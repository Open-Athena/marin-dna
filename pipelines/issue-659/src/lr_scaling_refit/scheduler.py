"""Dependency-aware multi-peer Iris scheduler with parameterized concurrency caps."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from lr_scaling_refit.s3_bus import BusClient, CoreWeaveS3Session, SsoExpiredError
from lr_scaling_refit.spec import (
    PINNED_PROD_BUS_ROOT,
    LrSweepRunSpec,
    RunKind,
)
from lr_scaling_refit.submit import (
    H100_PEERS,
    build_gpu_submit_argv,
    resolve_git_sha,
    resolve_iris_cmd,
    resolve_repo_root,
    resolve_topology_for_world_size,
)

log = logging.getLogger(__name__)

_ACTIVE_JOB_STATES = frozenset({"JOB_STATE_PENDING", "JOB_STATE_RUNNING", "JOB_STATE_BUILDING"})
_ACTIVE_STATE_FILTERS: tuple[str, ...] = ("running", "pending", "building")
_INTERACTIVE_BAND = "PRIORITY_BAND_INTERACTIVE"
_BATCH_BAND = "PRIORITY_BAND_BATCH"
DEFAULT_MAX_FAILED_ATTEMPTS = 3
DEFAULT_MAX_TOTAL_ATTEMPTS = 15


@dataclass(frozen=True)
class PeerCapacity:
    """Live H100 availability snapshot for one Iris peer."""

    peer_id: str
    reachable: bool
    total_h100: int
    free_h100: int
    interactive_held_h100: int
    batch_held_h100: int


@dataclass(frozen=True)
class ActiveJobRecord:
    """One currently active (running/pending/building) Iris job."""

    job_id: str
    state: str
    cluster: str
    priority: str
    gpu_count: int


@dataclass(frozen=True)
class SubmissionPlan:
    """Planned Iris submission for one run spec."""

    spec: LrSweepRunSpec
    spec_rel: str
    priority: str
    target_cluster: str
    job_name: str
    attempt: int


def _run_iris_rpc_json(endpoint: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    cmd = [*resolve_iris_cmd(), "--cluster=marin", "rpc", "controller", endpoint]
    if payload is not None:
        cmd.extend(["--json", json.dumps(payload)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Iris RPC {endpoint} failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    text = proc.stdout
    lines = [line for line in text.splitlines() if not line.startswith(("I202", "W202", "E202"))]
    joined = "\n".join(lines).strip()
    brace = joined.find("{")
    if brace < 0:
        raise RuntimeError(f"Unexpected Iris RPC {endpoint} output: {text[:200]!r}")
    return dict(json.loads(joined[brace:]))


def parse_peer_capacities(
    list_peers_payload: dict[str, Any],
    *,
    allowed_peers: tuple[str, ...] = H100_PEERS,
) -> list[PeerCapacity]:
    """Extract aggregated H100 peer capacity snapshots across positive-GPU backends."""
    out: list[PeerCapacity] = []
    allowed = set(allowed_peers)
    for peer in list_peers_payload.get("peers", []):
        peer_id = str(peer.get("peer_id", ""))
        if peer_id not in allowed:
            continue
        reachable = bool(peer.get("reachable", False))
        total_h100 = 0
        free_h100 = 0
        held_inter = 0
        held_batch = 0
        for backend in peer.get("backends", []):
            avail = backend.get("availability", {})
            tot_h100_b = int(avail.get("total_amounts", {}).get("h100", 0) or 0)
            if tot_h100_b <= 0:
                continue
            total_h100 += tot_h100_b
            free_h100 += int(avail.get("amounts", {}).get("h100", 0) or 0)
            for band_entry in avail.get("held_by_band", []):
                band = str(band_entry.get("band", ""))
                h100_val = int(band_entry.get("amounts", {}).get("h100", 0) or 0)
                if band == _INTERACTIVE_BAND:
                    held_inter += h100_val
                elif band == _BATCH_BAND:
                    held_batch += h100_val
        if total_h100 > 0:
            out.append(
                PeerCapacity(
                    peer_id=peer_id,
                    reachable=reachable,
                    total_h100=total_h100,
                    free_h100=free_h100,
                    interactive_held_h100=held_inter,
                    batch_held_h100=held_batch,
                )
            )
    return out


def fetch_peer_capacities(
    *,
    allowed_peers: tuple[str, ...] = H100_PEERS,
    rpc_fn: Callable[[str, dict[str, Any] | None], dict[str, Any]] = _run_iris_rpc_json,
) -> list[PeerCapacity]:
    """Query live H100 capacity across reachable Iris peers."""
    payload = rpc_fn("list-peers", None)
    return parse_peer_capacities(payload, allowed_peers=allowed_peers)


def _priority_from_band(band: str) -> str:
    if band == _INTERACTIVE_BAND:
        return "interactive"
    if band == _BATCH_BAND:
        return "batch"
    return "batch"


def fetch_active_user_jobs(
    *,
    user: str = "eczech",
    page_size: int = 100,
    max_pages: int = 20,
    rpc_fn: Callable[[str, dict[str, Any] | None], dict[str, Any]] = _run_iris_rpc_json,
) -> list[ActiveJobRecord]:
    """Return all currently active Iris jobs for ``user``, failing closed on truncation."""
    prefix = f"/{user}/"
    seen_ids: set[str] = set()
    active_entries: list[dict[str, Any]] = []

    for state_filter in _ACTIVE_STATE_FILTERS:
        offset = 0
        pages = 0
        while True:
            listing = rpc_fn(
                "list-jobs",
                {
                    "query": {
                        "job_id_prefix": prefix,
                        "state_filter": state_filter,
                        "limit": page_size,
                        "offset": offset,
                    }
                },
            )
            page_jobs = list(listing.get("jobs", []))
            for entry in page_jobs:
                job_id = str(entry.get("job_id", ""))
                state = str(entry.get("state", ""))
                if not job_id.startswith(prefix) or state not in _ACTIVE_JOB_STATES:
                    continue
                if job_id not in seen_ids:
                    seen_ids.add(job_id)
                    active_entries.append(entry)

            has_more = bool(listing.get("has_more", False))
            if not has_more:
                break
            pages += 1
            if not page_jobs or pages >= max_pages:
                raise RuntimeError(
                    f"Iris list-jobs truncated for prefix={prefix!r} state={state_filter!r} "
                    f"(pages={pages}, offset={offset}, total_count={listing.get('total_count')}); "
                    "refusing to schedule with incomplete active-job visibility"
                )
            offset += len(page_jobs)

    active: list[ActiveJobRecord] = []
    for entry in active_entries:
        job_id = str(entry["job_id"])
        state = str(entry["state"])
        detail = rpc_fn("get-job-status", {"job_id": job_id})
        job_obj = detail.get("job", {})
        req_obj = detail.get("request", {})
        gpu_per_task = int(
            job_obj.get("resources", {}).get("device", {}).get("gpu", {}).get("count", 0) or 0
        )
        task_count = max(1, int(job_obj.get("task_count", 1) or 1))
        band = str(req_obj.get("priority_band", ""))
        active.append(
            ActiveJobRecord(
                job_id=job_id,
                state=state,
                cluster=str(job_obj.get("cluster", "")),
                priority=_priority_from_band(band),
                gpu_count=gpu_per_task * task_count,
            )
        )
    return active


def choose_peer_for_job(
    peers: list[PeerCapacity],
    *,
    priority: str,
    gpus_needed: int,
    planned_gpus_by_peer: dict[str, int],
) -> str:
    """Select the best reachable H100 peer given priority band and already-planned load."""
    reachable = [p for p in peers if p.reachable and p.total_h100 >= gpus_needed]
    if not reachable:
        raise RuntimeError(f"No reachable H100 peer can fit {gpus_needed} GPUs")

    def _score(peer: PeerCapacity) -> tuple[float, float, str]:
        planned = planned_gpus_by_peer.get(peer.peer_id, 0)
        eff_free = peer.free_h100 - planned
        if priority == "interactive":
            headroom = (peer.free_h100 + peer.batch_held_h100) - planned
            return (1.0 if eff_free >= gpus_needed else 0.0, float(headroom), peer.peer_id)
        non_inter_avail = (peer.total_h100 - peer.interactive_held_h100) - planned
        return (1.0 if eff_free >= gpus_needed else 0.0, float(non_inter_avail), peer.peer_id)

    best = max(reachable, key=_score)
    return best.peer_id


def _is_run_active(run_id: str, active_jobs: list[ActiveJobRecord], *, user: str) -> bool:
    prefix = f"/{user}/mdna-exp659-{run_id}"
    for job in active_jobs:
        if job.job_id == prefix or job.job_id.startswith(f"{prefix}-a"):
            return True
    return False


def plan_next_submissions(
    *,
    specs: list[LrSweepRunSpec],
    completed_run_ids: set[str],
    ready_branch80_parent_ids: set[str],
    active_jobs: list[ActiveJobRecord],
    peers: list[PeerCapacity],
    attempt_counts: dict[str, int],
    terminal_run_ids: set[str] | None = None,
    user: str = "eczech",
    interactive_max_gpus: int = 0,
    batch_max_gpus: int = 256,
    interactive_tiers: tuple[int, ...] = (1,),
    max_submissions: int | None = None,
    max_total_attempts: int = DEFAULT_MAX_TOTAL_ATTEMPTS,
) -> list[SubmissionPlan]:
    """Plan next Iris submissions obeying strict per-band GPU caps and dependency order."""
    if interactive_max_gpus < 0 or batch_max_gpus < 0:
        raise ValueError("GPU concurrency caps must be non-negative")

    inter_used = sum(j.gpu_count for j in active_jobs if j.priority == "interactive")
    batch_used = sum(j.gpu_count for j in active_jobs if j.priority == "batch")
    done_or_terminal = set(completed_run_ids) | set(terminal_run_ids or set())

    eligible: list[LrSweepRunSpec] = []
    for spec in specs:
        if spec.run_id in done_or_terminal:
            continue
        if attempt_counts.get(spec.run_id, 0) >= max_total_attempts:
            continue
        if _is_run_active(spec.run_id, active_jobs, user=user):
            continue
        if (
            spec.run_kind == RunKind.WSM_BRANCH.value
            and spec.parent_run_id not in ready_branch80_parent_ids
        ):
            continue
        eligible.append(spec)

    def _sort_key(spec: LrSweepRunSpec) -> tuple[int, int, float, str]:
        is_wsm = 0 if spec.run_kind == RunKind.WSM_BRANCH.value else 1
        return (spec.schedule_tier, is_wsm, -spec.estimated_gpu_hours, spec.run_id)

    eligible.sort(key=_sort_key)

    inter_tier_set = set(interactive_tiers)
    planned_by_peer: dict[str, int] = {}
    plans: list[SubmissionPlan] = []

    for spec in eligible:
        if max_submissions is not None and len(plans) >= max_submissions:
            break
        gpus = spec.world_size
        chosen_priority: str | None = None
        if spec.schedule_tier in inter_tier_set and inter_used + gpus <= interactive_max_gpus:
            chosen_priority = "interactive"
            inter_used += gpus
        elif batch_used + gpus <= batch_max_gpus:
            chosen_priority = "batch"
            batch_used += gpus
        else:
            continue

        peer_id = choose_peer_for_job(
            peers,
            priority=chosen_priority,
            gpus_needed=gpus,
            planned_gpus_by_peer=planned_by_peer,
        )
        planned_by_peer[peer_id] = planned_by_peer.get(peer_id, 0) + gpus
        next_attempt = attempt_counts.get(spec.run_id, 0) + 1
        job_name = (
            f"mdna-exp659-{spec.run_id}"
            if next_attempt == 1
            else f"mdna-exp659-{spec.run_id}-a{next_attempt}"
        )
        plans.append(
            SubmissionPlan(
                spec=spec,
                spec_rel=f"specs/{spec.run_id}.json",
                priority=chosen_priority,
                target_cluster=peer_id,
                job_name=job_name,
                attempt=next_attempt,
            )
        )

    return plans


def _check_branch80_ready(spec: LrSweepRunSpec, *, s3_session: CoreWeaveS3Session) -> bool:
    if spec.branch80_checkpoint_root is None:
        return False
    s3_session.ensure_credentials()
    from rigging.filesystem.storage_path import StoragePath

    return bool(StoragePath(f"{spec.branch80_checkpoint_root.rstrip('/')}/latest.json").exists())


def _save_scheduler_state(
    bus: BusClient,
    *,
    attempt_counts: dict[str, int],
    failed_attempts: dict[str, int],
    last_failed_attempt_seen: dict[str, int],
) -> None:
    bus.write_json(
        "scheduler_state.json",
        {
            "updated_unix": time.time(),
            "attempt_counts": attempt_counts,
            "failed_attempts": failed_attempts,
            "last_failed_attempt_seen": last_failed_attempt_seen,
        },
    )


def run_scheduler_once(
    *,
    bus: BusClient,
    s3_session: CoreWeaveS3Session | None,
    user: str,
    interactive_max_gpus: int,
    batch_max_gpus: int,
    interactive_tiers: tuple[int, ...],
    allowed_peers: tuple[str, ...],
    max_submissions: int | None,
    dry_run: bool,
    max_failed_attempts: int = DEFAULT_MAX_FAILED_ATTEMPTS,
    max_total_attempts: int = DEFAULT_MAX_TOTAL_ATTEMPTS,
    branch80_ready_fn: Callable[[LrSweepRunSpec], bool] | None = None,
    fetch_active_fn: Callable[[], list[ActiveJobRecord]] | None = None,
    fetch_peers_fn: Callable[[], list[PeerCapacity]] | None = None,
    submit_fn: Callable[[list[str]], int] | None = None,
) -> dict[str, Any]:
    """Run one scheduling pass: inspect bus + Iris state, enforce caps/retries, and persist state."""
    spec_rels = bus.list_json("specs")
    specs: list[LrSweepRunSpec] = []
    for rel in spec_rels:
        raw = bus.read_json(rel)
        if raw is not None:
            specs.append(LrSweepRunSpec.from_dict(raw))

    result_status_by_id: dict[str, str] = {}
    for rel in bus.list_json("results"):
        rec = bus.read_json(rel)
        if rec is not None and "run_id" in rec:
            result_status_by_id[str(rec["run_id"])] = str(rec.get("status", "unknown"))

    completed_ids = {rid for rid, st in result_status_by_id.items() if st == "completed"}
    diverged_ids = {rid for rid, st in result_status_by_id.items() if st == "diverged"}
    failed_result_ids = {rid for rid, st in result_status_by_id.items() if st == "failed"}

    state_raw = bus.read_json("scheduler_state.json") or {}
    attempt_counts: dict[str, int] = {
        str(k): int(v) for k, v in state_raw.get("attempt_counts", {}).items()
    }
    failed_attempts: dict[str, int] = {
        str(k): int(v) for k, v in state_raw.get("failed_attempts", {}).items()
    }
    last_failed_attempt_seen: dict[str, int] = {
        str(k): int(v) for k, v in state_raw.get("last_failed_attempt_seen", {}).items()
    }

    active_jobs = (
        fetch_active_fn() if fetch_active_fn is not None else fetch_active_user_jobs(user=user)
    )
    peers = (
        fetch_peers_fn()
        if fetch_peers_fn is not None
        else fetch_peer_capacities(allowed_peers=allowed_peers)
    )

    state_dirty = False
    for rid in failed_result_ids:
        if _is_run_active(rid, active_jobs, user=user):
            continue
        cur_attempt = max(1, attempt_counts.get(rid, 0))
        if cur_attempt > last_failed_attempt_seen.get(rid, 0):
            failed_attempts[rid] = failed_attempts.get(rid, 0) + 1
            last_failed_attempt_seen[rid] = cur_attempt
            state_dirty = True

    def _is_b80_ready(sp: LrSweepRunSpec) -> bool:
        if branch80_ready_fn is not None:
            return branch80_ready_fn(sp)
        assert s3_session is not None
        return _check_branch80_ready(sp, s3_session=s3_session)

    # Require actual branch80 checkpoint readiness unconditionally and exclude diverged parents.
    ready_parents: set[str] = set()
    missing_b80_completed_parents: set[str] = set()
    for spec in specs:
        if spec.branch80_checkpoint_root is None or spec.run_id in diverged_ids:
            continue
        if _is_b80_ready(spec):
            ready_parents.add(spec.run_id)
        elif spec.run_id in completed_ids:
            missing_b80_completed_parents.add(spec.run_id)

    settled_ids = completed_ids | diverged_ids
    failed_capped_ids = {
        sp.run_id
        for sp in specs
        if sp.run_id not in settled_ids
        and not _is_run_active(sp.run_id, active_jobs, user=user)
        and (
            (
                sp.run_id in failed_result_ids
                and failed_attempts.get(sp.run_id, 0) >= max_failed_attempts
            )
            or attempt_counts.get(sp.run_id, 0) >= max_total_attempts
        )
    }
    skipped_wsm_ids: set[str] = set()
    for spec in specs:
        if spec.run_kind != RunKind.WSM_BRANCH.value:
            continue
        if spec.run_id in settled_ids or _is_run_active(spec.run_id, active_jobs, user=user):
            continue
        parent_id = spec.parent_run_id
        if (
            parent_id in diverged_ids
            or parent_id in missing_b80_completed_parents
            or parent_id in failed_capped_ids
        ):
            skipped_wsm_ids.add(spec.run_id)

    terminal_ids = completed_ids | diverged_ids | failed_capped_ids | skipped_wsm_ids

    plans = plan_next_submissions(
        specs=specs,
        completed_run_ids=completed_ids,
        ready_branch80_parent_ids=ready_parents,
        active_jobs=active_jobs,
        peers=peers,
        attempt_counts=attempt_counts,
        terminal_run_ids=terminal_ids,
        user=user,
        interactive_max_gpus=interactive_max_gpus,
        batch_max_gpus=batch_max_gpus,
        interactive_tiers=interactive_tiers,
        max_submissions=max_submissions,
        max_total_attempts=max_total_attempts,
    )

    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)
    submitted: list[dict[str, Any]] = []
    try:
        for plan in plans:
            replicas, nproc = resolve_topology_for_world_size(plan.spec.world_size)
            argv = build_gpu_submit_argv(
                job_name=plan.job_name,
                bus_root=bus.root,
                spec_rels=[plan.spec_rel],
                target_cluster=plan.target_cluster,
                nproc_per_node=nproc,
                replicas=replicas,
                user=user,
                priority=plan.priority,
                timeout_seconds=plan.spec.timeout_seconds,
                enable_wandb=plan.spec.enable_wandb,
                git_sha=git_sha,
                no_wait=True,
            )
            entry: dict[str, Any] = {
                "run_id": plan.spec.run_id,
                "job_name": plan.job_name,
                "priority": plan.priority,
                "target_cluster": plan.target_cluster,
                "gpus": plan.spec.world_size,
                "attempt": plan.attempt,
                "dry_run": dry_run,
            }
            if not dry_run:
                rc = (
                    submit_fn(argv)
                    if submit_fn is not None
                    else subprocess.call(argv, cwd=repo_root)
                )
                entry["submit_rc"] = rc
                if rc == 0:
                    attempt_counts[plan.spec.run_id] = plan.attempt
                    state_dirty = True
                    _save_scheduler_state(
                        bus,
                        attempt_counts=attempt_counts,
                        failed_attempts=failed_attempts,
                        last_failed_attempt_seen=last_failed_attempt_seen,
                    )
                    state_dirty = False
            submitted.append(entry)
    finally:
        if not dry_run and state_dirty:
            _save_scheduler_state(
                bus,
                attempt_counts=attempt_counts,
                failed_attempts=failed_attempts,
                last_failed_attempt_seen=last_failed_attempt_seen,
            )

    return {
        "total_staged": len(specs),
        "completed_count": len(completed_ids),
        "diverged_count": len(diverged_ids),
        "failed_capped_count": len(failed_capped_ids),
        "skipped_wsm_count": len(skipped_wsm_ids),
        "terminal_count": len(terminal_ids),
        "failed_capped_runs": sorted(failed_capped_ids),
        "skipped_wsm_runs": sorted(skipped_wsm_ids),
        "active_user_jobs": len(active_jobs),
        "active_interactive_gpus": sum(
            j.gpu_count for j in active_jobs if j.priority == "interactive"
        ),
        "active_batch_gpus": sum(j.gpu_count for j in active_jobs if j.priority == "batch"),
        "planned_or_submitted": submitted,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Multi-peer dependency-aware scheduler for Issue #659"
    )
    parser.add_argument("--bus-root", default=PINNED_PROD_BUS_ROOT)
    parser.add_argument("--user", default="eczech")
    parser.add_argument("--interactive-max-gpus", type=int, default=0)
    parser.add_argument("--batch-max-gpus", type=int, default=256)
    parser.add_argument(
        "--interactive-tiers",
        default="1",
        help="Comma-separated schedule_tier integers eligible for interactive band (e.g. '1' or '1,2')",
    )
    parser.add_argument(
        "--peers",
        default=",".join(H100_PEERS),
        help="Comma-separated H100 Iris peer IDs",
    )
    parser.add_argument("--max-submissions", type=int, default=None)
    parser.add_argument("--max-failed-attempts", type=int, default=DEFAULT_MAX_FAILED_ATTEMPTS)
    parser.add_argument("--max-total-attempts", type=int, default=DEFAULT_MAX_TOTAL_ATTEMPTS)
    parser.add_argument("--poll-seconds", type=int, default=0, help="0 = single pass; >0 = loop")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    tiers = tuple(int(x.strip()) for x in args.interactive_tiers.split(",") if x.strip())
    peers = tuple(x.strip() for x in args.peers.split(",") if x.strip())
    s3_session = CoreWeaveS3Session()
    bus = BusClient(args.bus_root, s3_session=s3_session)
    consecutive_errors = 0
    try:
        while True:
            try:
                summary = run_scheduler_once(
                    bus=bus,
                    s3_session=s3_session,
                    user=args.user,
                    interactive_max_gpus=args.interactive_max_gpus,
                    batch_max_gpus=args.batch_max_gpus,
                    interactive_tiers=tiers,
                    allowed_peers=peers,
                    max_submissions=args.max_submissions,
                    dry_run=args.dry_run,
                    max_failed_attempts=args.max_failed_attempts,
                    max_total_attempts=args.max_total_attempts,
                )
                consecutive_errors = 0
            except SsoExpiredError:
                raise
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                if args.poll_seconds <= 0:
                    raise
                consecutive_errors += 1
                backoff = min(max(10, args.poll_seconds), 15 * consecutive_errors)
                log.warning(
                    "Transient scheduler poll error (%s: %s); retrying in %ds",
                    type(exc).__name__,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
                continue

            print(json.dumps(summary, indent=2), flush=True)
            if args.poll_seconds <= 0:
                return 0
            if summary["terminal_count"] >= summary["total_staged"] and summary["total_staged"] > 0:
                return 0
            time.sleep(args.poll_seconds)
    finally:
        s3_session.close()


if __name__ == "__main__":
    raise SystemExit(main())
