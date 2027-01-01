"""Multi-peer paginated Iris scheduler with parameterized concurrency caps for Issue #661."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from reference_isoflops.s3_bus import BusClient, CoreWeaveS3Session, SsoExpiredError
from reference_isoflops.spec import PINNED_PROD_BUS_ROOT, IsoFlopRunSpec
from reference_isoflops.submit import (
    H100_PEERS,
    build_gpu_submit_argv,
    resolve_git_sha,
    resolve_iris_cmd,
    resolve_repo_root,
    resolve_topology_for_world_size,
)

log = logging.getLogger(__name__)

_ACTIVE_STATE_FILTERS: tuple[str, ...] = ("running", "pending", "building", "submitted")
_ACTIVE_JOB_STATES: frozenset[str] = frozenset(
    {
        "JOB_STATE_RUNNING",
        "JOB_STATE_PENDING",
        "JOB_STATE_BUILDING",
        "JOB_STATE_SUBMITTED",
    }
)
DEFAULT_MAX_FAILED_ATTEMPTS = 3
DEFAULT_MAX_TOTAL_ATTEMPTS = 12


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
    """One active Iris job owned by the target user."""

    job_id: str
    state: str
    cluster: str
    priority: str
    gpu_count: int
    task_state_counts: tuple[tuple[str, int], ...] = ()

    @property
    def building_tasks(self) -> int:
        return sum(
            cnt
            for st, cnt in self.task_state_counts
            if st.lower() in ("building", "task_state_building")
        )


@dataclass(frozen=True)
class SubmissionPlan:
    """Planned single Iris job submission."""

    spec: IsoFlopRunSpec
    spec_rel: str
    target_cluster: str
    priority: str
    job_name: str
    attempt: int


def _run_iris_rpc_json(
    method: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cmd = [*resolve_iris_cmd(), "--cluster=marin", "rpc", "controller", method]
    if payload is not None:
        cmd.extend(["--json", json.dumps(payload)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        if any(tok in err.lower() for tok in ("401", "403", "unauthorized", "access token")):
            raise SsoExpiredError(f"Iris RPC {method} auth failed: {err}")
        raise RuntimeError(f"Iris RPC {method} failed (rc={proc.returncode}): {err}")
    txt = proc.stdout
    idx = txt.find("{")
    if idx < 0:
        raise RuntimeError(f"Iris RPC {method} returned non-JSON stdout: {txt[:300]!r}")
    data = json.loads(txt[idx:])
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON dict from Iris RPC {method}")
    return data


def _priority_from_band(band: str) -> str:
    b = band.upper()
    if "INTERACTIVE" in b:
        return "interactive"
    if "PRODUCTION" in b:
        return "production"
    if "SCAVENGER" in b:
        return "scavenger"
    return "batch"


def parse_active_job_record(
    *,
    job_id: str,
    state: str,
    detail: dict[str, Any],
) -> ActiveJobRecord:
    """Parse exact multi-replica GPU count and task_state_counts from Iris get-job-status."""
    job_obj = detail.get("job", {}) if isinstance(detail.get("job"), dict) else {}
    req_obj = detail.get("request", {}) if isinstance(detail.get("request"), dict) else {}

    def _extract_gpu_count(container: dict[str, Any]) -> int:
        res = container.get("resources")
        if not isinstance(res, dict):
            return 0
        dev = res.get("device")
        if not isinstance(dev, dict):
            return 0
        gpu = dev.get("gpu")
        if not isinstance(gpu, dict):
            return 0
        return int(gpu.get("count") or 0)

    gpu_per_task = _extract_gpu_count(job_obj) or _extract_gpu_count(req_obj)
    raw_task_count = int(job_obj.get("task_count") or 0)
    raw_replicas = int(req_obj.get("replicas") or 0)
    task_count = max(1, raw_task_count, raw_replicas)

    raw_counts = job_obj.get("task_state_counts")
    task_state_counts: list[tuple[str, int]] = []
    if isinstance(raw_counts, dict):
        for k, v in sorted(raw_counts.items()):
            if isinstance(v, (int, float)) and int(v) > 0:
                task_state_counts.append((str(k), int(v)))

    band = str(req_obj.get("priority_band", ""))
    return ActiveJobRecord(
        job_id=job_id,
        state=state,
        cluster=str(job_obj.get("cluster", "")),
        priority=_priority_from_band(band),
        gpu_count=gpu_per_task * task_count,
        task_state_counts=tuple(task_state_counts),
    )


def fetch_peer_capacities(
    *,
    allowed_peers: tuple[str, ...] = H100_PEERS,
    rpc_fn: Callable[[str, dict[str, Any] | None], dict[str, Any]] = _run_iris_rpc_json,
) -> list[PeerCapacity]:
    """Query live H100 peer availability via Iris controller list-peers."""
    resp = rpc_fn("list-peers", None)
    allowed = set(allowed_peers)
    out: list[PeerCapacity] = []
    for peer in resp.get("peers", []):
        peer_id = str(peer.get("peer_id") or "")
        if peer_id not in allowed:
            continue
        reachable = bool(peer.get("reachable", False))
        total_h100 = 0
        free_h100 = 0
        inter_h100 = 0
        batch_h100 = 0
        for backend in peer.get("backends", []):
            avail = backend.get("availability", {})
            total_h100 += int(avail.get("total_amounts", {}).get("h100", 0) or 0)
            free_h100 += int(avail.get("amounts", {}).get("h100", 0) or 0)
            for held in avail.get("held_by_band", []):
                h_count = int(held.get("amounts", {}).get("h100", 0) or 0)
                band = str(held.get("band", "")).upper()
                if "INTERACTIVE" in band or "PRODUCTION" in band:
                    inter_h100 += h_count
                elif "BATCH" in band:
                    batch_h100 += h_count
        if total_h100 > 0:
            out.append(
                PeerCapacity(
                    peer_id=peer_id,
                    reachable=reachable,
                    total_h100=total_h100,
                    free_h100=free_h100,
                    interactive_held_h100=inter_h100,
                    batch_held_h100=batch_h100,
                )
            )
    return sorted(out, key=lambda p: p.peer_id)


def fetch_active_user_jobs(
    *,
    user: str = "eczech",
    page_size: int = 100,
    max_pages: int = 20,
    rpc_fn: Callable[[str, dict[str, Any] | None], dict[str, Any]] = _run_iris_rpc_json,
) -> list[ActiveJobRecord]:
    """Return all currently active Iris jobs for user, failing closed on pagination truncation."""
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
        active.append(parse_active_job_record(job_id=job_id, state=state, detail=detail))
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
    prefix = f"/{user}/mdna-exp661-{run_id}"
    for job in active_jobs:
        if job.job_id == prefix or job.job_id.startswith(f"{prefix}-a"):
            return True
    return False


def plan_next_submissions(
    *,
    specs: list[IsoFlopRunSpec],
    completed_run_ids: set[str],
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
    """Plan next Iris submissions obeying strict per-band GPU caps and long-pole priority."""
    if interactive_max_gpus < 0 or batch_max_gpus < 0:
        raise ValueError("GPU concurrency caps must be non-negative")
    terminal = terminal_run_ids if terminal_run_ids is not None else completed_run_ids

    used_interactive = sum(j.gpu_count for j in active_jobs if j.priority == "interactive")
    used_batch = sum(j.gpu_count for j in active_jobs if j.priority == "batch")

    eligible: list[IsoFlopRunSpec] = []
    for spec in specs:
        if spec.run_id in terminal:
            continue
        if _is_run_active(spec.run_id, active_jobs, user=user):
            continue
        if attempt_counts.get(spec.run_id, 0) >= max_total_attempts:
            continue
        eligible.append(spec)

    # Long-pole first: tier 1 (32g 3e19), tier 2 (16g 1e19), tier 3 (3e18/1e18);
    # within each tier, largest GPU count then largest token horizon first.
    eligible.sort(key=lambda s: (s.schedule_tier, -s.world_size, -s.realized_tokens, s.run_id))

    plans: list[SubmissionPlan] = []
    planned_gpus_by_peer: dict[str, int] = {}
    inter_tier_set = set(interactive_tiers)

    for spec in eligible:
        if max_submissions is not None and len(plans) >= max_submissions:
            break
        gpus = spec.world_size
        priority: str | None = None
        if spec.schedule_tier in inter_tier_set and used_interactive + gpus <= interactive_max_gpus:
            priority = "interactive"
            used_interactive += gpus
        elif used_batch + gpus <= batch_max_gpus:
            priority = "batch"
            used_batch += gpus
        if priority is None:
            continue

        peer_id = choose_peer_for_job(
            peers,
            priority=priority,
            gpus_needed=gpus,
            planned_gpus_by_peer=planned_gpus_by_peer,
        )
        planned_gpus_by_peer[peer_id] = planned_gpus_by_peer.get(peer_id, 0) + gpus
        attempt = attempt_counts.get(spec.run_id, 0) + 1
        job_name = f"mdna-exp661-{spec.run_id}-a{attempt}"
        plans.append(
            SubmissionPlan(
                spec=spec,
                spec_rel=f"specs/{spec.run_id}.json",
                target_cluster=peer_id,
                priority=priority,
                job_name=job_name,
                attempt=attempt,
            )
        )
    return plans


def _load_scheduler_state(bus: BusClient) -> tuple[dict[str, int], dict[str, list[str]]]:
    raw = bus.read_json("scheduler_state.json") or {}
    attempts = {str(k): int(v) for k, v in raw.get("attempt_counts", {}).items()}
    seen_failures = {
        str(k): [str(tok) for tok in v]
        for k, v in raw.get("seen_failure_ids", {}).items()
        if isinstance(v, list)
    }
    return attempts, seen_failures


def _save_scheduler_state(
    bus: BusClient,
    *,
    attempt_counts: dict[str, int],
    seen_failure_ids: dict[str, list[str]],
) -> None:
    bus.write_json(
        "scheduler_state.json",
        {
            "attempt_counts": attempt_counts,
            "seen_failure_ids": seen_failure_ids,
        },
    )


def _collect_distinct_failure_ids(
    bus: BusClient,
    *,
    run_id: str,
    existing_ids: set[str],
) -> set[str]:
    """Deduplicate failure records strictly by unique failure_id under runs/<run_id>/errors/."""
    merged = set(existing_ids)
    for rel in bus.list_json(f"runs/{run_id}/errors"):
        payload = bus.read_json(rel)
        if payload is None:
            continue
        fid = str(payload.get("failure_id") or rel)
        merged.add(fid)
    return merged


def run_scheduler_once(
    *,
    bus: BusClient,
    user: str = "eczech",
    interactive_max_gpus: int = 0,
    batch_max_gpus: int = 256,
    interactive_tiers: tuple[int, ...] = (1,),
    allowed_peers: tuple[str, ...] = H100_PEERS,
    max_submissions: int | None = None,
    dry_run: bool = False,
    max_failed_attempts: int = DEFAULT_MAX_FAILED_ATTEMPTS,
    max_total_attempts: int = DEFAULT_MAX_TOTAL_ATTEMPTS,
    rpc_fn: Callable[[str, dict[str, Any] | None], dict[str, Any]] = _run_iris_rpc_json,
    submit_fn: Callable[[list[str]], int] | None = None,
) -> dict[str, Any]:
    """Run one scheduling pass: inspect bus receipts, active Iris jobs, and submit eligible runs."""
    specs: list[IsoFlopRunSpec] = []
    for rel in bus.list_json("specs"):
        raw = bus.read_json(rel)
        if raw is not None:
            specs.append(IsoFlopRunSpec.from_dict(raw))

    attempt_counts, seen_failure_lists = _load_scheduler_state(bus)
    seen_failure_sets: dict[str, set[str]] = {k: set(v) for k, v in seen_failure_lists.items()}
    state_dirty = False

    active_jobs = fetch_active_user_jobs(user=user, rpc_fn=rpc_fn)
    peers = fetch_peer_capacities(allowed_peers=allowed_peers, rpc_fn=rpc_fn)

    completed_ids: set[str] = set()
    diverged_ids: set[str] = set()
    for rel in bus.list_json("results"):
        res = bus.read_json(rel)
        if res is None:
            continue
        run_id = str(res["run_id"])
        status = str(res.get("status", ""))
        if status == "completed":
            completed_ids.add(run_id)
        elif status == "diverged":
            diverged_ids.add(run_id)
        elif status == "failed":
            # Legacy compatibility: deduplicate strictly by failure_id if present in results/.
            fid = str(res.get("failure_id") or f"legacy:{rel}")
            prev = seen_failure_sets.setdefault(run_id, set())
            if fid not in prev:
                prev.add(fid)
                state_dirty = True

    failed_capped_ids: set[str] = set()
    for spec in specs:
        rid = spec.run_id
        if rid in completed_ids or rid in diverged_ids:
            continue
        if _is_run_active(rid, active_jobs, user=user):
            continue
        prev = seen_failure_sets.get(rid, set())
        updated = _collect_distinct_failure_ids(bus, run_id=rid, existing_ids=prev)
        if updated != prev:
            seen_failure_sets[rid] = updated
            state_dirty = True
        if len(updated) >= max_failed_attempts:
            failed_capped_ids.add(rid)

    terminal_ids = completed_ids | diverged_ids | failed_capped_ids

    plans = plan_next_submissions(
        specs=specs,
        completed_run_ids=completed_ids,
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
                "cluster": plan.target_cluster,
                "priority": plan.priority,
                "gpus": plan.spec.world_size,
                "attempt": plan.attempt,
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
                        seen_failure_ids={k: sorted(v) for k, v in seen_failure_sets.items()},
                    )
                    state_dirty = False
            submitted.append(entry)
    finally:
        if not dry_run and state_dirty:
            _save_scheduler_state(
                bus,
                attempt_counts=attempt_counts,
                seen_failure_ids={k: sorted(v) for k, v in seen_failure_sets.items()},
            )

    return {
        "total_staged": len(specs),
        "completed_count": len(completed_ids),
        "diverged_count": len(diverged_ids),
        "failed_capped_count": len(failed_capped_ids),
        "terminal_count": len(terminal_ids),
        "failed_capped_runs": sorted(failed_capped_ids),
        "active_user_jobs": len(active_jobs),
        "active_interactive_gpus": sum(
            j.gpu_count for j in active_jobs if j.priority == "interactive"
        ),
        "active_batch_gpus": sum(j.gpu_count for j in active_jobs if j.priority == "batch"),
        "active_building_jobs": [j.job_id for j in active_jobs if j.building_tasks > 0],
        "planned_or_submitted": submitted,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-peer Iris scheduler for Issue #661")
    parser.add_argument("--bus-root", default=PINNED_PROD_BUS_ROOT)
    parser.add_argument("--user", default="eczech")
    parser.add_argument("--interactive-max-gpus", type=int, default=0)
    parser.add_argument("--batch-max-gpus", type=int, default=256)
    parser.add_argument(
        "--interactive-tiers",
        default="1",
        help="Comma-separated schedule_tier integers eligible for interactive band (e.g. '1' or '1,2')",
    )
    parser.add_argument("--peers", default=",".join(H100_PEERS))
    parser.add_argument("--max-submissions", type=int, default=None)
    parser.add_argument("--max-failed-attempts", type=int, default=DEFAULT_MAX_FAILED_ATTEMPTS)
    parser.add_argument("--max-total-attempts", type=int, default=DEFAULT_MAX_TOTAL_ATTEMPTS)
    parser.add_argument("--poll-seconds", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    tiers = tuple(int(x.strip()) for x in args.interactive_tiers.split(",") if x.strip())
    peers = tuple(x.strip() for x in args.peers.split(",") if x.strip())
    s3_session = CoreWeaveS3Session() if args.bus_root.startswith("s3://") else None
    bus = BusClient(args.bus_root, s3_session=s3_session)
    consecutive_errors = 0
    try:
        while True:
            try:
                summary = run_scheduler_once(
                    bus=bus,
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
        if s3_session is not None:
            s3_session.close()


if __name__ == "__main__":
    raise SystemExit(main())
