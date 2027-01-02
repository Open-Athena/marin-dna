"""Iris job submission, dry-run audit, and multi-node gang launcher for Issue #661."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from reference_isoflops.runner import ensure_python_include_path
from reference_isoflops.s3_bus import BusClient, CoreWeaveS3Session
from reference_isoflops.spec import (
    PINNED_PROD_BUS_ROOT,
    PINNED_SMOKE_BUS_ROOT,
    PINNED_SMOKE_TMP_ROOT,
    PINNED_TMP_ROOT,
    IsoFlopRunSpec,
    build_deeper_holdout_d640_l8_spec,
    build_endpoint_extension_spec,
    build_narrow_width_extension_specs,
    build_production_manifest,
    build_smoke_a_specs,
    build_smoke_b_spec,
    format_manifest_table,
)

C_INCLUDE_PYTHON313 = "/uv/cache/python/cpython-3.13-linux-x86_64-gnu/include/python3.13"
DEFAULT_WANDB_SECRET_REF = "secret/tasks/users/me/wandb"
_LOOPBACK_HOSTS = frozenset({"", "127.0.0.1", "localhost", "::1"})

_GPU_RESOURCES: dict[int, tuple[int, str, str]] = {
    1: (8, "64GB", "128GB"),
    2: (16, "128GB", "192GB"),
    4: (24, "192GB", "256GB"),
    8: (32, "256GB", "256GB"),
}

CPU_CAPABLE_PEERS: tuple[str, ...] = ("cw-rno2a", "cw-us-east-02a")
H100_PEERS: tuple[str, ...] = ("cw-rno2a", "cw-us-east-02a", "cw-us-west-01a")


def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def resolve_git_sha(repo_root: Path) -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def resolve_iris_cmd() -> list[str]:
    if shutil.which("iris") is not None:
        return ["iris"]
    return [
        "uvx",
        "--from",
        "marin-iris",
        "--with",
        "marin-finelog==0.2.101.dev50424389447",
        "iris",
    ]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("0.0.0.0", 0))
        return int(sock.getsockname()[1])


def run_with_sigterm_forwarding(cmd: list[str]) -> int:
    """Spawn a child process, forward SIGTERM cleanly, and wait for graceful exit."""
    proc = subprocess.Popen(cmd)
    prev_handler = signal.getsignal(signal.SIGTERM)

    def _forward_sigterm(signum: int, _frame: Any) -> None:
        if proc.poll() is None:
            try:
                proc.send_signal(signum)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGTERM, _forward_sigterm)
    try:
        return int(proc.wait())
    finally:
        signal.signal(signal.SIGTERM, prev_handler)


def resolve_gang_coordination(
    *,
    expect_replicas: int,
    env: dict[str, str] | None = None,
) -> tuple[int, int, str]:
    """Validate Iris gang task count, task_index, and routable advertise_host."""
    e = env if env is not None else dict(os.environ)
    raw_num_tasks = e.get("IRIS_NUM_TASKS")
    if expect_replicas > 1 and not raw_num_tasks:
        raise RuntimeError(
            f"Multi-node gang requires IRIS_NUM_TASKS={expect_replicas}, but env var is unset"
        )
    num_tasks = int(raw_num_tasks) if raw_num_tasks else 1
    if num_tasks != expect_replicas:
        raise RuntimeError(
            f"Expected {expect_replicas} Iris gang tasks, got IRIS_NUM_TASKS={num_tasks}"
        )
    advertise_host = e.get("IRIS_ADVERTISE_HOST", "").strip()
    if num_tasks > 1 and advertise_host in _LOOPBACK_HOSTS:
        raise RuntimeError(
            f"Multi-node Iris gang requires non-loopback IRIS_ADVERTISE_HOST, got {advertise_host!r}"
        )
    task_index = 0
    if num_tasks > 1:
        raw_task_id = e.get("IRIS_TASK_ID", "").strip()
        if not raw_task_id:
            raise RuntimeError("Multi-node gang requires IRIS_TASK_ID")
        from iris.client.client import get_iris_ctx
        from iris.cluster.types import TaskAttempt

        ctx = get_iris_ctx()
        if ctx is not None and ctx.task_attempt is not None:
            raw_idx = ctx.task_attempt.task_id.task_index
        else:
            parsed = TaskAttempt.from_wire(raw_task_id)
            raw_idx = parsed.task_id.task_index
        if raw_idx is None:
            raise RuntimeError(
                f"Multi-node Iris gang task_index is None for IRIS_TASK_ID={raw_task_id!r}"
            )
        task_index = int(raw_idx)
    return num_tasks, task_index, advertise_host


def resolve_master_endpoint_url(
    resolver: Any,
    *,
    endpoint_name: str = "torch-master",
    timeout_seconds: float = 300.0,
    poll_interval: float = 2.0,
) -> tuple[str, str]:
    """Poll Iris resolver for the master endpoint published by gang task 0."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        resolved = resolver.resolve(endpoint_name)
        if not resolved.is_empty:
            url = str(resolved.endpoints[0].url)
            if "://" in url:
                url = url.split("://", 1)[1]
            master_addr, master_port = url.rsplit(":", 1)
            return master_addr, master_port
        time.sleep(poll_interval)
    raise TimeoutError(f"Timed out resolving {endpoint_name!r} endpoint from Iris task 0")


def launch_inside_iris(
    runner_args: list[str],
    *,
    nproc_per_node: int = 8,
    expect_replicas: int = 1,
) -> int:
    """Launch torchrun across 1 or N Iris gang tasks using ctx.registry.registered."""
    os.environ.setdefault("C_INCLUDE_PATH", C_INCLUDE_PYTHON313)
    ensure_python_include_path()
    num_tasks, task_index, advertise_host = resolve_gang_coordination(
        expect_replicas=expect_replicas
    )
    if num_tasks == 1:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={nproc_per_node}",
            "-m",
            "reference_isoflops.runner",
            *runner_args,
        ]
        return run_with_sigterm_forwarding(cmd)

    from iris.client.client import iris_ctx

    ctx = iris_ctx()
    if task_index == 0:
        port = _free_port()
        master_addr = advertise_host
        master_port = str(port)
        with ctx.registry.registered("torch-master", f"{master_addr}:{master_port}"):
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nnodes={num_tasks}",
                "--node_rank=0",
                f"--nproc_per_node={nproc_per_node}",
                f"--master_addr={master_addr}",
                f"--master_port={master_port}",
                "-m",
                "reference_isoflops.runner",
                *runner_args,
            ]
            return run_with_sigterm_forwarding(cmd)

    master_addr, master_port = resolve_master_endpoint_url(
        ctx.resolver, endpoint_name="torch-master"
    )
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nnodes={num_tasks}",
        f"--node_rank={task_index}",
        f"--nproc_per_node={nproc_per_node}",
        f"--master_addr={master_addr}",
        f"--master_port={master_port}",
        "-m",
        "reference_isoflops.runner",
        *runner_args,
    ]
    return run_with_sigterm_forwarding(cmd)


def resolve_topology_for_world_size(world_size: int) -> tuple[int, int]:
    """Map world_size to exact (replicas, nproc_per_node) validated against whole-node GPUs."""
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if world_size <= 8:
        nproc = world_size
        replicas = 1
    else:
        nproc = 8
        replicas = world_size // 8
    if nproc not in _GPU_RESOURCES or replicas * nproc != world_size:
        raise ValueError(
            f"Unsupported world_size={world_size}: expected <=8 in {sorted(_GPU_RESOURCES)} "
            "or a positive multiple of 8"
        )
    return replicas, nproc


def build_gpu_submit_argv(
    *,
    job_name: str,
    bus_root: str,
    spec_rels: list[str],
    target_cluster: str,
    nproc_per_node: int = 8,
    replicas: int = 1,
    user: str = "eczech",
    priority: str = "batch",
    timeout_seconds: int = 21600,
    enable_wandb: bool = True,
    git_sha: str = "unknown",
    no_wait: bool = True,
) -> list[str]:
    """Build exact Iris H100 job submission argv with OpenBao-only secrets and exec SIGTERM."""
    if target_cluster not in H100_PEERS:
        raise ValueError(f"Unsupported H100 peer {target_cluster!r}; expected one of {H100_PEERS}")
    if nproc_per_node not in _GPU_RESOURCES:
        raise ValueError(
            f"Unsupported nproc_per_node={nproc_per_node}; expected {sorted(_GPU_RESOURCES)}"
        )
    if replicas < 1:
        raise ValueError(f"replicas must be >= 1, got {replicas}")
    cpus, memory, disk = _GPU_RESOURCES[nproc_per_node]
    spec_flags = " ".join(f"--spec-rel {shlex.quote(s)}" for s in spec_rels)
    runner_flags = f"--bus-root {shlex.quote(bus_root)} {spec_flags}"

    if nproc_per_node == 1 and replicas == 1:
        exec_cmd = (
            "uv run --locked --python-preference only-managed "
            f"python -m reference_isoflops.runner {runner_flags}"
        )
    elif replicas == 1:
        exec_cmd = (
            "uv run --locked --python-preference only-managed "
            f"python -m torch.distributed.run --standalone --nproc_per_node={nproc_per_node} "
            f"-m reference_isoflops.runner {runner_flags}"
        )
    else:
        exec_cmd = (
            "uv run --locked --python-preference only-managed "
            f"python -m reference_isoflops.submit launch-gang "
            f"--nproc-per-node {nproc_per_node} --expect-replicas {replicas} "
            f"-- {runner_flags}"
        )

    env_lines = [
        "set -euo pipefail",
        f"export C_INCLUDE_PATH={shlex.quote(C_INCLUDE_PYTHON313)}",
        f"export MARIN_GIT_SHA={shlex.quote(git_sha)}",
    ]
    if enable_wandb:
        env_lines.append("export WANDB_BASE_URL=https://api.forge.coreweave.com")
    env_lines.append("cd pipelines/issue-661")
    env_lines.append(f"exec {exec_cmd}")
    bash_cmd = "; ".join(env_lines)

    argv = [
        *resolve_iris_cmd(),
        "--cluster=marin",
        "job",
        "run",
        "--user",
        user,
        "--priority",
        priority,
        "--target-cluster",
        target_cluster,
        "--gpu",
        f"H100x{nproc_per_node}",
        "--replicas",
        str(replicas),
        "--cpu",
        str(cpus),
        "--memory",
        memory,
        "--disk",
        disk,
        "--timeout",
        str(timeout_seconds),
        "--termination-grace",
        "300",
        "--enable-extra-resources",
        "--no-sync",
        "--secret-behavior",
        "isolate",
        "--job-name",
        job_name,
    ]
    if enable_wandb:
        argv.extend(
            [
                "--secret-ref",
                DEFAULT_WANDB_SECRET_REF,
                "--egress-allow",
                "api.forge.coreweave.com",
                "--egress-allow",
                "forge.coreweave.com",
            ]
        )
    if no_wait:
        argv.append("--no-wait")
    argv.extend(["--", "bash", "-c", bash_cmd])
    return argv


def build_cpu_verify_argv(
    *,
    job_name: str,
    bus_root: str,
    target_cluster: str = "cw-rno2a",
    user: str = "eczech",
    priority: str = "batch",
    backfill: bool = False,
    include_smoke: bool = False,
    git_sha: str = "unknown",
    no_wait: bool = False,
) -> list[str]:
    """Build Iris CPU batch W&B verification/backfill argv (CPU-capable peers only)."""
    if target_cluster not in CPU_CAPABLE_PEERS:
        raise ValueError(
            f"CPU verifier must run on a CPU-capable peer {CPU_CAPABLE_PEERS}, "
            f"got {target_cluster!r}"
        )
    extra_flags = ""
    if backfill:
        extra_flags += " --backfill"
    if include_smoke:
        extra_flags += " --include-smoke"
    bash_cmd = (
        "set -euo pipefail; "
        f"export MARIN_GIT_SHA={shlex.quote(git_sha)}; "
        "export WANDB_BASE_URL=https://api.forge.coreweave.com; "
        "cd pipelines/issue-661; "
        "exec uv run --locked --python-preference only-managed "
        f"python -m reference_isoflops.wandb_verify --bus-root {shlex.quote(bus_root)}{extra_flags}"
    )
    argv = [
        *resolve_iris_cmd(),
        "--cluster=marin",
        "job",
        "run",
        "--user",
        user,
        "--priority",
        priority,
        "--target-cluster",
        target_cluster,
        "--cpu",
        "4",
        "--memory",
        "16GB",
        "--disk",
        "32GB",
        "--timeout",
        "3600",
        "--enable-extra-resources",
        "--no-sync",
        "--secret-behavior",
        "isolate",
        "--secret-ref",
        DEFAULT_WANDB_SECRET_REF,
        "--egress-allow",
        "api.forge.coreweave.com",
        "--egress-allow",
        "forge.coreweave.com",
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    argv.extend(["--", "bash", "-c", bash_cmd])
    return argv


def stage_specs_to_bus(bus: BusClient, specs: list[IsoFlopRunSpec]) -> list[str]:
    """Write every spec JSON under specs/<run_id>.json on the bus."""
    rels: list[str] = []
    for spec in specs:
        rel = f"specs/{spec.run_id}.json"
        bus.write_json(rel, spec.to_dict())
        rels.append(rel)
    return rels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Issue #661 Reference IsoFLOPs CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_dry = sub.add_parser("dry-run", help="Print and audit the exact 28-run manifest")
    p_dry.add_argument("--d832-ep", type=int, default=1)
    p_dry.add_argument("--d832-mb", type=int, default=None)
    p_dry.add_argument("--d832-ga", type=int, default=None)
    p_dry.add_argument("--d832-ac", action="store_true")
    p_dry.add_argument("--json-out", type=Path, default=None)

    p_stage = sub.add_parser("stage-prod", help="Stage 28 production specs onto S3 bus")
    p_stage.add_argument("--bus-root", default=PINNED_PROD_BUS_ROOT)
    p_stage.add_argument("--tmp-root", default=PINNED_TMP_ROOT)
    p_stage.add_argument("--d832-ep", type=int, default=1)
    p_stage.add_argument("--d832-mb", type=int, default=None)
    p_stage.add_argument("--d832-ga", type=int, default=None)
    p_stage.add_argument("--d832-ac", action="store_true")

    p_ext = sub.add_parser("stage-extension", help="Stage one stride-64 extension run")
    p_ext.add_argument("--bus-root", default=PINNED_PROD_BUS_ROOT)
    p_ext.add_argument("--tmp-root", default=PINNED_TMP_ROOT)
    p_ext.add_argument("--budget", required=True)
    p_ext.add_argument("--side", choices=("low", "high"), required=True)
    p_ext.add_argument("--width", type=int, default=None)
    p_ext.add_argument("--allow-multi-epoch", action="store_true")
    p_ext.add_argument("--timeout-seconds", type=int, default=None)
    p_ext.add_argument("--world-size", type=int, default=None)
    p_ext.add_argument("--ep", type=int, default=None)
    p_ext.add_argument("--mb", type=int, default=None)
    p_ext.add_argument("--ga", type=int, default=None)

    p_narrow = sub.add_parser(
        "stage-narrow-extensions",
        help="Stage the four approved narrower-width extension runs (1e19 d=320/256, 3e19 d=384/320)",
    )
    p_narrow.add_argument("--bus-root", default=PINNED_PROD_BUS_ROOT)
    p_narrow.add_argument("--tmp-root", default=PINNED_TMP_ROOT)

    p_holdout = sub.add_parser(
        "stage-holdout-d640-l8",
        help="Stage the single-epoch deeper-aspect-ratio holdout spec (ext-c1p46e20-d640-l8)",
    )
    p_holdout.add_argument("--bus-root", default=PINNED_PROD_BUS_ROOT)
    p_holdout.add_argument("--tmp-root", default=PINNED_TMP_ROOT)
    p_holdout.add_argument("--json-out", type=Path, default=None)

    p_smoke = sub.add_parser("stage-smoke", help="Stage Smoke A (d=832 EP1/EP8) and Smoke B (e2e)")
    p_smoke.add_argument("--bus-root", default=PINNED_SMOKE_BUS_ROOT)
    p_smoke.add_argument("--tmp-root", default=PINNED_SMOKE_TMP_ROOT)
    p_smoke.add_argument("--smoke-a-steps", type=int, default=20)
    p_smoke.add_argument("--smoke-a-mb", type=int, default=8)
    p_smoke.add_argument("--smoke-a-ga", type=int, default=1)
    p_smoke.add_argument("--smoke-b-steps", type=int, default=40)
    p_smoke.add_argument("--tag", default="r1")

    p_sub = sub.add_parser("submit-run", help="Submit one staged spec JSON directly to Iris")
    p_sub.add_argument("--bus-root", required=True)
    p_sub.add_argument("--spec-rel", required=True)
    p_sub.add_argument("--target-cluster", required=True)
    p_sub.add_argument("--priority", default="batch")
    p_sub.add_argument("--user", default="eczech")
    p_sub.add_argument("--job-name", default=None)
    p_sub.add_argument("--wait", action="store_true")
    p_sub.add_argument("--dry-run", action="store_true")

    p_gang = sub.add_parser("launch-gang", help="Internal Iris gang entrypoint")
    p_gang.add_argument("--nproc-per-node", type=int, default=8)
    p_gang.add_argument("--expect-replicas", type=int, default=1)
    p_gang.add_argument("runner_args", nargs=argparse.REMAINDER)

    p_wb = sub.add_parser("verify-wandb", help="Run Iris CPU OpenBao W&B verifier")
    p_wb.add_argument("--bus-root", default=PINNED_PROD_BUS_ROOT)
    p_wb.add_argument("--target-cluster", default="cw-rno2a")
    p_wb.add_argument("--priority", default="batch")
    p_wb.add_argument("--user", default="eczech")
    p_wb.add_argument("--backfill", action="store_true")
    p_wb.add_argument("--include-smoke", action="store_true")
    p_wb.add_argument("--no-wait", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "dry-run":
        specs = build_production_manifest(
            d832_ep=args.d832_ep,
            d832_microbatch=args.d832_mb,
            d832_grad_accum=args.d832_ga,
            d832_activation_checkpointing=args.d832_ac,
        )
        print(format_manifest_table(specs))
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps([s.to_dict() for s in specs], indent=2) + "\n",
                encoding="utf-8",
            )
        return 0

    if args.cmd == "launch-gang":
        r_args = list(args.runner_args)
        if r_args and r_args[0] == "--":
            r_args = r_args[1:]
        return launch_inside_iris(
            r_args,
            nproc_per_node=args.nproc_per_node,
            expect_replicas=args.expect_replicas,
        )

    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)

    if args.cmd == "verify-wandb":
        wb_argv = build_cpu_verify_argv(
            job_name=f"mdna-exp661-wandb-verify-{int(time.time()) % 100000}",
            bus_root=args.bus_root,
            target_cluster=args.target_cluster,
            user=args.user,
            priority=args.priority,
            backfill=args.backfill,
            include_smoke=args.include_smoke,
            git_sha=git_sha,
            no_wait=args.no_wait,
        )
        return int(subprocess.call(wb_argv, cwd=repo_root))

    s3_session = CoreWeaveS3Session() if args.bus_root.startswith("s3://") else None
    try:
        bus = BusClient(args.bus_root, s3_session=s3_session)
        if args.cmd == "stage-prod":
            specs = build_production_manifest(
                d832_ep=args.d832_ep,
                d832_microbatch=args.d832_mb,
                d832_grad_accum=args.d832_ga,
                d832_activation_checkpointing=args.d832_ac,
                tmp_root=args.tmp_root,
            )
            rels = stage_specs_to_bus(bus, specs)
            print(f"Staged {len(rels)} production specs to {bus.root}")
            print(format_manifest_table(specs))
            return 0

        if args.cmd == "stage-extension":
            spec = build_endpoint_extension_spec(
                budget_label=args.budget,
                side=args.side,
                width_override=args.width,
                allow_multi_epoch=args.allow_multi_epoch,
                timeout_seconds_override=args.timeout_seconds,
                world_size_override=args.world_size,
                ep_override=args.ep,
                microbatch_override=args.mb,
                grad_accum_override=args.ga,
                tmp_root=args.tmp_root,
            )
            rels = stage_specs_to_bus(bus, [spec])
            print(f"Staged extension spec {rels[0]} to {bus.root}")
            print(format_manifest_table([spec]))
            return 0

        if args.cmd == "stage-narrow-extensions":
            specs = build_narrow_width_extension_specs(tmp_root=args.tmp_root)
            rels = stage_specs_to_bus(bus, specs)
            print(f"Staged {len(rels)} narrow-width extension specs to {bus.root}:")
            for rel in rels:
                print(f"  {rel}")
            print(format_manifest_table(specs))
            return 0

        if args.cmd == "stage-holdout-d640-l8":
            spec = build_deeper_holdout_d640_l8_spec(tmp_root=args.tmp_root)
            if args.json_out is not None:
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                args.json_out.write_text(
                    json.dumps(spec.to_dict(), indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            rels = stage_specs_to_bus(bus, [spec])
            print(f"Staged holdout spec {rels[0]} to {bus.root}")
            print(format_manifest_table([spec]))
            return 0

        if args.cmd == "stage-smoke":
            smoke_specs = [
                *build_smoke_a_specs(
                    total_steps=args.smoke_a_steps,
                    microbatch_size=args.smoke_a_mb,
                    grad_accum_steps=args.smoke_a_ga,
                    tag=args.tag,
                ),
                build_smoke_b_spec(
                    total_steps=args.smoke_b_steps,
                    tag=args.tag,
                    tmp_root=args.tmp_root,
                ),
            ]
            rels = stage_specs_to_bus(bus, smoke_specs)
            print(f"Staged {len(rels)} smoke specs to {bus.root}:")
            for rel in rels:
                print(f"  {rel}")
            return 0

        if args.cmd == "submit-run":
            raw = bus.read_json(args.spec_rel)
            if raw is None:
                raise FileNotFoundError(f"Spec not found on bus: {args.spec_rel}")
            spec = IsoFlopRunSpec.from_dict(raw)
            replicas, nproc = resolve_topology_for_world_size(spec.world_size)
            job_name = args.job_name or f"mdna-exp661-{spec.run_id}"
            submit_argv = build_gpu_submit_argv(
                job_name=job_name,
                bus_root=args.bus_root,
                spec_rels=[args.spec_rel],
                target_cluster=args.target_cluster,
                nproc_per_node=nproc,
                replicas=replicas,
                user=args.user,
                priority=args.priority,
                timeout_seconds=spec.timeout_seconds,
                enable_wandb=spec.enable_wandb,
                git_sha=git_sha,
                no_wait=(not args.wait),
            )
            if args.dry_run:
                print(" ".join(shlex.quote(x) for x in submit_argv))
                return 0
            return int(subprocess.call(submit_argv, cwd=repo_root))
    finally:
        if s3_session is not None:
            s3_session.close()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
