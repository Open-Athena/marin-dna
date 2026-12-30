"""Iris batch submission and multi-node gang launcher for Issue #655."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any

from critical_batch_size.s3_bus import BusClient, CoreWeaveS3Session
from critical_batch_size.spec import (
    DEFAULT_GUARD_LR_MULTIPLIER,
    PINNED_PROD_BUS_ROOT,
    PINNED_TMP_ROOT,
    CriticalBatchRunSpec,
    build_batch_extension_spec,
    build_lr_guard_spec,
    build_production_grid,
    build_smoke_spec,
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


def _ensure_python_include_path() -> None:
    cur = os.environ.get("C_INCLUDE_PATH", "")
    if cur and any((Path(p) / "Python.h").is_file() for p in cur.split(":") if p):
        return
    inc = sysconfig.get_path("include")
    if inc and (Path(inc) / "Python.h").is_file():
        os.environ["C_INCLUDE_PATH"] = f"{inc}:{cur}" if cur else inc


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
    """Resolve task-0 master host:port via Iris ResolvedEndpoint.url."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        resolved = resolver.resolve(endpoint_name)
        if resolved.endpoints:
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
    _ensure_python_include_path()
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
            "critical_batch_size.runner",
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
                "critical_batch_size.runner",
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
        "critical_batch_size.runner",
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
    priority: str = "batch",
    timeout_seconds: int = 18000,
    enable_wandb: bool = True,
    git_sha: str = "unknown",
    no_wait: bool = True,
) -> list[str]:
    """Build exact Iris H100 job submission argv with OpenBao-only secrets and exec SIGTERM."""
    if target_cluster not in H100_PEERS:
        raise ValueError(
            f"Unsupported H100 peer {target_cluster!r}; expected one of {H100_PEERS}"
        )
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
            f"python -m critical_batch_size.runner {runner_flags}"
        )
    elif replicas == 1:
        exec_cmd = (
            "uv run --locked --python-preference only-managed "
            f"python -m torch.distributed.run --standalone --nproc_per_node={nproc_per_node} "
            f"-m critical_batch_size.runner {runner_flags}"
        )
    else:
        exec_cmd = (
            "uv run --locked --python-preference only-managed "
            f"python -m critical_batch_size.submit launch-gang "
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
    env_lines.append("cd pipelines/issue-655")
    env_lines.append(f"exec {exec_cmd}")
    bash_cmd = "; ".join(env_lines)

    argv = [
        *resolve_iris_cmd(),
        "--cluster=marin",
        "job",
        "run",
        "--user",
        "eczech",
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
        "cd pipelines/issue-655; "
        "exec uv run --locked --python-preference only-managed "
        f"python -m critical_batch_size.wandb_verify --bus-root {shlex.quote(bus_root)}{extra_flags}"
    )
    argv = [
        *resolve_iris_cmd(),
        "--cluster=marin",
        "job",
        "run",
        "--user",
        "eczech",
        "--priority",
        "batch",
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
        "--egress-allow",
        "api.forge.coreweave.com",
        "--egress-allow",
        "forge.coreweave.com",
        "--enable-extra-resources",
        "--no-sync",
        "--secret-behavior",
        "isolate",
        "--secret-ref",
        DEFAULT_WANDB_SECRET_REF,
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    argv.extend(["--", "bash", "-c", bash_cmd])
    return argv


def stage_specs_to_bus(
    bus: BusClient, specs: list[CriticalBatchRunSpec]
) -> list[str]:
    """Write spec JSON files onto the S3/local bus and return their relative paths."""
    rels: list[str] = []
    for spec in specs:
        rel = f"specs/{spec.run_id}.json"
        bus.write_json(rel, spec.to_dict())
        rels.append(rel)
    return rels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Iris submission and gang launcher for #655")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gang = sub.add_parser("launch-gang", help="Launch multi-node torchrun inside Iris gang")
    p_gang.add_argument("--nproc-per-node", type=int, default=8)
    p_gang.add_argument("--expect-replicas", type=int, default=1)
    p_gang.add_argument("runner_args", nargs=argparse.REMAINDER)

    p_smoke = sub.add_parser("submit-smoke", help="Stage and submit a fast GPU smoke test")
    p_smoke.add_argument("--bus-root", default=f"{PINNED_TMP_ROOT}/bus-smoke")
    p_smoke.add_argument("--target-cluster", default="cw-rno2a")
    p_smoke.add_argument("--world-size", type=int, default=8)
    p_smoke.add_argument("--global-batch-size", type=int, default=64)
    p_smoke.add_argument("--grad-accum-steps", type=int, default=1)
    p_smoke.add_argument("--total-steps", type=int, default=20)
    p_smoke.add_argument("--val-eval-every", type=int, default=0)
    p_smoke.add_argument("--run-suffix", default="r1")
    p_smoke.add_argument("--priority", default="batch")
    p_smoke.add_argument("--no-wait", action="store_true")

    p_grid = sub.add_parser("stage-grid", help="Stage all 12 core production specs onto the bus")
    p_grid.add_argument("--bus-root", default=PINNED_PROD_BUS_ROOT)
    p_grid.add_argument("--slice3-large-batch-world-size", type=int, default=32)
    p_grid.add_argument("--val-eval-every", type=int, default=None)

    p_guard = sub.add_parser("stage-guard", help="Stage one targeted 0.7x LR guard spec")
    p_guard.add_argument("--bus-root", default=PINNED_PROD_BUS_ROOT)
    p_guard.add_argument("--slice-id", required=True, choices=["s1", "s2", "s3"])
    p_guard.add_argument("--batch-size", type=int, default=None)
    p_guard.add_argument("--lr-multiplier", type=float, default=DEFAULT_GUARD_LR_MULTIPLIER)
    p_guard.add_argument("--world-size", type=int, default=None)
    p_guard.add_argument("--run-suffix", default="")

    p_ext = sub.add_parser("stage-extension", help="Stage an optional batch extension spec")
    p_ext.add_argument("--bus-root", default=PINNED_PROD_BUS_ROOT)
    p_ext.add_argument("--slice-id", default="s3", choices=["s1", "s2", "s3"])
    p_ext.add_argument("--batch-size", type=int, default=4096)
    p_ext.add_argument("--world-size", type=int, default=64)
    p_ext.add_argument("--run-suffix", default="")

    p_run = sub.add_parser("submit-spec", help="Submit one staged spec JSON on Iris")
    p_run.add_argument("--bus-root", required=True)
    p_run.add_argument("--spec-rel", required=True)
    p_run.add_argument("--target-cluster", required=True)
    p_run.add_argument("--timeout-seconds", type=int, default=18000)
    p_run.add_argument("--job-suffix", default="")
    p_run.add_argument("--priority", default="batch")
    p_run.add_argument("--wait", action="store_true")

    p_ver = sub.add_parser("submit-verify", help="Submit CPU W&B verification job")
    p_ver.add_argument("--bus-root", required=True)
    p_ver.add_argument("--target-cluster", default="cw-rno2a")
    p_ver.add_argument("--backfill", action="store_true")
    p_ver.add_argument("--include-smoke", action="store_true")
    p_ver.add_argument("--job-suffix", default="")

    args = parser.parse_args(argv)
    if args.cmd == "launch-gang":
        rargs = list(args.runner_args)
        if rargs and rargs[0] == "--":
            rargs = rargs[1:]
        return launch_inside_iris(
            rargs,
            nproc_per_node=args.nproc_per_node,
            expect_replicas=args.expect_replicas,
        )

    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)
    s3_session = CoreWeaveS3Session()
    try:
        if args.cmd == "submit-smoke":
            bus = BusClient(args.bus_root, s3_session=s3_session)
            spec = build_smoke_spec(
                run_suffix=args.run_suffix,
                world_size=args.world_size,
                global_batch_size=args.global_batch_size,
                grad_accum_steps=args.grad_accum_steps,
                total_steps=args.total_steps,
                val_eval_every=args.val_eval_every,
            )
            rel = stage_specs_to_bus(bus, [spec])[0]
            replicas, nproc = resolve_topology_for_world_size(spec.world_size)
            cmd = build_gpu_submit_argv(
                job_name=f"mdna-exp655-{spec.run_id}",
                bus_root=args.bus_root,
                spec_rels=[rel],
                target_cluster=args.target_cluster,
                nproc_per_node=nproc,
                replicas=replicas,
                priority=args.priority,
                timeout_seconds=3600,
                enable_wandb=spec.enable_wandb,
                git_sha=git_sha,
                no_wait=args.no_wait,
            )
            return subprocess.call(cmd, cwd=repo_root)

        if args.cmd == "stage-grid":
            bus = BusClient(args.bus_root, s3_session=s3_session)
            specs = build_production_grid(
                slice3_large_batch_world_size=args.slice3_large_batch_world_size,
                val_eval_every=args.val_eval_every,
            )
            rels = stage_specs_to_bus(bus, specs)
            for rel in rels:
                print(rel)
            return 0

        if args.cmd == "stage-guard":
            bus = BusClient(args.bus_root, s3_session=s3_session)
            spec = build_lr_guard_spec(
                args.slice_id,
                batch_size=args.batch_size,
                lr_guard_multiplier=args.lr_multiplier,
                world_size=args.world_size,
                run_suffix=args.run_suffix,
            )
            rel = stage_specs_to_bus(bus, [spec])[0]
            print(rel)
            return 0

        if args.cmd == "stage-extension":
            bus = BusClient(args.bus_root, s3_session=s3_session)
            spec = build_batch_extension_spec(
                args.slice_id,
                batch_size=args.batch_size,
                world_size=args.world_size,
                run_suffix=args.run_suffix,
            )
            rel = stage_specs_to_bus(bus, [spec])[0]
            print(rel)
            return 0

        if args.cmd == "submit-spec":
            bus = BusClient(args.bus_root, s3_session=s3_session)
            raw = bus.read_json(args.spec_rel)
            if raw is None:
                raise FileNotFoundError(f"Spec not found on bus: {args.spec_rel}")
            spec = CriticalBatchRunSpec.from_dict(raw)
            replicas, nproc = resolve_topology_for_world_size(spec.world_size)
            jname = f"mdna-exp655-{spec.run_id}"
            if args.job_suffix:
                jname = f"{jname}-{args.job_suffix}"
            cmd = build_gpu_submit_argv(
                job_name=jname,
                bus_root=args.bus_root,
                spec_rels=[args.spec_rel],
                target_cluster=args.target_cluster,
                nproc_per_node=nproc,
                replicas=replicas,
                priority=args.priority,
                timeout_seconds=args.timeout_seconds,
                enable_wandb=spec.enable_wandb,
                git_sha=git_sha,
                no_wait=not args.wait,
            )
            return subprocess.call(cmd, cwd=repo_root)

        if args.cmd == "submit-verify":
            verify_job_name = (
                f"mdna-exp655-wandb-verify-{args.job_suffix}"
                if args.job_suffix
                else "mdna-exp655-wandb-verify"
            )
            cmd = build_cpu_verify_argv(
                job_name=verify_job_name,
                bus_root=args.bus_root,
                target_cluster=args.target_cluster,
                backfill=args.backfill,
                include_smoke=args.include_smoke,
                git_sha=git_sha,
                no_wait=False,
            )
            return subprocess.call(cmd, cwd=repo_root)
    finally:
        s3_session.close()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
