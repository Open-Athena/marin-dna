"""Iris multi-peer submission and gang launcher for Issue #657."""

from __future__ import annotations

import argparse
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

from quarter_octave_bench.parity import PARITY_CASES, PARITY_NUM_STEPS
from quarter_octave_bench.runner import ensure_python_include_path
from quarter_octave_bench.s3_bus import BusClient, CoreWeaveS3Session
from quarter_octave_bench.spec import (
    PINNED_BUS_ROOT,
    WIDTH_ORDER,
    BenchRunSpec,
    build_benchmark_grid,
    build_d768_mb10_followup_spec,
    build_d960_fallback_baseline_spec,
    group_specs_by_width,
)

C_INCLUDE_PYTHON313 = "/uv/cache/python/cpython-3.13-linux-x86_64-gnu/include/python3.13"
_LOOPBACK_HOSTS = frozenset({"", "127.0.0.1", "localhost", "::1"})

_GPU_RESOURCES: dict[int, tuple[int, str, str]] = {
    1: (8, "64GB", "128GB"),
    2: (16, "128GB", "192GB"),
    4: (24, "192GB", "256GB"),
    8: (32, "256GB", "256GB"),
}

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
    """Spawn a child process, forward SIGTERM cleanly, and wait for exit."""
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
    endpoint_name: str,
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


def _launch_one_torchrun(
    *,
    module_name: str,
    module_args: list[str],
    nproc_per_node: int,
    num_tasks: int,
    task_index: int,
    advertise_host: str,
    endpoint_name: str,
) -> int:
    if num_tasks == 1:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={nproc_per_node}",
            "-m",
            module_name,
            *module_args,
        ]
        return run_with_sigterm_forwarding(cmd)

    from iris.client.client import iris_ctx

    ctx = iris_ctx()
    if task_index == 0:
        port = _free_port()
        master_addr = advertise_host
        master_port = str(port)
        with ctx.registry.registered(endpoint_name, f"{master_addr}:{master_port}"):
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
                module_name,
                *module_args,
            ]
            return run_with_sigterm_forwarding(cmd)

    master_addr, master_port = resolve_master_endpoint_url(
        ctx.resolver, endpoint_name=endpoint_name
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
        module_name,
        *module_args,
    ]
    return run_with_sigterm_forwarding(cmd)


def launch_gang_specs(
    *,
    bus_root: str,
    spec_entries: list[str],
    nproc_per_node: int = 8,
    expect_replicas: int = 1,
) -> int:
    """Launch each spec in a fresh torchrun process inside one Iris gang allocation.

    Each entry in spec_entries may be either ``<spec_rel>`` or ``<spec_rel>|<fallback_rel>``.
    When a primary spec exits non-zero (for example CUDA OOM on d=960 mb=8) and a fallback
    is specified, the fallback spec executes immediately in a clean torchrun process.
    """
    os.environ.setdefault("C_INCLUDE_PATH", C_INCLUDE_PYTHON313)
    ensure_python_include_path()
    num_tasks, task_index, advertise_host = resolve_gang_coordination(
        expect_replicas=expect_replicas
    )

    for idx, entry in enumerate(spec_entries):
        if "|" in entry:
            primary_rel, fallback_rel = entry.split("|", 1)
        else:
            primary_rel, fallback_rel = entry, None

        rc = _launch_one_torchrun(
            module_name="quarter_octave_bench.runner",
            module_args=["--bus-root", bus_root, "--spec-rel", primary_rel],
            nproc_per_node=nproc_per_node,
            num_tasks=num_tasks,
            task_index=task_index,
            advertise_host=advertise_host,
            endpoint_name=f"torch-master-{idx}",
        )
        if rc != 0:
            if fallback_rel is not None:
                print(
                    f"[submit] Primary spec {primary_rel} exited {rc}; "
                    f"launching fallback {fallback_rel}",
                    flush=True,
                )
                rc_fb = _launch_one_torchrun(
                    module_name="quarter_octave_bench.runner",
                    module_args=["--bus-root", bus_root, "--spec-rel", fallback_rel],
                    nproc_per_node=nproc_per_node,
                    num_tasks=num_tasks,
                    task_index=task_index,
                    advertise_host=advertise_host,
                    endpoint_name=f"torch-master-{idx}-fb",
                )
                if rc_fb != 0:
                    return rc_fb
            else:
                return rc
    return 0


def launch_gang_parity(
    *,
    bus_root: str,
    ep: int = 8,
    nproc_per_node: int = 8,
    expect_replicas: int = 2,
) -> int:
    """Launch the EP=8 odd grad_accum parity suite across 1 or N Iris gang tasks."""
    os.environ.setdefault("C_INCLUDE_PATH", C_INCLUDE_PYTHON313)
    ensure_python_include_path()
    num_tasks, task_index, advertise_host = resolve_gang_coordination(
        expect_replicas=expect_replicas
    )
    return _launch_one_torchrun(
        module_name="quarter_octave_bench.parity",
        module_args=["--bus-root", bus_root, "--ep", str(ep)],
        nproc_per_node=nproc_per_node,
        num_tasks=num_tasks,
        task_index=task_index,
        advertise_host=advertise_host,
        endpoint_name="torch-master-parity",
    )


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


def build_gpu_bench_submit_argv(
    *,
    job_name: str,
    bus_root: str,
    spec_entries: list[str],
    target_cluster: str,
    nproc_per_node: int = 8,
    replicas: int = 2,
    priority: str = "batch",
    timeout_seconds: int = 3600,
    git_sha: str = "unknown",
    no_wait: bool = True,
) -> list[str]:
    """Build exact Iris H100 benchmark submission argv with exec SIGTERM forwarding."""
    if target_cluster not in H100_PEERS:
        raise ValueError(f"Unsupported H100 peer {target_cluster!r}; expected one of {H100_PEERS}")
    if nproc_per_node not in _GPU_RESOURCES:
        raise ValueError(
            f"Unsupported nproc_per_node={nproc_per_node}; expected {sorted(_GPU_RESOURCES)}"
        )
    if replicas < 1:
        raise ValueError(f"replicas must be >= 1, got {replicas}")
    cpus, memory, disk = _GPU_RESOURCES[nproc_per_node]
    entry_flags = " ".join(f"--spec-entry {shlex.quote(e)}" for e in spec_entries)
    exec_cmd = (
        "uv run --locked --python-preference only-managed "
        "python -m quarter_octave_bench.submit launch-gang "
        f"--bus-root {shlex.quote(bus_root)} "
        f"--nproc-per-node {nproc_per_node} --expect-replicas {replicas} "
        f"{entry_flags}"
    )
    bash_cmd = "; ".join(
        [
            "set -euo pipefail",
            f"export C_INCLUDE_PATH={shlex.quote(C_INCLUDE_PYTHON313)}",
            f"export MARIN_GIT_SHA={shlex.quote(git_sha)}",
            "cd pipelines/issue-657",
            f"exec {exec_cmd}",
        ]
    )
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
        "120",
        "--enable-extra-resources",
        "--no-sync",
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    argv.extend(["--", "bash", "-c", bash_cmd])
    return argv


def build_gpu_parity_submit_argv(
    *,
    job_name: str,
    bus_root: str,
    target_cluster: str,
    world_size: int = 16,
    ep: int = 8,
    priority: str = "batch",
    timeout_seconds: int = 2400,
    git_sha: str = "unknown",
    no_wait: bool = True,
) -> list[str]:
    """Build exact Iris H100 EP=8 odd grad_accum parity submission argv."""
    if target_cluster not in H100_PEERS:
        raise ValueError(f"Unsupported H100 peer {target_cluster!r}; expected one of {H100_PEERS}")
    replicas, nproc_per_node = resolve_topology_for_world_size(world_size)
    cpus, memory, disk = _GPU_RESOURCES[nproc_per_node]
    exec_cmd = (
        "uv run --locked --python-preference only-managed "
        "python -m quarter_octave_bench.submit launch-parity "
        f"--bus-root {shlex.quote(bus_root)} --ep {ep} "
        f"--nproc-per-node {nproc_per_node} --expect-replicas {replicas}"
    )
    bash_cmd = "; ".join(
        [
            "set -euo pipefail",
            f"export C_INCLUDE_PATH={shlex.quote(C_INCLUDE_PYTHON313)}",
            f"export MARIN_GIT_SHA={shlex.quote(git_sha)}",
            "cd pipelines/issue-657",
            f"exec {exec_cmd}",
        ]
    )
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
        "120",
        "--enable-extra-resources",
        "--no-sync",
        "--job-name",
        job_name,
    ]
    if no_wait:
        argv.append("--no-wait")
    argv.extend(["--", "bash", "-c", bash_cmd])
    return argv


def stage_grid_to_bus(bus: BusClient) -> dict[str, str]:
    """Write all 12 primary specs plus d=960 fallback and d=768 mb=10 follow-up to the S3 bus."""
    specs = [
        *build_benchmark_grid(),
        build_d960_fallback_baseline_spec(),
        build_d768_mb10_followup_spec(),
    ]
    staged: dict[str, str] = {}
    for spec in specs:
        rel = f"specs/{spec.run_id}.json"
        bus.write_json(rel, spec.to_dict())
        staged[spec.run_id] = rel
    return staged


def spec_entries_for_width(width: int) -> tuple[int, list[str]]:
    """Return (world_size, spec_entries) for one width gang job (including d960 fallback)."""
    grouped = group_specs_by_width(build_benchmark_grid())
    if width not in grouped or not grouped[width]:
        raise ValueError(f"Unsupported width={width}; expected one of {WIDTH_ORDER}")
    specs = grouped[width]
    world_size = specs[0].world_size
    fallback_rel = f"specs/{build_d960_fallback_baseline_spec().run_id}.json"
    d768_followup_rel = f"specs/{build_d768_mb10_followup_spec().run_id}.json"
    entries: list[str] = []
    for s in specs:
        rel = f"specs/{s.run_id}.json"
        if width == 960 and s.variant_kind == "pow2_baseline":
            entries.append(f"{rel}|{fallback_rel}")
        else:
            entries.append(rel)
    if width == 768:
        entries.append(d768_followup_rel)
    return world_size, entries


def print_dry_run_plan(*, bus_root: str, target_cluster: str, priority: str) -> None:
    """Print complete 12-run benchmark plan, parity plan, and sample Iris commands."""
    specs = build_benchmark_grid()
    fallback = build_d960_fallback_baseline_spec()
    d768_followup = build_d768_mb10_followup_spec()
    print("=== Issue #657 Benchmark Grid (12 primary + d=960 fallback + d=768 10x2 follow-up) ===")
    for s in specs:
        ms = s.build_model_spec()
        print(
            f"  {s.run_id:34s} | d={s.hidden_size:4d} L={ms.num_hidden_layers:2d} "
            f"d_ff={ms.moe_intermediate_size:3d} EP={s.ep} GPUs={s.world_size:2d} "
            f"B={s.global_batch_size:3d} ({s.microbatch_size}x{s.grad_accum_steps}) "
            f"kind={s.variant_kind:14s} factor={s.odd_factor:4s} regime={s.regime}"
        )
    print(
        f"  {fallback.run_id:34s} | [d=960 fallback if mb=8 approaches HBM limits] "
        f"B={fallback.global_batch_size} ({fallback.microbatch_size}x{fallback.grad_accum_steps})"
    )
    print(
        f"  {d768_followup.run_id:34s} | [d=768 follow-up lifting mb<=8 cap] "
        f"B={d768_followup.global_batch_size} "
        f"({d768_followup.microbatch_size}x{d768_followup.grad_accum_steps})"
    )
    print("\n=== Gang Jobs by Width (4 benchmark jobs + 1 EP=8 parity job) ===")
    for w in WIDTH_ORDER:
        ws, entries = spec_entries_for_width(w)
        replicas, nproc = resolve_topology_for_world_size(ws)
        cmd = build_gpu_bench_submit_argv(
            job_name=f"mdna-exp657-bench-d{w}",
            bus_root=bus_root,
            spec_entries=entries,
            target_cluster=target_cluster,
            nproc_per_node=nproc,
            replicas=replicas,
            priority=priority,
        )
        print(f"  Width {w:4d}: {replicas}x H100x{nproc} ({ws} GPUs) entries={entries}")
        print("    cmd: " + " ".join(shlex.quote(c) for c in cmd[:18]) + " ...")
    pcmd = build_gpu_parity_submit_argv(
        job_name="mdna-exp657-parity-ep8",
        bus_root=bus_root,
        target_cluster=target_cluster,
        world_size=16,
        ep=8,
        priority=priority,
    )
    print(
        f"  Parity EP=8: 2x H100x8 (16 GPUs, dp_outer=2, EP=8, fp32_exact+bf16_triton, "
        f"{len(PARITY_CASES)} cases x {PARITY_NUM_STEPS} steps)"
    )
    print("    cmd: " + " ".join(shlex.quote(c) for c in pcmd[:18]) + " ...")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Issue #657 Iris submission and gang launcher")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gang = sub.add_parser("launch-gang")
    p_gang.add_argument("--bus-root", required=True)
    p_gang.add_argument("--nproc-per-node", type=int, default=8)
    p_gang.add_argument("--expect-replicas", type=int, default=1)
    p_gang.add_argument("--spec-entry", action="append", required=True)

    p_par = sub.add_parser("launch-parity")
    p_par.add_argument("--bus-root", required=True)
    p_par.add_argument("--ep", type=int, default=8)
    p_par.add_argument("--nproc-per-node", type=int, default=8)
    p_par.add_argument("--expect-replicas", type=int, default=2)

    p_dry = sub.add_parser("dry-run")
    p_dry.add_argument("--bus-root", default=PINNED_BUS_ROOT)
    p_dry.add_argument("--target-cluster", default="cw-rno2a")
    p_dry.add_argument("--priority", default="batch")

    p_stage = sub.add_parser("stage-grid")
    p_stage.add_argument("--bus-root", default=PINNED_BUS_ROOT)

    p_subw = sub.add_parser("submit-width")
    p_subw.add_argument("--width", type=int, required=True, choices=list(WIDTH_ORDER))
    p_subw.add_argument("--target-cluster", required=True, choices=list(H100_PEERS))
    p_subw.add_argument("--bus-root", default=PINNED_BUS_ROOT)
    p_subw.add_argument("--priority", default="batch")
    p_subw.add_argument("--timeout-seconds", type=int, default=3600)
    p_subw.add_argument("--job-suffix", default="")
    p_subw.add_argument("--wait", action="store_true")

    p_subs = sub.add_parser("submit-spec")
    p_subs.add_argument("--spec-rel", required=True)
    p_subs.add_argument("--target-cluster", required=True, choices=list(H100_PEERS))
    p_subs.add_argument("--bus-root", default=PINNED_BUS_ROOT)
    p_subs.add_argument("--priority", default="batch")
    p_subs.add_argument("--timeout-seconds", type=int, default=2400)
    p_subs.add_argument("--job-suffix", default="")
    p_subs.add_argument("--wait", action="store_true")

    p_subp = sub.add_parser("submit-parity")
    p_subp.add_argument("--target-cluster", required=True, choices=list(H100_PEERS))
    p_subp.add_argument("--bus-root", default=PINNED_BUS_ROOT)
    p_subp.add_argument("--world-size", type=int, default=16)
    p_subp.add_argument("--ep", type=int, default=8)
    p_subp.add_argument("--priority", default="batch")
    p_subp.add_argument("--timeout-seconds", type=int, default=2400)
    p_subp.add_argument("--job-suffix", default="")
    p_subp.add_argument("--wait", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "launch-gang":
        return launch_gang_specs(
            bus_root=args.bus_root,
            spec_entries=list(args.spec_entry),
            nproc_per_node=args.nproc_per_node,
            expect_replicas=args.expect_replicas,
        )
    if args.cmd == "launch-parity":
        return launch_gang_parity(
            bus_root=args.bus_root,
            ep=args.ep,
            nproc_per_node=args.nproc_per_node,
            expect_replicas=args.expect_replicas,
        )
    if args.cmd == "dry-run":
        print_dry_run_plan(
            bus_root=args.bus_root,
            target_cluster=args.target_cluster,
            priority=args.priority,
        )
        return 0

    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)
    s3_session = CoreWeaveS3Session()
    try:
        if args.cmd == "stage-grid":
            bus = BusClient(args.bus_root, s3_session=s3_session)
            staged = stage_grid_to_bus(bus)
            for rid, rel in staged.items():
                print(f"{rid} -> {rel}")
            return 0

        if args.cmd == "submit-width":
            ws, entries = spec_entries_for_width(args.width)
            replicas, nproc = resolve_topology_for_world_size(ws)
            jname = f"mdna-exp657-bench-d{args.width}"
            if args.job_suffix:
                jname = f"{jname}-{args.job_suffix}"
            cmd = build_gpu_bench_submit_argv(
                job_name=jname,
                bus_root=args.bus_root,
                spec_entries=entries,
                target_cluster=args.target_cluster,
                nproc_per_node=nproc,
                replicas=replicas,
                priority=args.priority,
                timeout_seconds=args.timeout_seconds,
                git_sha=git_sha,
                no_wait=not args.wait,
            )
            return subprocess.call(cmd, cwd=repo_root)

        if args.cmd == "submit-spec":
            bus = BusClient(args.bus_root, s3_session=s3_session)
            raw = bus.read_json(args.spec_rel)
            if raw is None:
                raise FileNotFoundError(f"Spec not found on bus: {args.spec_rel}")
            spec = BenchRunSpec.from_dict(raw)
            replicas, nproc = resolve_topology_for_world_size(spec.world_size)
            jname = f"mdna-exp657-{spec.run_id}"
            if args.job_suffix:
                jname = f"{jname}-{args.job_suffix}"
            cmd = build_gpu_bench_submit_argv(
                job_name=jname,
                bus_root=args.bus_root,
                spec_entries=[args.spec_rel],
                target_cluster=args.target_cluster,
                nproc_per_node=nproc,
                replicas=replicas,
                priority=args.priority,
                timeout_seconds=args.timeout_seconds,
                git_sha=git_sha,
                no_wait=not args.wait,
            )
            return subprocess.call(cmd, cwd=repo_root)

        if args.cmd == "submit-parity":
            jname = "mdna-exp657-parity-ep8"
            if args.job_suffix:
                jname = f"{jname}-{args.job_suffix}"
            cmd = build_gpu_parity_submit_argv(
                job_name=jname,
                bus_root=args.bus_root,
                target_cluster=args.target_cluster,
                world_size=args.world_size,
                ep=args.ep,
                priority=args.priority,
                timeout_seconds=args.timeout_seconds,
                git_sha=git_sha,
                no_wait=not args.wait,
            )
            return subprocess.call(cmd, cwd=repo_root)
    finally:
        s3_session.close()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
