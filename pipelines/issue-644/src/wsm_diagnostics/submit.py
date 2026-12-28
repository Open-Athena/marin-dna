"""Iris batch submission and multi-node gang launcher for Issue #644."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import socket
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any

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
            task_index = int(ctx.task_attempt.task_id.task_index or 0)
        else:
            parsed = TaskAttempt.from_wire(raw_task_id)
            task_index = int(parsed.task_id.task_index or 0)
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
    """Launch torchrun across 1 or N Iris gang tasks."""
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
            "wsm_diagnostics.runner",
            *runner_args,
        ]
        return subprocess.call(cmd)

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
                "wsm_diagnostics.runner",
                *runner_args,
            ]
            return subprocess.call(cmd)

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
        "wsm_diagnostics.runner",
        *runner_args,
    ]
    return subprocess.call(cmd)


def build_gpu_submit_argv(
    *,
    job_name: str,
    bus_root: str,
    spec_rels: list[str],
    target_cluster: str,
    nproc_per_node: int = 8,
    replicas: int = 1,
    timeout_seconds: int = 14400,
    enable_wandb: bool = True,
    git_sha: str = "unknown",
    no_wait: bool = True,
) -> list[str]:
    """Build exact Iris batch H100 job submission argv with OpenBao-only secrets."""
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
            f"python -m wsm_diagnostics.runner {runner_flags}"
        )
    elif replicas == 1:
        exec_cmd = (
            "uv run --locked --python-preference only-managed "
            f"python -m torch.distributed.run --standalone --nproc_per_node={nproc_per_node} "
            f"-m wsm_diagnostics.runner {runner_flags}"
        )
    else:
        exec_cmd = (
            "uv run --locked --python-preference only-managed "
            f"python -m wsm_diagnostics.submit launch-gang "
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
    env_lines.append("cd pipelines/issue-644")
    env_lines.append(exec_cmd)
    bash_cmd = "; ".join(env_lines)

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


def build_uploader_submit_argv(
    *,
    job_name: str,
    bus_root: str,
    target_cluster: str = "cw-rno2a",
    once: bool = True,
    git_sha: str = "unknown",
    no_wait: bool = False,
) -> list[str]:
    """Build Iris CPU batch uploader argv (restricted to CPU-capable peers)."""
    if target_cluster not in CPU_CAPABLE_PEERS:
        raise ValueError(
            f"CPU uploader must run on a CPU-capable peer {CPU_CAPABLE_PEERS}, "
            f"got {target_cluster!r}"
        )
    once_flag = " --once" if once else ""
    bash_cmd = (
        "set -euo pipefail; "
        f"export MARIN_GIT_SHA={shlex.quote(git_sha)}; "
        "export WANDB_BASE_URL=https://api.forge.coreweave.com; "
        "cd pipelines/issue-644; "
        "uv run --locked --python-preference only-managed "
        f"python -m wsm_diagnostics.wandb_uploader --bus-root {shlex.quote(bus_root)}{once_flag}"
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
        "7200",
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Iris batch submission and gang launcher")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_gang = sub.add_parser("launch-gang", help="Launch multi-node torchrun inside Iris gang")
    p_gang.add_argument("--nproc-per-node", type=int, default=8)
    p_gang.add_argument("--expect-replicas", type=int, default=1)
    p_gang.add_argument("runner_args", nargs=argparse.REMAINDER)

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
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
