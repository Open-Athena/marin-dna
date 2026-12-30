"""Distributed 50-step H100 benchmark runner wrapping marin_dna.training.trainer."""

from __future__ import annotations

import argparse
import faulthandler
import json
import math
import os
import shutil
import signal
import socket
import statistics
import sysconfig
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from marin_dna.backends.distributed import ParallelConfig
from marin_dna.backends.ops import (
    BackendConfig,
    ConvBackendKind,
    MoeBackendKind,
    SsdBackendKind,
)
from marin_dna.training.checkpoint_config import CheckpointConfig
from marin_dna.training.trainer import TrainRunConfig, run_training

from quarter_octave_bench.s3_bus import BusClient
from quarter_octave_bench.spec import BenchRunSpec

OOM_EXIT_CODE = 86


def ensure_python_include_path() -> None:
    """Ensure C_INCLUDE_PATH includes Python.h on cold Iris nodes for Triton JIT."""
    cur = os.environ.get("C_INCLUDE_PATH", "")
    if cur and any((Path(p) / "Python.h").is_file() for p in cur.split(":") if p):
        return
    inc = sysconfig.get_path("include")
    if inc and (Path(inc) / "Python.h").is_file():
        os.environ["C_INCLUDE_PATH"] = f"{inc}:{cur}" if cur else inc


def read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    """Parse newline-delimited JSON rows, ignoring blank lines."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(dict(json.loads(stripped)))
    return rows


def _percentile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_steady_state(
    rows: list[dict[str, Any]],
    *,
    steady_state_start_step: int,
    steady_state_end_step: int,
) -> dict[str, Any]:
    """Summarize steady-state throughput, MFU, step time, and peak HBM over 1-indexed steps."""
    by_step: dict[int, dict[str, Any]] = {}
    for row in rows:
        if "step" in row:
            by_step[int(row["step"])] = row
    ordered = [by_step[s] for s in sorted(by_step)]

    # trainer.py logs 0-indexed step (0..total_steps-1), where completed_step = step + 1.
    steady_rows = [
        r
        for r in ordered
        if steady_state_start_step <= (int(r["step"]) + 1) <= steady_state_end_step
    ]

    def _finite_vals(subset: list[dict[str, Any]], key: str) -> list[float]:
        vals: list[float] = []
        for r in subset:
            v = r.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                vals.append(float(v))
        return vals

    durations_ms = [v * 1e3 for v in _finite_vals(steady_rows, "throughput/duration")]
    tps_gpu = _finite_vals(steady_rows, "throughput/tokens_per_second_per_gpu")
    tps_global = _finite_vals(steady_rows, "throughput/tokens_per_second")
    mfu_vals = _finite_vals(steady_rows, "throughput/mfu")
    steady_mems = _finite_vals(steady_rows, "system/peak_mem_gb")
    all_mems = _finite_vals(ordered, "system/peak_mem_gb")
    all_losses = _finite_vals(ordered, "train/loss")

    sorted_dur = sorted(durations_ms)
    return {
        "total_steps_logged": len(ordered),
        "steady_state_start_step": steady_state_start_step,
        "steady_state_end_step": steady_state_end_step,
        "steady_state_step_count": len(steady_rows),
        "median_step_ms": float(statistics.median(durations_ms)) if durations_ms else None,
        "mean_step_ms": float(statistics.fmean(durations_ms)) if durations_ms else None,
        "p10_step_ms": _percentile(sorted_dur, 0.10),
        "p90_step_ms": _percentile(sorted_dur, 0.90),
        "median_tokens_per_sec_per_gpu": (float(statistics.median(tps_gpu)) if tps_gpu else None),
        "mean_tokens_per_sec_per_gpu": (float(statistics.fmean(tps_gpu)) if tps_gpu else None),
        "median_tokens_per_sec_global": (
            float(statistics.median(tps_global)) if tps_global else None
        ),
        "median_mfu_percent": float(statistics.median(mfu_vals)) if mfu_vals else None,
        "mean_mfu_percent": float(statistics.fmean(mfu_vals)) if mfu_vals else None,
        "steady_state_peak_mem_gb": max(steady_mems) if steady_mems else None,
        "overall_peak_mem_gb": max(all_mems) if all_mems else None,
        "peak_mem_gb": max(all_mems) if all_mems else None,
        "final_train_loss": all_losses[-1] if all_losses else None,
        "all_losses_finite": bool(ordered) and len(all_losses) == len(ordered),
    }


def _optional_finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def extract_compact_steps(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract compact per-step timing, MFU, HBM, and loss trace for receipt auditing."""
    out: list[dict[str, Any]] = []
    for r in rows:
        if "step" not in r:
            continue
        out.append(
            {
                "step": int(r["step"]) + 1,
                "duration_ms": float(r.get("throughput/duration", 0.0)) * 1e3,
                "tokens_per_sec_per_gpu": float(r.get("throughput/tokens_per_second_per_gpu", 0.0)),
                "mfu_percent": float(r.get("throughput/mfu", 0.0)),
                "peak_mem_gb": float(r.get("system/peak_mem_gb", 0.0)),
                "train_loss": _optional_finite_float(r.get("train/loss")),
                "grad_norm": _optional_finite_float(r.get("optim/grad_norm")),
            }
        )
    return out


def build_train_run_config(
    spec: BenchRunSpec,
    *,
    metrics_path: Path,
    git_sha: str,
    gpu_type: str,
) -> TrainRunConfig:
    """Translate a BenchRunSpec into a zero-checkpoint canonical marin_dna TrainRunConfig."""
    return TrainRunConfig(
        model_spec=spec.build_model_spec(),
        metrics_path=metrics_path,
        data_prefix=spec.data_prefix,
        parallel=ParallelConfig(dp=spec.world_size // spec.cp, cp=spec.cp, ep=spec.ep),
        backend=BackendConfig(
            ssd=SsdBackendKind.TRITON,
            moe=MoeBackendKind.GROUPED_MM,
            conv=ConvBackendKind.TRITON,
            activation_checkpointing=spec.activation_checkpointing,
        ),
        optimizer=spec.build_optimizer_config(),
        checkpoint=CheckpointConfig(
            temporary_root=None,
            permanent_root=None,
            temporary_every=0,
            permanent_every=0,
            save_final=False,
        ),
        validation=None,
        lr_diagnostic=None,
        seq_len=spec.seq_len,
        global_batch_size=spec.global_batch_size,
        grad_accum_steps=spec.grad_accum_steps,
        total_steps=spec.total_steps,
        repeat_weight=spec.repeat_weight,
        lr_schedule=spec.build_lr_schedule(),
        merge_windows=(),
        seed=spec.seed,
        bf16=True,
        collect_step_profile=False,
        enable_wandb=False,
        git_sha=git_sha,
        gpu_type=gpu_type,
    )


def validate_benchmark_receipt(
    *,
    spec: BenchRunSpec,
    final_step: int,
    steady_state: dict[str, Any],
) -> None:
    """Assert benchmark completed all 50 steps with finite steady-state metrics."""
    if final_step != spec.total_steps:
        raise RuntimeError(
            f"Run {spec.run_id} ended at step {final_step}, expected {spec.total_steps}"
        )
    expected_steady = spec.steady_state_end_step - spec.steady_state_start_step + 1
    actual_steady = steady_state["steady_state_step_count"]
    if actual_steady != expected_steady:
        raise RuntimeError(
            f"Run {spec.run_id} logged {actual_steady} steady-state "
            f"steps, expected {expected_steady}"
        )
    if not steady_state["all_losses_finite"]:
        raise RuntimeError(f"Run {spec.run_id} encountered non-finite training loss")
    for key in (
        "median_step_ms",
        "median_tokens_per_sec_per_gpu",
        "median_mfu_percent",
        "peak_mem_gb",
    ):
        val = steady_state.get(key)
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
            raise RuntimeError(f"Run {spec.run_id} has invalid steady-state {key}={val!r}")


def run_one_spec(
    spec: BenchRunSpec,
    *,
    bus: BusClient,
    work_dir: Path,
) -> tuple[int, dict[str, Any] | None]:
    """Execute one 50-step benchmark spec and upload metrics and receipt."""
    ensure_python_include_path()
    use_cuda = torch.cuda.is_available()
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size != spec.world_size:
        raise RuntimeError(
            f"Run {spec.run_id} requires world_size={spec.world_size}, got {world_size}"
        )

    git_sha = os.environ.get("MARIN_GIT_SHA", "unknown")
    gpu_type = torch.cuda.get_device_name(0) if use_cuda else "cpu"
    metrics_path = work_dir / "metrics.jsonl"

    cfg = build_train_run_config(
        spec,
        metrics_path=metrics_path,
        git_sha=git_sha,
        gpu_type=gpu_type,
    )

    t0 = time.perf_counter()
    train_out = run_training(cfg)
    wall_seconds = time.perf_counter() - t0

    if rank != 0:
        return 0, None

    rows = read_jsonl_rows(metrics_path)
    if rows:
        bus.upload_file(metrics_path, f"runs/{spec.run_id}/metrics.jsonl")

    steady = summarize_steady_state(
        rows,
        steady_state_start_step=spec.steady_state_start_step,
        steady_state_end_step=spec.steady_state_end_step,
    )
    final_step = int(train_out.get("final_step", 0))
    validate_benchmark_receipt(spec=spec, final_step=final_step, steady_state=steady)

    receipt: dict[str, Any] = {
        "run_id": spec.run_id,
        "status": "completed",
        "git_sha": git_sha,
        "gpu_type": gpu_type,
        "hostname": socket.gethostname(),
        "world_size": world_size,
        "wall_seconds": wall_seconds,
        "final_step": final_step,
        "spec": spec.to_dict(),
        "steady_state": steady,
        "steps": extract_compact_steps(rows),
    }
    return 0, receipt


def execute_bus_spec(*, bus_root: str, spec_rel: str) -> int:
    """Initialize distributed group, run one spec from S3 bus, and tear down cleanly."""
    use_cuda = torch.cuda.is_available()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if use_cuda:
        torch.cuda.set_device(local_rank)

    created_pg = False
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
        created_pg = True

    rank = dist.get_rank() if dist.is_initialized() else 0
    bus = BusClient(bus_root)
    raw = bus.read_json(spec_rel)
    if raw is None:
        raise FileNotFoundError(f"Spec not found on bus: {spec_rel}")
    spec = BenchRunSpec.from_dict(raw)

    work_dir = Path(tempfile.mkdtemp(prefix=f"exp657_{spec.run_id}_"))
    rc = 0
    completed_cleanly = False
    try:
        rc, receipt = run_one_spec(spec, bus=bus, work_dir=work_dir)
        if rank == 0 and receipt is not None:
            bus.write_json(f"results/{spec.run_id}.json", receipt)
            ss = receipt["steady_state"]
            print(
                f"[quarter_octave_bench] DONE {spec.run_id} wall={receipt['wall_seconds']:.1f}s "
                f"step_ms={ss['median_step_ms']:.2f} "
                f"tps_gpu={ss['median_tokens_per_sec_per_gpu']:.1f} "
                f"mfu={ss['median_mfu_percent']:.2f}% "
                f"peak_mem={ss['peak_mem_gb']:.2f}GB",
                flush=True,
            )
        completed_cleanly = True
    except torch.cuda.OutOfMemoryError as exc:
        print(
            f"[quarter_octave_bench] OOM rank={rank} {spec.run_id}: {exc}",
            flush=True,
        )
        if rank == 0:
            bus.write_json(
                f"results/{spec.run_id}.json",
                {
                    "run_id": spec.run_id,
                    "status": "oom",
                    "reason": str(exc),
                    "hostname": socket.gethostname(),
                    "world_size": world_size,
                    "spec": spec.to_dict(),
                },
            )
        return OOM_EXIT_CODE
    except Exception as exc:
        print(
            f"[quarter_octave_bench] FAILED rank={rank} {spec.run_id}: {type(exc).__name__}: {exc}",
            flush=True,
        )
        traceback.print_exc()
        if rank == 0:
            try:
                bus.write_json(
                    f"results/{spec.run_id}.json",
                    {
                        "run_id": spec.run_id,
                        "status": "failed",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "hostname": socket.gethostname(),
                        "world_size": world_size,
                        "spec": spec.to_dict(),
                    },
                )
            except (OSError, RuntimeError, ValueError):
                pass
        raise
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        if completed_cleanly and created_pg and dist.is_initialized():
            faulthandler.dump_traceback_later(60.0, exit=True)
            if use_cuda:
                torch.cuda.synchronize()
            dist.destroy_process_group()
            faulthandler.cancel_dump_traceback_later()
    return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Issue #657 BenchRunSpec")
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--spec-rel", required=True)
    args = parser.parse_args(argv)
    return execute_bus_spec(bus_root=args.bus_root, spec_rel=args.spec_rel)


if __name__ == "__main__":
    raise SystemExit(main())
