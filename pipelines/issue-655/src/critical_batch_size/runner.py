"""Distributed WSD sweep runner wrapping marin_dna.training.trainer.run_training."""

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
from marin_dna.training.lr_diagnostics import (
    METRIC_NORM_SHRINKAGE,
    METRIC_REPROJ_LOSS_PENALTY,
)
from marin_dna.training.telemetry import verify_wandb_online_history
from marin_dna.training.trainer import TrainRunConfig, run_training

from critical_batch_size.s3_bus import BusClient
from critical_batch_size.spec import CriticalBatchRunSpec

PREEMPT_EXIT_CODE = 75
WANDB_FORGE_BASE_URL = "https://api.forge.coreweave.com"
REQUIRED_VAL_KEYS: tuple[str, ...] = (
    "val/loss",
    "val/domain_loss",
    "val/novel_loss",
    "val/homologous_loss",
)
REQUIRED_TELEMETRY_TAIL_KEYS: tuple[str, ...] = (
    "tail_moe_bias_std",
    "tail_activations_residual_rms",
    "tail_logits_logsumexp_sq",
)


def ensure_python_include_path() -> None:
    """Ensure C_INCLUDE_PATH includes Python.h on cold Iris nodes for Triton JIT."""
    cur = os.environ.get("C_INCLUDE_PATH", "")
    if cur and any((Path(p) / "Python.h").is_file() for p in cur.split(":") if p):
        return
    inc = sysconfig.get_path("include")
    if inc and (Path(inc) / "Python.h").is_file():
        os.environ["C_INCLUDE_PATH"] = f"{inc}:{cur}" if cur else inc


def resolve_wandb_api_key_openbao() -> str:
    """Resolve WANDB_API_KEY strictly via OpenBao (rigging.secrets)."""
    from rigging.secrets import require_secret

    return str(require_secret("WANDB_API_KEY")).strip()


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


def deduplicate_step_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate step telemetry by integer step, keeping the latest record per step."""
    by_step: dict[int, dict[str, Any]] = {}
    for row in rows:
        if "step" not in row:
            continue
        by_step[int(row["step"])] = row
    return [by_step[s] for s in sorted(by_step)]


def merge_resumed_step_rows(
    pre_resume_rows: list[dict[str, Any]],
    new_rows: list[dict[str, Any]],
    *,
    resume_start_step: int | None = None,
) -> list[dict[str, Any]]:
    """Merge pre-preemption and resumed step rows without losing early steps or keeping rolled-back rows."""
    clean_pre = deduplicate_step_rows(pre_resume_rows)
    clean_new = deduplicate_step_rows(new_rows)
    if not clean_pre:
        return clean_new
    if not clean_new:
        return clean_pre

    if resume_start_step is not None:
        if resume_start_step <= 0:
            return clean_new
        cut_step = int(resume_start_step)
    else:
        min_new_step = int(clean_new[0]["step"])
        if min_new_step <= 0:
            return clean_new
        cut_step = min_new_step

    kept_pre = [row for row in clean_pre if int(row["step"]) < cut_step]
    return deduplicate_step_rows([*kept_pre, *clean_new])


def summarize_telemetry(
    rows: list[dict[str, Any]],
    *,
    total_steps: int,
    warmup_steps: int = 0,
    lr_diagnostics_out: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute tail-10% router/activation/logit stability, passive LR diagnostics, and throughput."""
    ordered = deduplicate_step_rows(rows)
    tail_count = max(1, round(0.10 * total_steps))
    tail_start_step = max(0, total_steps - tail_count)
    if not ordered:
        return {
            "num_steps_logged": 0,
            "tail_start_step": tail_start_step,
            "tail_step_count": 0,
        }

    tail_rows = [r for r in ordered if int(r["step"]) >= tail_start_step]
    if not tail_rows:
        tail_rows = ordered[-tail_count:]

    def _vals(subset: list[dict[str, Any]], key: str) -> list[float]:
        out: list[float] = []
        for r in subset:
            v = r.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                out.append(float(v))
        return out

    def _mean(vals: list[float]) -> float | None:
        return float(sum(vals) / len(vals)) if vals else None

    def _median(vals: list[float]) -> float | None:
        return float(statistics.median(vals)) if vals else None

    bias_all = [
        (int(r["step"]), float(r["moe/bias_std"]))
        for r in ordered
        if isinstance(r.get("moe/bias_std"), (int, float))
        and not isinstance(r.get("moe/bias_std"), bool)
        and math.isfinite(float(r["moe/bias_std"]))
    ]
    bias_post_warmup = [(s, v) for s, v in bias_all if s >= warmup_steps]
    bias_tail = _vals(tail_rows, "moe/bias_std")
    tail_bias_mean = _mean(bias_tail)

    max_bias_step, max_bias_val = (
        max(bias_all, key=lambda pair: pair[1]) if bias_all else (None, None)
    )
    pw_max_bias_step, pw_max_bias_val = (
        max(bias_post_warmup, key=lambda pair: pair[1]) if bias_post_warmup else (None, None)
    )

    res_all = _vals(ordered, "activations/residual_rms")
    res_tail = _vals(tail_rows, "activations/residual_rms")
    lse_all = _vals(ordered, "logits/logsumexp_sq")
    lse_tail = _vals(tail_rows, "logits/logsumexp_sq")
    load_tail = _vals(tail_rows, "moe/max_load_ratio")
    load_worst_all = _vals(ordered, "moe/max_load_ratio_worst_layer")
    dead_tail = _vals(tail_rows, "moe/dead_experts")

    steady_rows = ordered[1:] if len(ordered) > 2 else ordered
    durations_s = _vals(steady_rows, "throughput/duration")
    tps_gpu = _vals(steady_rows, "throughput/tokens_per_second_per_gpu")
    mfu_vals = _vals(steady_rows, "throughput/mfu")
    peak_mems = _vals(ordered, "system/peak_mem_gb")

    lr_diag_summary: dict[str, Any] | None = None
    if lr_diagnostics_out:
        lr_diag_summary = dict(lr_diagnostics_out[-1])
    else:
        for r in reversed(ordered):
            if METRIC_REPROJ_LOSS_PENALTY in r and METRIC_NORM_SHRINKAGE in r:
                lr_diag_summary = {
                    "step": int(r["step"]) + 1,
                    "reproj_loss_penalty": float(r[METRIC_REPROJ_LOSS_PENALTY]),
                    "norm_shrinkage": float(r[METRIC_NORM_SHRINKAGE]),
                }
                break

    final_row = ordered[-1]
    return {
        "num_steps_logged": len(ordered),
        "tail_start_step": tail_start_step,
        "tail_step_count": len(tail_rows),
        "tail_moe_bias_std": tail_bias_mean,
        "max_moe_bias_std": max_bias_val,
        "max_moe_bias_std_step": max_bias_step,
        "post_warmup_max_moe_bias_std": pw_max_bias_val,
        "post_warmup_max_moe_bias_std_step": pw_max_bias_step,
        "tail_activations_residual_rms": _mean(res_tail),
        "max_activations_residual_rms": max(res_all) if res_all else None,
        "tail_logits_logsumexp_sq": _mean(lse_tail),
        "max_logits_logsumexp_sq": max(lse_all) if lse_all else None,
        "tail_moe_max_load_ratio": _mean(load_tail),
        "max_moe_max_load_ratio_worst_layer": max(load_worst_all) if load_worst_all else None,
        "tail_moe_dead_experts": _mean(dead_tail),
        "median_step_ms": (float(statistics.median(durations_s)) * 1e3) if durations_s else None,
        "median_tokens_per_sec_per_gpu": _median(tps_gpu),
        "median_mfu_percent": _median(mfu_vals),
        "peak_mem_gb": max(peak_mems) if peak_mems else None,
        "final_train_loss": (
            float(final_row["train/loss"]) if "train/loss" in final_row else None
        ),
        "lr_diagnostic": lr_diag_summary,
    }


def extract_final_validation(live_evals: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract all four headline validation losses and full report from final evaluation."""
    if not live_evals:
        return {}
    final_eval = live_evals[-1]
    report = dict(final_eval.get("report", {}))
    m10 = report.get("metrics_10to1", {})
    m1 = report.get("metrics_1to1", {})
    tier_10 = m10.get("tier_domain_loss", {}) if isinstance(m10, dict) else {}
    return {
        "step": int(final_eval.get("step", 0)),
        "total_windows": int(report.get("num_windows", 0)),
        "num_masked_tokens": int(report.get("num_masked_tokens", 0)),
        "duration": float(report.get("duration", 0.0)),
        "val/loss": float(m10["phase1_loss"]) if "phase1_loss" in m10 else None,
        "val/domain_loss": float(tier_10["combined"]) if "combined" in tier_10 else None,
        "val/novel_loss": float(tier_10["novel"]) if "novel" in tier_10 else None,
        "val/homologous_loss": float(tier_10["homologous"]) if "homologous" in tier_10 else None,
        "val/1to1/loss": float(m1["phase1_loss"]) if "phase1_loss" in m1 else None,
        "report": report,
    }


def validate_completed_receipt(
    *,
    spec: CriticalBatchRunSpec,
    final_step: int,
    final_val: dict[str, Any],
    telemetry: dict[str, Any],
) -> None:
    """Assert completed run reached total_steps with finite validation, stability, and LR diag."""
    if final_step != spec.total_steps:
        raise RuntimeError(
            f"Run {spec.run_id} ended at step {final_step}, expected {spec.total_steps}"
        )
    if not final_val or int(final_val.get("step", -1)) != spec.total_steps:
        raise RuntimeError(
            f"Run {spec.run_id} missing final validation evaluation at step {spec.total_steps} "
            f"(got {final_val.get('step') if final_val else None!r})"
        )
    for key in REQUIRED_VAL_KEYS:
        val = final_val.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            raise RuntimeError(f"Run {spec.run_id} has non-finite or missing {key}: {val!r}")
    for key in REQUIRED_TELEMETRY_TAIL_KEYS:
        val = telemetry.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            raise RuntimeError(f"Run {spec.run_id} has non-finite or missing {key}: {val!r}")
    lr_diag = telemetry.get("lr_diagnostic")
    if lr_diag is None:
        raise RuntimeError(f"Run {spec.run_id} is missing passive lr_diagnostic telemetry")
    if not isinstance(lr_diag, dict):
        raise TypeError(
            f"Run {spec.run_id} lr_diagnostic must be a mapping, got {type(lr_diag).__name__}"
        )
    for key in ("reproj_loss_penalty", "norm_shrinkage"):
        val = lr_diag.get(key)
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            raise RuntimeError(
                f"Run {spec.run_id} has non-finite or missing lr_diagnostic.{key}: {val!r}"
            )


def build_train_run_config(
    spec: CriticalBatchRunSpec,
    *,
    metrics_path: Path,
    wandb_api_key: str | None,
    git_sha: str,
    gpu_type: str,
) -> TrainRunConfig:
    """Translate a CriticalBatchRunSpec into a pinned marin_dna TrainRunConfig."""
    return TrainRunConfig(
        model_spec=spec.build_model_spec(),
        metrics_path=metrics_path,
        data_prefix=spec.data_prefix,
        parallel=ParallelConfig(dp=spec.world_size, cp=spec.cp, ep=spec.ep),
        backend=BackendConfig(
            ssd=SsdBackendKind.TRITON,
            moe=MoeBackendKind.GROUPED_MM,
            conv=ConvBackendKind.TRITON,
            activation_checkpointing=spec.activation_checkpointing,
        ),
        optimizer=spec.build_optimizer_config(),
        checkpoint=CheckpointConfig(
            temporary_root=spec.temporary_checkpoint_root,
            permanent_root=None,
            temporary_every=spec.temporary_checkpoint_every,
            temporary_keep=spec.temporary_checkpoint_keep,
            save_final=False,
        ),
        validation=spec.build_validation_config(),
        lr_diagnostic=spec.build_lr_diagnostic_config(),
        seq_len=spec.seq_len,
        global_batch_size=spec.global_batch_size,
        grad_accum_steps=spec.grad_accum_steps,
        total_steps=spec.total_steps,
        repeat_weight=spec.repeat_weight,
        lr_schedule=spec.build_lr_schedule(),
        merge_windows=(),
        seed=spec.seed,
        bf16=True,
        require_pinned_export=spec.require_pinned_export,
        enable_wandb=spec.enable_wandb,
        wandb_entity=spec.wandb_entity,
        wandb_project=spec.wandb_project,
        wandb_run_name=spec.wandb_run_id,
        wandb_run_id=spec.wandb_run_id,
        wandb_api_key=wandb_api_key,
        git_sha=git_sha,
        gpu_type=gpu_type,
    )


def run_one_spec(
    spec: CriticalBatchRunSpec,
    *,
    bus: BusClient,
    work_dir: Path,
) -> tuple[int, dict[str, Any] | None]:
    """Execute one run spec, syncing metrics even on failure or preemption."""
    ensure_python_include_path()
    os.environ.setdefault("WANDB_BASE_URL", WANDB_FORGE_BASE_URL)
    use_cuda = torch.cuda.is_available()
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size != spec.world_size:
        raise RuntimeError(
            f"Run {spec.run_id} requires world_size={spec.world_size}, got {world_size}"
        )

    git_sha = os.environ.get("MARIN_GIT_SHA", "unknown")
    gpu_type = torch.cuda.get_device_name(0) if use_cuda else "cpu"

    wandb_api_key: str | None = None
    if spec.enable_wandb and rank == 0:
        wandb_api_key = resolve_wandb_api_key_openbao()

    metrics_path = work_dir / "metrics.jsonl"
    pre_resume_path = work_dir / "pre_resume_metrics.jsonl"
    metrics_rel = f"runs/{spec.run_id}/metrics.jsonl"
    pre_resume_rows: list[dict[str, Any]] = []
    if rank == 0 and bus.exists(metrics_rel) and bus.download_file(metrics_rel, pre_resume_path):
        pre_resume_rows = read_jsonl_rows(pre_resume_path)

    cfg = build_train_run_config(
        spec,
        metrics_path=metrics_path,
        wandb_api_key=wandb_api_key,
        git_sha=git_sha,
        gpu_type=gpu_type,
    )

    t0 = time.perf_counter()
    train_out: dict[str, Any] | None = None
    try:
        train_out = run_training(cfg)
    finally:
        if rank == 0:
            new_rows = read_jsonl_rows(metrics_path) if metrics_path.is_file() else []
            raw_start = train_out.get("start_step") if isinstance(train_out, dict) else None
            resume_start = int(raw_start) if isinstance(raw_start, int) and not isinstance(raw_start, bool) else None
            merged = merge_resumed_step_rows(
                pre_resume_rows,
                new_rows,
                resume_start_step=resume_start,
            )
            if merged:
                metrics_path.write_text(
                    "\n".join(json.dumps(r) for r in merged) + "\n",
                    encoding="utf-8",
                )
                try:
                    bus.upload_file(metrics_path, metrics_rel)
                except (OSError, RuntimeError, ValueError) as exc:
                    print(
                        f"[critical_batch_size] WARNING failed to upload metrics.jsonl for "
                        f"{spec.run_id}: {type(exc).__name__}: {exc}",
                        flush=True,
                    )

    assert train_out is not None
    wall_seconds = time.perf_counter() - t0
    preempted = bool(train_out.get("preempted", False))
    if preempted:
        if rank == 0:
            bus.write_json(
                f"runs/{spec.run_id}/preempt_status.json",
                {
                    "run_id": spec.run_id,
                    "status": "preempted",
                    "final_step": int(train_out["final_step"]),
                    "total_steps": spec.total_steps,
                    "wall_seconds": wall_seconds,
                    "hostname": socket.gethostname(),
                },
            )
        return PREEMPT_EXIT_CODE, None

    if rank != 0:
        return 0, None

    rows = read_jsonl_rows(metrics_path)
    telemetry = summarize_telemetry(
        rows,
        total_steps=spec.total_steps,
        warmup_steps=spec.warmup_steps,
        lr_diagnostics_out=train_out.get("lr_diagnostics"),
    )
    final_val = extract_final_validation(train_out.get("live_evals", []))
    final_step = int(train_out["final_step"])
    validate_completed_receipt(
        spec=spec,
        final_step=final_step,
        final_val=final_val,
        telemetry=telemetry,
    )

    wandb_verification: dict[str, Any] | None = None
    if spec.verify_wandb_history and spec.enable_wandb and train_out.get("wandb_run_path"):
        wandb_verification = verify_wandb_online_history(
            run_path=str(train_out["wandb_run_path"]),
            metrics_path=metrics_path,
            api_key=wandb_api_key,
        )

    receipt: dict[str, Any] = {
        "run_id": spec.run_id,
        "slice_id": spec.slice_id,
        "slice_index": spec.slice_index,
        "slice_label": spec.slice_label,
        "is_smoke": spec.is_smoke,
        "is_lr_guard": spec.is_lr_guard,
        "is_batch_extension": spec.is_batch_extension,
        "lr_guard_multiplier": spec.lr_guard_multiplier,
        "status": "completed",
        "hostname": socket.gethostname(),
        "gpu_type": gpu_type,
        "world_size": world_size,
        "git_sha": git_sha,
        "wall_seconds": wall_seconds,
        "start_step": int(train_out["start_step"]),
        "final_step": final_step,
        "loaded_checkpoint_step": train_out.get("loaded_checkpoint_step"),
        "total_tokens": int(train_out["total_tokens"]),
        "total_flops": float(train_out["total_flops"]),
        "grouped_mm_calls": int(train_out.get("grouped_mm_calls", 0)),
        "telemetry": telemetry,
        "final_val": final_val,
        "wandb": {
            "run_id": spec.wandb_run_id,
            "url": train_out.get("wandb_url"),
            "run_path": train_out.get("wandb_run_path"),
            "verification": wandb_verification,
        },
        "spec": spec.to_dict(),
    }
    return 0, receipt


def execute_bus_specs(*, bus_root: str, spec_rel_paths: list[str]) -> int:
    """Initialize distributed group, run one or more specs from bus, and tear down cleanly."""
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
    overall_rc = 0
    completed_cleanly = False

    try:
        for spec_rel in spec_rel_paths:
            raw = bus.read_json(spec_rel)
            if raw is None:
                raise FileNotFoundError(f"Spec not found on bus: {spec_rel}")
            spec = CriticalBatchRunSpec.from_dict(raw)

            work_dir = Path(tempfile.mkdtemp(prefix=f"exp655_{spec.run_id}_"))
            spec_failed = False
            preempted = False
            try:
                rc, receipt = run_one_spec(spec, bus=bus, work_dir=work_dir)
                if rank == 0 and receipt is not None:
                    bus.write_json(f"results/{spec.run_id}.json", receipt)
                    fv = receipt.get("final_val", {})
                    tel = receipt.get("telemetry", {})
                    print(
                        f"[critical_batch_size] DONE {spec.run_id} wall={receipt['wall_seconds']:.1f}s "
                        f"val/novel_loss={fv.get('val/novel_loss')} val/loss={fv.get('val/loss')} "
                        f"tail_bias_std={tel.get('tail_moe_bias_std')} "
                        f"lr_diag={tel.get('lr_diagnostic')}",
                        flush=True,
                    )
                if rc == PREEMPT_EXIT_CODE:
                    overall_rc = PREEMPT_EXIT_CODE
                    preempted = True
                elif rc != 0:
                    overall_rc = rc
            except Exception as exc:
                spec_failed = True
                print(
                    f"[critical_batch_size] FAILED rank={rank} {spec.run_id}: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                traceback.print_exc()
                if rank == 0:
                    err_receipt = {
                        "run_id": spec.run_id,
                        "slice_id": spec.slice_id,
                        "status": "failed",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "hostname": socket.gethostname(),
                        "world_size": world_size,
                        "spec": spec.to_dict(),
                    }
                    try:
                        bus.write_json(f"results/{spec.run_id}.json", err_receipt)
                    except (OSError, RuntimeError, ValueError) as write_exc:
                        print(
                            f"[critical_batch_size] WARNING failed writing error receipt: {write_exc}",
                            flush=True,
                        )
                overall_rc = 1
                if dist.is_initialized() or len(spec_rel_paths) == 1:
                    raise
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
                if not spec_failed and dist.is_initialized():
                    sync_dev = torch.device("cuda" if use_cuda else "cpu")
                    sync_t = torch.ones(1, dtype=torch.int64, device=sync_dev)
                    dist.all_reduce(sync_t, op=dist.ReduceOp.SUM)
                    _ = int(sync_t.item())
            if preempted:
                break
        completed_cleanly = True
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        if completed_cleanly and created_pg and dist.is_initialized():
            if rank == 0:
                print("[critical_batch_size] TEARDOWN_START", flush=True)
            faulthandler.dump_traceback_later(60.0, exit=True)
            if use_cuda:
                torch.cuda.synchronize()
            dist.destroy_process_group()
            faulthandler.cancel_dump_traceback_later()
            if rank == 0:
                print("[critical_batch_size] TEARDOWN_DONE", flush=True)

    return overall_rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Issue #655 CriticalBatchRunSpec(s)")
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--spec-rel", action="append", required=True)
    args = parser.parse_args(argv)
    return execute_bus_specs(bus_root=args.bus_root, spec_rel_paths=args.spec_rel)


if __name__ == "__main__":
    raise SystemExit(main())
