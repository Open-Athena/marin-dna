"""Distributed Reference IsoFLOPs runner wrapping marin_dna.training.trainer."""

from __future__ import annotations

import argparse
import faulthandler
import gc
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import statistics
import sysconfig
import tempfile
import time
import traceback
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from marin_dna.backends.distributed import ParallelConfig, build_parallel_mesh
from marin_dna.backends.engine import (
    BiMamba2MoeRuntime,
    apply_activation_checkpointing,
    apply_fsdp2,
)
from marin_dna.backends.ops import (
    BackendConfig,
    ConvBackendKind,
    MoeBackendKind,
    SsdBackendKind,
    TritonGroupedBlockOps,
)
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
from marin_dna.training.checkpointing import (
    CheckpointCommit,
    TrainingStateful,
    load_dcp_checkpoint,
    read_latest_checkpoint,
)
from marin_dna.training.lr_diagnostics import (
    METRIC_NORM_SHRINKAGE,
    METRIC_REPROJ_LOSS_PENALTY,
)
from marin_dna.training.optimizers import MarinHyperballOptimizer
from marin_dna.training.telemetry import verify_wandb_online_history
from marin_dna.training.trainer import TrainRunConfig, run_training
from marin_dna.training.validation import (
    DecontamValidationDataset,
    MaskedValidationWindow,
    evaluate_decontaminated_mlm,
    mask_validation_window,
)
from marin_dna.training.validation_config import (
    BIOLOGICAL_DOMAINS,
    PINNED_VALIDATION_EVAL_SEED,
)

from reference_isoflops.s3_bus import BusClient
from reference_isoflops.spec import BRIDGE_EVAL_SEED, IsoFlopRunSpec

PREEMPT_EXIT_CODE = 75
WANDB_FORGE_BASE_URL = "https://api.forge.coreweave.com"
_REQUIRED_VAL_COLUMNS = ("window_id", "stratum", "text", "bp", "homology_tier")
_REQUIRED_VAL_SUFFIXES = (
    "loss",
    "domain_loss",
    "novel_loss",
    "homologous_loss",
    "10to1/tier/novel/pooled_loss",
)
_NON_DIVERGENCE_EXC_TYPES = (
    OSError,
    TimeoutError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    TypeError,
    KeyError,
    AttributeError,
)
_DIVERGENCE_WORD_RE = re.compile(r"\b(?:nan|inf|non-finite|diverg\w*)\b", re.IGNORECASE)


def classify_run_exception(exc: BaseException) -> str:
    """Classify a run exception as 'diverged' only for numerical errors, never infra failures."""
    if isinstance(exc, _NON_DIVERGENCE_EXC_TYPES):
        return "failed"
    if _DIVERGENCE_WORD_RE.search(str(exc)):
        return "diverged"
    return "failed"


def build_failure_token() -> str:
    """Build a filesystem/S3-safe unique failure token per distinct failed attempt."""
    job_id = os.environ.get("IRIS_JOB_ID", "").strip().strip("/")
    safe_job = re.sub(r"[^A-Za-z0-9._-]+", "_", job_id) if job_id else socket.gethostname()
    return f"{safe_job}-{int(time.time())}-{uuid4().hex[:8]}"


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


def resolve_resume_start_step(
    train_out: dict[str, Any] | None,
    new_rows: list[dict[str, Any]],
) -> int | None:
    """Resolve resume start step from train_out or, on exception, from first logged new step."""
    if isinstance(train_out, dict):
        raw_start = train_out.get("start_step")
        if isinstance(raw_start, int) and not isinstance(raw_start, bool):
            return int(raw_start)
    for row in new_rows:
        if "step" in row:
            return int(row["step"])
    return None


def merge_resumed_step_rows(
    pre_resume_rows: list[dict[str, Any]],
    new_rows: list[dict[str, Any]],
    *,
    resume_start_step: int | None,
) -> list[dict[str, Any]]:
    """Merge pre-resume and new step rows, discarding rolled-back tail steps cleanly."""
    kept_pre = (
        [r for r in pre_resume_rows if "step" in r and int(r["step"]) < resume_start_step]
        if resume_start_step is not None
        else list(pre_resume_rows)
    )
    by_step: dict[int, dict[str, Any]] = {}
    for row in (*kept_pre, *new_rows):
        if "step" not in row:
            continue
        by_step[int(row["step"])] = row
    return [by_step[s] for s in sorted(by_step)]


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _is_non_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and not math.isfinite(float(val))
    )


def _metric_series(rows: list[dict[str, Any]], key: str) -> list[float]:
    out: list[float] = []
    for row in rows:
        v = _finite_float(row.get(key))
        if v is not None:
            out.append(v)
    return out


def _summarize_series(vals: list[float], *, tail_count: int) -> dict[str, float | None]:
    if not vals:
        return {"mean": None, "max": None, "final": None, "tail_mean": None}
    tail = vals[-tail_count:] if tail_count > 0 else vals
    return {
        "mean": float(statistics.fmean(vals)),
        "max": float(max(vals)),
        "final": float(vals[-1]),
        "tail_mean": float(statistics.fmean(tail)),
    }


def summarize_telemetry(
    rows: list[dict[str, Any]],
    *,
    total_steps: int,
    warmup_steps: int,
    lr_diagnostics_out: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Summarize throughput, HBM, stability metrics, and passive #652 LR diagnostics."""
    if not rows:
        return {"num_rows": 0}

    steady = rows[min(len(rows), max(2, warmup_steps)) :] or rows
    tail_count = max(1, min(100, len(rows) // 10))

    durations_s = _metric_series(steady, "throughput/duration")
    tps_gpu = _metric_series(steady, "throughput/tokens_per_second_per_gpu")
    mfu_vals = _metric_series(steady, "throughput/mfu")
    peak_mems = _metric_series(rows, "system/peak_mem_gb")
    grad_norms = _metric_series(rows, "optim/grad_norm")
    optim_lrs = _metric_series(rows, "optim/lr")

    bias_std = _metric_series(rows, "moe/bias_std")
    residual_rms = _metric_series(rows, "activations/residual_rms")
    logsumexp_sq = _metric_series(rows, "logits/logsumexp_sq")

    non_finite_train = 0
    for row in rows:
        raw_loss = row.get("train/loss")
        if raw_loss is not None and _finite_float(raw_loss) is None:
            non_finite_train += 1

    lr_diag_summary: dict[str, Any] = {}
    if lr_diagnostics_out:
        last_diag = dict(lr_diagnostics_out[-1])
        lr_diag_summary = {
            "window": last_diag.get("window_name"),
            "step": int(last_diag["step"]) if last_diag.get("step") is not None else None,
            "reproj_loss_penalty": _finite_float(last_diag.get("reproj_loss_penalty")),
            "norm_shrinkage": _finite_float(last_diag.get("norm_shrinkage")),
            "loss_noreproj": _finite_float(last_diag.get("loss_noreproj")),
            "loss_reproj": _finite_float(last_diag.get("loss_reproj")),
            "num_probe_windows": (
                int(last_diag["num_probe_windows"])
                if last_diag.get("num_probe_windows") is not None
                else None
            ),
            "count": len(lr_diagnostics_out),
        }
    else:
        penalties = _metric_series(rows, METRIC_REPROJ_LOSS_PENALTY)
        shrinkages = _metric_series(rows, METRIC_NORM_SHRINKAGE)
        if penalties or shrinkages:
            lr_diag_summary = {
                "reproj_loss_penalty": penalties[-1] if penalties else None,
                "norm_shrinkage": shrinkages[-1] if shrinkages else None,
                "count": max(len(penalties), len(shrinkages)),
            }

    final_row = rows[-1]
    return {
        "num_rows": len(rows),
        "first_step": int(rows[0]["step"]),
        "last_step": int(final_row["step"]),
        "expected_last_step": total_steps - 1,
        "non_finite_train_loss_steps": non_finite_train,
        "final_train_loss": _finite_float(final_row.get("train/loss")),
        "median_step_ms": (float(statistics.median(durations_s)) * 1e3) if durations_s else None,
        "median_tokens_per_sec_per_gpu": (float(statistics.median(tps_gpu)) if tps_gpu else None),
        "median_mfu_percent": float(statistics.median(mfu_vals)) if mfu_vals else None,
        "peak_mem_gb": max(peak_mems) if peak_mems else None,
        "grad_norm_max": max(grad_norms) if grad_norms else None,
        "optim_lr_first": optim_lrs[0] if optim_lrs else None,
        "optim_lr_max": max(optim_lrs) if optim_lrs else None,
        "optim_lr_last": optim_lrs[-1] if optim_lrs else None,
        "moe_bias_std": _summarize_series(bias_std, tail_count=tail_count),
        "activations_residual_rms": _summarize_series(residual_rms, tail_count=tail_count),
        "logits_logsumexp_sq": _summarize_series(logsumexp_sq, tail_count=tail_count),
        "lr_diagnostic": lr_diag_summary,
    }


def extract_val_report(
    entry: dict[str, Any],
    *,
    prefix: str = "val",
    eval_seed: int = PINNED_VALIDATION_EVAL_SEED,
) -> dict[str, Any]:
    """Extract all four #649 headlines, flat-pooled novel loss, and per-domain losses."""
    report = dict(entry.get("report", {}))
    m10 = report.get("metrics_10to1", {})
    m1 = report.get("metrics_1to1", {})
    tier_dom = m10.get("tier_domain_loss", {}) if isinstance(m10, dict) else {}
    tier_pool = m10.get("tier_pooled_loss", {}) if isinstance(m10, dict) else {}
    dom_tier = m10.get("domain_tier_loss", {}) if isinstance(m10, dict) else {}

    per_domain: dict[str, dict[str, float]] = {}
    for domain in BIOLOGICAL_DOMAINS:
        cell = dom_tier.get(domain, {})
        if isinstance(cell, dict):
            per_domain[domain] = {
                str(k): float(v) for k, v in cell.items() if _finite_float(v) is not None
            }

    return {
        "step": int(entry.get("step", 0)),
        "eval_seed": int(eval_seed),
        "total_windows": int(report.get("num_windows", 0)),
        "num_masked_tokens": int(report.get("num_masked_tokens", 0)),
        "duration": float(report.get("duration", 0.0)),
        f"{prefix}/loss": _finite_float(m10.get("phase1_loss")),
        f"{prefix}/domain_loss": _finite_float(tier_dom.get("combined")),
        f"{prefix}/novel_loss": _finite_float(tier_dom.get("novel")),
        f"{prefix}/homologous_loss": _finite_float(tier_dom.get("homologous")),
        # Flat-pooled 10:1 novel tier loss (exact match to Pilot #643's val/10to1/tier/novel/loss).
        f"{prefix}/10to1/tier/novel/pooled_loss": _finite_float(tier_pool.get("novel")),
        f"{prefix}/10to1/tier/homologous/pooled_loss": _finite_float(tier_pool.get("homologous")),
        f"{prefix}/10to1/tier/combined/pooled_loss": _finite_float(tier_pool.get("combined")),
        f"{prefix}/1to1/loss": _finite_float(m1.get("phase1_loss")),
        "per_domain_10to1": per_domain,
        "report": report,
    }


def extract_val_from_metrics_row(
    row: dict[str, Any],
    *,
    completed_step: int,
    prefix: str = "val",
    eval_seed: int = PINNED_VALIDATION_EVAL_SEED,
) -> dict[str, Any] | None:
    """Reconstruct headline + per-domain validation summary from a persisted metrics.jsonl row."""
    if _finite_float(row.get(f"{prefix}/loss")) is None:
        return None
    per_domain: dict[str, dict[str, float]] = {}
    for domain in BIOLOGICAL_DOMAINS:
        dom_map: dict[str, float] = {}
        for tier in ("combined", "novel", "homologous"):
            v = _finite_float(row.get(f"{prefix}/10to1/domain/{domain}/{tier}_loss"))
            if v is not None:
                dom_map[tier] = v
        if dom_map:
            per_domain[domain] = dom_map
    return {
        "step": int(completed_step),
        "eval_seed": int(eval_seed),
        "total_windows": int(row.get(f"{prefix}/num_windows", 0)),
        "num_masked_tokens": int(row.get(f"{prefix}/num_masked_tokens", 0)),
        "duration": float(row.get(f"{prefix}/duration", 0.0)),
        f"{prefix}/loss": _finite_float(row.get(f"{prefix}/loss")),
        f"{prefix}/domain_loss": _finite_float(row.get(f"{prefix}/domain_loss")),
        f"{prefix}/novel_loss": _finite_float(row.get(f"{prefix}/novel_loss")),
        f"{prefix}/homologous_loss": _finite_float(row.get(f"{prefix}/homologous_loss")),
        f"{prefix}/10to1/tier/novel/pooled_loss": _finite_float(
            row.get(f"{prefix}/10to1/tier/novel/pooled_loss")
        ),
        f"{prefix}/10to1/tier/homologous/pooled_loss": _finite_float(
            row.get(f"{prefix}/10to1/tier/homologous/pooled_loss")
        ),
        f"{prefix}/10to1/tier/combined/pooled_loss": _finite_float(
            row.get(f"{prefix}/10to1/tier/combined/pooled_loss")
        ),
        f"{prefix}/1to1/loss": _finite_float(row.get(f"{prefix}/1to1/loss")),
        "per_domain_10to1": per_domain,
    }


def _all_finite_val(val_dict: dict[str, Any] | None, prefix: str = "val") -> bool:
    if not isinstance(val_dict, dict):
        return False
    for suffix in _REQUIRED_VAL_SUFFIXES:
        if _finite_float(val_dict.get(f"{prefix}/{suffix}")) is None:
            return False
    return True


def _has_non_finite_val(val_dict: dict[str, Any] | None, prefix: str = "val") -> bool:
    if not isinstance(val_dict, dict):
        return False
    for suffix in _REQUIRED_VAL_SUFFIXES:
        if _is_non_finite_number(val_dict.get(f"{prefix}/{suffix}")):
            return True
    return False


def classify_completion_status(
    *,
    completed_steps: int,
    total_steps: int,
    start_step: int,
    decay_start_step: int,
    non_finite_train_steps: int,
    enable_validation: bool,
    enable_pre_cooldown_eval: bool,
    enable_seed42_bridge: bool,
    final_val: dict[str, Any] | None,
    pre_cooldown_val: dict[str, Any] | None,
    final_val_seed42: dict[str, Any] | None,
) -> tuple[str, bool]:
    """Classify terminal vs retryable completion status cleanly without false divergence."""
    val_ok = (not enable_validation) or _all_finite_val(final_val)
    bridge_ok = (not enable_seed42_bridge) or _all_finite_val(final_val_seed42)

    pre_missing_after_crash = False
    if enable_pre_cooldown_eval:
        if _all_finite_val(pre_cooldown_val):
            pre_ok = True
        elif start_step >= decay_start_step and pre_cooldown_val is None:
            # Hard node crash (SIGKILL) past 0.8T before S3 persist; never discard a completed run.
            pre_ok = True
            pre_missing_after_crash = True
        else:
            pre_ok = False
    else:
        pre_ok = True

    if non_finite_train_steps > 0 or _has_non_finite_val(final_val):
        return "diverged", pre_missing_after_crash
    if completed_steps != total_steps or not (val_ok and pre_ok and bridge_ok):
        return "failed", pre_missing_after_crash
    return "completed", pre_missing_after_crash


def _recover_pre_cooldown_from_wandb(
    *,
    run_path: str,
    api_key: str,
    decay_start_step: int,
) -> dict[str, Any] | None:
    """Best-effort recovery of 0.8T pre-cooldown val metrics from W&B history after a hard crash."""
    try:
        import wandb

        api = wandb.Api(api_key=api_key, overrides={"base_url": WANDB_FORGE_BASE_URL})
        run = api.run(run_path)
        target_step = decay_start_step - 1
        for row in run.history(samples=2000, pandas=False):
            step_val = row.get("_step")
            if step_val is not None and int(step_val) == target_step and "val/loss" in row:
                return extract_val_from_metrics_row(
                    dict(row), completed_step=decay_start_step, prefix="val"
                )
    except Exception:  # noqa: BLE001 (wandb.errors.Error inherits Exception)
        return None
    return None


def _cache_path_for_uri(uri: str, cache_dir: Path) -> Path:
    digest = hashlib.sha256(uri.encode("utf-8")).hexdigest()[:24]
    suffix = Path(uri).suffix or ".bin"
    return cache_dir / f"{digest}{suffix}"


def load_validation_dataset_for_seed(
    val_prefix: str,
    *,
    eval_seed: int,
    mask_prob: float = 0.15,
    local_cache_dir: Path | None = None,
) -> tuple[DecontamValidationDataset, dict[str, Any]]:
    """Build a DecontamValidationDataset with an explicit eval_seed from cached local shards."""
    t0 = time.perf_counter()
    normalized = val_prefix.rstrip("/")
    is_s3 = normalized.startswith("s3://")
    cache_dir = (
        local_cache_dir
        if local_cache_dir is not None
        else Path(tempfile.gettempdir()) / "marin_dna_val_cache"
    )
    cache_hits = 0
    cache_misses = 0

    shards: list[tuple[str, str]] = []
    if is_s3:
        manifest_uri = f"{normalized}/manifest.json"
        cached_manifest = _cache_path_for_uri(manifest_uri, cache_dir)
        if cached_manifest.is_file():
            manifest_text = cached_manifest.read_text(encoding="utf-8")
            cache_hits += 1
        else:
            from rigging.filesystem.storage_path import StoragePath

            manifest_text = str(StoragePath(manifest_uri).read_text())
            cache_misses += 1
        payload = json.loads(manifest_text)
        output_prefix = str(payload.get("output_prefix", "")).rstrip("/")
        for entry in payload.get("output_shards", []):
            stratum = str(entry["stratum"])
            rel_path = str(entry["path"]).lstrip("/")
            row_uri = str(entry.get("uri", f"{normalized}/{rel_path}"))
            uri = (
                row_uri
                if output_prefix and normalized == output_prefix
                else f"{normalized}/{rel_path}"
            )
            shards.append((stratum, uri))
        shards.sort(key=lambda item: (item[0], item[1]))
    else:
        mf = Path(normalized) / "manifest.json"
        if mf.is_file():
            payload = json.loads(mf.read_text(encoding="utf-8"))
            for entry in payload.get("output_shards", []):
                stratum = str(entry["stratum"])
                rel_path = str(entry["path"]).lstrip("/")
                shards.append((stratum, str(Path(normalized) / rel_path)))
            shards.sort(key=lambda item: (item[0], item[1]))
        else:
            data_root = Path(normalized) / "data"
            for stratum_dir in sorted(data_root.iterdir()):
                if not stratum_dir.is_dir() or not stratum_dir.name.startswith("stratum="):
                    continue
                stratum = stratum_dir.name[len("stratum=") :]
                for part in sorted(stratum_dir.glob("*.parquet")):
                    shards.append((stratum, str(part)))

    if not shards:
        raise FileNotFoundError(f"No validation shards discovered under {val_prefix!r}")

    raw_by_stratum: dict[str, list[tuple[int, str, str, str]]] = defaultdict(list)
    for expected_stratum, uri in shards:
        if uri.startswith("s3://"):
            cached_shard = _cache_path_for_uri(uri, cache_dir)
            if cached_shard.is_file():
                table = pq.ParquetFile(cached_shard).read(columns=list(_REQUIRED_VAL_COLUMNS))
                cache_hits += 1
            else:
                from rigging.filesystem.storage_path import StoragePath

                with StoragePath(uri).open("rb") as fh:
                    table = pq.ParquetFile(fh).read(columns=list(_REQUIRED_VAL_COLUMNS))
                cache_misses += 1
        else:
            table = pq.ParquetFile(uri).read(columns=list(_REQUIRED_VAL_COLUMNS))
            cache_hits += 1

        wids = table.column("window_id").to_pylist()
        strata_col = table.column("stratum").to_pylist()
        texts = table.column("text").to_pylist()
        tiers = table.column("homology_tier").to_pylist()
        for wid, st, text, tier in zip(wids, strata_col, texts, tiers, strict=True):
            st_s = str(st)
            if st_s != expected_stratum:
                raise ValueError(
                    f"Validation shard {uri} stratum mismatch: {st_s!r} != {expected_stratum!r}"
                )
            raw_by_stratum[st_s].append((int(wid), st_s, str(text), str(tier)))

    found_strata = tuple(sorted(raw_by_stratum.keys()))
    masked_windows: list[MaskedValidationWindow] = []
    for stratum in found_strata:
        for wid, st_s, text_s, tier_s in sorted(raw_by_stratum[stratum], key=lambda r: r[0]):
            masked_windows.append(
                mask_validation_window(
                    window_id=wid,
                    stratum=st_s,
                    homology_tier=tier_s,
                    text=text_s,
                    eval_seed=eval_seed,
                    mask_prob=mask_prob,
                )
            )

    dataset = DecontamValidationDataset(
        windows=tuple(masked_windows),
        strata=found_strata,
        eval_seed=int(eval_seed),
        mask_prob=float(mask_prob),
    )
    stats = {
        "eval_seed": int(eval_seed),
        "num_shards": len(shards),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "mask_seconds": time.perf_counter() - t0,
    }
    return dataset, stats


def run_post_train_bridge_eval(
    spec: IsoFlopRunSpec,
    *,
    need_seed2026_fallback: bool,
) -> dict[str, Any]:
    """Reload final disposable DCP weights and run eval_seed=42 bridge pass on cached shards."""
    assert spec.final_eval_checkpoint_root is not None
    use_cuda = torch.cuda.is_available() and (
        not dist.is_initialized() or dist.get_backend() == "nccl"
    )
    device_type = "cuda" if use_cuda else "cpu"
    device = torch.device(device_type)
    rank = dist.get_rank() if dist.is_initialized() else 0

    t_load0 = time.perf_counter()
    parallel_cfg = ParallelConfig(dp=spec.world_size, cp=1, ep=spec.ep)
    parallel_mesh = (
        build_parallel_mesh(parallel_cfg, device_type=device_type)
        if dist.is_initialized() and (dist.get_world_size() > 1 or parallel_cfg.world_size > 1)
        else None
    )

    model_spec = spec.build_model_spec()
    hf_config = BiMamba2MoeConfig.from_spec(model_spec)
    model = BiMamba2MoeForMaskedLM(hf_config).to(device=device, dtype=torch.float32)

    if parallel_mesh is not None and (parallel_cfg.world_size > 1 or parallel_cfg.ep > 1):
        param_dtype = torch.bfloat16 if use_cuda else torch.float32
        apply_fsdp2(
            model,
            parallel_mesh,
            param_dtype=param_dtype,
            reduce_dtype=torch.float32,
            activation_checkpointing=spec.activation_checkpointing,
        )
    elif spec.activation_checkpointing:
        apply_activation_checkpointing(model)

    backend_cfg = BackendConfig(
        ssd=SsdBackendKind.TRITON,
        moe=MoeBackendKind.GROUPED_MM,
        conv=ConvBackendKind.TRITON,
        activation_checkpointing=spec.activation_checkpointing,
    )
    block_ops = TritonGroupedBlockOps(backend_cfg)
    runtime = BiMamba2MoeRuntime(
        model,
        block_ops=block_ops,
        parallel_mesh=parallel_mesh,
        activation_checkpointing=spec.activation_checkpointing,
    )
    optimizer = MarinHyperballOptimizer(
        model.named_parameters(),
        spec.build_optimizer_config(),
        cp_size=parallel_cfg.cp,
        ep_size=parallel_cfg.ep,
    )
    stateful = TrainingStateful(
        model,
        optimizer,
        parallel_mesh=parallel_mesh,
        global_num_experts=model_spec.num_experts,
    )

    if dist.is_initialized():
        commit_box: list[CheckpointCommit | None] = [
            read_latest_checkpoint(spec.final_eval_checkpoint_root) if rank == 0 else None
        ]
        dist.broadcast_object_list(commit_box, src=0, device=device)
        commit = commit_box[0]
    else:
        commit = read_latest_checkpoint(spec.final_eval_checkpoint_root)

    if commit is None:
        raise FileNotFoundError(
            f"Final eval checkpoint missing under {spec.final_eval_checkpoint_root!r}"
        )
    if commit.step != spec.total_steps:
        raise RuntimeError(
            f"Final eval checkpoint step mismatch for {spec.run_id}: "
            f"commit.step={commit.step} != total_steps={spec.total_steps}"
        )

    load_dcp_checkpoint(stateful, commit, load_merge_state=False)
    del optimizer
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    load_seconds = time.perf_counter() - t_load0

    result: dict[str, Any] = {
        "checkpoint_step": int(commit.step),
        "checkpoint_uri": commit.checkpoint_uri,
        "load_seconds": float(load_seconds),
    }

    if spec.verify_reload_parity or need_seed2026_fallback:
        ds2026, stats2026 = load_validation_dataset_for_seed(
            spec.val_prefix,
            eval_seed=PINNED_VALIDATION_EVAL_SEED,
            mask_prob=spec.mask_prob,
        )
        t_ev2026 = time.perf_counter()
        rep2026 = evaluate_decontaminated_mlm(
            runtime,
            ds2026,
            repeat_weight=spec.repeat_weight,
            batch_size=8,
            bf16=True,
            parallel_mesh=parallel_mesh,
            device=device,
        )
        eval2026_seconds = time.perf_counter() - t_ev2026
        result["seed2026_reload_val"] = extract_val_report(
            {"step": commit.step, "report": asdict(rep2026)},
            prefix="val",
            eval_seed=PINNED_VALIDATION_EVAL_SEED,
        )
        result["seed2026_reload_timing"] = {
            **stats2026,
            "eval_seconds": float(eval2026_seconds),
        }

    ds42, stats42 = load_validation_dataset_for_seed(
        spec.val_prefix,
        eval_seed=BRIDGE_EVAL_SEED,
        mask_prob=spec.mask_prob,
    )
    t_ev42 = time.perf_counter()
    rep42 = evaluate_decontaminated_mlm(
        runtime,
        ds42,
        repeat_weight=spec.repeat_weight,
        batch_size=8,
        bf16=True,
        parallel_mesh=parallel_mesh,
        device=device,
    )
    eval42_seconds = time.perf_counter() - t_ev42
    result["seed42_val"] = extract_val_report(
        {"step": commit.step, "report": asdict(rep42)},
        prefix="val",
        eval_seed=BRIDGE_EVAL_SEED,
    )
    result["seed42_timing"] = {
        **stats42,
        "eval_seconds": float(eval42_seconds),
    }

    del runtime, model, stateful
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    return result


def build_train_run_config(
    spec: IsoFlopRunSpec,
    *,
    metrics_path: Path,
    wandb_api_key: str | None,
    git_sha: str,
    gpu_type: str,
) -> TrainRunConfig:
    """Build exact TrainRunConfig with Triton/grouped_mm kernels and LrDiagnosticConfig."""
    model_spec = spec.build_model_spec()
    if model_spec.num_hidden_layers != spec.num_hidden_layers:
        raise ValueError(
            f"{spec.run_id}: model_spec.num_hidden_layers ({model_spec.num_hidden_layers}) "
            f"!= spec.num_hidden_layers ({spec.num_hidden_layers})"
        )
    return TrainRunConfig(
        model_spec=model_spec,
        data_prefix=spec.data_prefix,
        metrics_path=metrics_path,
        parallel=ParallelConfig(dp=spec.world_size, cp=1, ep=spec.ep),
        backend=BackendConfig(
            ssd=SsdBackendKind.TRITON,
            moe=MoeBackendKind.GROUPED_MM,
            conv=ConvBackendKind.TRITON,
            activation_checkpointing=spec.activation_checkpointing,
        ),
        optimizer=spec.build_optimizer_config(),
        checkpoint=spec.build_checkpoint_config(),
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


def _record_attempt_wall_seconds(
    bus: BusClient,
    *,
    run_id: str,
    wall_seconds: float,
    world_size: int,
    final_step: int,
    preempted: bool,
) -> float:
    rel = f"runs/{run_id}/attempt_timings.json"
    existing = bus.read_json(rel) or {"attempts": []}
    attempts = list(existing.get("attempts", []))
    attempts.append(
        {
            "wall_seconds": float(wall_seconds),
            "world_size": int(world_size),
            "gpu_hours": float(wall_seconds * world_size / 3600.0),
            "final_step": int(final_step),
            "preempted": bool(preempted),
            "hostname": socket.gethostname(),
        }
    )
    total_gpu_hours = float(sum(float(a["gpu_hours"]) for a in attempts))
    bus.write_json(
        rel,
        {
            "run_id": run_id,
            "total_gpu_hours": total_gpu_hours,
            "attempts": attempts,
        },
    )
    return total_gpu_hours


def run_one_spec(
    spec: IsoFlopRunSpec,
    *,
    bus: BusClient,
    work_dir: Path,
) -> tuple[int, dict[str, Any] | None]:
    """Execute one run spec, persisting metrics, 0.8T eval, and seed-42 bridge pass."""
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
    pre_cooldown_rel = f"runs/{spec.run_id}/pre_cooldown_val.json"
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

    if rank == 0:
        ms_cfg = cfg.model_spec
        print(
            f"[reference_isoflops] START {spec.run_id} "
            f"d={ms_cfg.hidden_size} L={ms_cfg.num_hidden_layers} "
            f"d/L={ms_cfg.hidden_size / ms_cfg.num_hidden_layers:.2f} "
            f"total_params={spec.total_params} active_params={spec.active_params} "
            f"flops_per_tok={spec.train_flops_per_token} "
            f"B={spec.global_batch_size} mb={spec.microbatch_size} ga={spec.grad_accum_steps} "
            f"steps={spec.total_steps} decay_start={spec.decay_start_step} "
            f"muonh_lr={spec.muonh_lr:.6f} adam_lr={spec.adam_lr:.6f}",
            flush=True,
        )

    t0 = time.perf_counter()
    train_out: dict[str, Any] | None = None
    try:
        train_out = run_training(cfg)
    finally:
        if rank == 0:
            new_rows = read_jsonl_rows(metrics_path) if metrics_path.is_file() else []
            resume_start = resolve_resume_start_step(train_out, new_rows)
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
                        f"[reference_isoflops] WARNING failed uploading metrics.jsonl for "
                        f"{spec.run_id}: {type(exc).__name__}: {exc}",
                        flush=True,
                    )

    assert train_out is not None
    train_wall_seconds = time.perf_counter() - t0
    preempted = bool(train_out.get("preempted", False))

    live_evals_raw: list[dict[str, Any]] = list(train_out.get("live_evals", []))
    pre_cooldown_from_run: dict[str, Any] | None = None
    final_val_from_run: dict[str, Any] | None = None
    for ev in live_evals_raw:
        ev_step = int(ev.get("step", 0))
        if spec.enable_pre_cooldown_eval and ev_step == spec.decay_start_step:
            pre_cooldown_from_run = extract_val_report(ev, prefix="val")
        if ev_step == spec.total_steps:
            final_val_from_run = extract_val_report(ev, prefix="val")

    if rank == 0 and pre_cooldown_from_run is not None:
        try:
            bus.write_json(pre_cooldown_rel, pre_cooldown_from_run)
        except (OSError, RuntimeError, ValueError) as exc:
            print(
                f"[reference_isoflops] WARNING failed writing pre_cooldown_val.json for "
                f"{spec.run_id}: {type(exc).__name__}: {exc}",
                flush=True,
            )

    if preempted:
        if rank == 0:
            total_gpu_hours = _record_attempt_wall_seconds(
                bus,
                run_id=spec.run_id,
                wall_seconds=train_wall_seconds,
                world_size=world_size,
                final_step=int(train_out["final_step"]),
                preempted=True,
            )
            bus.write_json(
                f"runs/{spec.run_id}/preempt_status.json",
                {
                    "run_id": spec.run_id,
                    "status": "preempted",
                    "final_step": int(train_out["final_step"]),
                    "total_steps": spec.total_steps,
                    "wall_seconds": train_wall_seconds,
                    "cumulative_gpu_hours": total_gpu_hours,
                    "hostname": socket.gethostname(),
                },
            )
        return PREEMPT_EXIT_CODE, None

    bridge_out: dict[str, Any] | None = None
    if spec.enable_seed42_bridge:
        need_seed2026_fallback = spec.enable_validation and (final_val_from_run is None)
        if dist.is_initialized():
            fb_box = [need_seed2026_fallback]
            dist.broadcast_object_list(
                fb_box, src=0, device=torch.device("cuda" if use_cuda else "cpu")
            )
            need_seed2026_fallback = bool(fb_box[0])
        bridge_out = run_post_train_bridge_eval(
            spec,
            need_seed2026_fallback=need_seed2026_fallback,
        )

    total_wall_seconds = time.perf_counter() - t0
    if rank != 0:
        return 0, None

    total_gpu_hours = _record_attempt_wall_seconds(
        bus,
        run_id=spec.run_id,
        wall_seconds=total_wall_seconds,
        world_size=world_size,
        final_step=int(train_out["final_step"]),
        preempted=False,
    )

    rows = read_jsonl_rows(metrics_path)
    telemetry = summarize_telemetry(
        rows,
        total_steps=spec.total_steps,
        warmup_steps=spec.warmup_steps,
        lr_diagnostics_out=train_out.get("lr_diagnostics"),
    )

    pre_cooldown_val = pre_cooldown_from_run
    if pre_cooldown_val is None and spec.enable_pre_cooldown_eval:
        persisted_pre = bus.read_json(pre_cooldown_rel)
        if persisted_pre is not None:
            pre_cooldown_val = persisted_pre
        else:
            for row in rows:
                if int(row.get("step", -1)) == spec.decay_start_step - 1:
                    pre_cooldown_val = extract_val_from_metrics_row(
                        row, completed_step=spec.decay_start_step, prefix="val"
                    )
                    break
        if (
            pre_cooldown_val is None
            and spec.enable_wandb
            and wandb_api_key
            and train_out.get("wandb_run_path")
        ):
            pre_cooldown_val = _recover_pre_cooldown_from_wandb(
                run_path=str(train_out["wandb_run_path"]),
                api_key=wandb_api_key,
                decay_start_step=spec.decay_start_step,
            )

    final_val = final_val_from_run
    if final_val is None and bridge_out is not None and "seed2026_reload_val" in bridge_out:
        final_val = dict(bridge_out["seed2026_reload_val"])
    if final_val is None and spec.enable_validation:
        for row in reversed(rows):
            if int(row.get("step", -1)) == spec.total_steps - 1:
                final_val = extract_val_from_metrics_row(
                    row, completed_step=spec.total_steps, prefix="val"
                )
                break

    final_val_seed42 = bridge_out["seed42_val"] if bridge_out is not None else None
    bridge_meta: dict[str, Any] = {}
    if bridge_out is not None:
        bridge_meta = {
            "load_seconds": bridge_out["load_seconds"],
            "seed42_timing": bridge_out["seed42_timing"],
            "checkpoint_step": bridge_out["checkpoint_step"],
        }
        if "seed2026_reload_val" in bridge_out and final_val is not None:
            l_orig = _finite_float(final_val.get("val/loss"))
            l_reld = _finite_float(bridge_out["seed2026_reload_val"].get("val/loss"))
            bridge_meta["seed2026_reload_timing"] = bridge_out.get("seed2026_reload_timing")
            bridge_meta["reload_parity_abs_diff"] = (
                abs(l_orig - l_reld) if (l_orig is not None and l_reld is not None) else None
            )
        if final_val is not None and final_val_seed42 is not None:
            l2026 = _finite_float(final_val.get("val/loss"))
            l42 = _finite_float(final_val_seed42.get("val/loss"))
            n2026 = _finite_float(final_val.get("val/10to1/tier/novel/pooled_loss"))
            n42 = _finite_float(final_val_seed42.get("val/10to1/tier/novel/pooled_loss"))
            bridge_meta["seed42_minus_seed2026_val_loss_mnat"] = (
                (l42 - l2026) * 1e3 if (l2026 is not None and l42 is not None) else None
            )
            bridge_meta["seed42_minus_seed2026_novel_pooled_mnat"] = (
                (n42 - n2026) * 1e3 if (n2026 is not None and n42 is not None) else None
            )

    wandb_check: dict[str, Any] = {
        "enabled": spec.enable_wandb,
        "run_id": spec.wandb_run_id,
        "url": train_out.get("wandb_url"),
        "run_path": train_out.get("wandb_run_path"),
    }
    if spec.enable_wandb and wandb_api_key and train_out.get("wandb_run_path"):
        run_path_str = str(train_out["wandb_run_path"])
        try:
            if len(rows) <= 500:
                wb_res = verify_wandb_online_history(
                    run_path=run_path_str,
                    metrics_path=metrics_path,
                    api_key=wandb_api_key,
                )
                wandb_check["verified"] = True
                wandb_check["history_rows"] = int(wb_res.get("remote_history_rows", 0))
            else:
                import wandb

                api = wandb.Api(api_key=wandb_api_key, overrides={"base_url": WANDB_FORGE_BASE_URL})
                wb_run = api.run(run_path_str)
                wandb_check["verified"] = str(wb_run.state) == "finished"
                wandb_check["state"] = str(wb_run.state)
                wandb_check["url"] = str(wb_run.url)
        except Exception as exc:  # noqa: BLE001 (wandb.errors.Error inherits Exception)
            wandb_check["verified"] = False
            wandb_check["error"] = f"{type(exc).__name__}: {exc}"

    completed_steps = int(train_out["final_step"])
    start_step = int(train_out.get("start_step", 0))
    status, pre_missing_after_crash = classify_completion_status(
        completed_steps=completed_steps,
        total_steps=spec.total_steps,
        start_step=start_step,
        decay_start_step=spec.decay_start_step,
        non_finite_train_steps=int(telemetry.get("non_finite_train_loss_steps", 0)),
        enable_validation=spec.enable_validation,
        enable_pre_cooldown_eval=spec.enable_pre_cooldown_eval,
        enable_seed42_bridge=spec.enable_seed42_bridge,
        final_val=final_val,
        pre_cooldown_val=pre_cooldown_val,
        final_val_seed42=final_val_seed42,
    )

    receipt = {
        "run_id": spec.run_id,
        "budget_label": spec.budget_label,
        "run_kind": spec.run_kind,
        "is_smoke": spec.is_smoke,
        "status": status,
        "pre_cooldown_missing_after_crash": pre_missing_after_crash,
        "hostname": socket.gethostname(),
        "gpu_type": gpu_type,
        "git_sha": git_sha,
        "world_size": world_size,
        "ep": spec.ep,
        "wall_seconds": total_wall_seconds,
        "train_wall_seconds": train_wall_seconds,
        "cumulative_gpu_hours": total_gpu_hours,
        "final_step": completed_steps,
        "start_step": start_step,
        "loaded_checkpoint_step": train_out.get("loaded_checkpoint_step"),
        "total_tokens": int(train_out["total_tokens"]),
        "total_flops": float(train_out["total_flops"]),
        "grouped_mm_calls": int(train_out.get("grouped_mm_calls", 0)),
        "metrics_s3_uri": bus.uri(metrics_rel),
        "telemetry": telemetry,
        "pre_cooldown_val": pre_cooldown_val,
        "final_val": final_val,
        "final_val_seed42": final_val_seed42,
        "bridge_meta": bridge_meta,
        "wandb": wandb_check,
        "spec": spec.to_dict(),
    }
    return (0 if status == "completed" else 1), receipt


def write_receipt_to_bus(bus: BusClient, *, run_id: str, receipt: dict[str, Any]) -> str:
    """Persist terminal (completed/diverged) receipts under results/, retryable failures under runs/*/errors/."""
    status = str(receipt.get("status", "failed"))
    if status in ("completed", "diverged"):
        rel = f"results/{run_id}.json"
        bus.write_json(rel, receipt)
        return rel
    failure_id = str(receipt.get("failure_id") or build_failure_token())
    payload = {**receipt, "failure_id": failure_id}
    rel = f"runs/{run_id}/errors/{failure_id}.json"
    bus.write_json(rel, payload)
    return rel


def execute_bus_specs(*, bus_root: str, spec_rel_paths: list[str]) -> int:
    """Initialize distributed group, execute each spec from bus, and write receipts."""
    use_cuda = torch.cuda.is_available()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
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
            spec = IsoFlopRunSpec.from_dict(raw)

            work_dir = Path(tempfile.mkdtemp(prefix=f"exp661_{spec.run_id}_"))
            spec_failed = False
            preempted = False
            try:
                rc, receipt = run_one_spec(spec, bus=bus, work_dir=work_dir)
                if rank == 0 and receipt is not None:
                    dest_rel = write_receipt_to_bus(bus, run_id=spec.run_id, receipt=receipt)
                    fv = receipt.get("final_val") or {}
                    fv42 = receipt.get("final_val_seed42") or {}
                    tel = receipt.get("telemetry") or {}
                    print(
                        f"[reference_isoflops] {receipt['status'].upper()} {spec.run_id} "
                        f"dest={dest_rel} wall={receipt['wall_seconds']:.1f}s "
                        f"val/loss={fv.get('val/loss')} val/novel_loss={fv.get('val/novel_loss')} "
                        f"s42/loss={fv42.get('val/loss')} "
                        f"peak_gb={tel.get('peak_mem_gb')} mfu={tel.get('median_mfu_percent')}",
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
                    f"[reference_isoflops] FAILED rank={rank} {spec.run_id}: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                traceback.print_exc()
                if rank == 0:
                    msg = f"{type(exc).__name__}: {exc}"
                    err_status = classify_run_exception(exc)
                    err_receipt = {
                        "run_id": spec.run_id,
                        "budget_label": spec.budget_label,
                        "run_kind": spec.run_kind,
                        "is_smoke": spec.is_smoke,
                        "status": err_status,
                        "failure_id": build_failure_token(),
                        "reason": msg,
                        "hostname": socket.gethostname(),
                        "world_size": world_size,
                        "spec": spec.to_dict(),
                    }
                    try:
                        write_receipt_to_bus(bus, run_id=spec.run_id, receipt=err_receipt)
                    except (OSError, RuntimeError, ValueError) as write_exc:
                        print(
                            f"[reference_isoflops] WARNING failed writing error receipt: {write_exc}",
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
                print("[reference_isoflops] TEARDOWN_START", flush=True)
            faulthandler.dump_traceback_later(60.0, exit=True)
            if use_cuda:
                torch.cuda.synchronize()
            dist.destroy_process_group()
            faulthandler.cancel_dump_traceback_later()
            if rank == 0:
                print("[reference_isoflops] TEARDOWN_DONE", flush=True)

    return overall_rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Issue #661 IsoFlopRunSpec(s)")
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--spec-rel", action="append", required=True)
    args = parser.parse_args(argv)
    return execute_bus_specs(bus_root=args.bus_root, spec_rel_paths=args.spec_rel)


if __name__ == "__main__":
    raise SystemExit(main())
