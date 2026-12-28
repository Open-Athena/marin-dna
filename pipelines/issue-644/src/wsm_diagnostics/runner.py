"""Three-phase paired WSM + WSD diagnostic runner for Issue #644."""

from __future__ import annotations

import argparse
import faulthandler
import gc
import json
import math
import os
import shutil
import signal
import socket
import sysconfig
import tempfile
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from marin_dna.backends.distributed import ParallelConfig, ParallelMesh, build_parallel_mesh
from marin_dna.backends.engine import (
    BiMamba2MoeRuntime,
    apply_activation_checkpointing,
    apply_fsdp2,
    sync_ep_cp_expert_grads,
    sync_qb_biases,
)
from marin_dna.backends.ops import (
    BackendConfig,
    BlockOps,
    ConvBackendKind,
    MoeBackendKind,
    ReferenceBlockOps,
    SsdBackendKind,
    TritonGroupedBlockOps,
)
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.flops import compute_flops
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import (
    BiMamba2MoeForMaskedLM,
    MoeLayerStats,
)
from marin_dna.training.checkpoint_config import CheckpointConfig
from marin_dna.training.checkpointing import (
    SigtermPreemptionFlag,
    StepHangWatchdog,
    TrainingStateful,
    load_dcp_checkpoint,
    read_latest_checkpoint,
    resolve_init_checkpoint,
)
from marin_dna.training.data import (
    PrefetchingParquetLoader,
    load_dataset_manifest,
    resolve_stratum_weights,
)
from marin_dna.training.lr_schedule import MergeWindowConfig, lr_schedule_multiplier
from marin_dna.training.merging import WsmMergeManager, temporary_model_weights
from marin_dna.training.optimizers import (
    MarinHyperballOptimizer,
    clip_grad_norm_with_stats_distributed,
)
from marin_dna.training.telemetry import (
    MetricsTracker,
    build_run_metadata,
    compute_step_metrics,
    verify_wandb_online_history,
)
from marin_dna.training.trainer import (
    TrainRunConfig,
    _compute_min_layer_expert_grad_ratio,
    _compute_weight_and_mamba_tripwires,
    _merge_microbatch_moe_stats,
    _transfer_and_scatter_batch,
    batch_sample_fingerprint,
    run_training,
)
from marin_dna.training.validation import (
    DecontamValidationDataset,
    ValidationReport,
    evaluate_decontaminated_mlm,
    load_decontaminated_validation_dataset,
)
from marin_dna.training.validation_config import ValidationConfig
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

from wsm_diagnostics.diagnostics import (
    WsmGeometryTracker,
    collect_router_assignments,
    compute_router_churn,
    extract_baseline_telemetry,
    flatten_geometry_metrics,
    reshard_fsdp2_modules,
    select_stratified_validation_subset,
)
from wsm_diagnostics.s3_bus import BusClient
from wsm_diagnostics.spec import (
    PINNED_WANDB_ENTITY,
    PINNED_WANDB_PROJECT,
    PairedRunSpec,
)

PREEMPT_EXIT_CODE = 75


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


def _build_block_ops(cfg: BackendConfig) -> BlockOps:
    if (
        cfg.ssd == SsdBackendKind.REFERENCE
        and cfg.moe == MoeBackendKind.REFERENCE
        and cfg.conv == ConvBackendKind.REFERENCE
    ):
        return ReferenceBlockOps()
    return TritonGroupedBlockOps(cfg)


def _broadcast_int(value: int, *, device: torch.device) -> int:
    if not dist.is_initialized():
        return value
    t = torch.tensor([value], dtype=torch.int64, device=device)
    dist.broadcast(t, src=0)
    return int(t.item())


def _local_cpu_fp32(tensor: Any) -> torch.Tensor:
    assert isinstance(tensor, torch.Tensor)
    local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
    if local.is_floating_point():
        return local.detach().to(device="cpu", dtype=torch.float32, copy=False)
    return local.detach().to(device="cpu", copy=False)


def _build_runtime_and_stateful(
    *,
    spec: PairedRunSpec,
    parallel: ParallelConfig,
    backend: BackendConfig,
    parallel_mesh: ParallelMesh | None,
    device: torch.device,
    bf16: bool,
) -> tuple[
    BiMamba2MoeForMaskedLM,
    BiMamba2MoeRuntime,
    MarinHyperballOptimizer,
    TrainingStateful,
    BlockOps,
]:
    use_cuda = device.type == "cuda"
    model_spec = spec.build_model_spec()
    hf_config = BiMamba2MoeConfig.from_spec(model_spec)
    torch.manual_seed(spec.seed)
    model = BiMamba2MoeForMaskedLM(hf_config).to(device=device, dtype=torch.float32)

    if parallel_mesh is not None and (parallel.world_size > 1 or parallel.ep > 1):
        param_dtype = torch.bfloat16 if (bf16 and use_cuda) else torch.float32
        apply_fsdp2(
            model,
            parallel_mesh,
            param_dtype=param_dtype,
            reduce_dtype=torch.float32,
            activation_checkpointing=backend.activation_checkpointing,
        )
    elif backend.activation_checkpointing:
        apply_activation_checkpointing(model)

    block_ops = _build_block_ops(backend)
    runtime = BiMamba2MoeRuntime(
        model,
        block_ops=block_ops,
        parallel_mesh=parallel_mesh,
        activation_checkpointing=backend.activation_checkpointing,
    )
    optimizer = MarinHyperballOptimizer(
        model.named_parameters(),
        spec.build_optimizer_config(),
        cp_size=parallel.cp,
        ep_size=parallel.ep,
    )
    stateful = TrainingStateful(
        model,
        optimizer,
        parallel_mesh=parallel_mesh,
        global_num_experts=model_spec.num_experts,
    )
    return model, runtime, optimizer, stateful, block_ops


def _eval_dual_datasets(
    *,
    runtime: BiMamba2MoeRuntime,
    val_subset: DecontamValidationDataset,
    val_full: DecontamValidationDataset,
    repeat_weight: float,
    batch_size: int,
    bf16: bool,
    parallel_mesh: ParallelMesh | None,
    device: torch.device,
    on_progress: Any = None,
) -> dict[str, dict[str, Any]]:
    rep_sub: ValidationReport = evaluate_decontaminated_mlm(
        runtime,
        val_subset,
        repeat_weight=repeat_weight,
        batch_size=batch_size,
        bf16=bf16,
        parallel_mesh=parallel_mesh,
        device=device,
        on_progress=on_progress,
    )
    rep_full: ValidationReport = evaluate_decontaminated_mlm(
        runtime,
        val_full,
        repeat_weight=repeat_weight,
        batch_size=batch_size,
        bf16=bf16,
        parallel_mesh=parallel_mesh,
        device=device,
        on_progress=on_progress,
    )
    return {
        "subset": asdict(rep_sub),
        "full": asdict(rep_full),
    }


def _extract_loss_pair(report_dict: dict[str, Any]) -> tuple[float, float]:
    return (
        float(report_dict["phase1_loss"]),
        float(report_dict["phase1_loss_unweighted"]),
    )


def _gather_replay_fingerprints(
    local_fps: list[dict[str, Any]],
    *,
    parallel_mesh: ParallelMesh | None,
) -> list[dict[str, Any]]:
    if not dist.is_initialized() or parallel_mesh is None or parallel_mesh.config.world_size <= 1:
        return sorted(local_fps, key=lambda r: (int(r["step"]), int(r["sample_idx"])))
    gathered: list[list[dict[str, Any]]] = [[] for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, local_fps)
    merged: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for part in gathered:
        for row in part:
            key = (int(row["step"]), int(row["sample_idx"]))
            if key not in seen:
                seen.add(key)
                merged.append(row)
    merged.sort(key=lambda r: (int(r["step"]), int(r["sample_idx"])))
    return merged


def run_wsm_tail_with_diagnostics(
    *,
    spec: PairedRunSpec,
    branch80_uri: str,
    metrics_wsm_path: Path,
    val_subset: DecontamValidationDataset,
    val_full: DecontamValidationDataset,
    val_router_probe: DecontamValidationDataset,
    parallel: ParallelConfig,
    backend: BackendConfig,
    device: torch.device,
    bf16: bool,
    wandb_api_key: str | None,
    git_sha: str,
    gpu_type: str,
    parallel_mesh: ParallelMesh | None = None,
) -> dict[str, Any]:
    """Run Phase 2 (0.8T -> 1.0T WSM tail) with all 5 in-flight diagnostics."""
    use_cuda = device.type == "cuda"
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if (
        parallel_mesh is None
        and dist.is_initialized()
        and (world_size > 1 or parallel.world_size > 1)
    ):
        parallel_mesh = build_parallel_mesh(parallel, device_type=device.type)

    dp_rank = parallel_mesh.dp_rank if parallel_mesh is not None else 0
    cp_rank = parallel_mesh.cp_rank if parallel_mesh is not None else 0
    local_batch_size = spec.global_batch_size // parallel.dp
    micro_batch_size = local_batch_size // spec.grad_accum_steps
    local_seq_len = spec.seq_len // parallel.cp
    model_spec = spec.build_model_spec()
    flops = compute_flops(model_spec)
    global_batch_tokens = spec.global_batch_size * spec.seq_len
    merge_windows = spec.build_merge_windows()
    wsm_schedule = spec.build_wsm_schedule()
    opt_cfg = spec.build_optimizer_config()

    model, runtime, optimizer, stateful, _block_ops = _build_runtime_and_stateful(
        spec=spec,
        parallel=parallel,
        backend=backend,
        parallel_mesh=parallel_mesh,
        device=device,
        bf16=bf16,
    )

    # Load disposable 0.8T branch checkpoint.
    if dist.is_initialized():
        init_box = [resolve_init_checkpoint(branch80_uri) if rank == 0 else None]
        dist.broadcast_object_list(init_box, src=0, device=device)
        init_commit = init_box[0]
    else:
        init_commit = resolve_init_checkpoint(branch80_uri)
    assert init_commit is not None
    load_dcp_checkpoint(stateful, init_commit, load_merge_state=False)
    optimizer.capture_hyperball_reference_norms()
    if stateful.step != spec.branch_step:
        raise RuntimeError(
            f"Loaded branch80 step {stateful.step} != expected branch_step {spec.branch_step}"
        )

    manifest_info = load_dataset_manifest(
        spec.data_prefix,
        require_phase1_strata=True,
        require_pinned_export=False,
    )
    resolved_stratum_weights = resolve_stratum_weights(
        manifest_info.eligible_strata,
        stratum_weights=None,
        strata_windows=manifest_info.strata_windows,
    )

    step_watchdog = StepHangWatchdog(300.0)
    step_watchdog.start()
    preempt = SigtermPreemptionFlag()
    preempt.install()

    tracker: MetricsTracker | None = None
    loader: PrefetchingParquetLoader | None = None
    preempted = False
    diverged = False
    diverge_reason: str | None = None

    try:
        if rank == 0:
            val_cfg = ValidationConfig(
                data_prefix=spec.val_prefix,
                eval_seed=spec.eval_seed,
                repeat_weight=spec.repeat_weight,
                batch_size=spec.val_batch_size,
                max_windows_per_stratum=spec.max_val_windows_per_stratum,
            )
            metadata = build_run_metadata(
                model_spec=model_spec,
                flop_breakdown=flops,
                dp=parallel.dp,
                cp=parallel.cp,
                ep=parallel.ep,
                optimizer=opt_cfg,
                seq_len=spec.seq_len,
                global_batch_tokens=global_batch_tokens,
                total_steps=spec.total_steps,
                lr_schedule=wsm_schedule,
                merge_windows=merge_windows,
                checkpoint=CheckpointConfig(),
                git_sha=git_sha,
                gpu_type=gpu_type,
                world_size=world_size,
                repeat_weight=spec.repeat_weight,
                validation=val_cfg,
                seed=spec.seed,
                grad_accum_steps=spec.grad_accum_steps,
                data_prefix=spec.data_prefix,
                stratum_weights=resolved_stratum_weights,
            )
            tracker = MetricsTracker(
                metrics_wsm_path,
                metadata=metadata,
                enable_wandb=spec.enable_wandb,
                wandb_entity=PINNED_WANDB_ENTITY,
                wandb_project=PINNED_WANDB_PROJECT,
                wandb_run_name=spec.wandb_wsm_run_id,
                wandb_run_id=spec.wandb_wsm_run_id,
                wandb_api_key=wandb_api_key,
            )

        # 0.8T live evaluation (2,048 subset + 35,399 full) and 64-window router probe.
        eval_live_0p8t = _eval_dual_datasets(
            runtime=runtime,
            val_subset=val_subset,
            val_full=val_full,
            repeat_weight=spec.repeat_weight,
            batch_size=spec.val_batch_size,
            bf16=bf16,
            parallel_mesh=parallel_mesh,
            device=device,
            on_progress=step_watchdog.heartbeat,
        )
        router_0p8t = collect_router_assignments(
            runtime,
            val_router_probe,
            batch_size=spec.val_batch_size,
            bf16=bf16,
            parallel_mesh=parallel_mesh,
            device=device,
        )
        step_watchdog.heartbeat()

        merge_manager = WsmMergeManager(merge_windows, total_steps=spec.total_steps)
        long_window_cfg = merge_windows[0]
        geom_tracker = WsmGeometryTracker(
            model=model,
            snapshot_steps=long_window_cfg.snapshot_steps(spec.total_steps),
            parallel_mesh=parallel_mesh,
            global_num_experts=model_spec.num_experts,
        )

        sample_start = dp_rank * local_batch_size
        sample_indices = range(sample_start, sample_start + local_batch_size)
        if cp_rank == 0:
            loader = PrefetchingParquetLoader(
                manifest_info.shards,
                start_step=spec.branch_step,
                end_step=spec.total_steps,
                global_batch_size=spec.global_batch_size,
                sample_indices=sample_indices,
                seed=spec.seed,
                seq_len=spec.seq_len,
                stratum_weights=None,
                validate_schema=True,
                num_workers=4,
                prefetch_steps=24,
                local_cache_dir=spec.data_cache_dir,
                local_cache_max_bytes=spec.data_cache_max_bytes,
                use_subprocess=use_cuda,
            )

        geometry_milestones: dict[str, dict[str, Any]] = {}
        early_subset_reproj: dict[str, dict[str, Any]] = {}
        merged_evals: dict[str, dict[str, Any]] = {}
        router_wsm20: dict[tuple[int, int], np.ndarray] | None = None
        replay_fingerprints: list[dict[str, Any]] = []

        for step in range(spec.branch_step, spec.total_steps):
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()

            batch = loader.next_batch(step) if loader is not None else None
            if spec.record_replay_fingerprints and cp_rank == 0:
                assert batch is not None and loader is not None
                for i, s_idx in enumerate(sample_indices):
                    asgn = loader.last_assignments[i]
                    replay_fingerprints.append(
                        {
                            "step": step,
                            "sample_idx": int(s_idx),
                            "stratum": asgn.stratum,
                            "window_id": int(asgn.window_id),
                            "epoch": int(asgn.epoch),
                            "sha256": batch_sample_fingerprint(
                                input_ids_row=batch.input_ids[i],
                                labels_row=batch.labels[i],
                                is_lowercase_row=batch.is_lowercase[i],
                                is_rc=bool(batch.is_rc[i]),
                            ),
                        }
                    )

            input_ids, labels, attention_mask, is_lowercase = _transfer_and_scatter_batch(
                batch=batch,
                local_batch_size=local_batch_size,
                local_seq_len=local_seq_len,
                vocab_size=model.config.vocab_size,
                parallel_mesh=parallel_mesh,
                device=device,
            )

            lr_mult = lr_schedule_multiplier(
                step, total_steps=spec.total_steps, config=wsm_schedule
            )
            optimizer.set_lr_multiplier(lr_mult)
            optimizer.zero_grad(set_to_none=True)

            local_masked_mask = labels != -100
            local_masked_total = local_masked_mask.sum(dtype=torch.float32)
            if spec.repeat_weight != 1.0:
                local_tok_weights = torch.where(
                    is_lowercase,
                    torch.full(
                        labels.shape,
                        float(spec.repeat_weight),
                        dtype=torch.float32,
                        device=device,
                    ),
                    torch.ones(labels.shape, dtype=torch.float32, device=device),
                ) * local_masked_mask.to(torch.float32)
                local_weight_total = local_tok_weights.sum(dtype=torch.float32)
            else:
                local_weight_total = local_masked_total

            if parallel_mesh is not None and parallel_mesh.config.world_size > 1:
                assert batch is not None
                denom_pair = torch.stack([local_weight_total, local_masked_total])
                dist.all_reduce(denom_pair, op=dist.ReduceOp.SUM, group=parallel_mesh.dp_cp_group)
                global_weight_total = denom_pair[0]
                global_masked = denom_pair[1]
                batch_all_valid = bool(batch.attention_mask.all())
            else:
                assert batch is not None
                global_weight_total = local_weight_total
                global_masked = local_masked_total
                batch_all_valid = bool(batch.attention_mask.all())

            local_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            local_unweighted_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            local_correct = torch.zeros((), dtype=torch.float32, device=device)
            local_lse_sq_sum = torch.zeros((), dtype=torch.float32, device=device)
            local_valid_tok_count = torch.zeros((), dtype=torch.float32, device=device)
            local_logits_max_abs = torch.zeros((), dtype=torch.float32, device=device)
            local_res_sq_sum = torch.zeros((), dtype=torch.float32, device=device)
            local_res_elem_count = torch.zeros((), dtype=torch.float32, device=device)
            micro_moe_stats: list[tuple[MoeLayerStats, ...]] = []

            for mb_idx in range(spec.grad_accum_steps):
                is_last_mb = mb_idx == spec.grad_accum_steps - 1
                if spec.grad_accum_steps > 1 and hasattr(model, "set_requires_gradient_sync"):
                    model.set_requires_gradient_sync(is_last_mb)

                if spec.grad_accum_steps == 1:
                    mb_ids, mb_labels, mb_attn, mb_lower = (
                        input_ids,
                        labels,
                        attention_mask,
                        is_lowercase,
                    )
                else:
                    s0 = mb_idx * micro_batch_size
                    s1 = s0 + micro_batch_size
                    mb_ids = input_ids[s0:s1]
                    mb_labels = labels[s0:s1]
                    mb_attn = attention_mask[s0:s1]
                    mb_lower = is_lowercase[s0:s1]

                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=(bf16 and use_cuda),
                ):
                    out = runtime(
                        mb_ids,
                        attention_mask=None if batch_all_valid else mb_attn,
                        labels=mb_labels,
                        is_lowercase=mb_lower,
                        repeat_weight=spec.repeat_weight,
                        global_masked_override=global_masked,
                        global_loss_weight_override=global_weight_total,
                    )
                assert out.loss is not None and out.moe_stats is not None
                assert runtime.last_local_loss_sum is not None
                assert runtime.last_local_unweighted_loss_sum is not None
                with torch.no_grad():
                    local_loss_sum = local_loss_sum + runtime.last_local_loss_sum
                    local_unweighted_loss_sum = (
                        local_unweighted_loss_sum + runtime.last_local_unweighted_loss_sum
                    )
                    mb_masked = mb_labels != -100
                    logits_f = out.logits.detach().float()
                    local_correct = local_correct + (
                        (logits_f.argmax(dim=-1) == mb_labels) & mb_masked
                    ).sum(dtype=torch.float32)

                    mb_valid_f = mb_attn.to(torch.float32)
                    lse = torch.logsumexp(logits_f, dim=-1)
                    local_lse_sq_sum = local_lse_sq_sum + (lse.square() * mb_valid_f).sum()
                    local_valid_tok_count = local_valid_tok_count + mb_valid_f.sum()
                    mb_max_abs = (logits_f.abs().amax(dim=-1) * mb_valid_f).max()
                    local_logits_max_abs = torch.maximum(local_logits_max_abs, mb_max_abs)

                    if (
                        model.model.last_residual_sq_sum is not None
                        and model.model.last_residual_elem_count is not None
                    ):
                        local_res_sq_sum = local_res_sq_sum + model.model.last_residual_sq_sum
                        local_res_elem_count = (
                            local_res_elem_count + model.model.last_residual_elem_count
                        )
                micro_moe_stats.append(out.moe_stats)
                out.loss.backward()
                del out

            if spec.grad_accum_steps > 1 and hasattr(model, "set_requires_gradient_sync"):
                model.set_requires_gradient_sync(True)

            sync_ep_cp_expert_grads(model, parallel_mesh)
            grad_norm_stats = clip_grad_norm_with_stats_distributed(
                model.named_parameters(),
                opt_cfg.max_grad_norm,
                cp_size=parallel.cp,
                ep_size=parallel.ep,
            )
            optimizer.step()

            step_moe_stats = _merge_microbatch_moe_stats(micro_moe_stats)
            qb_stats = sync_qb_biases(model, step_moe_stats, parallel_mesh)
            bias_std = torch.stack([s.bias_std for s in step_moe_stats]).mean()

            with torch.no_grad():
                hyperball_drift = optimizer.compute_hyperball_max_drift(reduce_distributed=False)
                (
                    final_norm_rms_t,
                    embed_rms_t,
                    router_rms_t,
                    dt_bias_rms_t,
                    decay_rate_max_t,
                ) = _compute_weight_and_mamba_tripwires(model, device=device)
                min_expert_grad_ratio_t = _compute_min_layer_expert_grad_ratio(
                    model, qb_stats.global_counts, parallel_mesh, device=device
                )
                sum_stats_vec = torch.stack(
                    [
                        local_loss_sum,
                        local_weight_total,
                        local_unweighted_loss_sum,
                        local_correct,
                        local_masked_total,
                        local_lse_sq_sum,
                        local_valid_tok_count,
                        local_res_sq_sum,
                        local_res_elem_count,
                    ]
                )
                if use_cuda:
                    torch.cuda.synchronize(device)
                    local_peak_gb = torch.tensor(
                        float(torch.cuda.max_memory_allocated(device)) / (1024**3),
                        dtype=torch.float32,
                        device=device,
                    )
                else:
                    local_peak_gb = torch.zeros((), dtype=torch.float32, device=device)
                max_stats_vec = torch.stack([local_logits_max_abs, hyperball_drift, local_peak_gb])
                if dist.is_initialized():
                    dist.all_reduce(sum_stats_vec, op=dist.ReduceOp.SUM)
                    dist.all_reduce(max_stats_vec, op=dist.ReduceOp.MAX)
                packed_telemetry = torch.cat(
                    [
                        sum_stats_vec,
                        max_stats_vec,
                        torch.stack(
                            [
                                qb_stats.load_mean.float(),
                                qb_stats.load_worst.float(),
                                qb_stats.dead_experts.float(),
                                bias_std.float(),
                                qb_stats.routing_entropy_norm.float(),
                                min_expert_grad_ratio_t.float(),
                                final_norm_rms_t.float(),
                                embed_rms_t.float(),
                                router_rms_t.float(),
                                dt_bias_rms_t.float(),
                                decay_rate_max_t.float(),
                            ]
                        ),
                    ]
                )
                t_vals = packed_telemetry.tolist()

            denom_weight = max(float(t_vals[1]), 1e-9)
            denom_masked = max(float(t_vals[4]), 1.0)
            denom_valid = max(float(t_vals[6]), 1.0)
            denom_res = max(float(t_vals[8]), 1.0)

            g_loss = float(t_vals[0]) / denom_weight
            g_loss_unweighted = float(t_vals[2]) / denom_masked
            g_acc = float(t_vals[3]) / denom_masked
            g_frac = float(t_vals[4]) / float(global_batch_tokens)
            logits_lse_sq = float(t_vals[5]) / denom_valid
            activations_res_rms = math.sqrt(max(float(t_vals[7]) / denom_res, 0.0))

            duration = time.perf_counter() - t0
            step_watchdog.heartbeat()

            completed_step = step + 1
            stateful.step = completed_step
            stateful.total_tokens += global_batch_tokens
            stateful.total_flops += float(global_batch_tokens * flops.train_flops_per_token)

            metrics = compute_step_metrics(
                loss=g_loss,
                loss_unweighted=g_loss_unweighted,
                masked_acc=g_acc,
                masked_fraction=g_frac,
                duration=duration,
                global_batch_tokens=global_batch_tokens,
                world_size=world_size,
                total_tokens=stateful.total_tokens,
                flops_per_token=flops,
                lr=opt_cfg.learning_rate * lr_mult,
                grad_norm=grad_norm_stats.total,
                grad_norm_unconstrained=grad_norm_stats.unconstrained,
                weight_norm=optimizer.last_step_norms.weight_norm,
                update_norm=optimizer.last_step_norms.update_norm,
                update_weight_ratio=optimizer.last_step_norms.update_weight_ratio,
                unconstrained_weight_norm=optimizer.last_step_norms.unconstrained_weight_norm,
                unconstrained_update_weight_ratio=(
                    optimizer.last_step_norms.unconstrained_update_weight_ratio
                ),
                hyperball_max_drift=float(t_vals[10]),
                logits_logsumexp_sq=logits_lse_sq,
                logits_max_abs=float(t_vals[9]),
                final_norm_rms=float(t_vals[18]),
                embed_rms=float(t_vals[19]),
                router_rms=float(t_vals[20]),
                moe_max_load_ratio_mean=float(t_vals[12]),
                moe_max_load_ratio_worst=float(t_vals[13]),
                moe_dead_experts=round(float(t_vals[14])),
                moe_bias_std=float(t_vals[15]),
                moe_routing_entropy_norm=float(t_vals[16]),
                moe_min_layer_expert_grad_ratio=float(t_vals[17]),
                activations_residual_rms=activations_res_rms,
                mamba_decay_rate_max=float(t_vals[22]),
                mamba_dt_bias_rms=float(t_vals[21]),
                peak_mem_gb=float(t_vals[11]) if use_cuda else 0.0,
            )

            if not math.isfinite(g_loss) or g_loss > 20.0:
                diverged = True
                diverge_reason = f"Non-finite or exploded train/loss={g_loss} at step {step}"
                if tracker is not None:
                    tracker.log(step, metrics)
                break

            step_extra_metrics: dict[str, float | int] = {}

            # Update in-flight geometry diagnostics on every 20%-window snapshot step.
            if geom_tracker.wants_snapshot(completed_step):
                reshard_fsdp2_modules(model)
                model_sd = get_model_state_dict(
                    model, options=StateDictOptions(full_state_dict=False, cpu_offload=True)
                )
                snap_cpu = {k: _local_cpu_fp32(v) for k, v in model_sd.items()}
                reached = geom_tracker.observe_snapshot(completed_step, snap_cpu)
                for ms_label in reached:
                    geom_sum = geom_tracker.summarize(milestone=ms_label)
                    geometry_milestones[ms_label] = geom_sum
                    step_extra_metrics.update(flatten_geometry_metrics(geom_sum, prefix="diag"))
                    if spec.eval_early_subset_reproj and ms_label in ("25pct", "50pct", "75pct"):
                        buf_nr = geom_tracker.build_partial_merged_buffers(
                            model=model, reproject_hyperball=False
                        )
                        with temporary_model_weights(model, buf_nr):
                            rep_nr = evaluate_decontaminated_mlm(
                                runtime,
                                val_subset,
                                repeat_weight=spec.repeat_weight,
                                batch_size=spec.val_batch_size,
                                bf16=bf16,
                                parallel_mesh=parallel_mesh,
                                device=device,
                                on_progress=step_watchdog.heartbeat,
                            )
                        buf_rp = geom_tracker.build_partial_merged_buffers(
                            model=model, reproject_hyperball=True
                        )
                        with temporary_model_weights(model, buf_rp):
                            rep_rp = evaluate_decontaminated_mlm(
                                runtime,
                                val_subset,
                                repeat_weight=spec.repeat_weight,
                                batch_size=spec.val_batch_size,
                                bf16=bf16,
                                parallel_mesh=parallel_mesh,
                                device=device,
                                on_progress=step_watchdog.heartbeat,
                            )
                        dl_sub_10 = float(rep_rp.phase1_loss - rep_nr.phase1_loss)
                        dl_sub_1 = float(
                            rep_rp.phase1_loss_unweighted - rep_nr.phase1_loss_unweighted
                        )
                        early_subset_reproj[ms_label] = {
                            "step": completed_step,
                            "noreproj_loss_10_1": float(rep_nr.phase1_loss),
                            "reproj_loss_10_1": float(rep_rp.phase1_loss),
                            "delta_l_reproj_10_1": dl_sub_10,
                            "delta_l_reproj_1_1": dl_sub_1,
                        }
                        step_extra_metrics["diag/delta_l_reproj_subset_10_1"] = dl_sub_10
                        step_extra_metrics["diag/delta_l_reproj_subset_1_1"] = dl_sub_1
                        del buf_nr, buf_rp
                    step_watchdog.heartbeat()

            # Update concurrent WSM accumulators (20% noreproj, 20% reproj, 5% noreproj).
            def _on_merged_ready(
                window: MergeWindowConfig,
                target_step: int,
                buffers: dict[str, torch.Tensor],
                *,
                _model: BiMamba2MoeForMaskedLM = model,
                _runtime: BiMamba2MoeRuntime = runtime,
                _extra: dict[str, float | int] = step_extra_metrics,
            ) -> None:
                nonlocal router_wsm20
                with temporary_model_weights(_model, buffers):
                    dual = _eval_dual_datasets(
                        runtime=_runtime,
                        val_subset=val_subset,
                        val_full=val_full,
                        repeat_weight=spec.repeat_weight,
                        batch_size=spec.val_batch_size,
                        bf16=bf16,
                        parallel_mesh=parallel_mesh,
                        device=device,
                        on_progress=step_watchdog.heartbeat,
                    )
                    if window.name == "wsm_20_noreproj":
                        router_wsm20 = collect_router_assignments(
                            _runtime,
                            val_router_probe,
                            batch_size=spec.val_batch_size,
                            bf16=bf16,
                            parallel_mesh=parallel_mesh,
                            device=device,
                        )
                merged_evals[window.name] = {
                    "window": window.name,
                    "target_step": target_step,
                    "reproject_hyperball": window.reproject_hyperball,
                    **dual,
                }
                _extra[f"val_wsm/{window.name}/loss"] = float(dual["full"]["phase1_loss"])
                _extra[f"val_wsm/{window.name}/loss_unweighted"] = float(
                    dual["full"]["phase1_loss_unweighted"]
                )
                _extra[f"val_wsm_subset/{window.name}/loss"] = float(dual["subset"]["phase1_loss"])
                step_watchdog.heartbeat()

            merge_manager.on_step_end(
                completed_step,
                model=model,
                total_tokens=stateful.total_tokens,
                total_flops=stateful.total_flops,
                permanent_root=None,
                git_sha=git_sha,
                rank=rank,
                parallel_mesh=parallel_mesh,
                global_num_experts=model_spec.num_experts,
                on_merged_ready=_on_merged_ready,
            )

            eval_live_1p0t: dict[str, dict[str, Any]] | None = None
            router_churn: dict[str, Any] = {}
            if completed_step == spec.total_steps:
                eval_live_1p0t = _eval_dual_datasets(
                    runtime=runtime,
                    val_subset=val_subset,
                    val_full=val_full,
                    repeat_weight=spec.repeat_weight,
                    batch_size=spec.val_batch_size,
                    bf16=bf16,
                    parallel_mesh=parallel_mesh,
                    device=device,
                    on_progress=step_watchdog.heartbeat,
                )
                router_1p0t = collect_router_assignments(
                    runtime,
                    val_router_probe,
                    batch_size=spec.val_batch_size,
                    bf16=bf16,
                    parallel_mesh=parallel_mesh,
                    device=device,
                )
                num_layers = len(model.model.layers)
                j_drift = compute_router_churn(
                    router_0p8t,
                    router_1p0t,
                    num_layers=num_layers,
                    parallel_mesh=parallel_mesh,
                    device=device,
                )
                assert router_wsm20 is not None
                j_merge = compute_router_churn(
                    router_1p0t,
                    router_wsm20,
                    num_layers=num_layers,
                    parallel_mesh=parallel_mesh,
                    device=device,
                )
                router_churn = {
                    "j_drift": j_drift,
                    "j_merge": j_merge,
                }
                step_extra_metrics["val/loss"] = float(eval_live_1p0t["full"]["phase1_loss"])
                step_extra_metrics["val/loss_unweighted"] = float(
                    eval_live_1p0t["full"]["phase1_loss_unweighted"]
                )
                step_extra_metrics["diag/j_drift/mean"] = float(j_drift["mean_jaccard"])
                step_extra_metrics["diag/j_drift/worst_layer"] = float(
                    j_drift["worst_layer_jaccard"]
                )
                step_extra_metrics["diag/j_merge/mean"] = float(j_merge["mean_jaccard"])
                step_extra_metrics["diag/j_merge/worst_layer"] = float(
                    j_merge["worst_layer_jaccard"]
                )
                step_watchdog.heartbeat()

            combined = {**metrics, **step_extra_metrics} if step_extra_metrics else metrics
            if tracker is not None:
                tracker.log(step, combined)

            if preempt.is_triggered(distributed=dist.is_initialized()):
                preempted = True
                break

        gathered_fps = (
            _gather_replay_fingerprints(replay_fingerprints, parallel_mesh=parallel_mesh)
            if spec.record_replay_fingerprints
            else []
        )

        # Verify spherical identity |delta_disp^2 - (2*r_shrink - r_shrink^2)| on 100pct.
        sphere_identity_max_err: float | None = None
        if "100pct" in geometry_milestones:
            errs: list[float] = []
            for row in geometry_milestones["100pct"]["per_tensor"]:
                if row["is_hyperball"] and row["ndim"] == 2 and row["r_shrink"] is not None:
                    rs = float(row["r_shrink"])
                    dd = float(row["delta_disp"])
                    errs.append(abs(dd * dd - (2.0 * rs - rs * rs)))
            if errs:
                sphere_identity_max_err = float(max(errs))

        return {
            "preempted": preempted,
            "diverged": diverged,
            "diverge_reason": diverge_reason,
            "final_step": stateful.step,
            "total_tokens": stateful.total_tokens,
            "total_flops": stateful.total_flops,
            "eval_live_0p8t": eval_live_0p8t,
            "eval_live_1p0t": eval_live_1p0t if not (preempted or diverged) else None,
            "merged_evals": merged_evals,
            "geometry_milestones": geometry_milestones,
            "early_subset_reproj": early_subset_reproj,
            "router_churn": router_churn if not (preempted or diverged) else {},
            "sphere_identity_max_err": sphere_identity_max_err,
            "replay_fingerprints": gathered_fps,
            "wandb_url": tracker.wandb_url if tracker is not None else None,
            "wandb_run_path": tracker.wandb_run_path if tracker is not None else None,
        }
    finally:
        step_watchdog.stop()
        if loader is not None:
            loader.close()
        if tracker is not None:
            tracker.close()
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()


def run_wsd_tail_eval(
    *,
    spec: PairedRunSpec,
    branch80_uri: str,
    metrics_wsd_path: Path,
    val_subset: DecontamValidationDataset,
    val_full: DecontamValidationDataset,
    parallel: ParallelConfig,
    backend: BackendConfig,
    device: torch.device,
    bf16: bool,
    wandb_api_key: str | None,
    git_sha: str,
    gpu_type: str,
    parallel_mesh: ParallelMesh | None = None,
) -> dict[str, Any]:
    """Run Phase 3 (0.8T -> 1.0T WSD 1-sqrt cooldown) and evaluate on subset + full."""
    use_cuda = device.type == "cuda"
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if (
        parallel_mesh is None
        and dist.is_initialized()
        and (world_size > 1 or parallel.world_size > 1)
    ):
        parallel_mesh = build_parallel_mesh(parallel, device_type=device.type)

    # Use canonical run_training for WSD cooldown; save disposable final weights locally
    # inside a temp dir so we can run both subset and full evals cleanly without modifying trainer.
    tmp_ckpt_dir = Path(tempfile.mkdtemp(prefix=f"wsd_final_{spec.run_id}_"))
    if dist.is_initialized():
        dir_box = [str(tmp_ckpt_dir) if rank == 0 else ""]
        dist.broadcast_object_list(dir_box, src=0, device=device)
        tmp_ckpt_dir = Path(dir_box[0])
        tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)
    wsd_final_root = str(tmp_ckpt_dir / "final_ckpt")

    try:
        cfg_wsd = TrainRunConfig(
            model_spec=spec.build_model_spec(),
            data_prefix=spec.data_prefix,
            metrics_path=metrics_wsd_path,
            parallel=parallel,
            backend=backend,
            optimizer=spec.build_optimizer_config(),
            checkpoint=CheckpointConfig(
                init_from=branch80_uri,
                permanent_root=wsd_final_root,
                permanent_every=0,
                save_final=True,
            ),
            validation=None,
            seq_len=spec.seq_len,
            global_batch_size=spec.global_batch_size,
            grad_accum_steps=spec.grad_accum_steps,
            total_steps=spec.total_steps,
            repeat_weight=spec.repeat_weight,
            lr_schedule=spec.build_wsd_schedule(),
            merge_windows=(),
            seed=spec.seed,
            data_cache_dir=spec.data_cache_dir,
            data_cache_max_bytes=spec.data_cache_max_bytes,
            bf16=bf16,
            record_replay_fingerprints=spec.record_replay_fingerprints,
            enable_wandb=spec.enable_wandb,
            wandb_entity=PINNED_WANDB_ENTITY,
            wandb_project=PINNED_WANDB_PROJECT,
            wandb_run_name=spec.wandb_wsd_run_id,
            wandb_run_id=spec.wandb_wsd_run_id,
            wandb_api_key=wandb_api_key,
            git_sha=git_sha,
            gpu_type=gpu_type,
        )
        res = run_training(cfg_wsd)
        if bool(res.get("preempted", False)):
            return {"preempted": True, "final_step": res["final_step"]}

        wsd_fps = (
            _gather_replay_fingerprints(
                list(res.get("replay_fingerprints", [])), parallel_mesh=parallel_mesh
            )
            if spec.record_replay_fingerprints
            else []
        )

        # Reload local final WSD weights for exact subset + full evaluation.
        model, runtime, optimizer, stateful, _ops = _build_runtime_and_stateful(
            spec=spec,
            parallel=parallel,
            backend=backend,
            parallel_mesh=parallel_mesh,
            device=device,
            bf16=bf16,
        )
        try:
            final_ckpt_uri = f"{wsd_final_root}/step_{spec.total_steps:08d}"
            if dist.is_initialized():
                cbox = [resolve_init_checkpoint(final_ckpt_uri) if rank == 0 else None]
                dist.broadcast_object_list(cbox, src=0, device=device)
                commit = cbox[0]
            else:
                commit = resolve_init_checkpoint(final_ckpt_uri)
            assert commit is not None
            load_dcp_checkpoint(stateful, commit, load_merge_state=False)
            eval_wsd = _eval_dual_datasets(
                runtime=runtime,
                val_subset=val_subset,
                val_full=val_full,
                repeat_weight=spec.repeat_weight,
                batch_size=spec.val_batch_size,
                bf16=bf16,
                parallel_mesh=parallel_mesh,
                device=device,
            )
        finally:
            del stateful, optimizer, runtime, model
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

        return {
            "preempted": False,
            "final_step": int(res["final_step"]),
            "total_tokens": int(res["total_tokens"]),
            "total_flops": float(res["total_flops"]),
            "eval_wsd_1p0t": eval_wsd,
            "replay_fingerprints": wsd_fps,
            "wandb_url": res.get("wandb_url"),
            "wandb_run_path": res.get("wandb_run_path"),
        }
    finally:
        if dist.is_initialized():
            dist.barrier()
        if rank == 0:
            shutil.rmtree(tmp_ckpt_dir, ignore_errors=True)


def verify_fsdp2_reshard_invariance(
    *,
    spec: PairedRunSpec,
    branch80_uri: str,
    val_subset: DecontamValidationDataset,
    val_router_probe: DecontamValidationDataset,
    parallel: ParallelConfig,
    backend: BackendConfig,
    device: torch.device,
    bf16: bool,
    num_steps: int = 4,
    parallel_mesh: ParallelMesh | None = None,
) -> dict[str, Any]:
    """Verify FSDP2 temporary_model_weights + eval + router probe leaves training invariant."""
    use_cuda = device.type == "cuda"
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if (
        parallel_mesh is None
        and dist.is_initialized()
        and (world_size > 1 or parallel.world_size > 1)
    ):
        parallel_mesh = build_parallel_mesh(parallel, device_type=device.type)

    dp_rank = parallel_mesh.dp_rank if parallel_mesh is not None else 0
    cp_rank = parallel_mesh.cp_rank if parallel_mesh is not None else 0
    local_batch_size = spec.global_batch_size // parallel.dp
    micro_batch_size = local_batch_size // spec.grad_accum_steps
    local_seq_len = spec.seq_len // parallel.cp
    wsm_schedule = spec.build_wsm_schedule()
    opt_cfg = spec.build_optimizer_config()
    manifest_info = load_dataset_manifest(
        spec.data_prefix, require_phase1_strata=True, require_pinned_export=False
    )

    def _run_short(*, inject_mid_eval: bool) -> tuple[list[float], dict[str, torch.Tensor]]:
        model, runtime, optimizer, stateful, _ops = _build_runtime_and_stateful(
            spec=spec,
            parallel=parallel,
            backend=backend,
            parallel_mesh=parallel_mesh,
            device=device,
            bf16=bf16,
        )
        loader: PrefetchingParquetLoader | None = None
        losses: list[float] = []
        try:
            if dist.is_initialized():
                cbox = [resolve_init_checkpoint(branch80_uri) if rank == 0 else None]
                dist.broadcast_object_list(cbox, src=0, device=device)
                commit = cbox[0]
            else:
                commit = resolve_init_checkpoint(branch80_uri)
            assert commit is not None
            load_dcp_checkpoint(stateful, commit, load_merge_state=False)
            sample_start = dp_rank * local_batch_size
            sample_indices = range(sample_start, sample_start + local_batch_size)
            end_s = min(spec.total_steps, spec.branch_step + num_steps)
            if cp_rank == 0:
                loader = PrefetchingParquetLoader(
                    manifest_info.shards,
                    start_step=spec.branch_step,
                    end_step=end_s,
                    global_batch_size=spec.global_batch_size,
                    sample_indices=sample_indices,
                    seed=spec.seed,
                    seq_len=spec.seq_len,
                    stratum_weights=None,
                    validate_schema=True,
                    num_workers=2,
                    prefetch_steps=4,
                    local_cache_dir=spec.data_cache_dir,
                    local_cache_max_bytes=spec.data_cache_max_bytes,
                    use_subprocess=use_cuda,
                )
            for idx_s, step in enumerate(range(spec.branch_step, end_s)):
                batch = loader.next_batch(step) if loader is not None else None
                input_ids, labels, _attention_mask, is_lowercase = _transfer_and_scatter_batch(
                    batch=batch,
                    local_batch_size=local_batch_size,
                    local_seq_len=local_seq_len,
                    vocab_size=model.config.vocab_size,
                    parallel_mesh=parallel_mesh,
                    device=device,
                )
                lr_mult = lr_schedule_multiplier(
                    step, total_steps=spec.total_steps, config=wsm_schedule
                )
                optimizer.set_lr_multiplier(lr_mult)
                optimizer.zero_grad(set_to_none=True)
                local_masked = (labels != -100).sum(dtype=torch.float32)
                local_w = (
                    torch.where(
                        is_lowercase,
                        torch.full(labels.shape, float(spec.repeat_weight), device=device),
                        torch.ones(labels.shape, device=device),
                    )
                    * (labels != -100).to(torch.float32)
                ).sum(dtype=torch.float32)
                pair = torch.stack([local_w, local_masked])
                if parallel_mesh is not None and parallel_mesh.config.world_size > 1:
                    dist.all_reduce(pair, op=dist.ReduceOp.SUM, group=parallel_mesh.dp_cp_group)
                loss_sum = torch.zeros((), dtype=torch.float32, device=device)
                micro_stats: list[tuple[MoeLayerStats, ...]] = []
                for mb_idx in range(spec.grad_accum_steps):
                    is_last = mb_idx == spec.grad_accum_steps - 1
                    if spec.grad_accum_steps > 1 and hasattr(model, "set_requires_gradient_sync"):
                        model.set_requires_gradient_sync(is_last)
                    s0 = mb_idx * micro_batch_size
                    s1 = s0 + micro_batch_size
                    with torch.amp.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=(bf16 and use_cuda),
                    ):
                        out = runtime(
                            input_ids[s0:s1],
                            attention_mask=None,
                            labels=labels[s0:s1],
                            is_lowercase=is_lowercase[s0:s1],
                            repeat_weight=spec.repeat_weight,
                            global_masked_override=pair[1],
                            global_loss_weight_override=pair[0],
                        )
                    assert out.loss is not None and out.moe_stats is not None
                    assert runtime.last_local_loss_sum is not None
                    loss_sum = loss_sum + runtime.last_local_loss_sum
                    micro_stats.append(out.moe_stats)
                    out.loss.backward()
                    del out
                if spec.grad_accum_steps > 1 and hasattr(model, "set_requires_gradient_sync"):
                    model.set_requires_gradient_sync(True)
                sync_ep_cp_expert_grads(model, parallel_mesh)
                clip_grad_norm_with_stats_distributed(
                    model.named_parameters(),
                    opt_cfg.max_grad_norm,
                    cp_size=parallel.cp,
                    ep_size=parallel.ep,
                )
                optimizer.step()
                sync_qb_biases(model, _merge_microbatch_moe_stats(micro_stats), parallel_mesh)
                if dist.is_initialized():
                    dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
                losses.append(float(loss_sum.item() / max(float(pair[0].item()), 1e-9)))

                if inject_mid_eval and idx_s == 1:
                    reshard_fsdp2_modules(model)
                    sd = get_model_state_dict(
                        model, options=StateDictOptions(full_state_dict=False, cpu_offload=True)
                    )
                    # Perturbed synthetic merged buffers to force real weight swap + restore.
                    fake_merged: dict[str, torch.Tensor] = {}
                    for k, v in sd.items():
                        loc_v = _local_cpu_fp32(v)
                        fake_merged[k] = (
                            loc_v * 0.99 if loc_v.is_floating_point() else loc_v.clone()
                        )
                    with temporary_model_weights(model, fake_merged):
                        _ = evaluate_decontaminated_mlm(
                            runtime,
                            val_subset,
                            repeat_weight=spec.repeat_weight,
                            batch_size=spec.val_batch_size,
                            bf16=bf16,
                            parallel_mesh=parallel_mesh,
                            device=device,
                        )
                        _ = collect_router_assignments(
                            runtime,
                            val_router_probe,
                            batch_size=spec.val_batch_size,
                            bf16=bf16,
                            parallel_mesh=parallel_mesh,
                            device=device,
                        )

            reshard_fsdp2_modules(model)
            final_sd = get_model_state_dict(
                model, options=StateDictOptions(full_state_dict=False, cpu_offload=True)
            )
            final_local = {k: _local_cpu_fp32(v).clone() for k, v in final_sd.items()}
            return losses, final_local
        finally:
            if loader is not None:
                loader.close()
            del stateful, optimizer, runtime, model
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

    def _max_sd_diff(
        sd_a: dict[str, torch.Tensor], sd_b: dict[str, torch.Tensor]
    ) -> tuple[float, str]:
        local_diff = 0.0
        worst_k = ""
        for k, t_a in sd_a.items():
            if t_a.is_floating_point() and t_a.numel() > 0:
                d = float((t_a - sd_b[k]).abs().max().item())
                if d > local_diff:
                    local_diff = d
                    worst_k = k
        diff_t = torch.tensor([local_diff], dtype=torch.float64, device=device)
        if dist.is_initialized():
            dist.all_reduce(diff_t, op=dist.ReduceOp.MAX)
        return float(diff_t.item()), worst_k

    losses_clean, sd_clean = _run_short(inject_mid_eval=False)
    losses_clean2, sd_clean2 = _run_short(inject_mid_eval=False)
    losses_swapped, sd_swapped = _run_short(inject_mid_eval=True)

    max_loss_diff = max(abs(a - b) for a, b in zip(losses_clean, losses_swapped, strict=True))
    baseline_loss_diff = max(abs(a - b) for a, b in zip(losses_clean, losses_clean2, strict=True))
    global_param_diff, worst_param = _max_sd_diff(sd_clean, sd_swapped)
    baseline_param_diff, baseline_worst = _max_sd_diff(sd_clean, sd_clean2)
    param_tol = max(1e-6, baseline_param_diff * 2.0 + 1e-7)
    return {
        "steps_checked": len(losses_clean),
        "max_abs_loss_diff": float(max_loss_diff),
        "baseline_clean_vs_clean_loss_diff": float(baseline_loss_diff),
        "max_abs_param_diff": float(global_param_diff),
        "max_abs_param_name": worst_param,
        "baseline_clean_vs_clean_param_diff": float(baseline_param_diff),
        "baseline_clean_vs_clean_param_name": baseline_worst,
        "losses_clean": losses_clean,
        "losses_swapped": losses_swapped,
        "passed": (
            max_loss_diff <= max(1e-6, baseline_loss_diff * 2.0) and global_param_diff <= param_tol
        ),
    }


def compute_loss_diagnostics(
    *,
    eval_live_0p8t: dict[str, Any],
    eval_live_1p0t: dict[str, Any],
    merged_evals: dict[str, Any],
    eval_wsd_1p0t: dict[str, Any],
) -> dict[str, Any]:
    """Derive exact ground-truth overshoot, Delta L_reproj, Delta L_win, and g_norm."""
    out: dict[str, Any] = {}
    for split in ("full", "subset"):
        l_08_10, l_08_1 = _extract_loss_pair(eval_live_0p8t[split])
        l_10_10, l_10_1 = _extract_loss_pair(eval_live_1p0t[split])
        l_20nr_10, l_20nr_1 = _extract_loss_pair(merged_evals["wsm_20_noreproj"][split])
        l_20rp_10, l_20rp_1 = _extract_loss_pair(merged_evals["wsm_20_reproj"][split])
        l_05nr_10, l_05nr_1 = _extract_loss_pair(merged_evals["wsm_05_noreproj"][split])
        l_wsd_10, l_wsd_1 = _extract_loss_pair(eval_wsd_1p0t[split])

        def _g_norm(l_08: float, l_10: float, l_20: float) -> float | None:
            denom = l_08 - l_20
            if abs(denom) < 1e-12:
                return None
            return float((l_10 - l_20) / denom)

        out[split] = {
            "loss_10_1": {
                "live_0p8t": l_08_10,
                "live_1p0t": l_10_10,
                "wsm_20_noreproj": l_20nr_10,
                "wsm_20_reproj": l_20rp_10,
                "wsm_05_noreproj": l_05nr_10,
                "wsd_1p0t": l_wsd_10,
                "l_wsm_minus_l_wsd": l_20nr_10 - l_wsd_10,
                "l_wsm_minus_l_wsd_mnats": 1000.0 * (l_20nr_10 - l_wsd_10),
                "delta_l_reproj": l_20rp_10 - l_20nr_10,
                "delta_l_reproj_mnats": 1000.0 * (l_20rp_10 - l_20nr_10),
                "delta_l_win": l_20nr_10 - l_05nr_10,
                "delta_l_win_mnats": 1000.0 * (l_20nr_10 - l_05nr_10),
                "g_norm": _g_norm(l_08_10, l_10_10, l_20nr_10),
                "wsm_recovery_from_live_1p0t": l_10_10 - l_20nr_10,
                "wsd_recovery_from_live_0p8t": l_08_10 - l_wsd_10,
                "wsd_recovery_from_live_1p0t": l_10_10 - l_wsd_10,
            },
            "loss_1_1": {
                "live_0p8t": l_08_1,
                "live_1p0t": l_10_1,
                "wsm_20_noreproj": l_20nr_1,
                "wsm_20_reproj": l_20rp_1,
                "wsm_05_noreproj": l_05nr_1,
                "wsd_1p0t": l_wsd_1,
                "l_wsm_minus_l_wsd": l_20nr_1 - l_wsd_1,
                "l_wsm_minus_l_wsd_mnats": 1000.0 * (l_20nr_1 - l_wsd_1),
                "delta_l_reproj": l_20rp_1 - l_20nr_1,
                "delta_l_reproj_mnats": 1000.0 * (l_20rp_1 - l_20nr_1),
                "delta_l_win": l_20nr_1 - l_05nr_1,
                "delta_l_win_mnats": 1000.0 * (l_20nr_1 - l_05nr_1),
                "g_norm": _g_norm(l_08_1, l_10_1, l_20nr_1),
                "wsm_recovery_from_live_1p0t": l_10_1 - l_20nr_1,
                "wsd_recovery_from_live_0p8t": l_08_1 - l_wsd_1,
                "wsd_recovery_from_live_1p0t": l_10_1 - l_wsd_1,
            },
        }
    return out


def _compare_replay_fingerprints(
    wsm_fps: list[dict[str, Any]],
    wsd_fps: list[dict[str, Any]],
) -> dict[str, Any]:
    wsm_map = {(int(r["step"]), int(r["sample_idx"])): str(r["sha256"]) for r in wsm_fps}
    wsd_map = {(int(r["step"]), int(r["sample_idx"])): str(r["sha256"]) for r in wsd_fps}
    keys_wsm = set(wsm_map.keys())
    keys_wsd = set(wsd_map.keys())
    common = keys_wsm & keys_wsd
    matches = sum(1 for k in common if wsm_map[k] == wsd_map[k])
    return {
        "wsm_count": len(wsm_map),
        "wsd_count": len(wsd_map),
        "common_count": len(common),
        "exact_matches": matches,
        "mismatches": len(common) - matches + len(keys_wsm ^ keys_wsd),
        "bit_identical": (keys_wsm == keys_wsd and matches == len(common) and len(common) > 0),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def run_paired_spec(
    spec: PairedRunSpec,
    *,
    bus: BusClient,
    work_dir: Path,
    bf16: bool = True,
) -> tuple[int, dict[str, Any] | None]:
    """Execute all 3 phases for one PairedRunSpec and return (exit_code, receipt_on_rank0)."""
    t_start = time.perf_counter()
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    if world_size != spec.world_size:
        raise RuntimeError(
            f"Run {spec.run_id} expects world_size={spec.world_size}, got {world_size}"
        )

    git_sha = os.environ.get("MARIN_GIT_SHA", "unknown")
    gpu_type = torch.cuda.get_device_name(device) if use_cuda else "cpu"
    wandb_api_key: str | None = None
    if spec.enable_wandb and rank == 0:
        os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
        wandb_api_key = resolve_wandb_api_key_openbao()

    parallel = ParallelConfig(dp=world_size, cp=1, ep=spec.ep)
    backend = (
        BackendConfig(
            ssd=SsdBackendKind.TRITON,
            moe=MoeBackendKind.GROUPED_MM,
            conv=ConvBackendKind.TRITON,
            activation_checkpointing=spec.activation_checkpointing,
        )
        if use_cuda
        else BackendConfig(
            ssd=SsdBackendKind.REFERENCE,
            moe=MoeBackendKind.REFERENCE,
            conv=ConvBackendKind.REFERENCE,
            activation_checkpointing=spec.activation_checkpointing,
        )
    )

    # Load full decontaminated validation dataset once and derive deterministic subsets.
    val_cfg_full = ValidationConfig(
        data_prefix=spec.val_prefix,
        eval_seed=spec.eval_seed,
        mask_prob=0.15,
        repeat_weight=spec.repeat_weight,
        eval_every=0,
        eval_final=False,
        eval_merged_windows=False,
        max_windows_per_stratum=spec.max_val_windows_per_stratum,
        batch_size=spec.val_batch_size,
        require_all_phase1_strata=True,
    )
    val_full = load_decontaminated_validation_dataset(val_cfg_full)
    val_subset = select_stratified_validation_subset(
        val_full,
        target_windows=spec.subset_windows,
        min_per_stratum=16,
        seed=spec.eval_seed,
    )
    val_router_probe = select_stratified_validation_subset(
        val_full,
        target_windows=spec.router_probe_windows,
        min_per_stratum=2,
        seed=spec.eval_seed + 1,
    )

    branch80_root = f"{bus.root}/checkpoints/{spec.run_id}/branch80"
    branch80_uri = f"{branch80_root}/step_{spec.branch_step:08d}"
    metrics_wsm_path = work_dir / "metrics_wsm.jsonl"
    metrics_wsd_path = work_dir / "metrics_wsd.jsonl"

    # --- Phase 1: 0 -> 0.8T WSM ---
    existing_step = 0
    if rank == 0:
        latest = read_latest_checkpoint(branch80_root)
        if latest is not None:
            existing_step = int(latest.step)
    existing_step = _broadcast_int(existing_step, device=device)

    if existing_step < spec.branch_step:
        if rank == 0 and existing_step > 0:
            bus.download_file(f"runs/{spec.run_id}/metrics_phase1.jsonl", metrics_wsm_path)
        steps_rem = spec.branch_step - existing_step
        cfg_p1 = TrainRunConfig(
            model_spec=spec.build_model_spec(),
            data_prefix=spec.data_prefix,
            metrics_path=metrics_wsm_path,
            parallel=parallel,
            backend=backend,
            optimizer=spec.build_optimizer_config(),
            checkpoint=CheckpointConfig(
                temporary_root=branch80_root,
                temporary_every=spec.branch_step,
                temporary_keep=2,
            ),
            validation=None,
            seq_len=spec.seq_len,
            global_batch_size=spec.global_batch_size,
            grad_accum_steps=spec.grad_accum_steps,
            total_steps=spec.total_steps,
            repeat_weight=spec.repeat_weight,
            lr_schedule=spec.build_wsm_schedule(),
            merge_windows=(),
            seed=spec.seed,
            data_cache_dir=spec.data_cache_dir,
            data_cache_max_bytes=spec.data_cache_max_bytes,
            bf16=bf16,
            enable_wandb=spec.enable_wandb,
            wandb_entity=PINNED_WANDB_ENTITY,
            wandb_project=PINNED_WANDB_PROJECT,
            wandb_run_name=spec.wandb_wsm_run_id,
            wandb_run_id=spec.wandb_wsm_run_id,
            wandb_api_key=wandb_api_key,
            git_sha=git_sha,
            gpu_type=gpu_type,
            max_steps_this_invocation=steps_rem,
        )
        p1_res = run_training(cfg_p1)
        if rank == 0 and metrics_wsm_path.is_file():
            bus.upload_file(metrics_wsm_path, f"runs/{spec.run_id}/metrics_phase1.jsonl")
        if bool(p1_res.get("preempted", False)):
            return PREEMPT_EXIT_CODE, None
        last_m = p1_res.get("last_metrics") or {}
        last_loss = float(last_m.get("train/loss", 0.0))
        if not math.isfinite(last_loss) or last_loss > 20.0:
            if rank == 0:
                rows_p1 = _read_jsonl(metrics_wsm_path)
                payload = {
                    "run_id": spec.run_id,
                    "stage": spec.stage,
                    "scale_label": spec.scale_label,
                    "status": "diverged",
                    "reason": f"Phase 1 diverged (train/loss={last_loss}) at step {p1_res['final_step']}",
                    "wall_seconds": time.perf_counter() - t_start,
                    "spec": spec.to_dict(),
                    "baselines": extract_baseline_telemetry(rows_p1, branch_step=spec.branch_step),
                }
                return 0, payload
            return 0, None
    elif rank == 0:
        bus.download_file(f"runs/{spec.run_id}/metrics_phase1.jsonl", metrics_wsm_path)

    if dist.is_initialized():
        dist.barrier()

    shared_mesh: ParallelMesh | None = None
    if dist.is_initialized() and (world_size > 1 or parallel.world_size > 1):
        shared_mesh = build_parallel_mesh(parallel, device_type=device.type)

    # --- Phase 2: 0.8T -> 1.0T WSM + 5 Diagnostics ---
    p2_res = run_wsm_tail_with_diagnostics(
        spec=spec,
        branch80_uri=branch80_uri,
        metrics_wsm_path=metrics_wsm_path,
        val_subset=val_subset,
        val_full=val_full,
        val_router_probe=val_router_probe,
        parallel=parallel,
        backend=backend,
        device=device,
        bf16=bf16,
        wandb_api_key=wandb_api_key,
        git_sha=git_sha,
        gpu_type=gpu_type,
        parallel_mesh=shared_mesh,
    )
    if bool(p2_res.get("preempted", False)):
        return PREEMPT_EXIT_CODE, None
    if bool(p2_res.get("diverged", False)):
        if rank == 0:
            rows_wsm = _read_jsonl(metrics_wsm_path)
            payload = {
                "run_id": spec.run_id,
                "stage": spec.stage,
                "scale_label": spec.scale_label,
                "status": "diverged",
                "reason": p2_res.get("diverge_reason"),
                "wall_seconds": time.perf_counter() - t_start,
                "spec": spec.to_dict(),
                "geometry_milestones": p2_res.get("geometry_milestones", {}),
                "baselines": extract_baseline_telemetry(rows_wsm, branch_step=spec.branch_step),
            }
            return 0, payload
        return 0, None

    if dist.is_initialized():
        dist.barrier()

    # --- Phase 3: 0.8T -> 1.0T WSD 1-sqrt cooldown ---
    p3_res = run_wsd_tail_eval(
        spec=spec,
        branch80_uri=branch80_uri,
        metrics_wsd_path=metrics_wsd_path,
        val_subset=val_subset,
        val_full=val_full,
        parallel=parallel,
        backend=backend,
        device=device,
        bf16=bf16,
        wandb_api_key=wandb_api_key,
        git_sha=git_sha,
        gpu_type=gpu_type,
        parallel_mesh=shared_mesh,
    )
    if bool(p3_res.get("preempted", False)):
        return PREEMPT_EXIT_CODE, None

    # Optional smoke-mode FSDP2 reshard invariance check.
    reshard_check: dict[str, Any] | None = None
    if spec.verify_reshard_invariance:
        reshard_check = verify_fsdp2_reshard_invariance(
            spec=spec,
            branch80_uri=branch80_uri,
            val_subset=val_subset,
            val_router_probe=val_router_probe,
            parallel=parallel,
            backend=backend,
            device=device,
            bf16=bf16,
            num_steps=4,
            parallel_mesh=shared_mesh,
        )

    if rank != 0:
        return 0, None

    tail_replay_match: dict[str, Any] | None = None
    if spec.record_replay_fingerprints:
        tail_replay_match = _compare_replay_fingerprints(
            p2_res["replay_fingerprints"], p3_res["replay_fingerprints"]
        )

    wandb_verification: dict[str, Any] | None = None
    if spec.verify_wandb_history and spec.enable_wandb:
        wsm_path = p2_res.get("wandb_run_path")
        wsd_path = p3_res.get("wandb_run_path")
        wandb_verification = {}
        if wsm_path:
            wandb_verification["wsm"] = verify_wandb_online_history(
                run_path=wsm_path,
                metrics_path=metrics_wsm_path,
                api_key=wandb_api_key,
            )
        if wsd_path:
            wandb_verification["wsd"] = verify_wandb_online_history(
                run_path=wsd_path,
                metrics_path=metrics_wsd_path,
                api_key=wandb_api_key,
            )

    rows_wsm = _read_jsonl(metrics_wsm_path)
    baselines = extract_baseline_telemetry(rows_wsm, branch_step=spec.branch_step)
    loss_diags = compute_loss_diagnostics(
        eval_live_0p8t=p2_res["eval_live_0p8t"],
        eval_live_1p0t=p2_res["eval_live_1p0t"],
        merged_evals=p2_res["merged_evals"],
        eval_wsd_1p0t=p3_res["eval_wsd_1p0t"],
    )

    flops = compute_flops(spec.build_model_spec())
    receipt: dict[str, Any] = {
        "run_id": spec.run_id,
        "stage": spec.stage,
        "scale_label": spec.scale_label,
        "status": "completed",
        "hostname": socket.gethostname(),
        "gpu_type": gpu_type,
        "world_size": world_size,
        "ep": spec.ep,
        "git_sha": git_sha,
        "wall_seconds": time.perf_counter() - t_start,
        "final_step": int(p2_res["final_step"]),
        "total_tokens": int(p2_res["total_tokens"]),
        "total_flops": float(p2_res["total_flops"]),
        "wandb": {
            "wsm_run_id": spec.wandb_wsm_run_id,
            "wsd_run_id": spec.wandb_wsd_run_id,
            "wsm_url": p2_res.get("wandb_url"),
            "wsd_url": p3_res.get("wandb_url"),
            "wsm_run_path": p2_res.get("wandb_run_path"),
            "wsd_run_path": p3_res.get("wandb_run_path"),
            "verification": wandb_verification,
        },
        "eval_counts": {
            "full_windows": len(val_full.windows),
            "subset_windows": len(val_subset.windows),
            "router_probe_windows": len(val_router_probe.windows),
        },
        "loss_diagnostics": loss_diags,
        "geometry_milestones": p2_res["geometry_milestones"],
        "early_subset_reproj": p2_res["early_subset_reproj"],
        "router_churn": p2_res["router_churn"],
        "baselines": baselines,
        "verification": {
            "sphere_identity_max_err": p2_res.get("sphere_identity_max_err"),
            "tail_replay_match": tail_replay_match,
            "fsdp2_reshard_invariance": reshard_check,
        },
        "census": {
            "active_params": flops.census.active_params,
            "total_params": flops.census.total_params,
            "dense_equiv_params": flops.census.dense_equiv_params,
            "train_flops_per_token": flops.train_flops_per_token,
        },
        "spec": spec.to_dict(),
    }
    return 0, receipt


def execute_bus_specs(*, bus_root: str, spec_rel_paths: list[str]) -> int:
    """Execute one or more PairedRunSpecs from the S3 bus inside one allocation."""
    ensure_python_include_path()
    use_cuda = torch.cuda.is_available()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    created_pg = False
    if world_size > 1 and not dist.is_initialized():
        if use_cuda:
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
        created_pg = True

    rank = dist.get_rank() if dist.is_initialized() else 0
    bus = BusClient(bus_root)
    overall_rc = 0

    had_exception = False
    try:
        for spec_rel in spec_rel_paths:
            raw = bus.read_json(spec_rel)
            if raw is None:
                raise FileNotFoundError(f"Spec not found on bus: {spec_rel}")
            spec = PairedRunSpec.from_dict(raw)

            work_dir = Path(tempfile.mkdtemp(prefix=f"exp644_{spec.run_id}_"))
            spec_failed = False
            try:
                rc, payload = run_paired_spec(spec, bus=bus, work_dir=work_dir, bf16=use_cuda)
                if rank == 0 and payload is not None:
                    m_wsm = work_dir / "metrics_wsm.jsonl"
                    m_wsd = work_dir / "metrics_wsd.jsonl"
                    if m_wsm.is_file():
                        bus.upload_file(m_wsm, f"runs/{spec.run_id}/metrics_wsm.jsonl")
                    if m_wsd.is_file():
                        bus.upload_file(m_wsd, f"runs/{spec.run_id}/metrics_wsd.jsonl")
                    bus.write_json(f"results/{spec.run_id}.json", payload)
                    ld = payload.get("loss_diagnostics", {}).get("full", {}).get("loss_10_1", {})
                    gap = ld.get("l_wsm_minus_l_wsd_mnats")
                    reproj = ld.get("delta_l_reproj_mnats")
                    print(
                        f"[wsm_diagnostics] DONE {spec.run_id} status={payload['status']} "
                        f"wall={payload['wall_seconds']:.1f}s "
                        f"L_WSM-L_WSD={gap}mnats dL_reproj={reproj}mnats",
                        flush=True,
                    )
                if rc != 0:
                    overall_rc = rc
            except Exception as exc:
                spec_failed = True
                had_exception = True
                print(
                    f"[wsm_diagnostics] FAILED rank={rank} {spec.run_id}: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                traceback.print_exc()
                if rank == 0:
                    err_payload = {
                        "run_id": spec.run_id,
                        "stage": spec.stage,
                        "scale_label": spec.scale_label,
                        "status": "failed",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "hostname": socket.gethostname(),
                        "world_size": world_size,
                        "spec": spec.to_dict(),
                    }
                    bus.write_json(f"results/{spec.run_id}.json", err_payload)
                overall_rc = 1
                if len(spec_rel_paths) == 1:
                    raise
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
                if not spec_failed and dist.is_initialized():
                    sync_dev = torch.device("cuda" if use_cuda else "cpu")
                    sync_t = torch.ones(1, dtype=torch.int64, device=sync_dev)
                    dist.all_reduce(sync_t, op=dist.ReduceOp.SUM)
                    _ = int(sync_t.item())
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        if not had_exception and created_pg and dist.is_initialized():
            if rank == 0:
                print("[wsm_diagnostics] TEARDOWN_START", flush=True)
            faulthandler.dump_traceback_later(60.0, exit=True)
            if use_cuda:
                torch.cuda.synchronize()
            dist.destroy_process_group()
            faulthandler.cancel_dump_traceback_later()
            if rank == 0:
                print("[wsm_diagnostics] TEARDOWN_DONE", flush=True)

    return overall_rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Issue #644 PairedRunSpec(s)")
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--spec-rel", action="append", required=True)
    args = parser.parse_args(argv)
    return execute_bus_specs(bus_root=args.bus_root, spec_rel_paths=args.spec_rel)


if __name__ == "__main__":
    raise SystemExit(main())
