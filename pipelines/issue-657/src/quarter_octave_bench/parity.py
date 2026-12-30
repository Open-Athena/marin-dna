"""Matched-batch GPU numerical parity test for odd grad_accum and odd microbatch (Issue #657)."""

from __future__ import annotations

import argparse
import faulthandler
import gc
import math
import os
import signal
import socket
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.distributed as dist
from marin_dna.backends.distributed import ParallelConfig, ParallelMesh, build_parallel_mesh
from marin_dna.backends.engine import (
    BiMamba2MoeRuntime,
    _unwrap_block,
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
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import (
    BiMamba2MoeForMaskedLM,
    MoeLayerStats,
)
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.optimizer_config import HyperballOptimizerConfig, OptimizerKind
from marin_dna.training.optimizers import (
    MarinHyperballOptimizer,
    classify_parameter_role,
    clip_grad_norm_with_stats_distributed,
)
from marin_dna.training.trainer import _merge_microbatch_moe_stats
from marin_dna.training.validation_config import DEFAULT_SOFTMASK_REPEAT_WEIGHT
from torch.distributed.tensor import DTensor

from quarter_octave_bench.runner import ensure_python_include_path
from quarter_octave_bench.s3_bus import BusClient

PARITY_SEED = 42
PARITY_SEQ_LEN = 1024
PARITY_NUM_STEPS = 3
PARITY_REPEAT_WEIGHT = DEFAULT_SOFTMASK_REPEAT_WEIGHT
FP32_DIAGNOSTIC_MIN_GRAD_COS = 0.99999


@dataclass(frozen=True)
class ParityCase:
    """One matched-batch factorization pair comparing ref (ga=1) vs test (ga>1)."""

    case_id: str
    local_batch_size: int
    ref_mb: int
    ref_ga: int
    test_mb: int
    test_ga: int
    is_control: bool
    description: str

    def __post_init__(self) -> None:
        if self.ref_mb * self.ref_ga != self.local_batch_size:
            raise ValueError(
                f"{self.case_id}: ref {self.ref_mb}*{self.ref_ga} != {self.local_batch_size}"
            )
        if self.test_mb * self.test_ga != self.local_batch_size:
            raise ValueError(
                f"{self.case_id}: test {self.test_mb}*{self.test_ga} != {self.local_batch_size}"
            )


PARITY_CASES: tuple[ParityCase, ...] = (
    ParityCase(
        case_id="ga2_vs_ga1_control",
        local_batch_size=4,
        ref_mb=4,
        ref_ga=1,
        test_mb=2,
        test_ga=2,
        is_control=True,
        description="power-of-two control: even grad_accum=2 vs grad_accum=1",
    ),
    ParityCase(
        case_id="ga3_vs_ga1",
        local_batch_size=3,
        ref_mb=3,
        ref_ga=1,
        test_mb=1,
        test_ga=3,
        is_control=False,
        description="odd grad_accum=3 vs grad_accum=1 (and odd microbatch=3)",
    ),
    ParityCase(
        case_id="ga5_vs_ga1",
        local_batch_size=5,
        ref_mb=5,
        ref_ga=1,
        test_mb=1,
        test_ga=5,
        is_control=False,
        description="odd grad_accum=5 vs grad_accum=1 (and odd microbatch=5)",
    ),
    ParityCase(
        case_id="ga7_vs_ga1",
        local_batch_size=7,
        ref_mb=7,
        ref_ga=1,
        test_mb=1,
        test_ga=7,
        is_control=False,
        description="odd grad_accum=7 vs grad_accum=1 (and odd microbatch=7)",
    ),
    ParityCase(
        case_id="mb3_ga2_vs_mb6_ga1",
        local_batch_size=6,
        ref_mb=6,
        ref_ga=1,
        test_mb=3,
        test_ga=2,
        is_control=False,
        description="odd microbatch=3 with grad_accum=2 vs mb=6, ga=1",
    ),
    ParityCase(
        case_id="mb2_ga3_vs_mb6_ga1",
        local_batch_size=6,
        ref_mb=6,
        ref_ga=1,
        test_mb=2,
        test_ga=3,
        is_control=False,
        description="even microbatch=2 with odd grad_accum=3 vs mb=6, ga=1",
    ),
)

# Exact FP32 reference-kernel suite (TF32 disabled): verifies algebraic and distributed
# gradient-accumulation identity down to FP32 precision. Note MarinHyperballOptimizer runs
# 5-step Newton-Schulz in BF16 on CUDA for MuonH matrices while AdamH updates stay FP32.
FP32_EXACT_THRESHOLDS: dict[str, float] = {
    "loss_abs_diff_max": 1e-5,
    "grad_cos_sim_min": 0.999999,
    "grad_rel_l2_diff_max": 1e-4,
    "grad_max_rel_diff_max": 1e-2,
    "adamh_update_cos_sim_min": 0.999999,
    "adamh_update_rel_l2_diff_max": 1e-4,
    "muonh_update_cos_sim_min": 0.9995,
    "muonh_update_rel_l2_diff_max": 0.03,
    "qb_bias_max_abs_diff_max": 1e-5,
    "step3_weight_cos_sim_min": 0.99995,
    "step3_weight_rel_l2_diff_max": 0.01,
}

# Production BF16 Triton + F.grouped_mm suite: verifies production H100 kernels stay tightly
# aligned across odd microbatch and odd grad_accum (compared against the ga=2 pow2 control).
BF16_TRITON_THRESHOLDS: dict[str, float] = {
    "loss_abs_diff_max": 2e-3,
    "grad_cos_sim_min": 0.999,
    "grad_rel_l2_diff_max": 0.05,
    "adamh_update_cos_sim_min": 0.995,
    "adamh_update_rel_l2_diff_max": 0.08,
    "muonh_update_cos_sim_min": 0.995,
    "muonh_update_rel_l2_diff_max": 0.08,
    "qb_bias_max_abs_diff_max": 5e-3,
    "step3_weight_cos_sim_min": 0.9999,
    "step3_weight_rel_l2_diff_max": 0.01,
}


def build_parity_model_spec() -> BiMamba2MoeSpec:
    """Build a production-topology E=256 k=4 32-aligned Bi-Mamba-2 MoE spec for EP=8 parity."""
    return BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=512,
        num_hidden_layers=4,
        num_heads=16,
        head_dim=64,
        expand=2,
        d_state=128,
        ngroups=1,
        d_conv=4,
        chunk_size=128,
        num_experts=256,
        num_experts_per_token=4,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=512,
        initializer_range=3.2170 * (0.5 / math.sqrt(512)),
        conv_initializer_range=0.02,
    )


def build_parity_optimizer_config() -> HyperballOptimizerConfig:
    """Build canonical MuonH + AdamH optimizer config for parity testing."""
    return HyperballOptimizerConfig(
        kind=OptimizerKind.MUONH,
        learning_rate=3.0e-3,
        adam_lr=3.74e-3,
        beta1=0.9426,
        beta2=0.98,
        epsilon=1.0e-6,
        momentum=0.8887,
        max_grad_norm=1.0,
    )


def make_deterministic_batch(
    *,
    step: int,
    dp_rank: int,
    local_batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    base_seed: int = PARITY_SEED,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate identical synthetic DNA MLM batch (tokens, 15% masks, 30% lowercase) per rank."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(base_seed * 100_003 + step * 1_009 + dp_rank * 37)
    input_ids = torch.randint(4, vocab_size, (local_batch_size, seq_len), generator=gen)
    mask_draw = torch.rand((local_batch_size, seq_len), generator=gen)
    masked = mask_draw < 0.15
    masked[:, 0] = True
    labels = torch.where(masked, input_ids, torch.full_like(input_ids, -100))
    masked_input = torch.where(masked, torch.full_like(input_ids, 2), input_ids)
    attention_mask = torch.ones((local_batch_size, seq_len), dtype=torch.bool)
    is_lowercase = torch.rand((local_batch_size, seq_len), generator=gen) < 0.30
    return (
        masked_input.to(device=device, dtype=torch.long),
        labels.to(device=device, dtype=torch.long),
        attention_mask.to(device=device, dtype=torch.bool),
        is_lowercase.to(device=device, dtype=torch.bool),
    )


def _local_tensor(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


def _owns_param_shard(name: str, param: torch.Tensor, *, rank: int, ep_size: int) -> bool:
    if isinstance(param, DTensor):
        return True
    if ep_size > 1 and ".moe.experts." in name:
        return True
    return rank == 0


def compare_tensor_maps_distributed(
    ref_map: dict[str, torch.Tensor],
    test_map: dict[str, torch.Tensor],
    *,
    names: list[str],
    device: torch.device,
) -> dict[str, float | int]:
    """Compute exact global cosine similarity, relative L2 diff, max rel diff, and max abs diff."""
    dot = torch.zeros((), dtype=torch.float64, device=device)
    ref_sq = torch.zeros((), dtype=torch.float64, device=device)
    test_sq = torch.zeros((), dtype=torch.float64, device=device)
    diff_sq = torch.zeros((), dtype=torch.float64, device=device)
    numel_t = torch.zeros((), dtype=torch.float64, device=device)
    max_abs = torch.zeros((), dtype=torch.float64, device=device)

    for name in names:
        r = ref_map[name].to(device=device, dtype=torch.float64)
        t = test_map[name].to(device=device, dtype=torch.float64)
        d = t - r
        dot = dot + (r * t).sum()
        ref_sq = ref_sq + r.square().sum()
        test_sq = test_sq + t.square().sum()
        diff_sq = diff_sq + d.square().sum()
        numel_t = numel_t + float(r.numel())
        if d.numel() > 0:
            max_abs = torch.maximum(max_abs, d.abs().max())

    sum_vec = torch.stack([dot, ref_sq, test_sq, diff_sq, numel_t])
    if dist.is_initialized():
        dist.all_reduce(sum_vec, op=dist.ReduceOp.SUM)
        dist.all_reduce(max_abs, op=dist.ReduceOp.MAX)

    g_dot = float(sum_vec[0].item())
    g_ref_sq = float(sum_vec[1].item())
    g_test_sq = float(sum_vec[2].item())
    g_diff_sq = float(sum_vec[3].item())
    g_numel = round(float(sum_vec[4].item()))

    ref_norm = math.sqrt(max(g_ref_sq, 0.0))
    test_norm = math.sqrt(max(g_test_sq, 0.0))
    diff_norm = math.sqrt(max(g_diff_sq, 0.0))
    ref_rms = math.sqrt(max(g_ref_sq / max(g_numel, 1), 0.0))

    rel_floor = max(1e-2 * ref_rms, 1e-12)
    max_rel = torch.zeros((), dtype=torch.float64, device=device)
    for name in names:
        r = ref_map[name].to(device=device, dtype=torch.float64)
        t = test_map[name].to(device=device, dtype=torch.float64)
        sig = r.abs() >= rel_floor
        if bool(sig.any()):
            rel = (t[sig] - r[sig]).abs() / r[sig].abs()
            max_rel = torch.maximum(max_rel, rel.max())
    if dist.is_initialized():
        dist.all_reduce(max_rel, op=dist.ReduceOp.MAX)

    cos_sim = (
        g_dot / max(ref_norm * test_norm, 1e-30) if (ref_norm > 0.0 and test_norm > 0.0) else 1.0
    )
    rel_l2 = diff_norm / max(ref_norm, 1e-30) if ref_norm > 0.0 else diff_norm
    return {
        "numel": g_numel,
        "cos_sim": float(cos_sim),
        "rel_l2_diff": float(rel_l2),
        "max_rel_diff": float(max_rel.item()),
        "max_abs_diff": float(max_abs.item()),
        "ref_norm": float(ref_norm),
        "test_norm": float(test_norm),
    }


def evaluate_parity_thresholds(
    metrics: dict[str, Any],
    *,
    bf16: bool,
) -> tuple[bool, list[str]]:
    """Evaluate strict FP32 exact or BF16 Triton parity pass criteria across parameter groups."""
    th = BF16_TRITON_THRESHOLDS if bf16 else FP32_EXACT_THRESHOLDS
    failures: list[str] = []

    if metrics["step1_loss_abs_diff"] > th["loss_abs_diff_max"]:
        failures.append(
            f"step1_loss_abs_diff={metrics['step1_loss_abs_diff']:.3e} > {th['loss_abs_diff_max']:.3e}"
        )
    for grp in ("all", "dense", "routed_experts", "muonh", "adamh"):
        gm = metrics["grad_parity"][grp]
        if gm["cos_sim"] < th["grad_cos_sim_min"]:
            failures.append(f"grad[{grp}].cos_sim={gm['cos_sim']:.8f} < {th['grad_cos_sim_min']}")
        if gm["rel_l2_diff"] > th["grad_rel_l2_diff_max"]:
            failures.append(
                f"grad[{grp}].rel_l2_diff={gm['rel_l2_diff']:.3e} > {th['grad_rel_l2_diff_max']:.3e}"
            )
        if not bf16 and gm["max_rel_diff"] > th["grad_max_rel_diff_max"]:
            failures.append(
                f"grad[{grp}].max_rel_diff={gm['max_rel_diff']:.3e} > {th['grad_max_rel_diff_max']:.3e}"
            )
        um = metrics["update_parity"][grp]
        cos_key = "adamh_update_cos_sim_min" if grp == "adamh" else "muonh_update_cos_sim_min"
        l2_key = (
            "adamh_update_rel_l2_diff_max" if grp == "adamh" else "muonh_update_rel_l2_diff_max"
        )
        if um["cos_sim"] < th[cos_key]:
            failures.append(f"update[{grp}].cos_sim={um['cos_sim']:.8f} < {th[cos_key]}")
        if um["rel_l2_diff"] > th[l2_key]:
            failures.append(f"update[{grp}].rel_l2_diff={um['rel_l2_diff']:.3e} > {th[l2_key]:.3e}")
    if metrics["step1_qb_bias_max_abs_diff"] > th["qb_bias_max_abs_diff_max"]:
        failures.append(
            f"step1_qb_bias_max_abs_diff={metrics['step1_qb_bias_max_abs_diff']:.3e} > "
            f"{th['qb_bias_max_abs_diff_max']:.3e}"
        )
    w3 = metrics["step3_weight_parity"]
    if w3["cos_sim"] < th["step3_weight_cos_sim_min"]:
        failures.append(
            f"step3_weight.cos_sim={w3['cos_sim']:.8f} < {th['step3_weight_cos_sim_min']}"
        )
    if w3["rel_l2_diff"] > th["step3_weight_rel_l2_diff_max"]:
        failures.append(
            f"step3_weight.rel_l2_diff={w3['rel_l2_diff']:.3e} > {th['step3_weight_rel_l2_diff_max']:.3e}"
        )
    return len(failures) == 0, failures


def _run_trajectory(
    *,
    model_spec: BiMamba2MoeSpec,
    opt_cfg: HyperballOptimizerConfig,
    parallel_mesh: ParallelMesh,
    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    grad_accum_steps: int,
    bf16: bool,
    use_triton_kernels: bool,
    device: torch.device,
) -> dict[str, Any]:
    """Run PARITY_NUM_STEPS with exact trainer.py grad_accum, MuonH+AdamH, and QB bias sync."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    ep_size = parallel_mesh.config.ep

    torch.manual_seed(PARITY_SEED)
    hf_cfg = BiMamba2MoeConfig.from_spec(model_spec)
    model = BiMamba2MoeForMaskedLM(hf_cfg).to(device=device, dtype=torch.float32)
    expected_total_params = sum(int(p.numel()) for p in model.parameters())

    param_dtype = torch.bfloat16 if bf16 else torch.float32
    apply_fsdp2(
        model,
        parallel_mesh,
        param_dtype=param_dtype,
        reduce_dtype=torch.float32,
        activation_checkpointing=False,
    )
    block_ops: BlockOps
    if use_triton_kernels:
        block_ops = TritonGroupedBlockOps(
            BackendConfig(
                ssd=SsdBackendKind.TRITON,
                moe=MoeBackendKind.GROUPED_MM,
                conv=ConvBackendKind.TRITON,
                activation_checkpointing=False,
            )
        )
    else:
        block_ops = ReferenceBlockOps()

    runtime = BiMamba2MoeRuntime(
        model,
        block_ops=block_ops,
        parallel_mesh=parallel_mesh,
        activation_checkpointing=False,
    )
    optimizer = MarinHyperballOptimizer(
        model.named_parameters(),
        opt_cfg,
        cp_size=parallel_mesh.config.cp,
        ep_size=ep_size,
    )

    owned_names: list[str] = []
    param_roles: dict[str, str] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _owns_param_shard(name, p, rank=rank, ep_size=ep_size):
            owned_names.append(name)
            param_roles[name] = classify_parameter_role(name, p, opt_cfg.kind)

    step_losses: list[float] = []
    step1_grads: dict[str, torch.Tensor] = {}
    step1_updates: dict[str, torch.Tensor] = {}
    step1_grad_norm = 0.0
    step1_qb_biases: list[torch.Tensor] = []

    for step_idx, (input_ids, labels, _attention_mask, is_lowercase) in enumerate(batches):
        local_bs = int(input_ids.shape[0])
        mb_size = local_bs // grad_accum_steps
        optimizer.zero_grad(set_to_none=True)

        w_before: dict[str, torch.Tensor] = {}
        if step_idx == 0:
            for name, p in model.named_parameters():
                if name in param_roles:
                    w_before[name] = _local_tensor(p).detach().float().cpu().clone()

        local_masked_mask = labels != -100
        local_masked_total = local_masked_mask.sum(dtype=torch.float32)
        local_tok_weights = torch.where(
            is_lowercase,
            torch.full(
                labels.shape, float(PARITY_REPEAT_WEIGHT), dtype=torch.float32, device=device
            ),
            torch.ones(labels.shape, dtype=torch.float32, device=device),
        ) * local_masked_mask.to(torch.float32)
        local_weight_total = local_tok_weights.sum(dtype=torch.float32)

        denom_pair = torch.stack([local_weight_total, local_masked_total])
        dist.all_reduce(denom_pair, op=dist.ReduceOp.SUM, group=parallel_mesh.dp_cp_group)
        global_weight_total = denom_pair[0]
        global_masked = denom_pair[1]

        local_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        micro_moe_stats: list[tuple[MoeLayerStats, ...]] = []

        for mb_idx in range(grad_accum_steps):
            is_last_mb = mb_idx == grad_accum_steps - 1
            if grad_accum_steps > 1 and hasattr(model, "set_requires_gradient_sync"):
                model.set_requires_gradient_sync(is_last_mb)
            s0 = mb_idx * mb_size
            s1 = s0 + mb_size
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
                out = runtime(
                    input_ids[s0:s1],
                    attention_mask=None,
                    labels=labels[s0:s1],
                    is_lowercase=is_lowercase[s0:s1],
                    repeat_weight=PARITY_REPEAT_WEIGHT,
                    global_masked_override=global_masked,
                    global_loss_weight_override=global_weight_total,
                )
            assert out.loss is not None and out.moe_stats is not None
            assert runtime.last_local_loss_sum is not None
            with torch.no_grad():
                local_loss_sum = local_loss_sum + runtime.last_local_loss_sum
            micro_moe_stats.append(out.moe_stats)
            out.loss.backward()
            del out

        if grad_accum_steps > 1 and hasattr(model, "set_requires_gradient_sync"):
            model.set_requires_gradient_sync(True)

        sync_ep_cp_expert_grads(model, parallel_mesh)

        if step_idx == 0:
            for name, p in model.named_parameters():
                if name in param_roles:
                    assert p.grad is not None, f"Missing gradient on {name}"
                    step1_grads[name] = _local_tensor(p.grad).detach().float().cpu().clone()

        grad_stats = clip_grad_norm_with_stats_distributed(
            model.named_parameters(),
            opt_cfg.max_grad_norm,
            cp_size=parallel_mesh.config.cp,
            ep_size=ep_size,
        )
        if step_idx == 0:
            step1_grad_norm = float(grad_stats.total)

        optimizer.step()
        step_moe_stats = _merge_microbatch_moe_stats(micro_moe_stats)
        sync_qb_biases(model, step_moe_stats, parallel_mesh)

        loss_vec = local_loss_sum.clone()
        dist.all_reduce(loss_vec, op=dist.ReduceOp.SUM, group=parallel_mesh.dp_cp_group)
        step_losses.append(float((loss_vec / global_weight_total.clamp(min=1e-9)).item()))

        if step_idx == 0:
            for name, p in model.named_parameters():
                if name in param_roles:
                    w_after = _local_tensor(p).detach().float().cpu()
                    step1_updates[name] = w_after - w_before[name]
            step1_qb_biases = [
                _unwrap_block(lm).moe.router_bias.detach().float().cpu().clone()
                for lm in model.model.layers
            ]

    final_weights: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if name in param_roles:
            final_weights[name] = _local_tensor(p).detach().float().cpu().clone()
    final_qb_biases = [
        _unwrap_block(lm).moe.router_bias.detach().float().cpu().clone()
        for lm in model.model.layers
    ]

    del optimizer, runtime, model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "expected_total_params": expected_total_params,
        "owned_names": owned_names,
        "param_roles": param_roles,
        "step_losses": step_losses,
        "step1_grad_norm": step1_grad_norm,
        "step1_grads": step1_grads,
        "step1_updates": step1_updates,
        "step1_qb_biases": step1_qb_biases,
        "final_weights": final_weights,
        "final_qb_biases": final_qb_biases,
    }


def run_parity_suite(*, bus_root: str, ep: int = 8) -> int:
    """Run exact FP32 reference and production BF16 Triton parity checks under EP=8 + MuonH/AdamH."""
    ensure_python_include_path()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    created_pg = False
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        created_pg = True

    rank = dist.get_rank()
    completed_cleanly = False
    all_passed = True
    try:
        parallel_cfg = ParallelConfig(dp=world_size, cp=1, ep=ep)
        parallel_mesh = build_parallel_mesh(parallel_cfg, device_type="cuda")
        model_spec = build_parity_model_spec()
        opt_cfg = build_parity_optimizer_config()
        git_sha = os.environ.get("MARIN_GIT_SHA", "unknown")
        gpu_type = torch.cuda.get_device_name(0)

        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []

        suites = (
            ("fp32_exact", False, False, False),
            ("bf16_triton", True, True, True),
        )
        for suite_name, bf16, use_triton, allow_tf32 in suites:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            torch.backends.cudnn.allow_tf32 = allow_tf32
            ref_cache: dict[int, tuple[list[Any], dict[str, Any]]] = {}

            for case in PARITY_CASES:
                if case.local_batch_size not in ref_cache:
                    batches = [
                        make_deterministic_batch(
                            step=s,
                            dp_rank=parallel_mesh.dp_rank,
                            local_batch_size=case.local_batch_size,
                            seq_len=PARITY_SEQ_LEN,
                            vocab_size=model_spec.vocab_size,
                            device=device,
                        )
                        for s in range(PARITY_NUM_STEPS)
                    ]
                    ref_out = _run_trajectory(
                        model_spec=model_spec,
                        opt_cfg=opt_cfg,
                        parallel_mesh=parallel_mesh,
                        batches=batches,
                        grad_accum_steps=case.ref_ga,
                        bf16=bf16,
                        use_triton_kernels=use_triton,
                        device=device,
                    )
                    ref_cache[case.local_batch_size] = (batches, ref_out)
                else:
                    batches, ref_out = ref_cache[case.local_batch_size]

                test_out = _run_trajectory(
                    model_spec=model_spec,
                    opt_cfg=opt_cfg,
                    parallel_mesh=parallel_mesh,
                    batches=batches,
                    grad_accum_steps=case.test_ga,
                    bf16=bf16,
                    use_triton_kernels=use_triton,
                    device=device,
                )

                owned_names: list[str] = ref_out["owned_names"]
                param_roles: dict[str, str] = ref_out["param_roles"]
                groups: dict[str, list[str]] = {
                    "all": owned_names,
                    "dense": [n for n in owned_names if ".moe.experts." not in n],
                    "routed_experts": [n for n in owned_names if ".moe.experts." in n],
                    "muonh": [n for n in owned_names if param_roles[n] == "muonh"],
                    "adamh": [n for n in owned_names if param_roles[n] != "muonh"],
                }

                grad_parity = {
                    g: compare_tensor_maps_distributed(
                        ref_out["step1_grads"],
                        test_out["step1_grads"],
                        names=gnames,
                        device=device,
                    )
                    for g, gnames in groups.items()
                }
                update_parity = {
                    g: compare_tensor_maps_distributed(
                        ref_out["step1_updates"],
                        test_out["step1_updates"],
                        names=gnames,
                        device=device,
                    )
                    for g, gnames in groups.items()
                }
                step3_weight_parity = compare_tensor_maps_distributed(
                    ref_out["final_weights"],
                    test_out["final_weights"],
                    names=owned_names,
                    device=device,
                )

                if grad_parity["all"]["numel"] != ref_out["expected_total_params"]:
                    raise RuntimeError(
                        f"Parameter shard accounting mismatch: checked "
                        f"{grad_parity['all']['numel']} != expected {ref_out['expected_total_params']}"
                    )

                s1_qb_diff = max(
                    float((a - b).abs().max().item())
                    for a, b in zip(
                        ref_out["step1_qb_biases"], test_out["step1_qb_biases"], strict=True
                    )
                )
                s3_qb_diff = max(
                    float((a - b).abs().max().item())
                    for a, b in zip(
                        ref_out["final_qb_biases"], test_out["final_qb_biases"], strict=True
                    )
                )

                s1_loss_ref = ref_out["step_losses"][0]
                s1_loss_test = test_out["step_losses"][0]
                s3_loss_ref = ref_out["step_losses"][-1]
                s3_loss_test = test_out["step_losses"][-1]
                gn_ref = ref_out["step1_grad_norm"]
                gn_test = test_out["step1_grad_norm"]

                entry: dict[str, Any] = {
                    "precision": suite_name,
                    "diagnostic_only": not bf16,
                    "bf16": bf16,
                    "use_triton_kernels": use_triton,
                    "allow_tf32": allow_tf32,
                    "case": asdict(case),
                    "global_batch_size": case.local_batch_size * world_size,
                    "expected_total_params": ref_out["expected_total_params"],
                    "step1_loss_ref": s1_loss_ref,
                    "step1_loss_test": s1_loss_test,
                    "step1_loss_abs_diff": abs(s1_loss_test - s1_loss_ref),
                    "step1_grad_norm_ref": gn_ref,
                    "step1_grad_norm_test": gn_test,
                    "step1_grad_norm_rel_diff": abs(gn_test - gn_ref) / max(abs(gn_ref), 1e-12),
                    "grad_parity": grad_parity,
                    "update_parity": update_parity,
                    "step1_qb_bias_max_abs_diff": s1_qb_diff,
                    "step3_loss_ref": s3_loss_ref,
                    "step3_loss_test": s3_loss_test,
                    "step3_loss_abs_diff": abs(s3_loss_test - s3_loss_ref),
                    "step3_weight_parity": step3_weight_parity,
                    "step3_qb_bias_max_abs_diff": s3_qb_diff,
                }
                passed, failures = evaluate_parity_thresholds(entry, bf16=bf16)
                entry["passed"] = passed
                entry["failures"] = failures
                results.append(entry)

                if rank == 0:
                    ga_all = grad_parity["all"]
                    ga_exp = grad_parity["routed_experts"]
                    up_all = update_parity["all"]
                    up_ad = update_parity["adamh"]
                    print(
                        f"[parity] {suite_name:11s} {case.case_id:20s} (GBS={entry['global_batch_size']:3d}): "
                        f"passed={passed} loss_diff={entry['step1_loss_abs_diff']:.2e} "
                        f"grad_cos(all/exp)={ga_all['cos_sim']:.7f}/{ga_exp['cos_sim']:.7f} "
                        f"grad_rel_l2={ga_all['rel_l2_diff']:.2e} "
                        f"upd_cos(all/adamh)={up_all['cos_sim']:.7f}/{up_ad['cos_sim']:.7f} "
                        f"qb_diff={s1_qb_diff:.2e}",
                        flush=True,
                    )

            ref_cache.clear()
            gc.collect()
            torch.cuda.empty_cache()

        bf16_entries = [r for r in results if r.get("precision") == "bf16_triton"]
        fp32_entries = [r for r in results if r.get("precision") == "fp32_exact"]
        bf16_all_passed = bool(bf16_entries) and all(bool(r.get("passed")) for r in bf16_entries)
        fp32_min_cos = min(
            (float(r["grad_parity"]["all"]["cos_sim"]) for r in fp32_entries),
            default=None,
        )
        fp32_cos_ok = (
            bool(fp32_entries)
            and fp32_min_cos is not None
            and fp32_min_cos >= FP32_DIAGNOSTIC_MIN_GRAD_COS
        )
        all_passed = bf16_all_passed and fp32_cos_ok

        wall_seconds = time.perf_counter() - t0
        if rank == 0:
            bus = BusClient(bus_root)
            receipt = {
                "status": "passed" if all_passed else "failed",
                "all_passed": all_passed,
                "git_sha": git_sha,
                "gpu_type": gpu_type,
                "hostname": socket.gethostname(),
                "world_size": world_size,
                "dp": world_size,
                "cp": 1,
                "ep": ep,
                "dp_outer": world_size // ep,
                "seq_len": PARITY_SEQ_LEN,
                "num_steps": PARITY_NUM_STEPS,
                "repeat_weight": PARITY_REPEAT_WEIGHT,
                "wall_seconds": wall_seconds,
                "bf16_triton_all_passed": bf16_all_passed,
                "fp32_diagnostic_min_grad_cos": fp32_min_cos,
                "fp32_diagnostic_cos_ok": fp32_cos_ok,
                "thresholds": {
                    "fp32_exact": FP32_EXACT_THRESHOLDS,
                    "fp32_diagnostic_min_grad_cos": FP32_DIAGNOSTIC_MIN_GRAD_COS,
                    "bf16_triton": BF16_TRITON_THRESHOLDS,
                },
                "results": results,
            }
            bus.write_json("results/parity_ep8.json", receipt)
            print(
                f"[parity] DONE all_passed={all_passed} checks={len(results)} wall={wall_seconds:.1f}s",
                flush=True,
            )
        completed_cleanly = True
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        if completed_cleanly and created_pg and dist.is_initialized():
            faulthandler.dump_traceback_later(60.0, exit=True)
            torch.cuda.synchronize()
            dist.destroy_process_group()
            faulthandler.cancel_dump_traceback_later()

    return 0 if all_passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Issue #657 EP=8 odd grad_accum parity suite")
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--ep", type=int, default=8)
    args = parser.parse_args(argv)
    return run_parity_suite(bus_root=args.bus_root, ep=args.ep)


if __name__ == "__main__":
    raise SystemExit(main())
