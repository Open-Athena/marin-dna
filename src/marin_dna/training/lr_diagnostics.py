"""Passive in-memory excessive-LR diagnostics on uniform trailing-window averages."""

import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor, Shard

from marin_dna.backends.distributed import ParallelMesh
from marin_dna.backends.engine import BiMamba2MoeRuntime
from marin_dna.training.merging import (
    reshard_fsdp2_modules,
    temporary_model_weights,
)
from marin_dna.training.optimizers import is_hyperball_constrained
from marin_dna.training.validation import (
    DecontamValidationDataset,
    evaluate_decontaminated_mlm,
)
from marin_dna.training.validation_config import DEFAULT_SOFTMASK_REPEAT_WEIGHT

METRIC_REPROJ_LOSS_PENALTY = "optim/reproj_loss_penalty"
METRIC_NORM_SHRINKAGE = "optim/norm_shrinkage"

_REPROJ_NORM_FLOOR = 1e-10
_SHRINK_NORM_FLOOR = 1e-12


@dataclass(frozen=True)
class PassiveLrDiagnosticResult:
    """Scalar results from one passive excessive-LR diagnostic evaluation."""

    step: int
    window_name: str
    reproj_loss_penalty: float
    norm_shrinkage: float
    loss_noreproj: float
    loss_reproj: float
    num_probe_windows: int

    def to_metrics(self) -> dict[str, float]:
        """Return the two canonical scalar telemetry keys."""
        return {
            METRIC_REPROJ_LOSS_PENALTY: float(self.reproj_loss_penalty),
            METRIC_NORM_SHRINKAGE: float(self.norm_shrinkage),
        }


def _canonical_param_map(model: nn.Module) -> dict[str, nn.Parameter]:
    return {
        name.replace("._checkpoint_wrapped_module.", "."): param
        for name, param in model.named_parameters()
    }


def _shard_groups_for_param(param: torch.Tensor) -> tuple[dist.ProcessGroup, ...]:
    if isinstance(param, DTensor) and dist.is_initialized():
        return tuple(
            param.device_mesh.get_group(dim_idx)
            for dim_idx, placement in enumerate(param.placements)
            if isinstance(placement, Shard)
        )
    return ()


def _split_3d_shard_groups(
    param: torch.Tensor,
) -> tuple[tuple[dist.ProcessGroup, ...], tuple[dist.ProcessGroup, ...]]:
    """Split DTensor Shard groups into dim-0 (expert-axis) and inner-dim groups."""
    if not (isinstance(param, DTensor) and dist.is_initialized()):
        return (), ()
    dim0_groups: list[dist.ProcessGroup] = []
    inner_groups: list[dist.ProcessGroup] = []
    for dim_idx, placement in enumerate(param.placements):
        if isinstance(placement, Shard):
            grp = param.device_mesh.get_group(dim_idx)
            if placement.dim == 0:
                dim0_groups.append(grp)
            else:
                inner_groups.append(grp)
    return tuple(dim0_groups), tuple(inner_groups)


def _gather_3d_expert_table(
    local_table: torch.Tensor,
    *,
    dim0_groups: tuple[dist.ProcessGroup, ...],
    parallel_mesh: ParallelMesh | None,
    reduce_device: torch.device,
) -> torch.Tensor:
    """Gather per-expert [E_local, 2] FP64 (R_e, r_shrink_e) across FSDP2 and EP groups."""
    groups: list[dist.ProcessGroup] = list(dim0_groups)
    if (
        parallel_mesh is not None
        and parallel_mesh.config.ep > 1
        and dist.is_initialized()
    ):
        groups.append(parallel_mesh.ep_group)

    cur = local_table.to(device=reduce_device, dtype=torch.float64).contiguous()
    if not groups:
        return cur.cpu()

    valid = torch.ones((cur.shape[0], 1), dtype=torch.float64, device=reduce_device)
    cur = torch.cat([cur, valid], dim=1)

    for grp in groups:
        world_g = dist.get_world_size(group=grp)
        if world_g <= 1:
            continue
        local_n = torch.tensor([cur.shape[0]], dtype=torch.int64, device=reduce_device)
        dist.all_reduce(local_n, op=dist.ReduceOp.MAX, group=grp)
        max_n = int(local_n.item())
        if max_n == 0:
            continue
        if cur.shape[0] < max_n:
            pad = torch.zeros(
                (max_n - cur.shape[0], 3), dtype=torch.float64, device=reduce_device
            )
            send_buf = torch.cat([cur, pad], dim=0).contiguous()
        else:
            send_buf = cur.contiguous()
        recv_bufs = [torch.empty_like(send_buf) for _ in range(world_g)]
        dist.all_gather(recv_bufs, send_buf, group=grp)
        cat = torch.cat(recv_bufs, dim=0)
        cur = cat[cat[:, 2] > 0.5]

    return cur[:, :2].cpu()


@torch.no_grad()
def reproject_hyperball_buffers_and_shrinkage(
    buffers: dict[str, torch.Tensor],
    model: nn.Module,
    *,
    parallel_mesh: ParallelMesh | None = None,
    global_num_experts: int | None = None,
) -> tuple[dict[str, torch.Tensor], float]:
    """Clone and reproject Hyperball-constrained buffers and compute global RMS-weighted shrinkage.

    Does not mutate ``buffers``. Uses live end-of-window parameter norms on ``model`` as
    the Hyperball sphere radii ``R``, matching the archived PR #645 diagnostic math across
    unsharded, FSDP2, and EP topologies.
    """
    reshard_fsdp2_modules(model)
    param_map = _canonical_param_map(model)

    reproj_buffers: dict[str, torch.Tensor] = dict(buffers)
    grouped_2d: dict[
        tuple[dist.ProcessGroup, ...], list[tuple[str, torch.Tensor, torch.Tensor]]
    ] = defaultdict(list)
    entries_3d: list[tuple[str, nn.Parameter, torch.Tensor, torch.Tensor]] = []

    for key in sorted(param_map.keys()):
        param = param_map[key]
        if not is_hyperball_constrained(key, param):
            continue
        if key not in buffers:
            raise KeyError(f"Hyperball parameter {key!r} missing from merge buffers")
        cloned = buffers[key].clone()
        reproj_buffers[key] = cloned
        live_local = param.to_local() if hasattr(param, "to_local") else param
        if param.ndim == 2:
            grouped_2d[_shard_groups_for_param(param)].append((key, live_local, cloned))
        else:
            entries_3d.append((key, param, live_local, cloned))

    shrinkage_terms: list[tuple[float, float]] = []

    for groups, entries in grouped_2d.items():
        target_sqs = [
            float(live_local.detach().to(dtype=torch.float64).square().sum().item())
            for _k, live_local, _c in entries
        ]
        merged_sqs = [
            float(cloned.to(dtype=torch.float64).square().sum().item())
            for _k, _l, cloned in entries
        ]
        if groups:
            reduce_device = entries[0][1].device
            packed = torch.tensor(
                [target_sqs, merged_sqs],
                dtype=torch.float64,
                device=reduce_device,
            )
            for grp in groups:
                dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=grp)
            packed_cpu = packed.cpu()
            target_sqs = packed_cpu[0].tolist()
            merged_sqs = packed_cpu[1].tolist()

        for (_k, _l, cloned), t_sq, m_sq in zip(
            entries, target_sqs, merged_sqs, strict=True
        ):
            r_live = math.sqrt(max(t_sq, 0.0))
            m_norm = math.sqrt(max(m_sq, 0.0))
            cloned.mul_(r_live / max(m_norm, _REPROJ_NORM_FLOOR))
            r_shrink = 1.0 - m_norm / max(r_live, _SHRINK_NORM_FLOOR)
            shrinkage_terms.append((r_shrink, r_live * r_live))

    for key, param, live_local, cloned in entries_3d:
        dim0_groups, inner_groups = _split_3d_shard_groups(param)
        reduce_dims = tuple(range(1, cloned.ndim))
        live_cpu_fp64 = live_local.detach().to(device="cpu", dtype=torch.float64)
        live_sq = live_cpu_fp64.square().sum(dim=reduce_dims)
        merged_sq = cloned.to(dtype=torch.float64).square().sum(dim=reduce_dims)

        if inner_groups:
            packed_inner = torch.stack([live_sq, merged_sq], dim=0).to(
                device=live_local.device
            )
            for grp in inner_groups:
                dist.all_reduce(packed_inner, op=dist.ReduceOp.SUM, group=grp)
            packed_inner_cpu = packed_inner.cpu()
            live_sq = packed_inner_cpu[0]
            merged_sq = packed_inner_cpu[1]

        live_r = live_sq.clamp(min=0.0).sqrt()
        merged_norm = merged_sq.clamp(min=0.0).sqrt()

        scale = (live_r / merged_norm.clamp(min=_REPROJ_NORM_FLOOR)).to(
            dtype=cloned.dtype
        )
        cloned.mul_(scale.view((-1,) + (1,) * (cloned.ndim - 1)))

        r_shrink_e = 1.0 - merged_norm / live_r.clamp(min=_SHRINK_NORM_FLOOR)
        local_table = torch.stack([live_r, r_shrink_e], dim=1)
        gathered = _gather_3d_expert_table(
            local_table,
            dim0_groups=dim0_groups,
            parallel_mesh=parallel_mesh,
            reduce_device=live_local.device,
        )
        if global_num_experts is not None and int(gathered.shape[0]) != int(
            global_num_experts
        ):
            raise RuntimeError(
                f"Expert slice gather mismatch for {key}: "
                f"got {gathered.shape[0]}, expected {global_num_experts}"
            )
        if gathered.shape[0] > 0:
            g_r = gathered[:, 0]
            g_rs = gathered[:, 1]
            tensor_shrinkage = float(g_rs.mean().item())
            # Single-expert RMS-equivalent norm squared: (1 / E) * sum_e R_{l,e}^2.
            tensor_weight = float(g_r.square().mean().item())
            shrinkage_terms.append((tensor_shrinkage, tensor_weight))

    valid_pairs = [
        (val, weight)
        for val, weight in shrinkage_terms
        if math.isfinite(val) and math.isfinite(weight) and weight > 0.0
    ]
    if not valid_pairs:
        norm_shrinkage = 0.0
    else:
        total_weight = sum(weight for _val, weight in valid_pairs)
        norm_shrinkage = float(
            sum(val * weight for val, weight in valid_pairs) / total_weight
        )

    return reproj_buffers, norm_shrinkage


@torch.no_grad()
def evaluate_passive_lr_diagnostic(
    runtime: BiMamba2MoeRuntime,
    buffers: dict[str, torch.Tensor],
    probe_dataset: DecontamValidationDataset,
    *,
    window_name: str,
    step: int,
    repeat_weight: float = DEFAULT_SOFTMASK_REPEAT_WEIGHT,
    batch_size: int = 8,
    bf16: bool = True,
    parallel_mesh: ParallelMesh | None = None,
    global_num_experts: int | None = None,
    device: torch.device | None = None,
    on_progress: Callable[[], None] | None = None,
) -> PassiveLrDiagnosticResult:
    """Evaluate passive excessive-LR diagnostics without mutating live weights or ``buffers``."""
    model = runtime.model

    with temporary_model_weights(model, buffers):
        report_noreproj = evaluate_decontaminated_mlm(
            runtime,
            probe_dataset,
            repeat_weight=repeat_weight,
            batch_size=batch_size,
            bf16=bf16,
            parallel_mesh=parallel_mesh,
            device=device,
            on_progress=on_progress,
        )

    reproj_buffers, norm_shrinkage = reproject_hyperball_buffers_and_shrinkage(
        buffers,
        model,
        parallel_mesh=parallel_mesh,
        global_num_experts=global_num_experts,
    )
    try:
        with temporary_model_weights(model, reproj_buffers):
            report_reproj = evaluate_decontaminated_mlm(
                runtime,
                probe_dataset,
                repeat_weight=repeat_weight,
                batch_size=batch_size,
                bf16=bf16,
                parallel_mesh=parallel_mesh,
                device=device,
                on_progress=on_progress,
            )
    finally:
        del reproj_buffers

    loss_noreproj = float(report_noreproj.metrics_10to1.phase1_loss)
    loss_reproj = float(report_reproj.metrics_10to1.phase1_loss)
    return PassiveLrDiagnosticResult(
        step=int(step),
        window_name=window_name,
        reproj_loss_penalty=float(loss_reproj - loss_noreproj),
        norm_shrinkage=float(norm_shrinkage),
        loss_noreproj=loss_noreproj,
        loss_reproj=loss_reproj,
        num_probe_windows=int(report_noreproj.num_windows),
    )
