"""In-flight WSM geometry diagnostics, stratified eval subsets, router churn, and baselines."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from marin_dna.backends.distributed import ParallelMesh
from marin_dna.backends.engine import BiMamba2MoeRuntime, _unwrap_block
from marin_dna.models.bimamba_moe.tokenization import PAD_TOKEN_ID
from marin_dna.training.data import splitmix64
from marin_dna.training.optimizers import is_hyperball_constrained
from marin_dna.training.validation import (
    DecontamValidationDataset,
    MaskedValidationWindow,
    eval_alignment_for_model,
    padded_length_for_window,
)
from marin_dna.training.validation_config import PHASE1_STRATA_TOKEN_SHARES
from torch import nn
from torch.distributed.tensor import DTensor, Shard

_NORM_FLOOR = 1e-12
_SUBSET_SALT = 0x517CC1B727220A95


def reshard_fsdp2_modules(model: nn.Module) -> None:
    """Reshard any FSDP2-wrapped modules so sharded DTensor params are active."""
    for mod in model.modules():
        reshard_fn = getattr(mod, "reshard", None)
        if callable(reshard_fn):
            reshard_fn()


def canonical_param_map(model: nn.Module) -> dict[str, nn.Parameter]:
    """Map canonical parameter names (stripping activation-checkpoint wrapper) to params."""
    return {
        name.replace("._checkpoint_wrapped_module.", "."): param
        for name, param in model.named_parameters()
    }


def classify_diagnostic_parameter(name: str, param: torch.Tensor) -> tuple[str, str, bool] | None:
    """Classify a parameter into (module_group, sub_group, is_hyperball) or None."""
    hyperball = is_hyperball_constrained(name, param)
    if hyperball:
        if "lm_head" in name:
            return ("lm_head", "lm_head", True)
        if ".mamba_fwd." in name or ".mamba_rev." in name:
            return ("mamba_proj", "mamba_proj", True)
        if ".moe.experts." in name:
            return ("moe_experts", "moe_routed_experts", True)
        if ".moe.shared_expert." in name:
            return ("moe_experts", "moe_shared_expert", True)
        return ("other_hyperball", "other_hyperball", True)

    parts = name.split(".")
    if "embed_tokens" in name and param.ndim == 2:
        return ("embed_tokens", "embed_tokens", False)
    if "router" in parts and param.ndim == 2:
        return ("router", "router", False)
    return None


def window_milestone_snapshot_counts(num_snapshots: int) -> dict[str, int]:
    """Map 25%, 50%, 75%, 100% of a K-snapshot WSM window to 1-indexed snapshot counts."""
    if num_snapshots < 1:
        raise ValueError(f"num_snapshots must be >= 1, got {num_snapshots}")
    if num_snapshots <= 3:
        return {
            "25pct": 1,
            "50pct": min(2, num_snapshots),
            "75pct": min(3, num_snapshots),
            "100pct": num_snapshots,
        }
    return {
        "25pct": min(num_snapshots, max(3, round(0.25 * num_snapshots))),
        "50pct": min(num_snapshots, max(3, round(0.50 * num_snapshots))),
        "75pct": min(num_snapshots, max(3, round(0.75 * num_snapshots))),
        "100pct": num_snapshots,
    }


def _shard_groups_for_param(param: torch.Tensor) -> tuple[dist.ProcessGroup, ...]:
    if isinstance(param, DTensor) and dist.is_initialized():
        return tuple(
            param.device_mesh.get_group(dim_idx)
            for dim_idx, placement in enumerate(param.placements)
            if isinstance(placement, Shard)
        )
    return ()


def _param_device(param: torch.Tensor) -> torch.device:
    local = param.to_local() if hasattr(param, "to_local") else param
    return local.device


@torch.no_grad()
def reproject_hyperball_buffers_inplace(
    buffers: dict[str, torch.Tensor],
    model: nn.Module,
) -> None:
    """Re-project Hyperball-constrained matrices in CPU FP32 buffers to live sphere norms."""
    param_map = canonical_param_map(model)
    grouped_2d: dict[
        tuple[dist.ProcessGroup, ...], list[tuple[str, torch.Tensor, torch.Tensor]]
    ] = defaultdict(list)

    for key, param in param_map.items():
        if not is_hyperball_constrained(key, param):
            continue
        if key not in buffers:
            raise KeyError(f"Hyperball parameter {key!r} missing from merge buffers")
        merged_local = buffers[key]
        live_local = param.to_local() if hasattr(param, "to_local") else param
        if param.ndim == 2:
            grouped_2d[_shard_groups_for_param(param)].append((key, live_local, merged_local))
            continue
        reduce_dims = tuple(range(1, merged_local.ndim))
        live_cpu_fp32 = live_local.detach().to(device="cpu", dtype=torch.float32)
        target_norm = live_cpu_fp32.square().sum(dim=reduce_dims, keepdim=True).sqrt()
        merged_norm = (
            merged_local.square().sum(dim=reduce_dims, keepdim=True).sqrt().clamp(min=1e-10)
        )
        merged_local.mul_(target_norm / merged_norm)

    for groups, entries in grouped_2d.items():
        target_sqs = [
            float(live_local.detach().float().square().sum().item())
            for _k, live_local, _m in entries
        ]
        merged_sqs = [float(merged_local.square().sum().item()) for _k, _l, merged_local in entries]
        if groups:
            reduce_device = entries[0][1].device
            packed = torch.tensor(
                [target_sqs, merged_sqs], dtype=torch.float64, device=reduce_device
            )
            for grp in groups:
                dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=grp)
            packed_cpu = packed.cpu()
            target_sqs = packed_cpu[0].tolist()
            merged_sqs = packed_cpu[1].tolist()
        for (_k, _l, merged_local), t_sq, m_sq in zip(entries, target_sqs, merged_sqs, strict=True):
            t_norm_2d = math.sqrt(max(t_sq, 0.0))
            m_norm_2d = max(math.sqrt(max(m_sq, 0.0)), 1e-10)
            merged_local.mul_(t_norm_2d / m_norm_2d)


@dataclass
class _Tracked2DState:
    key: str
    module_group: str
    sub_group: str
    is_hyperball: bool
    shard_groups: tuple[dist.ProcessGroup, ...]
    reduce_device: torch.device
    w_first: torch.Tensor | None = None
    w_prev: torch.Tensor | None = None
    sum_u: torch.Tensor | None = None
    delta_prev: torch.Tensor | None = None
    delta_prev_norm: float = 0.0
    r_ref: float = 0.0
    sum_u_sq: float = 0.0
    sum_step_norm: float = 0.0
    sum_cos: float = 0.0
    cos_count: int = 0


@dataclass
class _Tracked3DState:
    key: str
    module_group: str
    sub_group: str
    is_hyperball: bool
    shard_groups: tuple[dist.ProcessGroup, ...]
    reduce_device: torch.device
    w_first: torch.Tensor | None = None
    w_prev: torch.Tensor | None = None
    sum_u: torch.Tensor | None = None
    delta_prev: torch.Tensor | None = None
    delta_prev_norm: torch.Tensor | None = None
    r_ref: torch.Tensor | None = None
    sum_u_sq: torch.Tensor | None = None
    sum_step_norm: torch.Tensor | None = None
    sum_cos: torch.Tensor | None = None
    cos_count: torch.Tensor | None = None


def _weighted_mean(values: list[float], weights: list[float]) -> float | None:
    pairs = [
        (v, w)
        for v, w in zip(values, weights, strict=True)
        if math.isfinite(v) and math.isfinite(w) and w > 0.0
    ]
    if not pairs:
        return None
    w_sum = sum(w for _v, w in pairs)
    if w_sum <= 0.0:
        return None
    return float(sum(v * w for v, w in pairs) / w_sum)


def _summarize_metric_list(
    values: list[float],
    rms_weights: list[float],
    total_weights: list[float],
) -> dict[str, float | int | None]:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return {
            "rms_weighted_mean": None,
            "total_norm_weighted_mean": None,
            "unweighted_mean": None,
            "p05": None,
            "median": None,
            "p95": None,
            "min": None,
            "max": None,
            "num_tensors": 0,
        }
    arr = np.asarray(finite, dtype=np.float64)
    return {
        "rms_weighted_mean": _weighted_mean(values, rms_weights),
        "total_norm_weighted_mean": _weighted_mean(values, total_weights),
        "unweighted_mean": float(arr.mean()),
        "p05": float(np.percentile(arr, 5)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "num_tensors": len(finite),
    }


class WsmGeometryTracker:
    """Streaming exact FSDP2/DTensor tracker for r_shrink, delta_disp, tau, and c_delta."""

    def __init__(
        self,
        *,
        model: nn.Module,
        snapshot_steps: tuple[int, ...],
        parallel_mesh: ParallelMesh | None = None,
        global_num_experts: int | None = None,
    ) -> None:
        if not snapshot_steps:
            raise ValueError("snapshot_steps must be non-empty")
        self.snapshot_steps = tuple(int(s) for s in snapshot_steps)
        self._step_to_index = {s: idx for idx, s in enumerate(self.snapshot_steps)}
        self.milestones = window_milestone_snapshot_counts(len(self.snapshot_steps))
        self.parallel_mesh = parallel_mesh
        self.global_num_experts = global_num_experts
        self._snapshots_seen = 0
        self._last_step = 0

        self._states_2d: list[_Tracked2DState] = []
        self._states_3d: list[_Tracked3DState] = []
        self._all_sum_buffers: dict[str, torch.Tensor] = {}
        self._all_last_nonfloat: dict[str, torch.Tensor] = {}

        for key, param in canonical_param_map(model).items():
            cls_info = classify_diagnostic_parameter(key, param)
            if cls_info is None:
                continue
            mod_group, sub_group, is_hb = cls_info
            groups = _shard_groups_for_param(param)
            dev = _param_device(param)
            if param.ndim == 2:
                self._states_2d.append(
                    _Tracked2DState(
                        key=key,
                        module_group=mod_group,
                        sub_group=sub_group,
                        is_hyperball=is_hb,
                        shard_groups=groups,
                        reduce_device=dev,
                    )
                )
            elif param.ndim == 3:
                self._states_3d.append(
                    _Tracked3DState(
                        key=key,
                        module_group=mod_group,
                        sub_group=sub_group,
                        is_hyperball=is_hb,
                        shard_groups=groups,
                        reduce_device=dev,
                    )
                )

    @property
    def snapshots_seen(self) -> int:
        return self._snapshots_seen

    def wants_snapshot(self, completed_step: int) -> bool:
        return completed_step in self._step_to_index

    def due_milestones(self) -> list[str]:
        """Return milestone names whose target snapshot count equals ``snapshots_seen``."""
        return [
            label for label, target_k in self.milestones.items() if target_k == self._snapshots_seen
        ]

    @torch.no_grad()
    def observe_snapshot(
        self,
        completed_step: int,
        snapshot_local_cpu: dict[str, torch.Tensor],
    ) -> list[str]:
        """Ingest one chronological rank-local CPU FP32 snapshot; return reached milestones."""
        if completed_step not in self._step_to_index:
            raise ValueError(f"Step {completed_step} is not in snapshot_steps")
        idx = self._step_to_index[completed_step]
        if idx != self._snapshots_seen:
            raise RuntimeError(
                f"Out-of-order snapshot at step {completed_step}: "
                f"expected index {self._snapshots_seen}, got {idx}"
            )
        k = self._snapshots_seen + 1

        # Maintain exact running sum of all model state keys for partial-window evals.
        for key, tensor in snapshot_local_cpu.items():
            if tensor.is_floating_point():
                t_fp32 = tensor.detach().to(device="cpu", dtype=torch.float32, copy=False)
                if key not in self._all_sum_buffers:
                    self._all_sum_buffers[key] = t_fp32.clone()
                else:
                    self._all_sum_buffers[key].add_(t_fp32)
            else:
                self._all_last_nonfloat[key] = tensor.detach().to(device="cpu", copy=True)

        # 1. Batched 2D updates grouped by DTensor shard process groups.
        by_group_2d: dict[
            tuple[dist.ProcessGroup, ...],
            list[tuple[_Tracked2DState, torch.Tensor, torch.Tensor | None, torch.Tensor | None]],
        ] = defaultdict(list)
        for st in self._states_2d:
            w_k = snapshot_local_cpu[st.key].detach().to(device="cpu", dtype=torch.float32)
            if k == 1:
                by_group_2d[st.shard_groups].append((st, w_k, None, None))
            else:
                assert st.w_first is not None and st.w_prev is not None
                u = w_k - st.w_first
                delta = w_k - st.w_prev
                by_group_2d[st.shard_groups].append((st, w_k, u, delta))

        for groups, items in by_group_2d.items():
            if k == 1:
                sqs = [float(w_k.double().square().sum().item()) for _st, w_k, _u, _d in items]
                if groups:
                    packed = torch.tensor(
                        sqs, dtype=torch.float64, device=items[0][0].reduce_device
                    )
                    for grp in groups:
                        dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=grp)
                    sqs = packed.cpu().tolist()
                for (st, w_k, _u, _d), w1_sq in zip(items, sqs, strict=True):
                    st.w_first = w_k.clone()
                    st.w_prev = w_k.clone()
                    st.sum_u = torch.zeros_like(w_k)
                    st.r_ref = math.sqrt(max(w1_sq, 0.0))
            else:
                u_sqs: list[float] = []
                d_sqs: list[float] = []
                dots: list[float] = []
                for st, _w_k, u_opt, delta_opt in items:
                    assert u_opt is not None and delta_opt is not None
                    u_sqs.append(float(u_opt.double().square().sum().item()))
                    d_sqs.append(float(delta_opt.double().square().sum().item()))
                    if k >= 3 and st.delta_prev is not None:
                        dots.append(
                            float((delta_opt.double() * st.delta_prev.double()).sum().item())
                        )
                    else:
                        dots.append(0.0)
                if groups:
                    packed = torch.tensor(
                        [u_sqs, d_sqs, dots],
                        dtype=torch.float64,
                        device=items[0][0].reduce_device,
                    )
                    for grp in groups:
                        dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=grp)
                    packed_cpu = packed.cpu()
                    u_sqs = packed_cpu[0].tolist()
                    d_sqs = packed_cpu[1].tolist()
                    dots = packed_cpu[2].tolist()
                for (st, w_k2, u2, delta2), u_sq, d_sq, dot_val in zip(
                    items, u_sqs, d_sqs, dots, strict=True
                ):
                    assert st.sum_u is not None and u2 is not None and delta2 is not None
                    st.sum_u.add_(u2)
                    st.sum_u_sq += u_sq
                    d_norm = math.sqrt(max(d_sq, 0.0))
                    st.sum_step_norm += d_norm
                    if k >= 3 and d_norm > _NORM_FLOOR and st.delta_prev_norm > _NORM_FLOOR:
                        cos_v = max(-1.0, min(1.0, dot_val / (d_norm * st.delta_prev_norm)))
                        st.sum_cos += cos_v
                        st.cos_count += 1
                    st.delta_prev = delta2
                    st.delta_prev_norm = d_norm
                    st.w_prev = w_k2.clone()

        # 2. Rank-3 routed expert updates (exact per-expert slice norms, local on dim 0).
        for st3 in self._states_3d:
            w_k3 = snapshot_local_cpu[st3.key].detach().to(device="cpu", dtype=torch.float32)
            reduce_dims = tuple(range(1, w_k3.ndim))
            if k == 1:
                st3.w_first = w_k3.clone()
                st3.w_prev = w_k3.clone()
                st3.sum_u = torch.zeros_like(w_k3)
                st3.r_ref = w_k3.double().square().sum(dim=reduce_dims).sqrt()
                e_local = int(w_k3.shape[0])
                st3.sum_u_sq = torch.zeros(e_local, dtype=torch.float64)
                st3.sum_step_norm = torch.zeros(e_local, dtype=torch.float64)
                st3.sum_cos = torch.zeros(e_local, dtype=torch.float64)
                st3.cos_count = torch.zeros(e_local, dtype=torch.float64)
            else:
                assert (
                    st3.w_first is not None
                    and st3.w_prev is not None
                    and st3.sum_u is not None
                    and st3.sum_u_sq is not None
                    and st3.sum_step_norm is not None
                    and st3.sum_cos is not None
                    and st3.cos_count is not None
                )
                u3 = w_k3 - st3.w_first
                delta3 = w_k3 - st3.w_prev
                st3.sum_u.add_(u3)
                st3.sum_u_sq.add_(u3.double().square().sum(dim=reduce_dims))
                d_norm3 = delta3.double().square().sum(dim=reduce_dims).sqrt()
                st3.sum_step_norm.add_(d_norm3)
                if k >= 3 and st3.delta_prev is not None and st3.delta_prev_norm is not None:
                    dot3 = (delta3.double() * st3.delta_prev.double()).sum(dim=reduce_dims)
                    valid3 = (d_norm3 > _NORM_FLOOR) & (st3.delta_prev_norm > _NORM_FLOOR)
                    denom3 = (d_norm3 * st3.delta_prev_norm).clamp(min=1e-30)
                    cos_vec = torch.where(
                        valid3,
                        (dot3 / denom3).clamp(-1.0, 1.0),
                        torch.zeros_like(dot3),
                    )
                    st3.sum_cos.add_(cos_vec)
                    st3.cos_count.add_(valid3.to(torch.float64))
                st3.delta_prev = delta3
                st3.delta_prev_norm = d_norm3
                st3.w_prev = w_k3.clone()

        self._snapshots_seen = k
        self._last_step = completed_step
        return self.due_milestones()

    @torch.no_grad()
    def build_partial_merged_buffers(
        self,
        *,
        model: nn.Module,
        reproject_hyperball: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Build the current uniform-mean CPU FP32 merged buffers across observed snapshots."""
        if self._snapshots_seen < 1:
            raise RuntimeError("No snapshots observed yet")
        inv_k = 1.0 / float(self._snapshots_seen)
        buffers: dict[str, torch.Tensor] = {}
        for key, sum_buf in self._all_sum_buffers.items():
            buffers[key] = sum_buf.mul(inv_k)
        for key, nonfloat in self._all_last_nonfloat.items():
            buffers[key] = nonfloat.clone()
        if reproject_hyperball:
            reproject_hyperball_buffers_inplace(buffers, model)
        return buffers

    @torch.no_grad()
    def _gather_3d_slices(
        self,
        local_table: torch.Tensor,
        *,
        shard_groups: tuple[dist.ProcessGroup, ...],
        reduce_device: torch.device,
    ) -> torch.Tensor:
        """Gather per-expert [E_local, C] FP64 metrics across FSDP2 Shard(0) and EP groups."""
        cur = local_table.to(device=reduce_device, dtype=torch.float64).contiguous()
        for grp in shard_groups:
            world_g = dist.get_world_size(group=grp)
            if world_g <= 1:
                continue
            bufs = [torch.empty_like(cur) for _ in range(world_g)]
            dist.all_gather(bufs, cur, group=grp)
            cur = torch.cat(bufs, dim=0)
        if (
            self.parallel_mesh is not None
            and self.parallel_mesh.config.ep > 1
            and dist.is_initialized()
        ):
            ep_group = self.parallel_mesh.ep_group
            ep_size = dist.get_world_size(group=ep_group)
            if ep_size > 1:
                bufs = [torch.empty_like(cur) for _ in range(ep_size)]
                dist.all_gather(bufs, cur, group=ep_group)
                cur = torch.cat(bufs, dim=0)
        return cur.cpu()

    @torch.no_grad()
    def summarize(self, *, milestone: str | None = None) -> dict[str, Any]:
        """Compute exact global, module-split, and per-tensor geometry diagnostics."""
        k = self._snapshots_seen
        if k < 1:
            raise RuntimeError("Cannot summarize WsmGeometryTracker with zero snapshots")
        inv_k = 1.0 / float(k)

        per_tensor: list[dict[str, Any]] = []

        # 1. Exact 2D readouts via one batched all_reduce per shard group.
        by_group_2d: dict[tuple[dist.ProcessGroup, ...], list[_Tracked2DState]] = defaultdict(list)
        for st in self._states_2d:
            by_group_2d[st.shard_groups].append(st)

        for groups, states in by_group_2d.items():
            w_bar_sqs: list[float] = []
            u_bar_sqs: list[float] = []
            net_sqs: list[float] = []
            for st in states:
                assert st.w_first is not None and st.w_prev is not None and st.sum_u is not None
                u_bar = st.sum_u * inv_k
                w_bar = st.w_first + u_bar
                net = st.w_prev - st.w_first
                w_bar_sqs.append(float(w_bar.double().square().sum().item()))
                u_bar_sqs.append(float(u_bar.double().square().sum().item()))
                net_sqs.append(float(net.double().square().sum().item()))
            if groups:
                packed = torch.tensor(
                    [w_bar_sqs, u_bar_sqs, net_sqs],
                    dtype=torch.float64,
                    device=states[0].reduce_device,
                )
                for grp in groups:
                    dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=grp)
                packed_cpu = packed.cpu()
                w_bar_sqs = packed_cpu[0].tolist()
                u_bar_sqs = packed_cpu[1].tolist()
                net_sqs = packed_cpu[2].tolist()

            for st, wb_sq, ub_sq, net_sq in zip(states, w_bar_sqs, u_bar_sqs, net_sqs, strict=True):
                r_ref = max(st.r_ref, _NORM_FLOOR)
                wb_norm = math.sqrt(max(wb_sq, 0.0))
                r_shrink = (1.0 - wb_norm / r_ref) if st.is_hyperball else None
                var_sq = max(0.0, st.sum_u_sq * inv_k - ub_sq)
                delta_disp = math.sqrt(var_sq) / r_ref
                net_norm = math.sqrt(max(net_sq, 0.0))
                tau = (net_norm / st.sum_step_norm) if st.sum_step_norm > _NORM_FLOOR else 0.0
                c_delta = (st.sum_cos / float(st.cos_count)) if st.cos_count > 0 else float("nan")
                per_tensor.append(
                    {
                        "name": st.key,
                        "module_group": st.module_group,
                        "sub_group": st.sub_group,
                        "ndim": 2,
                        "is_hyperball": st.is_hyperball,
                        "ref_norm_rms_equiv": float(st.r_ref),
                        "ref_norm_total": float(st.r_ref),
                        "r_shrink": r_shrink,
                        "delta_disp": float(delta_disp),
                        "tau": float(tau),
                        "c_delta": float(c_delta) if math.isfinite(c_delta) else None,
                    }
                )

        # 2. Exact 3D expert readouts gathered across all expert slices.
        for st3 in self._states_3d:
            assert (
                st3.w_first is not None
                and st3.w_prev is not None
                and st3.sum_u is not None
                and st3.r_ref is not None
                and st3.sum_u_sq is not None
                and st3.sum_step_norm is not None
                and st3.sum_cos is not None
                and st3.cos_count is not None
            )
            reduce_dims = tuple(range(1, st3.w_first.ndim))
            u_bar = st3.sum_u * inv_k
            w_bar = st3.w_first + u_bar
            net = st3.w_prev - st3.w_first

            wb_norm3 = w_bar.double().square().sum(dim=reduce_dims).sqrt()
            ub_sq3 = u_bar.double().square().sum(dim=reduce_dims)
            net_norm3 = net.double().square().sum(dim=reduce_dims).sqrt()
            r_safe = st3.r_ref.clamp(min=_NORM_FLOOR)

            r_shrink_e = 1.0 - wb_norm3 / r_safe
            var_sq_e = (st3.sum_u_sq * inv_k - ub_sq3).clamp(min=0.0)
            disp_e = var_sq_e.sqrt() / r_safe
            tau_e = torch.where(
                st3.sum_step_norm > _NORM_FLOOR,
                net_norm3 / st3.sum_step_norm.clamp(min=_NORM_FLOOR),
                torch.zeros_like(net_norm3),
            )
            has_cos = st3.cos_count > 0.0
            c_delta_e = torch.where(
                has_cos,
                st3.sum_cos / st3.cos_count.clamp(min=1.0),
                torch.zeros_like(st3.sum_cos),
            )
            local_table = torch.stack(
                [
                    st3.r_ref,
                    r_shrink_e,
                    disp_e,
                    tau_e,
                    c_delta_e,
                    has_cos.to(torch.float64),
                ],
                dim=1,
            )
            gathered = self._gather_3d_slices(
                local_table,
                shard_groups=st3.shard_groups,
                reduce_device=st3.reduce_device,
            )
            if self.global_num_experts is not None and int(gathered.shape[0]) != int(
                self.global_num_experts
            ):
                raise RuntimeError(
                    f"Expert slice gather mismatch for {st3.key}: "
                    f"got {gathered.shape[0]}, expected {self.global_num_experts}"
                )
            g_r = gathered[:, 0].numpy()
            g_rs = gathered[:, 1].numpy()
            g_disp = gathered[:, 2].numpy()
            g_tau = gathered[:, 3].numpy()
            g_cd = gathered[:, 4].numpy()
            g_has_cd = gathered[:, 5].numpy() > 0.5

            cd_valid = g_cd[g_has_cd]
            cd_mean = float(cd_valid.mean()) if cd_valid.size > 0 else None
            per_tensor.append(
                {
                    "name": st3.key,
                    "module_group": st3.module_group,
                    "sub_group": st3.sub_group,
                    "ndim": 3,
                    "num_experts": int(gathered.shape[0]),
                    "is_hyperball": st3.is_hyperball,
                    "ref_norm_rms_equiv": float(np.sqrt(np.mean(g_r**2))),
                    "ref_norm_total": float(np.sqrt(np.sum(g_r**2))),
                    "r_shrink": float(g_rs.mean()) if st3.is_hyperball else None,
                    "r_shrink_slice_p95": float(np.percentile(g_rs, 95))
                    if st3.is_hyperball
                    else None,
                    "r_shrink_slice_max": float(g_rs.max()) if st3.is_hyperball else None,
                    "delta_disp": float(g_disp.mean()),
                    "delta_disp_slice_p95": float(np.percentile(g_disp, 95)),
                    "delta_disp_slice_max": float(g_disp.max()),
                    "tau": float(g_tau.mean()),
                    "tau_slice_p05": float(np.percentile(g_tau, 5)),
                    "tau_slice_min": float(g_tau.min()),
                    "c_delta": cd_mean,
                    "c_delta_slice_p05": (
                        float(np.percentile(cd_valid, 5)) if cd_valid.size > 0 else None
                    ),
                    "c_delta_slice_min": float(cd_valid.min()) if cd_valid.size > 0 else None,
                }
            )

        per_tensor.sort(key=lambda row: str(row["name"]))

        def _agg_subset(rows: list[dict[str, Any]], *, include_r_shrink: bool) -> dict[str, Any]:
            rms_w = [float(r["ref_norm_rms_equiv"]) ** 2 for r in rows]
            tot_w = [float(r["ref_norm_total"]) ** 2 for r in rows]
            out: dict[str, Any] = {}
            if include_r_shrink:
                rs_vals = [
                    float(r["r_shrink"]) if r["r_shrink"] is not None else float("nan")
                    for r in rows
                ]
                out["r_shrink"] = _summarize_metric_list(rs_vals, rms_w, tot_w)
            disp_vals = [float(r["delta_disp"]) for r in rows]
            tau_vals = [float(r["tau"]) for r in rows]
            cd_vals = [
                float(r["c_delta"]) if r["c_delta"] is not None else float("nan") for r in rows
            ]
            out["delta_disp"] = _summarize_metric_list(disp_vals, rms_w, tot_w)
            out["tau"] = _summarize_metric_list(tau_vals, rms_w, tot_w)
            out["c_delta"] = _summarize_metric_list(cd_vals, rms_w, tot_w)
            return out

        hb_rows = [r for r in per_tensor if r["is_hyperball"]]
        splits: dict[str, Any] = {
            "global": _agg_subset(hb_rows, include_r_shrink=True),
        }
        for group_name, inc_rs in (
            ("mamba_proj", True),
            ("moe_experts", True),
            ("lm_head", True),
            ("embed_tokens", False),
            ("router", False),
        ):
            grp_rows = [r for r in per_tensor if r["module_group"] == group_name]
            if grp_rows:
                splits[group_name] = _agg_subset(grp_rows, include_r_shrink=inc_rs)
        for sub_name in ("moe_routed_experts", "moe_shared_expert"):
            sub_rows = [r for r in per_tensor if r["sub_group"] == sub_name]
            if sub_rows:
                splits[sub_name] = _agg_subset(sub_rows, include_r_shrink=True)

        return {
            "milestone": milestone,
            "step": int(self._last_step),
            "snapshots_seen": int(k),
            "total_snapshots": len(self.snapshot_steps),
            "window_fraction_observed": float(k) / float(len(self.snapshot_steps)),
            "summary": splits,
            "per_tensor": per_tensor,
        }


def flatten_geometry_metrics(
    geom_summary: dict[str, Any], *, prefix: str = "diag"
) -> dict[str, float]:
    """Flatten key global and module-split geometry diagnostics into scalar W&B metrics."""
    out: dict[str, float] = {}
    splits = geom_summary.get("summary", {})
    for group_name, metrics in splits.items():
        if group_name not in (
            "global",
            "mamba_proj",
            "moe_experts",
            "lm_head",
            "embed_tokens",
            "router",
        ):
            continue
        for diag_name, stats in metrics.items():
            if not isinstance(stats, dict):
                continue
            for stat_key in ("rms_weighted_mean", "p95", "max", "min"):
                val = stats.get(stat_key)
                if val is not None and math.isfinite(float(val)):
                    out[f"{prefix}/{diag_name}/{group_name}/{stat_key}"] = float(val)
    return out


def select_stratified_validation_subset(
    dataset: DecontamValidationDataset,
    *,
    target_windows: int,
    min_per_stratum: int = 16,
    seed: int | None = None,
    stratum_token_shares: dict[str, float] | None = None,
) -> DecontamValidationDataset:
    """Deterministically select a fixed stratified subset reusing pre-masked windows."""
    if target_windows < 1:
        raise ValueError(f"target_windows must be >= 1, got {target_windows}")
    if len(dataset.windows) <= target_windows:
        return dataset

    by_stratum: dict[str, list[MaskedValidationWindow]] = defaultdict(list)
    for win in dataset.windows:
        by_stratum[win.stratum].append(win)
    strata = tuple(sorted(by_stratum.keys()))
    eff_seed = int(dataset.eval_seed if seed is None else seed)

    shares_src = (
        stratum_token_shares if stratum_token_shares is not None else PHASE1_STRATA_TOKEN_SHARES
    )
    if all(s in shares_src and shares_src[s] > 0.0 for s in strata):
        raw_shares = {s: float(shares_src[s]) for s in strata}
    else:
        raw_shares = {s: float(len(by_stratum[s])) for s in strata}
    share_sum = sum(raw_shares.values())
    norm_shares = {s: raw_shares[s] / share_sum for s in strata}

    eff_floor = min(min_per_stratum, max(1, target_windows // len(strata)))
    quotas: dict[str, int] = {s: min(len(by_stratum[s]), eff_floor) for s in strata}
    remaining = target_windows - sum(quotas.values())
    if remaining > 0:
        cap = {s: len(by_stratum[s]) - quotas[s] for s in strata}
        while remaining > 0:
            active = [s for s in strata if cap[s] > 0]
            if not active:
                break
            active_share_sum = sum(norm_shares[s] for s in active)
            exact = {s: remaining * (norm_shares[s] / active_share_sum) for s in active}
            added_any = 0
            remainders: list[tuple[float, str]] = []
            for s in active:
                add_i = min(cap[s], math.floor(exact[s]))
                quotas[s] += add_i
                cap[s] -= add_i
                remaining -= add_i
                added_any += add_i
                if cap[s] > 0:
                    remainders.append((exact[s] - math.floor(exact[s]), s))
            if remaining > 0:
                remainders.sort(key=lambda item: (-item[0], item[1]))
                for _rem, s in remainders:
                    if remaining == 0:
                        break
                    if cap[s] > 0:
                        quotas[s] += 1
                        cap[s] -= 1
                        remaining -= 1
                        added_any += 1
            if added_any == 0:
                break

    selected: list[MaskedValidationWindow] = []
    for s in strata:
        ordered = sorted(
            by_stratum[s],
            key=lambda w: (splitmix64((eff_seed ^ w.window_id) ^ _SUBSET_SALT), w.window_id),
        )
        selected.extend(ordered[: quotas[s]])

    return DecontamValidationDataset(
        windows=tuple(selected),
        strata=strata,
        eval_seed=dataset.eval_seed,
        mask_prob=dataset.mask_prob,
    )


def token_topk_jaccard_sum(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """Return (sum of per-token top-k Jaccard overlaps, num_tokens) for [N, k] int arrays."""
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"Expected matching [N, k] arrays, got {a.shape} vs {b.shape}")
    n, k = a.shape
    if n == 0 or k == 0:
        return 0.0, 0
    inter = (a[:, :, None] == b[:, None, :]).any(axis=-1).sum(axis=-1)
    union = 2 * k - inter
    return float(np.sum(inter.astype(np.float64) / union.astype(np.float64))), int(n)


@torch.no_grad()
def collect_router_assignments(
    runtime: BiMamba2MoeRuntime,
    probe_dataset: DecontamValidationDataset,
    *,
    batch_size: int = 32,
    bf16: bool = True,
    parallel_mesh: ParallelMesh | None = None,
    device: torch.device | None = None,
) -> dict[tuple[int, int], np.ndarray]:
    """Capture per-(layer_idx, window_id) top-k expert assignments on valid tokens.

    Preserves model training mode, FSDP2 reshard state, and CPU/CUDA RNG state.
    """
    model = runtime.model
    if device is None:
        first_p = next(model.parameters())
        device = first_p.to_local().device if hasattr(first_p, "to_local") else first_p.device
    use_cuda = device.type == "cuda"

    was_training = model.training
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state(device) if use_cuda else None

    dp_size = parallel_mesh.config.dp if parallel_mesh is not None else 1
    dp_rank = parallel_mesh.dp_rank if parallel_mesh is not None else 0
    cp_size = parallel_mesh.config.cp if parallel_mesh is not None else 1
    cp_rank = parallel_mesh.cp_rank if parallel_mesh is not None else 0
    chunk_size = int(model.config.chunk_size)
    align = eval_alignment_for_model(chunk_size=chunk_size, cp_size=cp_size)

    num_layers = len(model.model.layers)
    captured_step: dict[int, torch.Tensor] = {}
    handles: list[Any] = []

    def _register_hook(layer_idx: int) -> None:
        layer = _unwrap_block(model.model.layers[layer_idx])

        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            # BiMamba2RoutedExperts.forward(x_flat, selected_experts, combine_weights, ...)
            sel = args[1]
            captured_step[layer_idx] = sel.detach().to(device="cpu", dtype=torch.int16)

        handles.append(layer.moe.experts.register_forward_pre_hook(_pre_hook))

    for layer_idx in range(num_layers):
        _register_hook(layer_idx)

    assignments: dict[tuple[int, int], np.ndarray] = {}
    buckets: dict[int, list[MaskedValidationWindow]] = defaultdict(list)
    for win in probe_dataset.windows:
        buckets[padded_length_for_window(win.bp, align=align)].append(win)

    model.eval()
    try:
        for padded_len in sorted(buckets.keys()):
            bucket_windows = sorted(buckets[padded_len], key=lambda w: (w.stratum, w.window_id))
            per_step_global = dp_size * batch_size
            num_steps = math.ceil(len(bucket_windows) / per_step_global)
            total_slots = num_steps * per_step_global
            padded_items: list[tuple[MaskedValidationWindow, bool]] = [
                (w, True) for w in bucket_windows
            ]
            while len(padded_items) < total_slots:
                padded_items.append((bucket_windows[-1], False))

            local_seq = padded_len // cp_size
            s0 = cp_rank * local_seq
            s1 = s0 + local_seq

            for step_idx in range(num_steps):
                base = step_idx * per_step_global + dp_rank * batch_size
                rank_items = padded_items[base : base + batch_size]
                ids_np = np.full((batch_size, padded_len), PAD_TOKEN_ID, dtype=np.int64)
                attn_np = np.zeros((batch_size, padded_len), dtype=bool)
                real_flags = [flag for _w, flag in rank_items]
                for b, (win, _flag) in enumerate(rank_items):
                    ids_np[b, : win.bp] = win.input_ids
                    attn_np[b, : win.bp] = True

                local_ids = torch.as_tensor(ids_np[:, s0:s1], dtype=torch.long, device=device)
                local_attn = torch.as_tensor(attn_np[:, s0:s1], dtype=torch.bool, device=device)
                local_attn_np = attn_np[:, s0:s1]

                captured_step.clear()
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=(bf16 and use_cuda),
                ):
                    _ = runtime(local_ids, attention_mask=local_attn, labels=None)

                for layer_idx in range(num_layers):
                    sel = captured_step[layer_idx]
                    k = int(sel.shape[-1])
                    sel_3d = sel.view(batch_size, local_seq, k).numpy()
                    for b, ((win, _flag), is_real) in enumerate(
                        zip(rank_items, real_flags, strict=True)
                    ):
                        if not is_real:
                            continue
                        valid_toks = sel_3d[b][local_attn_np[b]]
                        assignments[(layer_idx, int(win.window_id))] = valid_toks.copy()
    finally:
        for h in handles:
            h.remove()
        reshard_fsdp2_modules(model)
        model.train(was_training)
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, device)

    return assignments


def compute_router_churn(
    assignments_a: dict[tuple[int, int], np.ndarray],
    assignments_b: dict[tuple[int, int], np.ndarray],
    *,
    num_layers: int,
    parallel_mesh: ParallelMesh | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Compute exact global mean and worst-layer token-averaged top-k Jaccard overlap."""
    if set(assignments_a.keys()) != set(assignments_b.keys()):
        raise ValueError("Router assignment key mismatch between compared checkpoints")
    dev = device if device is not None else torch.device("cpu")
    acc = torch.zeros((num_layers, 2), dtype=torch.float64, device=dev)
    local_windows: set[int] = set()

    for (layer_idx, win_id), arr_a in assignments_a.items():
        arr_b = assignments_b[(layer_idx, win_id)]
        j_sum, n_tok = token_topk_jaccard_sum(arr_a, arr_b)
        acc[layer_idx, 0] += j_sum
        acc[layer_idx, 1] += float(n_tok)
        local_windows.add(win_id)

    local_win_n = (
        float(len(local_windows)) if (parallel_mesh is None or parallel_mesh.cp_rank == 0) else 0.0
    )
    win_count = torch.tensor([local_win_n], dtype=torch.float64, device=dev)
    if parallel_mesh is not None and parallel_mesh.config.world_size > 1 and dist.is_initialized():
        dist.all_reduce(acc, op=dist.ReduceOp.SUM, group=parallel_mesh.dp_cp_group)
        dist.all_reduce(win_count, op=dist.ReduceOp.SUM, group=parallel_mesh.dp_cp_group)

    rows = acc.cpu().tolist()
    per_layer: list[float] = []
    total_tokens = 0
    for l_idx in range(num_layers):
        j_sum, n_tok = rows[l_idx]
        if l_idx == 0:
            total_tokens = round(n_tok)
        per_layer.append(float(j_sum / n_tok) if n_tok > 0.0 else float("nan"))

    finite_layers = [(i, v) for i, v in enumerate(per_layer) if math.isfinite(v)]
    if finite_layers:
        worst_idx, worst_val = min(finite_layers, key=lambda item: item[1])
        mean_val = float(sum(v for _i, v in finite_layers) / len(finite_layers))
    else:
        worst_idx, worst_val, mean_val = -1, float("nan"), float("nan")

    return {
        "mean_jaccard": mean_val,
        "worst_layer_jaccard": float(worst_val),
        "worst_layer_index": int(worst_idx),
        "per_layer_jaccard": per_layer,
        "total_valid_tokens": int(total_tokens),
        "num_windows": round(float(win_count.cpu().item())),
    }


def extract_baseline_telemetry(
    rows: list[dict[str, Any]],
    *,
    branch_step: int,
) -> dict[str, Any]:
    """Extract the 6 existing telemetry baselines from combined WSM step metrics."""
    ordered = sorted(rows, key=lambda r: int(r["step"]))
    if not ordered:
        return {}

    def _series(key: str, subset: list[dict[str, Any]]) -> np.ndarray:
        vals = [
            float(r[key])
            for r in subset
            if key in r and r[key] is not None and math.isfinite(float(r[key]))
        ]
        return np.asarray(vals, dtype=np.float64)

    win_rows = [r for r in ordered if int(r["step"]) >= branch_step]
    if not win_rows:
        win_rows = ordered

    router_all = _series("norms/router_rms", ordered)
    embed_all = _series("norms/embed_rms", ordered)
    decay_all = _series("mamba/decay_rate_max", ordered)
    decay_win = _series("mamba/decay_rate_max", win_rows)
    dead_all = _series("moe/dead_experts", ordered)
    dead_win = _series("moe/dead_experts", win_rows)
    load_all = _series("moe/max_load_ratio_worst_layer", ordered)
    load_win = _series("moe/max_load_ratio_worst_layer", win_rows)

    loss_pairs = [
        (float(r["step"]), float(r["train/loss"]))
        for r in win_rows
        if "train/loss" in r
        and r["train/loss"] is not None
        and math.isfinite(float(r["train/loss"]))
    ]
    detrended_std: float | None = None
    first_diff_std: float | None = None
    slope_per_1k: float | None = None
    if len(loss_pairs) >= 3:
        xs = np.asarray([p[0] for p in loss_pairs], dtype=np.float64)
        ys = np.asarray([p[1] for p in loss_pairs], dtype=np.float64)
        x_centered = xs - xs.mean()
        denom = float(np.dot(x_centered, x_centered))
        slope = float(np.dot(x_centered, ys - ys.mean()) / denom) if denom > 0.0 else 0.0
        y_hat = ys.mean() + slope * x_centered
        detrended_std = float(np.std(ys - y_hat, ddof=1))
        first_diff_std = float(np.std(np.diff(ys), ddof=1) / math.sqrt(2.0))
        slope_per_1k = float(slope * 1000.0)

    router_init = float(router_all[0]) if router_all.size > 0 else None
    router_final = float(router_all[-1]) if router_all.size > 0 else None
    embed_init = float(embed_all[0]) if embed_all.size > 0 else None
    embed_final = float(embed_all[-1]) if embed_all.size > 0 else None

    return {
        "router_rms_init": router_init,
        "router_rms_final": router_final,
        "router_rms_ratio": (
            float(router_final / router_init)
            if (router_init is not None and router_final is not None and router_init > 0.0)
            else None
        ),
        "embed_rms_init": embed_init,
        "embed_rms_final": embed_final,
        "embed_rms_ratio": (
            float(embed_final / embed_init)
            if (embed_init is not None and embed_final is not None and embed_init > 0.0)
            else None
        ),
        "mamba_decay_rate_max_final": float(decay_all[-1]) if decay_all.size > 0 else None,
        "mamba_decay_rate_max_peak": float(decay_all.max()) if decay_all.size > 0 else None,
        "mamba_decay_rate_max_win_mean": float(decay_win.mean()) if decay_win.size > 0 else None,
        "moe_dead_experts_final": float(dead_all[-1]) if dead_all.size > 0 else None,
        "moe_dead_experts_peak": float(dead_all.max()) if dead_all.size > 0 else None,
        "moe_dead_experts_win_mean": float(dead_win.mean()) if dead_win.size > 0 else None,
        "moe_max_load_ratio_worst_final": float(load_all[-1]) if load_all.size > 0 else None,
        "moe_max_load_ratio_worst_peak": float(load_all.max()) if load_all.size > 0 else None,
        "moe_max_load_ratio_worst_win_mean": float(load_win.mean()) if load_win.size > 0 else None,
        "train_loss_detrended_std": detrended_std,
        "train_loss_first_diff_std": first_diff_std,
        "train_loss_slope_per_1k_steps": slope_per_1k,
        "num_total_rows": len(ordered),
        "num_window_rows": len(win_rows),
    }
