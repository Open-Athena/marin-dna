"""Sharded CPU fp32 WSM checkpoint merge accumulators and weights-only DCP I/O."""

import json
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    set_model_state_dict,
)

from marin_dna.backends.distributed import ParallelMesh
from marin_dna.training.checkpoint_config import normalize_checkpoint_root
from marin_dna.training.checkpointing import (
    build_dcp_tensor_like,
    load_dcp_state_from_uri,
    read_text_from_uri,
    remap_ep_model_state_dict_for_dcp,
    restore_ep_model_state_dict_from_dcp,
    save_dcp_state_to_uri,
    write_text_to_uri,
)
from marin_dna.training.lr_schedule import MergeWindowConfig

_MERGED_SUBDIR = "merged"
_MERGE_METADATA_FILENAME = "merge_metadata.json"


@dataclass(frozen=True)
class MergedCheckpointCommit:
    """Self-describing metadata for one completed WSM weights-only merged artifact."""

    name: str
    window_steps: int
    snapshot_every: int
    target_step: int
    snapshot_steps: tuple[int, ...]
    weights: tuple[float, ...]
    checkpoint_uri: str
    total_tokens: int
    total_flops: float
    git_sha: str
    timestamp_unix: float


def _local_cpu_tensor(tensor: torch.Tensor, *, copy: bool = False) -> torch.Tensor:
    local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
    if local.is_floating_point():
        return local.detach().to(device="cpu", dtype=torch.float32, copy=copy)
    return local.detach().to(device="cpu", copy=copy)


def _canonical_state_tensor_map(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Map canonical state keys to live parameter/buffer tensors on ``model``."""
    out: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        out[name.replace("._checkpoint_wrapped_module.", ".")] = param
    for name, buf in model.named_buffers():
        out[name.replace("._checkpoint_wrapped_module.", ".")] = buf
    return out


def _reshard_fsdp2_modules(model: torch.nn.Module) -> None:
    """Reshard any FSDP2-wrapped modules so sharded DTensor params are active."""
    for mod in model.modules():
        reshard_fn = getattr(mod, "reshard", None)
        if callable(reshard_fn):
            reshard_fn()


@contextmanager
def temporary_model_weights(
    model: torch.nn.Module,
    merged_buffers: dict[str, torch.Tensor],
) -> Iterator[None]:
    """Swap rank-local model weights/buffers in place and restore them bit-for-bit on exit.

    Preserves all ``nn.Parameter`` object identities, FSDP2/DTensor sharding metadata,
    optimizer parameter references, training mode, and PyTorch RNG state so mid-run
    in-memory WSM evaluations leave the live training trajectory invariant.
    """
    _reshard_fsdp2_modules(model)
    state_map = _canonical_state_tensor_map(model)
    missing = sorted(set(state_map.keys()) - set(merged_buffers.keys()))
    if missing:
        raise KeyError(f"Merged buffers missing live model keys: {missing[:5]}")

    saved_live: dict[str, torch.Tensor] = {}
    was_training = model.training
    cpu_rng_state = torch.random.get_rng_state()
    cuda_devices = sorted(
        {
            (t.to_local() if hasattr(t, "to_local") else t).device
            for t in state_map.values()
            if (t.to_local() if hasattr(t, "to_local") else t).is_cuda
        },
        key=lambda d: d.index or 0,
    )
    cuda_rng_states = {dev: torch.cuda.get_rng_state(dev) for dev in cuda_devices}

    try:
        with torch.no_grad():
            for key, live_tensor in state_map.items():
                live_local = (
                    live_tensor.to_local()
                    if hasattr(live_tensor, "to_local")
                    else live_tensor
                )
                saved_live[key] = live_local.detach().cpu().clone()
                src = merged_buffers[key]
                live_local.data.copy_(
                    src.to(device=live_local.device, dtype=live_local.dtype)
                )
        model.eval()
        yield
    finally:
        # Discard any unsharded root FSDP2 parameter buffers retained after no_grad forward.
        _reshard_fsdp2_modules(model)
        state_map_after = _canonical_state_tensor_map(model)
        with torch.no_grad():
            for key, saved_cpu in saved_live.items():
                live_tensor = state_map_after[key]
                live_local = (
                    live_tensor.to_local()
                    if hasattr(live_tensor, "to_local")
                    else live_tensor
                )
                live_local.data.copy_(
                    saved_cpu.to(device=live_local.device, dtype=live_local.dtype)
                )
        model.train(was_training)
        torch.random.set_rng_state(cpu_rng_state)
        for dev, rng_state in cuda_rng_states.items():
            torch.cuda.set_rng_state(rng_state, dev)


def merged_checkpoint_uri(permanent_root: str, *, name: str, target_step: int) -> str:
    """Return canonical permanent URI for a completed weights-only merged artifact."""
    root = normalize_checkpoint_root(permanent_root, field_name="permanent_root")
    return f"{root}/{_MERGED_SUBDIR}/{name}_step_{target_step:08d}"


def save_merged_checkpoint(
    buffers: dict[str, torch.Tensor],
    model_sd_template: dict[str, Any],
    *,
    permanent_root: str,
    window: MergeWindowConfig,
    target_step: int,
    snapshot_steps: tuple[int, ...],
    weights: tuple[float, ...],
    total_tokens: int,
    total_flops: float,
    git_sha: str,
    rank: int = 0,
    process_group: dist.ProcessGroup | None = None,
) -> MergedCheckpointCommit:
    """Write a completed weights-only merged DCP artifact (no optimizer state)."""
    target_uri = merged_checkpoint_uri(
        permanent_root, name=window.name, target_step=target_step
    )
    merged_model_sd: dict[str, Any] = {}
    for key, template_val in model_sd_template.items():
        if key not in buffers:
            raise KeyError(f"Merged accumulator missing model state key {key!r}")
        template_local = (
            template_val.to_local()
            if hasattr(template_val, "to_local")
            else template_val
        )
        buf = buffers[key]
        if buf.dtype != template_local.dtype:
            buf = buf.to(dtype=template_local.dtype)
        merged_model_sd[key] = build_dcp_tensor_like(buf, template_val)

    save_dcp_state_to_uri(
        {"model": merged_model_sd},
        target_uri,
        rank=rank,
        process_group=process_group,
    )

    commit = MergedCheckpointCommit(
        name=window.name,
        window_steps=window.window_steps,
        snapshot_every=window.snapshot_every,
        target_step=target_step,
        snapshot_steps=snapshot_steps,
        weights=weights,
        checkpoint_uri=target_uri,
        total_tokens=int(total_tokens),
        total_flops=float(total_flops),
        git_sha=git_sha,
        timestamp_unix=time.time(),
    )
    if rank == 0:
        write_text_to_uri(
            f"{target_uri}/{_MERGE_METADATA_FILENAME}",
            json.dumps(asdict(commit), indent=2) + "\n",
        )
    if dist.is_initialized():
        dist.barrier(group=process_group)
    return commit


def read_merged_checkpoint_metadata(
    checkpoint_uri: str,
) -> MergedCheckpointCommit | None:
    """Read ``merge_metadata.json`` from a merged checkpoint directory or S3 prefix.

    Ignores legacy keys such as ``curve`` and ``reproject_hyperball`` present in
    older checkpoint metadata files.
    """
    uri = normalize_checkpoint_root(checkpoint_uri, field_name="checkpoint_uri")
    raw = read_text_from_uri(f"{uri}/{_MERGE_METADATA_FILENAME}")
    if raw is None:
        return None
    payload = json.loads(raw)
    return MergedCheckpointCommit(
        name=str(payload["name"]),
        window_steps=int(payload["window_steps"]),
        snapshot_every=int(payload["snapshot_every"]),
        target_step=int(payload["target_step"]),
        snapshot_steps=tuple(int(s) for s in payload["snapshot_steps"]),
        weights=tuple(float(w) for w in payload["weights"]),
        checkpoint_uri=str(payload["checkpoint_uri"]),
        total_tokens=int(payload["total_tokens"]),
        total_flops=float(payload["total_flops"]),
        git_sha=str(payload.get("git_sha", "")),
        timestamp_unix=float(payload.get("timestamp_unix", 0.0)),
    )


def load_merged_checkpoint(
    model: torch.nn.Module,
    checkpoint_uri: str,
    *,
    parallel_mesh: ParallelMesh | None = None,
    global_num_experts: int | None = None,
    process_group: dist.ProcessGroup | None = None,
) -> MergedCheckpointCommit | None:
    """Load a weights-only merged DCP artifact into an unsharded or FSDP2/EP model."""
    uri = normalize_checkpoint_root(checkpoint_uri, field_name="checkpoint_uri")
    model_sd = get_model_state_dict(
        model,
        options=StateDictOptions(full_state_dict=False, cpu_offload=True),
    )
    remapped_sd = remap_ep_model_state_dict_for_dcp(
        model_sd,
        parallel_mesh=parallel_mesh,
        global_num_experts=global_num_experts,
    )
    load_dcp_state_from_uri(
        {"model": remapped_sd},
        uri,
        process_group=process_group,
    )
    restored_sd = restore_ep_model_state_dict_from_dcp(
        remapped_sd,
        parallel_mesh=parallel_mesh,
        global_num_experts=global_num_experts,
    )
    set_model_state_dict(
        model,
        model_state_dict=restored_sd,
        options=StateDictOptions(full_state_dict=False, strict=True),
    )
    return read_merged_checkpoint_metadata(uri)


class WsmMergeAccumulator:
    """Single sharded CPU fp32 weighted-average accumulator for one merge window."""

    def __init__(self, config: MergeWindowConfig, *, total_steps: int) -> None:
        self.config = config
        self.target_step = config.resolve_target_step(total_steps)
        self.snapshot_steps = config.snapshot_steps(total_steps)
        self.weights = config.merge_weights(total_steps)
        self._step_to_index = {
            step: idx for idx, step in enumerate(self.snapshot_steps)
        }
        self._buffers: dict[str, torch.Tensor] | None = None
        self._snapshots_taken = 0
        self._last_snapshot_step = 0
        self._completed = False

    @property
    def is_active(self) -> bool:
        return (
            not self._completed
            and self._buffers is not None
            and 0 < self._snapshots_taken < len(self.snapshot_steps)
        )

    def is_active_at_step(self, step: int) -> bool:
        """Return True iff this window has started and not yet flushed at ``step``."""
        return self.snapshot_steps[0] <= step < self.target_step

    def expected_snapshots_at_step(self, step: int) -> int:
        return sum(1 for s in self.snapshot_steps if s <= step)

    def expected_last_snapshot_step(self, step: int) -> int:
        taken = [s for s in self.snapshot_steps if s <= step]
        return taken[-1] if taken else 0

    def wants_snapshot(self, completed_step: int) -> bool:
        return not self._completed and completed_step in self._step_to_index

    def reset_unstarted(self) -> None:
        self._buffers = None
        self._snapshots_taken = 0
        self._last_snapshot_step = 0
        self._completed = False

    def mark_completed_and_free(self) -> None:
        self._buffers = None
        self._completed = True

    @torch.no_grad()
    def accumulate_snapshot(
        self,
        completed_step: int,
        snapshot_local_cpu: dict[str, torch.Tensor],
    ) -> bool:
        """Accumulate weighted snapshot for ``completed_step``; return True if ready to flush."""
        if completed_step not in self._step_to_index:
            raise ValueError(
                f"Step {completed_step} is not a snapshot step for window {self.config.name!r}"
            )
        idx = self._step_to_index[completed_step]
        if idx != self._snapshots_taken:
            raise RuntimeError(
                f"Out-of-order snapshot for window {self.config.name!r}: expected index "
                f"{self._snapshots_taken}, got {idx} at step {completed_step}"
            )
        weight = self.weights[idx]

        if self._buffers is None:
            new_buffers: dict[str, torch.Tensor] = {}
            for key, tensor in snapshot_local_cpu.items():
                if tensor.is_floating_point():
                    buf = tensor.to(device="cpu", dtype=torch.float32, copy=True)
                    buf.mul_(weight)
                    new_buffers[key] = buf
                else:
                    new_buffers[key] = tensor.to(device="cpu", copy=True)
            self._buffers = new_buffers
        else:
            for key, tensor in snapshot_local_cpu.items():
                buf = self._buffers[key]
                if tensor.is_floating_point():
                    buf.add_(tensor, alpha=weight)
                else:
                    buf.copy_(tensor)

        self._snapshots_taken += 1
        self._last_snapshot_step = completed_step
        return completed_step == self.target_step

    def export_dcp_state(self, model_sd_template: dict[str, Any]) -> dict[str, Any]:
        assert self._buffers is not None
        return {
            "tensors": {
                key: build_dcp_tensor_like(self._buffers[key], template_val)
                for key, template_val in model_sd_template.items()
            },
            "meta": {
                "window_steps": int(self.config.window_steps),
                "snapshot_every": int(self.config.snapshot_every),
                "snapshots_taken": int(self._snapshots_taken),
                "last_snapshot_step": int(self._last_snapshot_step),
                "target_step": int(self.target_step),
            },
        }

    def allocate_dcp_load_state(
        self, model_sd_template: dict[str, Any]
    ) -> dict[str, Any]:
        placeholders: dict[str, Any] = {}
        for key, template_val in model_sd_template.items():
            template_local = (
                template_val.to_local()
                if hasattr(template_val, "to_local")
                else template_val
            )
            dtype = (
                torch.float32
                if template_local.is_floating_point()
                else template_local.dtype
            )
            empty_cpu = torch.empty(template_local.shape, dtype=dtype, device="cpu")
            placeholders[key] = build_dcp_tensor_like(empty_cpu, template_val)
        return {
            "tensors": placeholders,
            "meta": {
                "window_steps": 0,
                "snapshot_every": 0,
                "snapshots_taken": 0,
                "last_snapshot_step": 0,
                "target_step": int(self.target_step),
            },
        }

    def restore_from_dcp_state(self, state: dict[str, Any], *, step: int) -> None:
        meta = state["meta"]
        saved_window_steps = int(meta["window_steps"])
        saved_snapshot_every = int(meta["snapshot_every"])
        saved_target = int(meta["target_step"])
        saved_count = int(meta["snapshots_taken"])
        saved_last = int(meta["last_snapshot_step"])
        expected_count = self.expected_snapshots_at_step(step)
        expected_last = self.expected_last_snapshot_step(step)
        if (
            saved_window_steps != self.config.window_steps
            or saved_snapshot_every != self.config.snapshot_every
            or saved_target != self.target_step
        ):
            raise ValueError(
                f"Checkpoint merge config mismatch for window {self.config.name!r}: "
                f"saved=(window_steps={saved_window_steps}, "
                f"snapshot_every={saved_snapshot_every}, target_step={saved_target}), "
                f"configured=(window_steps={self.config.window_steps}, "
                f"snapshot_every={self.config.snapshot_every}, "
                f"target_step={self.target_step})"
            )
        if saved_count != expected_count or saved_last != expected_last:
            raise ValueError(
                f"Checkpoint merge state mismatch for window {self.config.name!r} at step "
                f"{step}: saved=(count={saved_count}, last={saved_last}), "
                f"expected=(count={expected_count}, last={expected_last})"
            )
        restored_buffers: dict[str, torch.Tensor] = {}
        for key, tensor in state["tensors"].items():
            restored_buffers[key] = _local_cpu_tensor(tensor, copy=True)
        self._buffers = restored_buffers
        self._snapshots_taken = saved_count
        self._last_snapshot_step = saved_last
        self._completed = False


class WsmMergeManager:
    """Coordinator for multiple concurrent WSM CPU-memory merge accumulators."""

    def __init__(
        self,
        windows: Sequence[MergeWindowConfig],
        *,
        total_steps: int,
    ) -> None:
        self._accumulators = tuple(
            WsmMergeAccumulator(w, total_steps=total_steps) for w in windows
        )

    def has_active_accumulators(self) -> bool:
        return any(acc.is_active for acc in self._accumulators)

    def active_state_dict(self, model_sd_template: dict[str, Any]) -> dict[str, Any]:
        return {
            acc.config.name: acc.export_dcp_state(model_sd_template)
            for acc in self._accumulators
            if acc.is_active
        }

    def prepare_load_state_dict(
        self,
        *,
        step: int,
        present_window_names: set[str],
        model_sd_template: dict[str, Any],
    ) -> dict[str, Any]:
        expected_active = {
            acc.config.name: acc
            for acc in self._accumulators
            if acc.is_active_at_step(step)
        }
        missing = sorted(set(expected_active) - present_window_names)
        if missing:
            raise ValueError(
                f"Resume checkpoint at step {step} is missing active WSM merge state "
                f"for windows: {missing}"
            )
        unexpected = sorted(present_window_names - set(expected_active))
        if unexpected:
            raise ValueError(
                f"Resume checkpoint at step {step} contains unexpected WSM merge state "
                f"for windows: {unexpected}"
            )
        return {
            name: acc.allocate_dcp_load_state(model_sd_template)
            for name, acc in expected_active.items()
        }

    def load_active_state_dict(
        self, loaded_merges: dict[str, Any], *, step: int
    ) -> None:
        for acc in self._accumulators:
            if acc.target_step <= step:
                acc.mark_completed_and_free()
            elif acc.is_active_at_step(step):
                name = acc.config.name
                if name not in loaded_merges:
                    raise ValueError(
                        f"Missing loaded WSM merge state for active window {name!r} at step {step}"
                    )
                acc.restore_from_dcp_state(loaded_merges[name], step=step)
            else:
                acc.reset_unstarted()

    @torch.no_grad()
    def on_step_end(
        self,
        completed_step: int,
        *,
        model: torch.nn.Module,
        total_tokens: int,
        total_flops: float,
        permanent_root: str | None = None,
        git_sha: str,
        rank: int = 0,
        parallel_mesh: ParallelMesh | None = None,
        global_num_experts: int | None = None,
        process_group: dist.ProcessGroup | None = None,
        on_merged_ready: (
            Callable[[MergeWindowConfig, int, dict[str, torch.Tensor]], None] | None
        ) = None,
    ) -> list[MergedCheckpointCommit]:
        """Update any accumulators scheduled at ``completed_step`` and flush completed ones.

        When ``permanent_root`` is configured, persists each completed window as a
        weights-only DCP artifact. When ``on_merged_ready`` is provided, invokes it
        with the completed rank-local CPU FP32 buffers before freeing the
        accumulator buffers.
        """
        due = [acc for acc in self._accumulators if acc.wants_snapshot(completed_step)]
        if not due:
            return []

        model_sd = get_model_state_dict(
            model,
            options=StateDictOptions(full_state_dict=False, cpu_offload=True),
        )
        snapshot_local_cpu = {
            key: _local_cpu_tensor(val, copy=False) for key, val in model_sd.items()
        }

        flushing: list[WsmMergeAccumulator] = []
        for acc in due:
            if acc.accumulate_snapshot(completed_step, snapshot_local_cpu):
                flushing.append(acc)

        if not flushing:
            return []

        model_sd_template = (
            remap_ep_model_state_dict_for_dcp(
                model_sd,
                parallel_mesh=parallel_mesh,
                global_num_experts=global_num_experts,
            )
            if permanent_root is not None
            else None
        )
        commits: list[MergedCheckpointCommit] = []
        for acc in flushing:
            assert acc._buffers is not None
            if permanent_root is not None:
                assert model_sd_template is not None
                commit = save_merged_checkpoint(
                    acc._buffers,
                    model_sd_template,
                    permanent_root=permanent_root,
                    window=acc.config,
                    target_step=acc.target_step,
                    snapshot_steps=acc.snapshot_steps,
                    weights=acc.weights,
                    total_tokens=total_tokens,
                    total_flops=total_flops,
                    git_sha=git_sha,
                    rank=rank,
                    process_group=process_group,
                )
                commits.append(commit)
            if on_merged_ready is not None:
                on_merged_ready(acc.config, acc.target_step, acc._buffers)
            acc.mark_completed_and_free()
        return commits
