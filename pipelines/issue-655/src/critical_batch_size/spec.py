"""Pinned experiment grid and run specifications for Issue #655."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from marin_dna.models.bimamba_moe.scaling import DEFAULT_WSD_DECAY_FRACTION, ScalingHeuristic
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.data import PINNED_PHASE1_DATA_PREFIX
from marin_dna.training.lr_schedule import LrDiagnosticConfig, LrScheduleConfig, LrScheduleKind
from marin_dna.training.optimizer_config import HyperballOptimizerConfig, OptimizerKind
from marin_dna.training.validation_config import (
    DEFAULT_SOFTMASK_REPEAT_WEIGHT,
    PINNED_DECONTAM_VAL_PREFIX,
    PINNED_VALIDATION_EVAL_SEED,
    ValidationConfig,
)

HIDDEN_SIZE = 512
SEQ_LEN = 8192
MAX_MICROBATCH_SIZE = 8
BASE_LR_COEFF = 0.532888

PINNED_TRAIN_DATA_PREFIX = PINNED_PHASE1_DATA_PREFIX
PINNED_VAL_DATA_PREFIX = PINNED_DECONTAM_VAL_PREFIX
PINNED_TRAIN_SEED = 42
PINNED_VAL_SEED = PINNED_VALIDATION_EVAL_SEED
PINNED_MASK_PROB = 0.15
PINNED_REPEAT_WEIGHT = DEFAULT_SOFTMASK_REPEAT_WEIGHT
PINNED_MAX_GRAD_NORM = 1.0

PINNED_WANDB_ENTITY = "eric-czech"
PINNED_WANDB_PROJECT = "marin-dna-2"
PINNED_WANDB_PREFIX = "mdna-exp655"
PINNED_TMP_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp655"
PINNED_PROD_BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp655/bus-prod"

PILOT_PAIRED_NOVEL_NOISE_MNAT = 1.13
VISUAL_THRESHOLD_REF_MNAT = 1.50
GUARD_TRIGGER_NOVEL_MNAT = 2.0 * PILOT_PAIRED_NOVEL_NOISE_MNAT
GUARD_TRIGGER_VAL_LOSS_MNAT = 1.70
DEFAULT_GUARD_LR_MULTIPLIER = 0.7

DEFAULT_VAL_BATCH_SIZE = 8


@dataclass(frozen=True)
class BatchAllocation:
    """Default GPU count and gradient accumulation layout for one batch size."""

    batch_size: int
    world_size: int
    grad_accum_steps: int

    @property
    def microbatch_size(self) -> int:
        return self.batch_size // (self.world_size * self.grad_accum_steps)


@dataclass(frozen=True)
class SliceDefinition:
    """Definition of one token-horizon slice in the Issue #655 grid."""

    slice_id: str
    slice_index: int
    label: str
    tokens: float
    lr_multiplier: float
    allocations: tuple[BatchAllocation, ...]

    @property
    def scaled_lr_coeff(self) -> float:
        return round(BASE_LR_COEFF * self.lr_multiplier, 6)

    @property
    def batch_sizes(self) -> tuple[int, ...]:
        return tuple(a.batch_size for a in self.allocations)

    def allocation_for_batch(self, batch_size: int) -> BatchAllocation:
        for alloc in self.allocations:
            if alloc.batch_size == batch_size:
                return alloc
        raise KeyError(
            f"Slice {self.slice_id!r} has no default allocation for batch_size={batch_size}"
        )


SLICE_DEFINITIONS: tuple[SliceDefinition, ...] = (
    SliceDefinition(
        slice_id="s1",
        slice_index=1,
        label="10.3B",
        tokens=10.3e9,
        lr_multiplier=1.25,
        allocations=(
            BatchAllocation(batch_size=32, world_size=8, grad_accum_steps=1),
            BatchAllocation(batch_size=64, world_size=8, grad_accum_steps=1),
            BatchAllocation(batch_size=128, world_size=8, grad_accum_steps=2),
            BatchAllocation(batch_size=256, world_size=8, grad_accum_steps=4),
        ),
    ),
    SliceDefinition(
        slice_id="s2",
        slice_index=2,
        label="41.2B",
        tokens=41.2e9,
        lr_multiplier=1.50,
        allocations=(
            BatchAllocation(batch_size=128, world_size=16, grad_accum_steps=1),
            BatchAllocation(batch_size=256, world_size=16, grad_accum_steps=2),
            BatchAllocation(batch_size=512, world_size=16, grad_accum_steps=4),
            BatchAllocation(batch_size=1024, world_size=32, grad_accum_steps=4),
        ),
    ),
    SliceDefinition(
        slice_id="s3",
        slice_index=3,
        label="123.5B",
        tokens=123.5e9,
        lr_multiplier=1.50,
        allocations=(
            BatchAllocation(batch_size=256, world_size=32, grad_accum_steps=1),
            BatchAllocation(batch_size=512, world_size=32, grad_accum_steps=2),
            BatchAllocation(batch_size=1024, world_size=32, grad_accum_steps=4),
            BatchAllocation(batch_size=2048, world_size=32, grad_accum_steps=8),
        ),
    ),
)

SLICE_BY_ID: dict[str, SliceDefinition] = {s.slice_id: s for s in SLICE_DEFINITIONS}


def format_multiplier_slug(multiplier: float) -> str:
    """Format an LR multiplier into a deterministic URL/filename-safe slug."""
    text = f"{multiplier:.4f}".rstrip("0").rstrip(".")
    if "." not in text:
        text = f"{text}.0"
    return text.replace(".", "p")


def build_slice_heuristic(
    slice_def: SliceDefinition,
    *,
    lr_guard_multiplier: float = 1.0,
) -> ScalingHeuristic:
    """Return the calibrated WSD ScalingHeuristic for one slice and LR guard multiplier."""
    if not math.isfinite(lr_guard_multiplier) or lr_guard_multiplier <= 0.0:
        raise ValueError(
            f"lr_guard_multiplier must be positive and finite, got {lr_guard_multiplier!r}"
        )
    lr_coeff = slice_def.scaled_lr_coeff * float(lr_guard_multiplier)
    return ScalingHeuristic(
        lr_coeff=lr_coeff,
        lr_schedule="wsd",
        decay_fraction=DEFAULT_WSD_DECAY_FRACTION,
    )


def default_checkpoint_every(total_steps: int) -> int:
    """Choose a rolling recovery checkpoint interval (~10 to 15 min across slices)."""
    return max(500, min(5000, round(total_steps / 8)))


def default_val_eval_every(total_steps: int) -> int:
    """Choose an intermediate validation cadence (~4 intermediate checks plus final)."""
    return max(1000, round(total_steps / 5))


def resolve_grad_accum_for_world_size(batch_size: int, world_size: int) -> int:
    """Compute minimum grad_accum_steps keeping microbatch_size <= MAX_MICROBATCH_SIZE."""
    if batch_size <= 0 or world_size <= 0:
        raise ValueError(f"batch_size and world_size must be positive, got {batch_size}, {world_size}")
    if batch_size % world_size != 0:
        raise ValueError(
            f"batch_size ({batch_size}) must be divisible by world_size ({world_size})"
        )
    per_rank = batch_size // world_size
    min_ga = max(1, math.ceil(per_rank / MAX_MICROBATCH_SIZE))
    ga = min_ga
    while per_rank % ga != 0:
        ga += 1
    if (per_rank // ga) > MAX_MICROBATCH_SIZE:
        raise ValueError(
            f"Cannot satisfy microbatch <= {MAX_MICROBATCH_SIZE} for "
            f"batch_size={batch_size}, world_size={world_size}"
        )
    return ga


@dataclass(frozen=True)
class CriticalBatchRunSpec:
    """Complete deterministic specification for one Issue #655 WSD run."""

    run_id: str
    slice_id: str
    slice_index: int
    slice_label: str
    is_smoke: bool
    is_lr_guard: bool
    is_batch_extension: bool
    lr_guard_multiplier: float

    hidden_size: int
    seq_len: int
    tokens: float
    target_flops: float
    global_batch_size: int
    total_steps: int
    warmup_steps: int
    decay_steps: int

    slice_lr_multiplier: float
    lr_coeff: float
    muonh_lr: float
    adam_lr: float
    beta1: float
    beta2: float
    epsilon: float
    muon_momentum: float
    init_scale_mult: float
    max_grad_norm: float

    world_size: int
    grad_accum_steps: int
    ep: int
    cp: int
    activation_checkpointing: bool

    seed: int
    repeat_weight: float
    data_prefix: str
    val_data_prefix: str
    val_mask_prob: float
    val_eval_every: int
    val_batch_size: int
    val_max_windows_per_stratum: int | None
    lr_diag_probe_windows: int | None

    temporary_checkpoint_root: str
    temporary_checkpoint_every: int
    temporary_checkpoint_keep: int

    wandb_run_id: str
    wandb_entity: str = PINNED_WANDB_ENTITY
    wandb_project: str = PINNED_WANDB_PROJECT
    enable_wandb: bool = True
    verify_wandb_history: bool = False
    require_pinned_export: bool = True

    def __post_init__(self) -> None:
        if not self.wandb_run_id.startswith(f"{PINNED_WANDB_PREFIX}-"):
            raise ValueError(
                f"wandb_run_id must start with {PINNED_WANDB_PREFIX!r}-, got {self.wandb_run_id!r}"
            )
        if self.ep != 1 or self.cp != 1:
            raise ValueError(
                f"Issue #655 requires pure FSDP2 DP (ep=1, cp=1), got ep={self.ep}, cp={self.cp}"
            )
        if self.activation_checkpointing:
            raise ValueError("Issue #655 pins activation_checkpointing=False")
        denom = self.world_size * self.grad_accum_steps
        if self.global_batch_size % denom != 0:
            raise ValueError(
                f"global_batch_size ({self.global_batch_size}) must be divisible by "
                f"world_size * grad_accum_steps ({self.world_size} * {self.grad_accum_steps})"
            )
        if self.microbatch_size > MAX_MICROBATCH_SIZE:
            raise ValueError(
                f"Issue #655 requires microbatch <= {MAX_MICROBATCH_SIZE}, "
                f"got {self.microbatch_size}"
            )
        if not math.isfinite(self.lr_guard_multiplier) or self.lr_guard_multiplier <= 0.0:
            raise ValueError(
                f"lr_guard_multiplier must be positive and finite, got {self.lr_guard_multiplier!r}"
            )
        if "/tmp/ttl=1d/" not in self.temporary_checkpoint_root:
            raise ValueError(
                "temporary_checkpoint_root must live under tmp/ttl=1d/, "
                f"got {self.temporary_checkpoint_root!r}"
            )

    @property
    def microbatch_size(self) -> int:
        return self.global_batch_size // (self.world_size * self.grad_accum_steps)

    def build_model_spec(self) -> BiMamba2MoeSpec:
        return ScalingHeuristic(
            lr_coeff=self.lr_coeff,
            lr_schedule="wsd",
            decay_fraction=DEFAULT_WSD_DECAY_FRACTION,
        ).build_model_spec(self.hidden_size)

    def build_optimizer_config(self) -> HyperballOptimizerConfig:
        return HyperballOptimizerConfig(
            kind=OptimizerKind.MUONH,
            learning_rate=self.muonh_lr,
            adam_lr=self.adam_lr,
            beta1=self.beta1,
            beta2=self.beta2,
            epsilon=self.epsilon,
            momentum=self.muon_momentum,
            max_grad_norm=self.max_grad_norm,
        )

    def build_lr_schedule(self) -> LrScheduleConfig:
        return LrScheduleConfig(
            kind=LrScheduleKind.WSD,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
        )

    def build_validation_config(self) -> ValidationConfig:
        # Validation seed is globally pinned to PINNED_VALIDATION_EVAL_SEED (2026) in marin_dna.
        return ValidationConfig(
            data_prefix=self.val_data_prefix,
            mask_prob=self.val_mask_prob,
            repeat_weight=self.repeat_weight,
            eval_every=self.val_eval_every,
            eval_final=True,
            eval_merged_windows=False,
            max_windows_per_stratum=self.val_max_windows_per_stratum,
            batch_size=self.val_batch_size,
            require_all_phase1_strata=True,
        )

    def build_lr_diagnostic_config(self) -> LrDiagnosticConfig:
        if self.lr_diag_probe_windows is None:
            return LrDiagnosticConfig()
        return LrDiagnosticConfig(probe_windows=self.lr_diag_probe_windows)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CriticalBatchRunSpec:
        return cls(**payload)


def build_slice_run_spec(
    slice_def: SliceDefinition,
    *,
    batch_size: int,
    lr_guard_multiplier: float = 1.0,
    world_size: int | None = None,
    grad_accum_steps: int | None = None,
    tmp_root: str = PINNED_TMP_ROOT,
    val_eval_every: int | None = None,
    temporary_checkpoint_every: int | None = None,
    run_suffix: str = "",
    is_batch_extension: bool = False,
    enable_wandb: bool = True,
) -> CriticalBatchRunSpec:
    """Build one pinned core, 0.7x LR guard, or batch-extension CriticalBatchRunSpec."""
    is_lr_guard = not math.isclose(lr_guard_multiplier, 1.0, rel_tol=0.0, abs_tol=1e-9)
    heuristic = build_slice_heuristic(slice_def, lr_guard_multiplier=lr_guard_multiplier)
    rec = heuristic.recommend(
        hidden_size=HIDDEN_SIZE,
        tokens=slice_def.tokens,
        batch_size=batch_size,
        seq_len=SEQ_LEN,
    )
    tc = rec.train_config
    assert tc.decay_steps is not None

    if world_size is None:
        if batch_size in slice_def.batch_sizes:
            alloc = slice_def.allocation_for_batch(batch_size)
            resolved_world = alloc.world_size
            resolved_ga = (
                grad_accum_steps if grad_accum_steps is not None else alloc.grad_accum_steps
            )
        else:
            resolved_world = 64 if batch_size >= 4096 else 32
            resolved_ga = (
                grad_accum_steps
                if grad_accum_steps is not None
                else resolve_grad_accum_for_world_size(batch_size, resolved_world)
            )
    else:
        resolved_world = world_size
        if (
            grad_accum_steps is None
            and batch_size in slice_def.batch_sizes
            and resolved_world == slice_def.allocation_for_batch(batch_size).world_size
        ):
            resolved_ga = slice_def.allocation_for_batch(batch_size).grad_accum_steps
        elif grad_accum_steps is None:
            resolved_ga = resolve_grad_accum_for_world_size(batch_size, resolved_world)
        else:
            resolved_ga = grad_accum_steps

    resolved_val_every = (
        val_eval_every if val_eval_every is not None else default_val_eval_every(tc.num_steps)
    )
    resolved_ckpt_every = (
        temporary_checkpoint_every
        if temporary_checkpoint_every is not None
        else default_checkpoint_every(tc.num_steps)
    )

    guard_tag = f"-lr{format_multiplier_slug(lr_guard_multiplier)}x" if is_lr_guard else ""
    ext_tag = "-ext" if is_batch_extension else ""
    base_id = f"{slice_def.slice_id}-b{batch_size}{guard_tag}{ext_tag}"
    run_id = f"{base_id}-{run_suffix}" if run_suffix else base_id
    wandb_run_id = f"{PINNED_WANDB_PREFIX}-{run_id}"
    ckpt_root = f"{tmp_root.rstrip('/')}/ckpts/{run_id}"

    return CriticalBatchRunSpec(
        run_id=run_id,
        slice_id=slice_def.slice_id,
        slice_index=slice_def.slice_index,
        slice_label=slice_def.label,
        is_smoke=False,
        is_lr_guard=is_lr_guard,
        is_batch_extension=is_batch_extension,
        lr_guard_multiplier=float(lr_guard_multiplier),
        hidden_size=HIDDEN_SIZE,
        seq_len=SEQ_LEN,
        tokens=tc.tokens,
        target_flops=tc.target_flops,
        global_batch_size=tc.batch_size,
        total_steps=tc.num_steps,
        warmup_steps=tc.warmup_steps,
        decay_steps=tc.decay_steps,
        slice_lr_multiplier=slice_def.lr_multiplier,
        lr_coeff=heuristic.lr_coeff,
        muonh_lr=tc.muonh_lr,
        adam_lr=tc.adam_lr,
        beta1=tc.beta1,
        beta2=tc.beta2,
        epsilon=tc.epsilon,
        muon_momentum=tc.muon_momentum,
        init_scale_mult=heuristic.init_scale_mult,
        max_grad_norm=PINNED_MAX_GRAD_NORM,
        world_size=resolved_world,
        grad_accum_steps=resolved_ga,
        ep=1,
        cp=1,
        activation_checkpointing=False,
        seed=PINNED_TRAIN_SEED,
        repeat_weight=PINNED_REPEAT_WEIGHT,
        data_prefix=PINNED_TRAIN_DATA_PREFIX,
        val_data_prefix=PINNED_VAL_DATA_PREFIX,
        val_mask_prob=PINNED_MASK_PROB,
        val_eval_every=resolved_val_every,
        val_batch_size=DEFAULT_VAL_BATCH_SIZE,
        val_max_windows_per_stratum=None,
        lr_diag_probe_windows=None,
        temporary_checkpoint_root=ckpt_root,
        temporary_checkpoint_every=resolved_ckpt_every,
        temporary_checkpoint_keep=2,
        wandb_run_id=wandb_run_id,
        enable_wandb=enable_wandb,
    )


def build_production_grid(
    *,
    tmp_root: str = PINNED_TMP_ROOT,
    slice3_large_batch_world_size: int = 32,
    val_eval_every: int | None = None,
    temporary_checkpoint_every: int | None = None,
    run_suffix: str = "",
) -> list[CriticalBatchRunSpec]:
    """Build all 12 pinned core WSD run specs in slice and batch-size order."""
    specs: list[CriticalBatchRunSpec] = []
    for sdef in SLICE_DEFINITIONS:
        for alloc in sdef.allocations:
            ws = alloc.world_size
            if sdef.slice_id == "s3" and alloc.batch_size >= 1024:
                ws = slice3_large_batch_world_size
            specs.append(
                build_slice_run_spec(
                    sdef,
                    batch_size=alloc.batch_size,
                    world_size=ws,
                    tmp_root=tmp_root,
                    val_eval_every=val_eval_every,
                    temporary_checkpoint_every=temporary_checkpoint_every,
                    run_suffix=run_suffix,
                )
            )
    return specs


def build_lr_guard_spec(
    slice_id: str,
    *,
    batch_size: int | None = None,
    lr_guard_multiplier: float = DEFAULT_GUARD_LR_MULTIPLIER,
    world_size: int | None = None,
    tmp_root: str = PINNED_TMP_ROOT,
    val_eval_every: int | None = None,
    temporary_checkpoint_every: int | None = None,
    run_suffix: str = "",
) -> CriticalBatchRunSpec:
    """Build one targeted 0.7x LR guard run spec (defaulting to the slice top batch size)."""
    sdef = SLICE_BY_ID[slice_id]
    resolved_batch = batch_size if batch_size is not None else max(sdef.batch_sizes)
    return build_slice_run_spec(
        sdef,
        batch_size=resolved_batch,
        lr_guard_multiplier=lr_guard_multiplier,
        world_size=world_size,
        tmp_root=tmp_root,
        val_eval_every=val_eval_every,
        temporary_checkpoint_every=temporary_checkpoint_every,
        run_suffix=run_suffix,
    )


def build_batch_extension_spec(
    slice_id: str = "s3",
    *,
    batch_size: int = 4096,
    world_size: int = 64,
    tmp_root: str = PINNED_TMP_ROOT,
    val_eval_every: int | None = None,
    temporary_checkpoint_every: int | None = None,
    run_suffix: str = "",
) -> CriticalBatchRunSpec:
    """Build an optional batch-size extension spec (for example B=4096 on Slice 3)."""
    sdef = SLICE_BY_ID[slice_id]
    return build_slice_run_spec(
        sdef,
        batch_size=batch_size,
        world_size=world_size,
        tmp_root=tmp_root,
        val_eval_every=val_eval_every,
        temporary_checkpoint_every=temporary_checkpoint_every,
        run_suffix=run_suffix,
        is_batch_extension=True,
    )


def build_smoke_spec(
    *,
    run_suffix: str = "r1",
    world_size: int = 8,
    global_batch_size: int = 64,
    grad_accum_steps: int = 1,
    total_steps: int = 20,
    val_eval_every: int = 0,
    tmp_root: str = PINNED_TMP_ROOT,
    val_max_windows_per_stratum: int | None = None,
    lr_diag_probe_windows: int | None = None,
    enable_wandb: bool = True,
    verify_wandb_history: bool = True,
) -> CriticalBatchRunSpec:
    """Build a short disposable 8x H100 smoke spec exercising all production code paths."""
    sdef = SLICE_BY_ID["s1"]
    heuristic = build_slice_heuristic(sdef)
    rec = heuristic.recommend(
        hidden_size=HIDDEN_SIZE,
        tokens=sdef.tokens,
        batch_size=global_batch_size,
        seq_len=SEQ_LEN,
    )
    tc = rec.train_config
    warmup_steps = max(1, round(total_steps * 0.10))
    decay_steps = max(2, round(total_steps * 0.20))
    run_id = f"smoke-d512-w{world_size}-{run_suffix}"
    wandb_run_id = f"{PINNED_WANDB_PREFIX}-{run_id}"
    ckpt_root = f"{tmp_root.rstrip('/')}/smoke-ckpts/{run_id}"

    return CriticalBatchRunSpec(
        run_id=run_id,
        slice_id="smoke",
        slice_index=0,
        slice_label="smoke",
        is_smoke=True,
        is_lr_guard=False,
        is_batch_extension=False,
        lr_guard_multiplier=1.0,
        hidden_size=HIDDEN_SIZE,
        seq_len=SEQ_LEN,
        tokens=float(total_steps * global_batch_size * SEQ_LEN),
        target_flops=float(
            total_steps * global_batch_size * SEQ_LEN * rec.flop_breakdown.train_flops_per_token
        ),
        global_batch_size=global_batch_size,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        slice_lr_multiplier=sdef.lr_multiplier,
        lr_coeff=heuristic.lr_coeff,
        muonh_lr=tc.muonh_lr,
        adam_lr=tc.adam_lr,
        beta1=tc.beta1,
        beta2=tc.beta2,
        epsilon=tc.epsilon,
        muon_momentum=tc.muon_momentum,
        init_scale_mult=heuristic.init_scale_mult,
        max_grad_norm=PINNED_MAX_GRAD_NORM,
        world_size=world_size,
        grad_accum_steps=grad_accum_steps,
        ep=1,
        cp=1,
        activation_checkpointing=False,
        seed=PINNED_TRAIN_SEED,
        repeat_weight=PINNED_REPEAT_WEIGHT,
        data_prefix=PINNED_TRAIN_DATA_PREFIX,
        val_data_prefix=PINNED_VAL_DATA_PREFIX,
        val_mask_prob=PINNED_MASK_PROB,
        val_eval_every=val_eval_every,
        val_batch_size=DEFAULT_VAL_BATCH_SIZE,
        val_max_windows_per_stratum=val_max_windows_per_stratum,
        lr_diag_probe_windows=lr_diag_probe_windows,
        temporary_checkpoint_root=ckpt_root,
        temporary_checkpoint_every=max(1, total_steps // 2),
        temporary_checkpoint_keep=2,
        wandb_run_id=wandb_run_id,
        enable_wandb=enable_wandb,
        verify_wandb_history=verify_wandb_history,
    )
