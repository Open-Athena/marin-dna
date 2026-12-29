"""Pinned experiment grid and run specifications for Issue #653."""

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
    ValidationConfig,
)

HIDDEN_SIZE = 512
SEQ_LEN = 8192
BASE_LR_COEFF = 0.532888
LR_MULTIPLIER = 1.5
SCALED_LR_COEFF = round(BASE_LR_COEFF * LR_MULTIPLIER, 6)  # 0.799332

PINNED_TRAIN_DATA_PREFIX = PINNED_PHASE1_DATA_PREFIX
PINNED_VAL_DATA_PREFIX = PINNED_DECONTAM_VAL_PREFIX
PINNED_TRAIN_SEED = 42
PINNED_VAL_SEED = 2026
PINNED_MASK_PROB = 0.15
PINNED_REPEAT_WEIGHT = DEFAULT_SOFTMASK_REPEAT_WEIGHT
PINNED_MAX_GRAD_NORM = 1.0

PINNED_WANDB_ENTITY = "eric-czech"
PINNED_WANDB_PROJECT = "marin-dna-2"
PINNED_WANDB_PREFIX = "mdna-exp653"
PINNED_TMP_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp653"
PINNED_PROD_BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp653/bus-prod"
PILOT_PAIRED_NOISE_FLOOR_MNATS = 0.87

DEFAULT_TEMPORARY_CHECKPOINT_EVERY = 1500
DEFAULT_VAL_EVAL_EVERY = 2000
DEFAULT_VAL_BATCH_SIZE = 8


@dataclass(frozen=True)
class SliceDefinition:
    """Definition of one batch-size slice in the Issue #653 grid."""

    slice_id: str
    slice_index: int
    tokens: float
    batch_size: int
    beta2_grid: tuple[float, ...]
    default_world_size: int
    default_grad_accum_steps: int


SLICE_DEFINITIONS: tuple[SliceDefinition, ...] = (
    SliceDefinition(
        slice_id="s1",
        slice_index=1,
        tokens=41.2e9,
        batch_size=512,
        beta2_grid=(0.85, 0.90, 0.95, 0.98, 0.99),
        default_world_size=16,
        default_grad_accum_steps=4,
    ),
    SliceDefinition(
        slice_id="s2",
        slice_index=2,
        tokens=82.4e9,
        batch_size=1024,
        beta2_grid=(0.85, 0.90, 0.95, 0.98, 0.99),
        default_world_size=32,
        default_grad_accum_steps=4,
    ),
    SliceDefinition(
        slice_id="s3",
        slice_index=3,
        tokens=123.5e9,
        batch_size=2048,
        beta2_grid=(0.90, 0.95, 0.98),
        default_world_size=32,
        default_grad_accum_steps=8,
    ),
)

SLICE_BY_ID: dict[str, SliceDefinition] = {s.slice_id: s for s in SLICE_DEFINITIONS}


def beta2_half_life_steps(beta2: float) -> float:
    """Return Adam second-moment half-life in steps: -ln(2) / ln(beta2)."""
    if not (0.0 < beta2 < 1.0):
        raise ValueError(f"beta2 must be in (0, 1), got {beta2!r}")
    return -math.log(2.0) / math.log(beta2)


def format_beta2_slug(beta2: float) -> str:
    """Format a beta2 scalar into a deterministic URL/filename-safe token."""
    text = f"{beta2:.4f}".rstrip("0").rstrip(".")
    if "." not in text:
        text = f"{text}.0"
    return text.replace(".", "p")


def build_reference_heuristic() -> ScalingHeuristic:
    """Return the pinned 1.5x-LR WSD ScalingHeuristic used across all Issue #653 runs."""
    return ScalingHeuristic(
        lr_coeff=SCALED_LR_COEFF,
        lr_schedule="wsd",
        decay_fraction=DEFAULT_WSD_DECAY_FRACTION,
    )


@dataclass(frozen=True)
class CalibrationRunSpec:
    """Complete deterministic specification for one Issue #653 calibration run."""

    run_id: str
    slice_id: str
    slice_index: int
    is_smoke: bool
    is_boundary_extension: bool

    hidden_size: int
    seq_len: int
    tokens: float
    target_flops: float
    global_batch_size: int
    total_steps: int
    warmup_steps: int
    decay_steps: int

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
    val_eval_seed: int
    val_mask_prob: float
    val_eval_every: int
    val_batch_size: int
    val_max_windows_per_stratum: int | None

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
                f"Issue #653 requires pure FSDP2 DP (ep=1, cp=1), got ep={self.ep}, cp={self.cp}"
            )
        if self.activation_checkpointing:
            raise ValueError("Issue #653 pins activation_checkpointing=False")
        denom = self.world_size * self.grad_accum_steps
        if self.global_batch_size % denom != 0:
            raise ValueError(
                f"global_batch_size ({self.global_batch_size}) must be divisible by "
                f"world_size * grad_accum_steps ({self.world_size} * {self.grad_accum_steps})"
            )
        if "/tmp/ttl=1d/" not in self.temporary_checkpoint_root:
            raise ValueError(
                "temporary_checkpoint_root must live under tmp/ttl=1d/, "
                f"got {self.temporary_checkpoint_root!r}"
            )

    @property
    def microbatch_size(self) -> int:
        return self.global_batch_size // (self.world_size * self.grad_accum_steps)

    @property
    def half_life_steps(self) -> float:
        return beta2_half_life_steps(self.beta2)

    def build_model_spec(self) -> BiMamba2MoeSpec:
        return build_reference_heuristic().build_model_spec(self.hidden_size)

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
        return ValidationConfig(
            data_prefix=self.val_data_prefix,
            eval_seed=self.val_eval_seed,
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
        return LrDiagnosticConfig()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CalibrationRunSpec:
        return cls(**payload)


def build_slice_run_spec(
    slice_def: SliceDefinition,
    *,
    beta2: float,
    world_size: int | None = None,
    grad_accum_steps: int | None = None,
    tmp_root: str = PINNED_TMP_ROOT,
    val_eval_every: int = DEFAULT_VAL_EVAL_EVERY,
    temporary_checkpoint_every: int = DEFAULT_TEMPORARY_CHECKPOINT_EVERY,
    run_suffix: str = "",
    is_boundary_extension: bool = False,
    enable_wandb: bool = True,
) -> CalibrationRunSpec:
    """Build one pinned production or boundary-extension CalibrationRunSpec."""
    heuristic = build_reference_heuristic()
    rec = heuristic.recommend(
        hidden_size=HIDDEN_SIZE,
        tokens=slice_def.tokens,
        batch_size=slice_def.batch_size,
        seq_len=SEQ_LEN,
    )
    tc = rec.train_config
    assert tc.decay_steps is not None

    resolved_world = world_size if world_size is not None else slice_def.default_world_size
    if grad_accum_steps is not None:
        resolved_ga = grad_accum_steps
    elif resolved_world == slice_def.default_world_size:
        resolved_ga = slice_def.default_grad_accum_steps
    else:
        # Keep microbatch <= 8 across multi-node allocations (e.g., 64 GPUs -> microbatch=8, ga=4).
        min_ga = math.ceil(slice_def.batch_size / (resolved_world * 8))
        resolved_ga = max(1, min_ga)

    b2_slug = format_beta2_slug(beta2)
    ext_tag = "-ext" if is_boundary_extension else ""
    base_id = f"{slice_def.slice_id}-b{slice_def.batch_size}-b2-{b2_slug}{ext_tag}"
    run_id = f"{base_id}-{run_suffix}" if run_suffix else base_id
    wandb_run_id = f"{PINNED_WANDB_PREFIX}-{run_id}"
    ckpt_root = f"{tmp_root.rstrip('/')}/ckpts/{run_id}"

    return CalibrationRunSpec(
        run_id=run_id,
        slice_id=slice_def.slice_id,
        slice_index=slice_def.slice_index,
        is_smoke=False,
        is_boundary_extension=is_boundary_extension,
        hidden_size=HIDDEN_SIZE,
        seq_len=SEQ_LEN,
        tokens=tc.tokens,
        target_flops=tc.target_flops,
        global_batch_size=tc.batch_size,
        total_steps=tc.num_steps,
        warmup_steps=tc.warmup_steps,
        decay_steps=tc.decay_steps,
        muonh_lr=tc.muonh_lr,
        adam_lr=tc.adam_lr,
        beta1=tc.beta1,
        beta2=float(beta2),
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
        val_eval_seed=PINNED_VAL_SEED,
        val_mask_prob=PINNED_MASK_PROB,
        val_eval_every=val_eval_every,
        val_batch_size=DEFAULT_VAL_BATCH_SIZE,
        val_max_windows_per_stratum=None,
        temporary_checkpoint_root=ckpt_root,
        temporary_checkpoint_every=temporary_checkpoint_every,
        temporary_checkpoint_keep=2,
        wandb_run_id=wandb_run_id,
        enable_wandb=enable_wandb,
    )


def build_production_grid(
    *,
    tmp_root: str = PINNED_TMP_ROOT,
    slice3_world_size: int = 32,
    val_eval_every: int = DEFAULT_VAL_EVAL_EVERY,
    temporary_checkpoint_every: int = DEFAULT_TEMPORARY_CHECKPOINT_EVERY,
    run_suffix: str = "",
) -> list[CalibrationRunSpec]:
    """Build all 13 pinned production calibration run specs in slice order."""
    specs: list[CalibrationRunSpec] = []
    for sdef in SLICE_DEFINITIONS:
        ws = slice3_world_size if sdef.slice_id == "s3" else sdef.default_world_size
        for b2 in sdef.beta2_grid:
            specs.append(
                build_slice_run_spec(
                    sdef,
                    beta2=b2,
                    world_size=ws,
                    tmp_root=tmp_root,
                    val_eval_every=val_eval_every,
                    temporary_checkpoint_every=temporary_checkpoint_every,
                    run_suffix=run_suffix,
                )
            )
    return specs


def build_smoke_spec(
    *,
    run_suffix: str = "r1",
    world_size: int = 8,
    global_batch_size: int | None = None,
    grad_accum_steps: int = 4,
    total_steps: int = 20,
    beta2: float = 0.95,
    tmp_root: str = PINNED_TMP_ROOT,
    val_max_windows_per_stratum: int | None = None,
    enable_wandb: bool = True,
    verify_wandb_history: bool = True,
) -> CalibrationRunSpec:
    """Build a short disposable GPU smoke-test spec exercising all production code paths."""
    resolved_gbs = global_batch_size if global_batch_size is not None else world_size * 8 * grad_accum_steps
    heuristic = build_reference_heuristic()
    # Use Slice 1 LR/epsilon scale so optimizer numerics match production regime.
    rec = heuristic.recommend(
        hidden_size=HIDDEN_SIZE,
        tokens=SLICE_DEFINITIONS[0].tokens,
        batch_size=SLICE_DEFINITIONS[0].batch_size,
        seq_len=SEQ_LEN,
    )
    tc = rec.train_config
    warmup_steps = max(1, round(total_steps * 0.10))
    decay_steps = max(2, round(total_steps * 0.20))
    run_id = f"smoke-d512-w{world_size}-{run_suffix}"
    wandb_run_id = f"{PINNED_WANDB_PREFIX}-{run_id}"
    ckpt_root = f"{tmp_root.rstrip('/')}/smoke-ckpts/{run_id}"

    return CalibrationRunSpec(
        run_id=run_id,
        slice_id="smoke",
        slice_index=0,
        is_smoke=True,
        is_boundary_extension=False,
        hidden_size=HIDDEN_SIZE,
        seq_len=SEQ_LEN,
        tokens=float(total_steps * resolved_gbs * SEQ_LEN),
        target_flops=float(total_steps * resolved_gbs * SEQ_LEN * rec.flop_breakdown.train_flops_per_token),
        global_batch_size=resolved_gbs,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        muonh_lr=tc.muonh_lr,
        adam_lr=tc.adam_lr,
        beta1=tc.beta1,
        beta2=float(beta2),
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
        val_eval_seed=PINNED_VAL_SEED,
        val_mask_prob=PINNED_MASK_PROB,
        val_eval_every=0,
        val_batch_size=DEFAULT_VAL_BATCH_SIZE,
        val_max_windows_per_stratum=val_max_windows_per_stratum,
        temporary_checkpoint_root=ckpt_root,
        temporary_checkpoint_every=max(1, total_steps // 2),
        temporary_checkpoint_keep=2,
        wandb_run_id=wandb_run_id,
        enable_wandb=enable_wandb,
        verify_wandb_history=verify_wandb_history,
    )
