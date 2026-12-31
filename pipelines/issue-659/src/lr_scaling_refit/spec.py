"""Pinned experiment grid, 60-job manifest, and smoke specs for Issue #659."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from marin_dna.models.bimamba_moe.scaling import DEFAULT_SEQ_LEN, ScalingHeuristic
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.checkpoint_config import CheckpointConfig
from marin_dna.training.lr_schedule import (
    LrDiagnosticConfig,
    LrScheduleConfig,
    LrScheduleKind,
    MergeWindowConfig,
)
from marin_dna.training.optimizer_config import HyperballOptimizerConfig, OptimizerKind
from marin_dna.training.validation_config import (
    DEFAULT_SOFTMASK_REPEAT_WEIGHT,
    PINNED_DECONTAM_VAL_PREFIX,
    ValidationConfig,
)

PINNED_DATA_PREFIX = "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-8k-v1"
PINNED_VAL_PREFIX = PINNED_DECONTAM_VAL_PREFIX
PINNED_TMP_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp659"
PINNED_SMOKE_TMP_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp659-smoke"
PINNED_PROD_BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp659/bus-prod"
PINNED_SMOKE_BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp659-smoke/bus-smoke"

WANDB_ENTITY = "eric-czech"
WANDB_PROJECT = "marin-dna-2"
WANDB_RUN_PREFIX = "mdna-exp659-"

TRAIN_SEED = 42
MASK_PROB = 0.15
REPEAT_WEIGHT = DEFAULT_SOFTMASK_REPEAT_WEIGHT
MAX_GRAD_NORM = 1.0

WORKING_CENTER_REF_TOKENS = 4.0e9
WORKING_CENTER_REF_DIM = 512.0
WORKING_CENTER_TOKENS_EXP = 0.17
WORKING_CENTER_DIM_EXP = -0.17

BRACKET_MULTIPLIERS: tuple[float, ...] = (0.45, 0.75, 1.25, 2.10)
WSM_BRANCH_MULTIPLIERS: tuple[float, ...] = (0.45, 0.75, 1.25)
BOUNDARY_LOW_MULTIPLIER = 0.27
BOUNDARY_HIGH_MULTIPLIER = 3.50
ADAM_RATIO_MULTIPLIERS: tuple[float, ...] = (0.50, 2.00)

WSM_MERGE_WINDOW_NAME = "wsm20"
WSM_TARGET_SNAPSHOTS = 20

ADAM_RATIO_CELL_ID = "d768_t48b"


# Pre-sweep post-#658 baseline LR parameters (preserved so Issue #659 manifest & analysis stay reproducible
# after ScalingHeuristic defaults are updated).
BASELINE_658_LR_COEFF = 0.532888
BASELINE_658_LR_TOKENS_EXP = -0.5
BASELINE_658_LR_TPB_EXP = 0.5
BASELINE_658_LR_DIM_EXP = 0.0


def baseline_658_heuristic(*, init_scale_mult: float | None = None) -> ScalingHeuristic:
    """Return the pinned pre-sweep (#658) ScalingHeuristic baseline."""
    kwargs: dict[str, Any] = {
        "lr_coeff": BASELINE_658_LR_COEFF,
        "lr_tokens_exp": BASELINE_658_LR_TOKENS_EXP,
        "lr_tpb_exp": BASELINE_658_LR_TPB_EXP,
        "lr_dim_exp": BASELINE_658_LR_DIM_EXP,
    }
    if init_scale_mult is not None:
        kwargs["init_scale_mult"] = init_scale_mult
    return ScalingHeuristic(**kwargs)


class RunKind(StrEnum):
    """Category of run inside the Issue #659 sweep."""

    CORE_WSD = "core_wsd"
    ORTHO_B_WSD = "ortho_b_wsd"
    WSM_BRANCH = "wsm_branch"
    ADAM_RATIO = "adam_ratio"
    BOUNDARY_EXT = "boundary_ext"
    SMOKE_WSD = "smoke_wsd"
    SMOKE_WSM = "smoke_wsm"
    SMOKE_EP8 = "smoke_ep8"


def format_multiplier_tag(mult: float) -> str:
    """Format a positive multiplier cleanly as a deterministic run-ID token."""
    return f"m{mult:.2f}".replace(".", "p")


def working_center_multiplier(*, tokens: float, hidden_size: int) -> float:
    """Compute pre-registered working center shift m = (T / 4B)^0.17 * (d / 512)^(-0.17)."""
    return float(
        ((tokens / WORKING_CENTER_REF_TOKENS) ** WORKING_CENTER_TOKENS_EXP)
        * ((hidden_size / WORKING_CENTER_REF_DIM) ** WORKING_CENTER_DIM_EXP)
    )


def compute_wsm_snapshot_every(
    window_steps: int, *, target_snapshots: int = WSM_TARGET_SNAPSHOTS
) -> int:
    """Compute snapshot cadence yielding ~20-21 snapshots strictly inside (decay_start, total_steps]."""
    if window_steps < 1:
        raise ValueError(f"window_steps must be >= 1, got {window_steps}")
    if target_snapshots < 1:
        raise ValueError(f"target_snapshots must be >= 1, got {target_snapshots}")
    return max(1, window_steps // target_snapshots)


@dataclass(frozen=True)
class CellDefinition:
    """One (width, horizon, batch) cell in the 13-cell Issue #659 design."""

    cell_id: str
    hidden_size: int
    tokens: float
    batch_size_override: int | None
    is_ortho_b: bool
    is_held_out_width: bool
    ep: int
    world_size: int
    microbatch_size: int
    grad_accum_steps: int
    has_wsm_branch: bool
    has_adam_ratio_check: bool
    schedule_tier: int
    estimated_gpu_hours_per_run: float
    temporary_checkpoint_every: int
    timeout_seconds: int


PRODUCTION_CELLS: tuple[CellDefinition, ...] = (
    # Width 384 (EP = 1)
    CellDefinition(
        cell_id="d384_t8b",
        hidden_size=384,
        tokens=8.0e9,
        batch_size_override=None,
        is_ortho_b=False,
        is_held_out_width=False,
        ep=1,
        world_size=8,
        microbatch_size=8,
        grad_accum_steps=1,
        has_wsm_branch=False,
        has_adam_ratio_check=False,
        schedule_tier=3,
        estimated_gpu_hours_per_run=2.8,
        temporary_checkpoint_every=5000,
        timeout_seconds=7200,
    ),
    CellDefinition(
        cell_id="d384_t24b",
        hidden_size=384,
        tokens=24.0e9,
        batch_size_override=None,
        is_ortho_b=False,
        is_held_out_width=False,
        ep=1,
        world_size=16,
        microbatch_size=12,
        grad_accum_steps=1,
        has_wsm_branch=False,
        has_adam_ratio_check=False,
        schedule_tier=3,
        estimated_gpu_hours_per_run=8.4,
        temporary_checkpoint_every=5000,
        timeout_seconds=7200,
    ),
    CellDefinition(
        cell_id="d384_t64b",
        hidden_size=384,
        tokens=64.0e9,
        batch_size_override=None,
        is_ortho_b=False,
        is_held_out_width=False,
        ep=1,
        world_size=16,
        microbatch_size=12,
        grad_accum_steps=2,
        has_wsm_branch=False,
        has_adam_ratio_check=False,
        schedule_tier=3,
        estimated_gpu_hours_per_run=22.4,
        temporary_checkpoint_every=3000,
        timeout_seconds=14400,
    ),
    CellDefinition(
        cell_id="d384_t64b_ob",
        hidden_size=384,
        tokens=64.0e9,
        batch_size_override=128,
        is_ortho_b=True,
        is_held_out_width=False,
        ep=1,
        world_size=16,
        microbatch_size=8,
        grad_accum_steps=1,
        has_wsm_branch=False,
        has_adam_ratio_check=False,
        schedule_tier=2,
        estimated_gpu_hours_per_run=25.6,
        temporary_checkpoint_every=5000,
        timeout_seconds=18000,
    ),
    # Width 512 (EP = 1)
    CellDefinition(
        cell_id="d512_t16b",
        hidden_size=512,
        tokens=16.0e9,
        batch_size_override=None,
        is_ortho_b=False,
        is_held_out_width=False,
        ep=1,
        world_size=16,
        microbatch_size=8,
        grad_accum_steps=1,
        has_wsm_branch=False,
        has_adam_ratio_check=False,
        schedule_tier=3,
        estimated_gpu_hours_per_run=9.6,
        temporary_checkpoint_every=5000,
        timeout_seconds=10800,
    ),
    CellDefinition(
        cell_id="d512_t64b",
        hidden_size=512,
        tokens=64.0e9,
        batch_size_override=None,
        is_ortho_b=False,
        is_held_out_width=False,
        ep=1,
        world_size=16,
        microbatch_size=12,
        grad_accum_steps=2,
        has_wsm_branch=True,
        has_adam_ratio_check=False,
        schedule_tier=1,
        estimated_gpu_hours_per_run=38.4,
        temporary_checkpoint_every=2500,
        timeout_seconds=21600,
    ),
    CellDefinition(
        cell_id="d512_t256b",
        hidden_size=512,
        tokens=256.0e9,
        batch_size_override=None,
        is_ortho_b=False,
        is_held_out_width=False,
        ep=1,
        world_size=32,
        microbatch_size=12,
        grad_accum_steps=2,
        has_wsm_branch=False,
        has_adam_ratio_check=False,
        schedule_tier=1,
        estimated_gpu_hours_per_run=160.0,
        temporary_checkpoint_every=2500,
        timeout_seconds=36000,
    ),
    CellDefinition(
        cell_id="d512_t64b_ob",
        hidden_size=512,
        tokens=64.0e9,
        batch_size_override=128,
        is_ortho_b=True,
        is_held_out_width=False,
        ep=1,
        world_size=16,
        microbatch_size=8,
        grad_accum_steps=1,
        has_wsm_branch=False,
        has_adam_ratio_check=False,
        schedule_tier=2,
        estimated_gpu_hours_per_run=44.0,
        temporary_checkpoint_every=5000,
        timeout_seconds=25200,
    ),
    # Width 768 (EP = 1)
    CellDefinition(
        cell_id="d768_t16b",
        hidden_size=768,
        tokens=16.0e9,
        batch_size_override=None,
        is_ortho_b=False,
        is_held_out_width=False,
        ep=1,
        world_size=16,
        microbatch_size=8,
        grad_accum_steps=1,
        has_wsm_branch=False,
        has_adam_ratio_check=False,
        schedule_tier=2,
        estimated_gpu_hours_per_run=24.0,
        temporary_checkpoint_every=3000,
        timeout_seconds=14400,
    ),
    CellDefinition(
        cell_id="d768_t48b",
        hidden_size=768,
        tokens=48.0e9,
        batch_size_override=None,
        is_ortho_b=False,
        is_held_out_width=False,
        ep=1,
        world_size=16,
        microbatch_size=10,
        grad_accum_steps=2,
        has_wsm_branch=False,
        has_adam_ratio_check=True,
        schedule_tier=1,
        estimated_gpu_hours_per_run=68.5,
        temporary_checkpoint_every=2500,
        timeout_seconds=28800,
    ),
    CellDefinition(
        cell_id="d768_t128b",
        hidden_size=768,
        tokens=128.0e9,
        batch_size_override=None,
        is_ortho_b=False,
        is_held_out_width=False,
        ep=1,
        world_size=32,
        microbatch_size=8,
        grad_accum_steps=2,
        has_wsm_branch=True,
        has_adam_ratio_check=False,
        schedule_tier=1,
        estimated_gpu_hours_per_run=186.5,
        temporary_checkpoint_every=2000,
        timeout_seconds=39600,
    ),
    # Width 1,024 (EP = 8, held-out width)
    CellDefinition(
        cell_id="d1024_t32b",
        hidden_size=1024,
        tokens=32.0e9,
        batch_size_override=None,
        is_ortho_b=False,
        is_held_out_width=True,
        ep=8,
        world_size=32,
        microbatch_size=4,
        grad_accum_steps=2,
        has_wsm_branch=False,
        has_adam_ratio_check=False,
        schedule_tier=2,
        estimated_gpu_hours_per_run=89.6,
        temporary_checkpoint_every=2000,
        timeout_seconds=25200,
    ),
    CellDefinition(
        cell_id="d1024_t64b",
        hidden_size=1024,
        tokens=64.0e9,
        batch_size_override=None,
        is_ortho_b=False,
        is_held_out_width=True,
        ep=8,
        world_size=32,
        microbatch_size=4,
        grad_accum_steps=3,
        has_wsm_branch=False,
        has_adam_ratio_check=False,
        schedule_tier=1,
        estimated_gpu_hours_per_run=178.1,
        temporary_checkpoint_every=2000,
        timeout_seconds=39600,
    ),
)

CELLS_BY_ID: dict[str, CellDefinition] = {c.cell_id: c for c in PRODUCTION_CELLS}


@dataclass(frozen=True)
class LrSweepRunSpec:
    """Self-describing serialized run specification for one Issue #659 Iris GPU job."""

    run_id: str
    cell_id: str
    run_kind: str
    hidden_size: int
    tokens: float
    total_params: int
    active_params: int
    tokens_per_total_param: float
    is_ortho_b: bool
    is_held_out_width: bool
    seq_len: int
    global_batch_size: int
    tokens_per_batch: int
    world_size: int
    ep: int
    microbatch_size: int
    grad_accum_steps: int
    total_steps: int
    warmup_steps: int
    lr_schedule: str
    decay_steps: int | None
    decay_start_step: int | None
    wsm_window_steps: int | None
    wsm_snapshot_every: int | None
    baseline_muonh_lr: float
    working_center_mult: float
    working_center_muonh_lr: float
    lr_multiplier: float
    muonh_lr: float
    adam_ratio_multiplier: float
    adam_to_muon_ratio: float
    adam_lr: float
    beta1: float
    beta2: float
    epsilon: float
    muon_momentum: float
    init_scale_mult: float
    max_grad_norm: float
    seed: int
    repeat_weight: float
    activation_checkpointing: bool
    data_prefix: str
    val_prefix: str
    val_batch_size: int
    val_eval_every: int
    val_max_windows_per_stratum: int | None
    temporary_checkpoint_root: str | None
    temporary_checkpoint_every: int
    temporary_checkpoint_keep: int
    branch80_checkpoint_root: str | None
    branch80_checkpoint_step: int | None
    init_from_checkpoint: str | None
    parent_run_id: str | None
    schedule_tier: int
    estimated_gpu_hours: float
    timeout_seconds: int
    enable_wandb: bool
    wandb_entity: str
    wandb_project: str
    wandb_run_id: str
    require_pinned_export: bool = True
    record_replay_fingerprints: bool = False
    is_smoke: bool = False

    def __post_init__(self) -> None:
        if self.world_size * self.microbatch_size * self.grad_accum_steps != self.global_batch_size:
            raise ValueError(
                f"Layout mismatch on {self.run_id}: world_size({self.world_size}) * "
                f"mb({self.microbatch_size}) * ga({self.grad_accum_steps}) != "
                f"global_batch_size({self.global_batch_size})"
            )
        if self.tokens_per_batch != self.global_batch_size * self.seq_len:
            raise ValueError(
                f"tokens_per_batch mismatch on {self.run_id}: {self.tokens_per_batch} != "
                f"{self.global_batch_size * self.seq_len}"
            )
        if self.lr_schedule not in ("wsd", "wsm"):
            raise ValueError(f"Unsupported lr_schedule={self.lr_schedule!r}")
        if self.lr_schedule == "wsd" and (self.decay_steps is None or self.decay_steps < 1):
            raise ValueError(f"WSD run {self.run_id} requires decay_steps >= 1")
        if self.lr_schedule == "wsm" and (
            self.wsm_window_steps is None or self.wsm_snapshot_every is None
        ):
            raise ValueError(
                f"WSM run {self.run_id} requires wsm_window_steps and wsm_snapshot_every"
            )
        if not self.wandb_run_id.startswith(WANDB_RUN_PREFIX):
            raise ValueError(
                f"W&B run ID must start with {WANDB_RUN_PREFIX!r}, got {self.wandb_run_id!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LrSweepRunSpec:
        return cls(**raw)

    def build_model_spec(self) -> BiMamba2MoeSpec:
        heuristic = baseline_658_heuristic(init_scale_mult=self.init_scale_mult)
        return heuristic.build_model_spec(self.hidden_size)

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
        if self.lr_schedule == "wsm":
            return LrScheduleConfig(
                kind=LrScheduleKind.WSM,
                warmup_steps=self.warmup_steps,
                decay_steps=None,
            )
        return LrScheduleConfig(
            kind=LrScheduleKind.WSD,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
        )

    def build_merge_windows(self) -> tuple[MergeWindowConfig, ...]:
        if self.lr_schedule != "wsm":
            return ()
        assert self.wsm_window_steps is not None
        assert self.wsm_snapshot_every is not None
        return (
            MergeWindowConfig(
                name=WSM_MERGE_WINDOW_NAME,
                window_steps=self.wsm_window_steps,
                snapshot_every=self.wsm_snapshot_every,
                target_step=self.total_steps,
            ),
        )

    def build_validation_config(self) -> ValidationConfig:
        return ValidationConfig(
            data_prefix=self.val_prefix,
            mask_prob=MASK_PROB,
            repeat_weight=self.repeat_weight,
            eval_every=self.val_eval_every,
            eval_final=True,
            eval_merged_windows=True,
            max_windows_per_stratum=self.val_max_windows_per_stratum,
            batch_size=self.val_batch_size,
            require_all_phase1_strata=True,
        )

    def build_lr_diagnostic_config(self) -> LrDiagnosticConfig:
        return LrDiagnosticConfig()

    def build_checkpoint_config(self) -> CheckpointConfig:
        return CheckpointConfig(
            temporary_root=self.temporary_checkpoint_root,
            permanent_root=self.branch80_checkpoint_root,
            init_from=self.init_from_checkpoint,
            temporary_every=self.temporary_checkpoint_every,
            temporary_keep=self.temporary_checkpoint_keep,
            permanent_every=self.branch80_checkpoint_step or 0,
            save_final=False,
        )


def _val_batch_size_for_width(hidden_size: int) -> int:
    if hidden_size >= 1024:
        return 4
    return 8


def build_cell_wsd_spec(
    cell: CellDefinition,
    *,
    lr_multiplier: float,
    run_kind: RunKind | None = None,
    save_branch80: bool = False,
    adam_ratio_multiplier: float = 1.0,
    muonh_lr_override: float | None = None,
    run_id_override: str | None = None,
    tmp_root: str = PINNED_TMP_ROOT,
    enable_wandb: bool = True,
) -> LrSweepRunSpec:
    """Build one pinned WSD run spec from ScalingHeuristic.recommend."""
    heuristic = baseline_658_heuristic()
    rec = heuristic.recommend(
        hidden_size=cell.hidden_size,
        tokens=cell.tokens,
        batch_size=cell.batch_size_override,
        seq_len=DEFAULT_SEQ_LEN,
    )
    tc = rec.train_config
    census = rec.flop_breakdown.census
    assert tc.decay_steps is not None

    m_shift = working_center_multiplier(tokens=cell.tokens, hidden_size=cell.hidden_size)
    center_lr = m_shift * tc.muonh_lr
    if muonh_lr_override is not None:
        muonh_lr = float(muonh_lr_override)
        eff_mult = muonh_lr / center_lr
    else:
        muonh_lr = min(heuristic.max_learning_rate, lr_multiplier * center_lr)
        eff_mult = float(lr_multiplier)

    eff_adam_ratio = heuristic.adam_to_muon_ratio * adam_ratio_multiplier
    adam_lr = min(heuristic.max_learning_rate, eff_adam_ratio * muonh_lr)
    decay_start = tc.num_steps - tc.decay_steps

    resolved_kind = run_kind
    if resolved_kind is None:
        resolved_kind = RunKind.ORTHO_B_WSD if cell.is_ortho_b else RunKind.CORE_WSD

    if run_id_override is not None:
        run_id = run_id_override
    else:
        tag = format_multiplier_tag(eff_mult)
        run_id = f"{cell.cell_id}-wsd-{tag}"

    branch80_root = f"{tmp_root.rstrip('/')}/branch80/{run_id}" if save_branch80 else None
    branch80_step = decay_start if save_branch80 else None

    return LrSweepRunSpec(
        run_id=run_id,
        cell_id=cell.cell_id,
        run_kind=resolved_kind.value,
        hidden_size=cell.hidden_size,
        tokens=float(cell.tokens),
        total_params=int(census.total_params),
        active_params=int(census.active_params),
        tokens_per_total_param=float(cell.tokens / census.total_params),
        is_ortho_b=cell.is_ortho_b,
        is_held_out_width=cell.is_held_out_width,
        seq_len=tc.seq_len,
        global_batch_size=tc.batch_size,
        tokens_per_batch=tc.tokens_per_batch,
        world_size=cell.world_size,
        ep=cell.ep,
        microbatch_size=cell.microbatch_size,
        grad_accum_steps=cell.grad_accum_steps,
        total_steps=tc.num_steps,
        warmup_steps=tc.warmup_steps,
        lr_schedule="wsd",
        decay_steps=tc.decay_steps,
        decay_start_step=decay_start,
        wsm_window_steps=None,
        wsm_snapshot_every=None,
        baseline_muonh_lr=float(tc.muonh_lr),
        working_center_mult=m_shift,
        working_center_muonh_lr=center_lr,
        lr_multiplier=eff_mult,
        muonh_lr=muonh_lr,
        adam_ratio_multiplier=float(adam_ratio_multiplier),
        adam_to_muon_ratio=eff_adam_ratio,
        adam_lr=adam_lr,
        beta1=float(tc.beta1),
        beta2=float(tc.beta2),
        epsilon=float(tc.epsilon),
        muon_momentum=float(tc.muon_momentum),
        init_scale_mult=float(heuristic.init_scale_mult),
        max_grad_norm=MAX_GRAD_NORM,
        seed=TRAIN_SEED,
        repeat_weight=REPEAT_WEIGHT,
        activation_checkpointing=False,
        data_prefix=PINNED_DATA_PREFIX,
        val_prefix=PINNED_VAL_PREFIX,
        val_batch_size=_val_batch_size_for_width(cell.hidden_size),
        val_eval_every=0,
        val_max_windows_per_stratum=None,
        temporary_checkpoint_root=f"{tmp_root.rstrip('/')}/ckpt/{run_id}",
        temporary_checkpoint_every=cell.temporary_checkpoint_every,
        temporary_checkpoint_keep=2,
        branch80_checkpoint_root=branch80_root,
        branch80_checkpoint_step=branch80_step,
        init_from_checkpoint=None,
        parent_run_id=None,
        schedule_tier=cell.schedule_tier,
        estimated_gpu_hours=cell.estimated_gpu_hours_per_run,
        timeout_seconds=cell.timeout_seconds,
        enable_wandb=enable_wandb,
        wandb_entity=WANDB_ENTITY,
        wandb_project=WANDB_PROJECT,
        wandb_run_id=f"{WANDB_RUN_PREFIX}{run_id}",
    )


def build_wsm_branch_spec(
    parent: LrSweepRunSpec,
    *,
    tmp_root: str = PINNED_TMP_ROOT,
    enable_wandb: bool = True,
) -> LrSweepRunSpec:
    """Build a 0.8T -> 1.0T constant-LR WSM tail branched from a parent WSD 0.8T checkpoint."""
    if (
        parent.branch80_checkpoint_root is None
        or parent.decay_steps is None
        or parent.decay_start_step is None
    ):
        raise ValueError(f"Parent run {parent.run_id} does not save a 0.8T branch checkpoint")
    tag = format_multiplier_tag(parent.lr_multiplier)
    run_id = f"{parent.cell_id}-wsm-{tag}"
    window_steps = int(parent.decay_steps)
    snapshot_every = compute_wsm_snapshot_every(window_steps)
    return LrSweepRunSpec(
        run_id=run_id,
        cell_id=parent.cell_id,
        run_kind=RunKind.WSM_BRANCH.value,
        hidden_size=parent.hidden_size,
        tokens=parent.tokens,
        total_params=parent.total_params,
        active_params=parent.active_params,
        tokens_per_total_param=parent.tokens_per_total_param,
        is_ortho_b=parent.is_ortho_b,
        is_held_out_width=parent.is_held_out_width,
        seq_len=parent.seq_len,
        global_batch_size=parent.global_batch_size,
        tokens_per_batch=parent.tokens_per_batch,
        world_size=parent.world_size,
        ep=parent.ep,
        microbatch_size=parent.microbatch_size,
        grad_accum_steps=parent.grad_accum_steps,
        total_steps=parent.total_steps,
        warmup_steps=parent.warmup_steps,
        lr_schedule="wsm",
        decay_steps=None,
        decay_start_step=parent.decay_start_step,
        wsm_window_steps=window_steps,
        wsm_snapshot_every=snapshot_every,
        baseline_muonh_lr=parent.baseline_muonh_lr,
        working_center_mult=parent.working_center_mult,
        working_center_muonh_lr=parent.working_center_muonh_lr,
        lr_multiplier=parent.lr_multiplier,
        muonh_lr=parent.muonh_lr,
        adam_ratio_multiplier=parent.adam_ratio_multiplier,
        adam_to_muon_ratio=parent.adam_to_muon_ratio,
        adam_lr=parent.adam_lr,
        beta1=parent.beta1,
        beta2=parent.beta2,
        epsilon=parent.epsilon,
        muon_momentum=parent.muon_momentum,
        init_scale_mult=parent.init_scale_mult,
        max_grad_norm=parent.max_grad_norm,
        seed=parent.seed,
        repeat_weight=parent.repeat_weight,
        activation_checkpointing=parent.activation_checkpointing,
        data_prefix=parent.data_prefix,
        val_prefix=parent.val_prefix,
        val_batch_size=parent.val_batch_size,
        val_eval_every=0,
        val_max_windows_per_stratum=parent.val_max_windows_per_stratum,
        temporary_checkpoint_root=f"{tmp_root.rstrip('/')}/ckpt/{run_id}",
        temporary_checkpoint_every=min(1000, max(1, window_steps // 3)),
        temporary_checkpoint_keep=2,
        branch80_checkpoint_root=None,
        branch80_checkpoint_step=None,
        init_from_checkpoint=parent.branch80_checkpoint_root,
        parent_run_id=parent.run_id,
        schedule_tier=1,
        estimated_gpu_hours=round(0.20 * parent.estimated_gpu_hours, 2),
        timeout_seconds=max(7200, int(0.35 * parent.timeout_seconds)),
        enable_wandb=enable_wandb,
        wandb_entity=WANDB_ENTITY,
        wandb_project=WANDB_PROJECT,
        wandb_run_id=f"{WANDB_RUN_PREFIX}{run_id}",
    )


def build_adam_ratio_specs(
    *,
    measured_muonh_lr: float,
    tmp_root: str = PINNED_TMP_ROOT,
    enable_wandb: bool = True,
) -> list[LrSweepRunSpec]:
    """Build the 2 adam_to_muon_ratio check runs (0.5x, 2.0x) at 768 @ 48B."""
    cell = CELLS_BY_ID[ADAM_RATIO_CELL_ID]
    specs: list[LrSweepRunSpec] = []
    for ratio_mult in ADAM_RATIO_MULTIPLIERS:
        rtag = format_multiplier_tag(ratio_mult)
        specs.append(
            build_cell_wsd_spec(
                cell,
                lr_multiplier=1.0,
                run_kind=RunKind.ADAM_RATIO,
                save_branch80=False,
                adam_ratio_multiplier=ratio_mult,
                muonh_lr_override=measured_muonh_lr,
                run_id_override=f"{cell.cell_id}-adamr-{rtag}",
                tmp_root=tmp_root,
                enable_wandb=enable_wandb,
            )
        )
    return specs


def build_boundary_extension_spec(
    cell_id: str,
    *,
    direction: str,
    tmp_root: str = PINNED_TMP_ROOT,
    enable_wandb: bool = True,
) -> LrSweepRunSpec:
    """Build a conditional 0.27x (low) or 3.50x (high) boundary-extension WSD run."""
    if cell_id not in CELLS_BY_ID:
        raise ValueError(f"Unknown cell_id={cell_id!r}; expected one of {sorted(CELLS_BY_ID)}")
    if direction == "low":
        mult = BOUNDARY_LOW_MULTIPLIER
    elif direction == "high":
        mult = BOUNDARY_HIGH_MULTIPLIER
    else:
        raise ValueError(f"direction must be 'low' or 'high', got {direction!r}")
    cell = CELLS_BY_ID[cell_id]
    return build_cell_wsd_spec(
        cell,
        lr_multiplier=mult,
        run_kind=RunKind.BOUNDARY_EXT,
        save_branch80=False,
        tmp_root=tmp_root,
        enable_wandb=enable_wandb,
    )


def build_production_manifest(
    *,
    tmp_root: str = PINNED_TMP_ROOT,
    enable_wandb: bool = True,
    adam_ratio_muonh_lr: float | None = None,
) -> list[LrSweepRunSpec]:
    """Build the complete 60-job Issue #659 manifest (52 WSD + 6 WSM tails + 2 Adam-ratio)."""
    wsd_specs: list[LrSweepRunSpec] = []
    wsm_specs: list[LrSweepRunSpec] = []

    for cell in PRODUCTION_CELLS:
        for mult in BRACKET_MULTIPLIERS:
            save_b80 = cell.has_wsm_branch and any(
                math.isclose(mult, w, rel_tol=0.0, abs_tol=1e-9) for w in WSM_BRANCH_MULTIPLIERS
            )
            wsd_spec = build_cell_wsd_spec(
                cell,
                lr_multiplier=mult,
                save_branch80=save_b80,
                tmp_root=tmp_root,
                enable_wandb=enable_wandb,
            )
            wsd_specs.append(wsd_spec)
            if save_b80:
                wsm_specs.append(
                    build_wsm_branch_spec(
                        wsd_spec,
                        tmp_root=tmp_root,
                        enable_wandb=enable_wandb,
                    )
                )

    cell_adam = CELLS_BY_ID[ADAM_RATIO_CELL_ID]
    if adam_ratio_muonh_lr is None:
        rec = baseline_658_heuristic().recommend(
            hidden_size=cell_adam.hidden_size,
            tokens=cell_adam.tokens,
            batch_size=cell_adam.batch_size_override,
        )
        adam_lr_center = (
            working_center_multiplier(tokens=cell_adam.tokens, hidden_size=cell_adam.hidden_size)
            * rec.train_config.muonh_lr
        )
    else:
        adam_lr_center = float(adam_ratio_muonh_lr)

    adam_specs = build_adam_ratio_specs(
        measured_muonh_lr=adam_lr_center,
        tmp_root=tmp_root,
        enable_wandb=enable_wandb,
    )
    return [*wsd_specs, *wsm_specs, *adam_specs]


def build_smoke_specs(
    *,
    run_suffix: str = "r1",
    tmp_root: str = PINNED_SMOKE_TMP_ROOT,
    enable_wandb: bool = True,
) -> dict[str, LrSweepRunSpec]:
    """Build Smoke A (WSD + 0.8T ckpt + LrDiag), Smoke B (0.8T->1.0T WSM branch), Smoke C (d=1024 EP=8)."""
    heuristic = baseline_658_heuristic()

    # Smoke A: d=512, 16 H100s, mb=12, ga=2 (exact 512@64B layout, B=384), 50 steps (warmup=5, decay=10, decay_start=40)
    cell_512 = CELLS_BY_ID["d512_t64b"]
    rec_512 = heuristic.recommend(hidden_size=512, tokens=64.0e9, seq_len=DEFAULT_SEQ_LEN)
    m_512 = working_center_multiplier(tokens=64.0e9, hidden_size=512)
    center_512 = m_512 * rec_512.train_config.muonh_lr
    smoke_a_id = f"smoke-a-d512-wsd-{run_suffix}"
    smoke_a_total = 50
    smoke_a_warm = 5
    smoke_a_decay = 10
    smoke_a_decay_start = smoke_a_total - smoke_a_decay
    smoke_a_b80 = f"{tmp_root.rstrip('/')}/branch80/{smoke_a_id}"
    smoke_a = LrSweepRunSpec(
        run_id=smoke_a_id,
        cell_id="d512_t64b",
        run_kind=RunKind.SMOKE_WSD.value,
        hidden_size=512,
        tokens=float(
            smoke_a_total
            * cell_512.world_size
            * cell_512.microbatch_size
            * cell_512.grad_accum_steps
            * DEFAULT_SEQ_LEN
        ),
        total_params=int(rec_512.flop_breakdown.census.total_params),
        active_params=int(rec_512.flop_breakdown.census.active_params),
        tokens_per_total_param=float(
            (smoke_a_total * 384 * DEFAULT_SEQ_LEN) / rec_512.flop_breakdown.census.total_params
        ),
        is_ortho_b=False,
        is_held_out_width=False,
        seq_len=DEFAULT_SEQ_LEN,
        global_batch_size=384,
        tokens_per_batch=384 * DEFAULT_SEQ_LEN,
        world_size=16,
        ep=1,
        microbatch_size=12,
        grad_accum_steps=2,
        total_steps=smoke_a_total,
        warmup_steps=smoke_a_warm,
        lr_schedule="wsd",
        decay_steps=smoke_a_decay,
        decay_start_step=smoke_a_decay_start,
        wsm_window_steps=None,
        wsm_snapshot_every=None,
        baseline_muonh_lr=float(rec_512.train_config.muonh_lr),
        working_center_mult=m_512,
        working_center_muonh_lr=center_512,
        lr_multiplier=0.75,
        muonh_lr=0.75 * center_512,
        adam_ratio_multiplier=1.0,
        adam_to_muon_ratio=heuristic.adam_to_muon_ratio,
        adam_lr=heuristic.adam_to_muon_ratio * 0.75 * center_512,
        beta1=float(rec_512.train_config.beta1),
        beta2=float(rec_512.train_config.beta2),
        epsilon=float(rec_512.train_config.epsilon),
        muon_momentum=float(rec_512.train_config.muon_momentum),
        init_scale_mult=float(heuristic.init_scale_mult),
        max_grad_norm=MAX_GRAD_NORM,
        seed=TRAIN_SEED,
        repeat_weight=REPEAT_WEIGHT,
        activation_checkpointing=False,
        data_prefix=PINNED_DATA_PREFIX,
        val_prefix=PINNED_VAL_PREFIX,
        val_batch_size=8,
        val_eval_every=0,
        val_max_windows_per_stratum=None,
        temporary_checkpoint_root=f"{tmp_root.rstrip('/')}/ckpt/{smoke_a_id}",
        temporary_checkpoint_every=0,
        temporary_checkpoint_keep=2,
        branch80_checkpoint_root=smoke_a_b80,
        branch80_checkpoint_step=smoke_a_decay_start,
        init_from_checkpoint=None,
        parent_run_id=None,
        schedule_tier=1,
        estimated_gpu_hours=0.5,
        timeout_seconds=2400,
        enable_wandb=enable_wandb,
        wandb_entity=WANDB_ENTITY,
        wandb_project=WANDB_PROJECT,
        wandb_run_id=f"{WANDB_RUN_PREFIX}{smoke_a_id}",
        record_replay_fingerprints=True,
        is_smoke=True,
    )

    # Smoke B: Branched 0.8T -> 1.0T WSM tail from Smoke A's exact step_00000040 checkpoint
    smoke_b_id = f"smoke-b-d512-wsm-{run_suffix}"
    smoke_b = LrSweepRunSpec(
        run_id=smoke_b_id,
        cell_id="d512_t64b",
        run_kind=RunKind.SMOKE_WSM.value,
        hidden_size=512,
        tokens=smoke_a.tokens,
        total_params=smoke_a.total_params,
        active_params=smoke_a.active_params,
        tokens_per_total_param=smoke_a.tokens_per_total_param,
        is_ortho_b=False,
        is_held_out_width=False,
        seq_len=smoke_a.seq_len,
        global_batch_size=smoke_a.global_batch_size,
        tokens_per_batch=smoke_a.tokens_per_batch,
        world_size=smoke_a.world_size,
        ep=smoke_a.ep,
        microbatch_size=smoke_a.microbatch_size,
        grad_accum_steps=smoke_a.grad_accum_steps,
        total_steps=smoke_a.total_steps,
        warmup_steps=smoke_a.warmup_steps,
        lr_schedule="wsm",
        decay_steps=None,
        decay_start_step=smoke_a_decay_start,
        wsm_window_steps=smoke_a_decay,
        wsm_snapshot_every=compute_wsm_snapshot_every(smoke_a_decay),
        baseline_muonh_lr=smoke_a.baseline_muonh_lr,
        working_center_mult=smoke_a.working_center_mult,
        working_center_muonh_lr=smoke_a.working_center_muonh_lr,
        lr_multiplier=smoke_a.lr_multiplier,
        muonh_lr=smoke_a.muonh_lr,
        adam_ratio_multiplier=smoke_a.adam_ratio_multiplier,
        adam_to_muon_ratio=smoke_a.adam_to_muon_ratio,
        adam_lr=smoke_a.adam_lr,
        beta1=smoke_a.beta1,
        beta2=smoke_a.beta2,
        epsilon=smoke_a.epsilon,
        muon_momentum=smoke_a.muon_momentum,
        init_scale_mult=smoke_a.init_scale_mult,
        max_grad_norm=smoke_a.max_grad_norm,
        seed=smoke_a.seed,
        repeat_weight=smoke_a.repeat_weight,
        activation_checkpointing=False,
        data_prefix=PINNED_DATA_PREFIX,
        val_prefix=PINNED_VAL_PREFIX,
        val_batch_size=8,
        val_eval_every=0,
        val_max_windows_per_stratum=None,
        temporary_checkpoint_root=f"{tmp_root.rstrip('/')}/ckpt/{smoke_b_id}",
        temporary_checkpoint_every=0,
        temporary_checkpoint_keep=2,
        branch80_checkpoint_root=None,
        branch80_checkpoint_step=None,
        init_from_checkpoint=smoke_a_b80,
        parent_run_id=smoke_a_id,
        schedule_tier=1,
        estimated_gpu_hours=0.25,
        timeout_seconds=2400,
        enable_wandb=enable_wandb,
        wandb_entity=WANDB_ENTITY,
        wandb_project=WANDB_PROJECT,
        wandb_run_id=f"{WANDB_RUN_PREFIX}{smoke_b_id}",
        record_replay_fingerprints=True,
        is_smoke=True,
    )

    # Smoke C: d=1024 EP=8, 32 H100s, mb=4, ga=2 (exact d1024_t32b layout, B=256), 25 steps
    rec_1024 = heuristic.recommend(hidden_size=1024, tokens=32.0e9, seq_len=DEFAULT_SEQ_LEN)
    m_1024 = working_center_multiplier(tokens=32.0e9, hidden_size=1024)
    center_1024 = m_1024 * rec_1024.train_config.muonh_lr
    smoke_c_id = f"smoke-c-d1024-ep8-{run_suffix}"
    smoke_c_total = 25
    smoke_c = LrSweepRunSpec(
        run_id=smoke_c_id,
        cell_id="d1024_t32b",
        run_kind=RunKind.SMOKE_EP8.value,
        hidden_size=1024,
        tokens=float(smoke_c_total * 256 * DEFAULT_SEQ_LEN),
        total_params=int(rec_1024.flop_breakdown.census.total_params),
        active_params=int(rec_1024.flop_breakdown.census.active_params),
        tokens_per_total_param=float(
            (smoke_c_total * 256 * DEFAULT_SEQ_LEN) / rec_1024.flop_breakdown.census.total_params
        ),
        is_ortho_b=False,
        is_held_out_width=True,
        seq_len=DEFAULT_SEQ_LEN,
        global_batch_size=256,
        tokens_per_batch=256 * DEFAULT_SEQ_LEN,
        world_size=32,
        ep=8,
        microbatch_size=4,
        grad_accum_steps=2,
        total_steps=smoke_c_total,
        warmup_steps=3,
        lr_schedule="wsd",
        decay_steps=5,
        decay_start_step=20,
        wsm_window_steps=None,
        wsm_snapshot_every=None,
        baseline_muonh_lr=float(rec_1024.train_config.muonh_lr),
        working_center_mult=m_1024,
        working_center_muonh_lr=center_1024,
        lr_multiplier=0.75,
        muonh_lr=0.75 * center_1024,
        adam_ratio_multiplier=1.0,
        adam_to_muon_ratio=heuristic.adam_to_muon_ratio,
        adam_lr=heuristic.adam_to_muon_ratio * 0.75 * center_1024,
        beta1=float(rec_1024.train_config.beta1),
        beta2=float(rec_1024.train_config.beta2),
        epsilon=float(rec_1024.train_config.epsilon),
        muon_momentum=float(rec_1024.train_config.muon_momentum),
        init_scale_mult=float(heuristic.init_scale_mult),
        max_grad_norm=MAX_GRAD_NORM,
        seed=TRAIN_SEED,
        repeat_weight=REPEAT_WEIGHT,
        activation_checkpointing=False,
        data_prefix=PINNED_DATA_PREFIX,
        val_prefix=PINNED_VAL_PREFIX,
        val_batch_size=4,
        val_eval_every=0,
        val_max_windows_per_stratum=None,
        temporary_checkpoint_root=f"{tmp_root.rstrip('/')}/ckpt/{smoke_c_id}",
        temporary_checkpoint_every=0,
        temporary_checkpoint_keep=2,
        branch80_checkpoint_root=None,
        branch80_checkpoint_step=None,
        init_from_checkpoint=None,
        parent_run_id=None,
        schedule_tier=1,
        estimated_gpu_hours=0.5,
        timeout_seconds=2400,
        enable_wandb=enable_wandb,
        wandb_entity=WANDB_ENTITY,
        wandb_project=WANDB_PROJECT,
        wandb_run_id=f"{WANDB_RUN_PREFIX}{smoke_c_id}",
        is_smoke=True,
    )

    return {"smoke_a": smoke_a, "smoke_b": smoke_b, "smoke_c": smoke_c}
