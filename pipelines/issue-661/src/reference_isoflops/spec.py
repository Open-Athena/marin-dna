"""Pinned 28-run Reference IsoFLOPs grid, conditional extensions, and smoke specs for Issue #661."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from typing import Any

from marin_dna.models.bimamba_moe.flops import compute_flops
from marin_dna.models.bimamba_moe.scaling import (
    DEFAULT_SEQ_LEN,
    ScalingHeuristic,
    _ceil_to_quarter_octave,
)
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.checkpoint_config import CheckpointConfig
from marin_dna.training.lr_schedule import (
    LrDiagnosticConfig,
    LrScheduleConfig,
    LrScheduleKind,
)
from marin_dna.training.optimizer_config import HyperballOptimizerConfig, OptimizerKind
from marin_dna.training.validation_config import (
    DEFAULT_SOFTMASK_REPEAT_WEIGHT,
    PINNED_DECONTAM_VAL_PREFIX,
    ValidationConfig,
)

PINNED_DATA_PREFIX = "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-8k-v1"
PINNED_VAL_PREFIX = PINNED_DECONTAM_VAL_PREFIX
PINNED_TMP_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp661"
PINNED_SMOKE_TMP_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp661-smoke"
PINNED_PROD_BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp661/bus-prod"
PINNED_SMOKE_BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp661-smoke/bus-smoke"

WANDB_ENTITY = "eric-czech"
WANDB_PROJECT = "marin-dna-2"
WANDB_RUN_PREFIX = "mdna-exp661-"

TRAIN_SEED = 42
BRIDGE_EVAL_SEED = 42
MASK_PROB = 0.15
REPEAT_WEIGHT = DEFAULT_SOFTMASK_REPEAT_WEIGHT
MAX_GRAD_NORM = 1.0

WIDTH_STRIDE = 64
SINGLE_EPOCH_MAX_TOKENS = 300.0e9
MIN_ALLOWED_WIDTH_3E19 = 448
APPROVED_MULTI_EPOCH_EXTENSIONS: frozenset[tuple[str, int]] = frozenset(
    {
        ("3e19", 384),
        ("3e19", 320),
    }
)

# Proven H100 80GB HBM ceilings at seq_len=8192, activation_checkpointing=False, EP=1.
# Calibrated from #658/#659 measurements (d=384 mb=12 19.4GB, d=512 mb=12 40.3GB,
# d=768 mb=10 67.7GB, d=960 EP=8 mb=6 59.4GB).
MAX_MICROBATCH_EP1_BY_WIDTH: dict[int, int] = {
    192: 16,
    256: 16,
    320: 16,
    384: 16,
    448: 14,
    512: 14,
    576: 12,
    640: 10,
    704: 10,
    768: 10,
    832: 8,
}
MAX_MICROBATCH_EP8_BY_WIDTH: dict[int, int] = {
    832: 8,
    896: 6,
    960: 6,
    1024: 4,
}


class RunKind(StrEnum):
    """Category of run inside the Issue #661 sweep."""

    CORE_ISOFLOP = "core_isoflop"
    ENDPOINT_EXT = "endpoint_ext"
    HOLDOUT_EVAL = "holdout_eval"
    SMOKE_D832 = "smoke_d832"
    SMOKE_E2E = "smoke_e2e"


@dataclass(frozen=True)
class BudgetDefinition:
    """One compute budget slice in the 4-budget Reference IsoFLOPs ladder."""

    label: str
    target_flops: float
    is_held_out: bool
    widths: tuple[int, ...]
    schedule_tier: int
    timeout_seconds: int
    temporary_checkpoint_every: int


PRODUCTION_BUDGETS: tuple[BudgetDefinition, ...] = (
    BudgetDefinition(
        label="1e18",
        target_flops=1.0e18,
        is_held_out=False,
        widths=(256, 320, 384, 448, 512, 576, 640),
        schedule_tier=3,
        timeout_seconds=7200,
        temporary_checkpoint_every=5000,
    ),
    BudgetDefinition(
        label="3e18",
        target_flops=3.0e18,
        is_held_out=False,
        widths=(320, 384, 448, 512, 576, 640, 704),
        schedule_tier=3,
        timeout_seconds=10800,
        temporary_checkpoint_every=4000,
    ),
    BudgetDefinition(
        label="1e19",
        target_flops=1.0e19,
        is_held_out=False,
        widths=(384, 448, 512, 576, 640, 704, 768),
        schedule_tier=2,
        timeout_seconds=18000,
        temporary_checkpoint_every=3000,
    ),
    BudgetDefinition(
        label="3e19",
        target_flops=3.0e19,
        is_held_out=True,
        widths=(448, 512, 576, 640, 704, 768, 832),
        schedule_tier=1,
        timeout_seconds=25200,
        temporary_checkpoint_every=2500,
    ),
)

BUDGET_BY_LABEL: dict[str, BudgetDefinition] = {b.label: b for b in PRODUCTION_BUDGETS}


def choose_world_size(budget_label: str, *, hidden_size: int, global_batch_size: int) -> int:
    """Choose whole-node H100 world size matching the pinned hardware policy."""
    if budget_label == "1e18":
        ws = 8
    elif budget_label == "3e18":
        ws = 16 if hidden_size <= 576 and global_batch_size % 16 == 0 else 8
    elif budget_label == "1e19":
        ws = 16 if global_batch_size % 16 == 0 else 8
    elif budget_label == "3e19":
        ws = 32 if global_batch_size % 32 == 0 else 16
    else:
        raise ValueError(f"Unknown budget label {budget_label!r}")
    if global_batch_size % ws != 0:
        raise ValueError(
            f"global_batch_size={global_batch_size} is not divisible by world_size={ws} "
            f"for {budget_label} d={hidden_size}"
        )
    return ws


def choose_microbatch_layout(
    *,
    global_batch_size: int,
    world_size: int,
    max_microbatch: int,
) -> tuple[int, int]:
    """Place odd quarter-octave factors in the largest HBM-fitting microbatch (#658 rule)."""
    if global_batch_size <= 0 or world_size <= 0 or max_microbatch <= 0:
        raise ValueError("global_batch_size, world_size, and max_microbatch must be positive")
    if global_batch_size % world_size != 0:
        raise ValueError(
            f"global_batch_size ({global_batch_size}) must divide evenly by world_size ({world_size})"
        )
    per_gpu = global_batch_size // world_size
    for mb in range(min(per_gpu, max_microbatch), 0, -1):
        if per_gpu % mb == 0:
            return mb, per_gpu // mb
    raise ValueError(f"Could not factor per_gpu={per_gpu} with max_microbatch={max_microbatch}")


def default_max_microbatch(*, hidden_size: int, ep: int) -> int:
    """Return HBM-safe microbatch ceiling at seq_len=8192, activation_checkpointing=False."""
    table = MAX_MICROBATCH_EP8_BY_WIDTH if ep > 1 else MAX_MICROBATCH_EP1_BY_WIDTH
    if hidden_size in table:
        return table[hidden_size]
    if ep > 1:
        return 4 if hidden_size >= 1024 else 6
    if hidden_size <= 384:
        return 16
    if hidden_size <= 512:
        return 14
    if hidden_size <= 576:
        return 12
    if hidden_size <= 768:
        return 10
    return 8


def is_bcrit_capped(
    heuristic: ScalingHeuristic,
    *,
    tokens: float,
    batch_size: int,
    seq_len: int = DEFAULT_SEQ_LEN,
) -> bool:
    """Return whether the #656 0.20 * B_crit(T) cap bound the recommended batch size."""
    uncapped = max(
        heuristic.min_batch_size,
        _ceil_to_quarter_octave(tokens / float(heuristic.target_steps * seq_len)),
    )
    return batch_size < uncapped


@dataclass(frozen=True)
class IsoFlopRunSpec:
    """Fully resolved, JSON-serializable training spec for one Issue #661 run."""

    run_id: str
    budget_label: str
    target_flops: float
    is_held_out_budget: bool
    run_kind: str
    hidden_size: int
    num_hidden_layers: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    num_experts: int
    num_experts_per_token: int
    initializer_range: float
    conv_initializer_range: float
    total_params: int
    active_params: int
    train_flops_per_token: float
    target_tokens: float
    realized_tokens: int
    seq_len: int
    global_batch_size: int
    bcrit_capped: bool
    world_size: int
    ep: int
    activation_checkpointing: bool
    microbatch_size: int
    grad_accum_steps: int
    total_steps: int
    warmup_steps: int
    decay_steps: int
    decay_start_step: int
    muonh_lr: float
    adam_lr: float
    beta1: float
    beta2: float
    epsilon: float
    muon_momentum: float
    max_grad_norm: float
    seed: int
    repeat_weight: float
    mask_prob: float
    data_prefix: str
    val_prefix: str
    temporary_checkpoint_root: str | None
    final_eval_checkpoint_root: str | None
    temporary_checkpoint_every: int
    enable_validation: bool
    enable_pre_cooldown_eval: bool
    enable_seed42_bridge: bool
    verify_reload_parity: bool
    enable_lr_diagnostic: bool
    enable_wandb: bool
    wandb_entity: str
    wandb_project: str
    wandb_run_id: str
    schedule_tier: int
    timeout_seconds: int
    is_smoke: bool = False
    require_pinned_export: bool = False
    allow_multi_epoch: bool = False

    def __post_init__(self) -> None:
        if self.hidden_size % WIDTH_STRIDE != 0:
            raise ValueError(
                f"hidden_size must be a multiple of {WIDTH_STRIDE}, got {self.hidden_size}"
            )
        if self.global_batch_size != self.world_size * self.microbatch_size * self.grad_accum_steps:
            raise ValueError(
                f"{self.run_id}: global_batch_size={self.global_batch_size} != "
                f"world_size({self.world_size}) * mb({self.microbatch_size}) * ga({self.grad_accum_steps})"
            )
        approved_multi_epoch = (
            self.allow_multi_epoch
            and (self.budget_label, self.hidden_size) in APPROVED_MULTI_EPOCH_EXTENSIONS
        )
        if (
            not self.is_smoke
            and not approved_multi_epoch
            and self.realized_tokens > int(SINGLE_EPOCH_MAX_TOKENS)
        ):
            raise ValueError(
                f"{self.run_id}: realized_tokens={self.realized_tokens} exceeds single-epoch 300B limit"
            )
        if (
            not self.is_smoke
            and not approved_multi_epoch
            and self.budget_label == "3e19"
            and self.hidden_size < MIN_ALLOWED_WIDTH_3E19
        ):
            raise ValueError(
                f"{self.run_id}: 3e19 width {self.hidden_size} < allowed floor {MIN_ALLOWED_WIDTH_3E19}"
            )
        if self.decay_start_step != self.total_steps - self.decay_steps:
            raise ValueError(
                f"{self.run_id}: decay_start_step={self.decay_start_step} != "
                f"total_steps({self.total_steps}) - decay_steps({self.decay_steps})"
            )
        if self.enable_pre_cooldown_eval and (
            self.decay_start_step <= 0 or 2 * self.decay_start_step <= self.total_steps
        ):
            raise ValueError(
                f"{self.run_id}: eval_every=decay_start_step ({self.decay_start_step}) must "
                f"satisfy 2 * decay_start_step > total_steps ({self.total_steps}) to fire exactly once"
            )
        if self.enable_seed42_bridge and not self.final_eval_checkpoint_root:
            raise ValueError(
                f"{self.run_id}: enable_seed42_bridge requires final_eval_checkpoint_root under tmp/ttl=1d/"
            )
        if (
            self.temporary_checkpoint_root is not None
            and "/tmp/ttl=1d/" not in self.temporary_checkpoint_root
        ):
            raise ValueError(
                f"{self.run_id}: temporary_checkpoint_root must live under tmp/ttl=1d/: "
                f"{self.temporary_checkpoint_root!r}"
            )
        if (
            self.final_eval_checkpoint_root is not None
            and "/tmp/ttl=1d/" not in self.final_eval_checkpoint_root
        ):
            raise ValueError(
                f"{self.run_id}: final_eval_checkpoint_root must live under tmp/ttl=1d/: "
                f"{self.final_eval_checkpoint_root!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IsoFlopRunSpec:
        return cls(**data)

    def build_model_spec(self) -> BiMamba2MoeSpec:
        return BiMamba2MoeSpec(
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_heads=(2 * self.hidden_size) // 64,
            num_experts=self.num_experts,
            num_experts_per_token=self.num_experts_per_token,
            moe_intermediate_size=self.moe_intermediate_size,
            shared_expert_intermediate_size=self.shared_expert_intermediate_size,
            initializer_range=self.initializer_range,
            conv_initializer_range=self.conv_initializer_range,
        )

    def build_optimizer_config(self) -> HyperballOptimizerConfig:
        return HyperballOptimizerConfig(
            kind=OptimizerKind.MUONH,
            learning_rate=self.muonh_lr,
            adam_lr=self.adam_lr,
            beta1=self.beta1,
            beta2=self.beta2,
            epsilon=self.epsilon,
            momentum=self.muon_momentum,
            nesterov=True,
            ns_steps=5,
            max_grad_norm=self.max_grad_norm,
        )

    def build_lr_schedule(self) -> LrScheduleConfig:
        return LrScheduleConfig(
            kind=LrScheduleKind.WSD,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
        )

    def build_checkpoint_config(self) -> CheckpointConfig:
        if self.temporary_checkpoint_root is None and self.final_eval_checkpoint_root is None:
            return CheckpointConfig()
        return CheckpointConfig(
            temporary_root=self.temporary_checkpoint_root,
            temporary_every=(
                self.temporary_checkpoint_every if self.temporary_checkpoint_root is not None else 0
            ),
            temporary_keep=2,
            permanent_root=self.final_eval_checkpoint_root,
            permanent_every=0,
            save_final=(self.final_eval_checkpoint_root is not None),
        )

    def build_validation_config(self) -> ValidationConfig | None:
        if not self.enable_validation:
            return None
        return ValidationConfig(
            data_prefix=self.val_prefix,
            mask_prob=self.mask_prob,
            repeat_weight=self.repeat_weight,
            eval_every=self.decay_start_step if self.enable_pre_cooldown_eval else 0,
            eval_final=True,
            eval_merged_windows=False,
            batch_size=8,
            require_all_phase1_strata=True,
        )

    def build_lr_diagnostic_config(self) -> LrDiagnosticConfig | None:
        if not self.enable_lr_diagnostic:
            return None
        return LrDiagnosticConfig()


def _build_recommended_run_spec(
    *,
    budget: BudgetDefinition,
    hidden_size: int,
    run_kind: RunKind,
    world_size_override: int | None = None,
    ep_override: int | None = None,
    microbatch_override: int | None = None,
    grad_accum_override: int | None = None,
    activation_checkpointing: bool = False,
    tmp_root: str = PINNED_TMP_ROOT,
    data_prefix: str = PINNED_DATA_PREFIX,
    val_prefix: str = PINNED_VAL_PREFIX,
    enable_wandb: bool = True,
    run_id_suffix: str = "",
    allow_multi_epoch: bool = False,
    timeout_seconds_override: int | None = None,
) -> IsoFlopRunSpec:
    heuristic = ScalingHeuristic()
    rec = heuristic.recommend(hidden_size=hidden_size, target_flops=budget.target_flops)
    tc = rec.train_config
    ms = rec.model_spec
    fb = rec.flop_breakdown
    assert tc.decay_steps is not None

    ep = ep_override if ep_override is not None else (1 if hidden_size <= 768 else 8)
    world_size = (
        world_size_override
        if world_size_override is not None
        else choose_world_size(
            budget.label,
            hidden_size=hidden_size,
            global_batch_size=tc.batch_size,
        )
    )
    if microbatch_override is not None and grad_accum_override is not None:
        mb, ga = microbatch_override, grad_accum_override
    else:
        mb, ga = choose_microbatch_layout(
            global_batch_size=tc.batch_size,
            world_size=world_size,
            max_microbatch=default_max_microbatch(hidden_size=hidden_size, ep=ep),
        )

    prefix_tag = "ext-" if run_kind is RunKind.ENDPOINT_EXT else ""
    run_id = f"{prefix_tag}c{budget.label}-d{hidden_size}{run_id_suffix}"
    decay_start = tc.num_steps - tc.decay_steps
    realized_tokens = tc.num_steps * tc.batch_size * tc.seq_len
    capped = is_bcrit_capped(
        heuristic,
        tokens=tc.tokens,
        batch_size=tc.batch_size,
        seq_len=tc.seq_len,
    )

    tmp_norm = tmp_root.rstrip("/")
    return IsoFlopRunSpec(
        run_id=run_id,
        budget_label=budget.label,
        target_flops=budget.target_flops,
        is_held_out_budget=budget.is_held_out,
        run_kind=run_kind.value,
        hidden_size=ms.hidden_size,
        num_hidden_layers=ms.num_hidden_layers,
        moe_intermediate_size=ms.moe_intermediate_size,
        shared_expert_intermediate_size=ms.shared_expert_intermediate_size,
        num_experts=ms.num_experts,
        num_experts_per_token=ms.num_experts_per_token,
        initializer_range=ms.initializer_range,
        conv_initializer_range=ms.conv_initializer_range,
        total_params=fb.census.total_params,
        active_params=fb.census.active_params,
        train_flops_per_token=fb.train_flops_per_token,
        target_tokens=tc.tokens,
        realized_tokens=realized_tokens,
        seq_len=tc.seq_len,
        global_batch_size=tc.batch_size,
        bcrit_capped=capped,
        world_size=world_size,
        ep=ep,
        activation_checkpointing=activation_checkpointing,
        microbatch_size=mb,
        grad_accum_steps=ga,
        total_steps=tc.num_steps,
        warmup_steps=tc.warmup_steps,
        decay_steps=tc.decay_steps,
        decay_start_step=decay_start,
        muonh_lr=tc.muonh_lr,
        adam_lr=tc.adam_lr,
        beta1=tc.beta1,
        beta2=tc.beta2,
        epsilon=tc.epsilon,
        muon_momentum=tc.muon_momentum,
        max_grad_norm=MAX_GRAD_NORM,
        seed=TRAIN_SEED,
        repeat_weight=REPEAT_WEIGHT,
        mask_prob=MASK_PROB,
        data_prefix=data_prefix,
        val_prefix=val_prefix,
        temporary_checkpoint_root=f"{tmp_norm}/recovery/{run_id}",
        final_eval_checkpoint_root=f"{tmp_norm}/final_eval/{run_id}",
        temporary_checkpoint_every=budget.temporary_checkpoint_every,
        enable_validation=True,
        enable_pre_cooldown_eval=True,
        enable_seed42_bridge=True,
        verify_reload_parity=False,
        enable_lr_diagnostic=True,
        enable_wandb=enable_wandb,
        wandb_entity=WANDB_ENTITY,
        wandb_project=WANDB_PROJECT,
        wandb_run_id=f"{WANDB_RUN_PREFIX}{run_id}",
        schedule_tier=budget.schedule_tier,
        timeout_seconds=(
            timeout_seconds_override
            if timeout_seconds_override is not None
            else budget.timeout_seconds
        ),
        is_smoke=False,
        allow_multi_epoch=allow_multi_epoch,
    )


def build_production_manifest(
    *,
    d832_ep: int = 1,
    d832_microbatch: int | None = None,
    d832_grad_accum: int | None = None,
    d832_activation_checkpointing: bool = False,
    tmp_root: str = PINNED_TMP_ROOT,
    data_prefix: str = PINNED_DATA_PREFIX,
    val_prefix: str = PINNED_VAL_PREFIX,
    enable_wandb: bool = True,
) -> list[IsoFlopRunSpec]:
    """Build the exact 28-run Reference IsoFLOPs manifest from post-#660 ScalingHeuristic."""
    specs: list[IsoFlopRunSpec] = []
    for budget in PRODUCTION_BUDGETS:
        for width in budget.widths:
            is_d832 = budget.label == "3e19" and width == 832
            specs.append(
                _build_recommended_run_spec(
                    budget=budget,
                    hidden_size=width,
                    run_kind=RunKind.CORE_ISOFLOP,
                    ep_override=d832_ep if is_d832 else 1,
                    microbatch_override=d832_microbatch if is_d832 else None,
                    grad_accum_override=d832_grad_accum if is_d832 else None,
                    activation_checkpointing=(d832_activation_checkpointing if is_d832 else False),
                    tmp_root=tmp_root,
                    data_prefix=data_prefix,
                    val_prefix=val_prefix,
                    enable_wandb=enable_wandb,
                )
            )
    return specs


def build_endpoint_extension_spec(
    *,
    budget_label: str,
    side: str,
    width_override: int | None = None,
    allow_multi_epoch: bool = False,
    timeout_seconds_override: int | None = None,
    world_size_override: int | None = None,
    ep_override: int | None = None,
    microbatch_override: int | None = None,
    grad_accum_override: int | None = None,
    tmp_root: str = PINNED_TMP_ROOT,
    data_prefix: str = PINNED_DATA_PREFIX,
    val_prefix: str = PINNED_VAL_PREFIX,
    enable_wandb: bool = True,
) -> IsoFlopRunSpec:
    """Build a stride-64 endpoint extension run for a budget side."""
    if budget_label not in BUDGET_BY_LABEL:
        raise ValueError(f"Unknown budget label {budget_label!r}")
    if side not in ("low", "high"):
        raise ValueError(f"side must be 'low' or 'high', got {side!r}")
    budget = BUDGET_BY_LABEL[budget_label]
    if width_override is not None:
        width = int(width_override)
        if width % WIDTH_STRIDE != 0:
            raise ValueError(f"Extension width must be a multiple of {WIDTH_STRIDE}, got {width}")
        if side == "low" and width >= budget.widths[0]:
            raise ValueError(
                f"Low extension width {width} must be < {budget_label} min core width {budget.widths[0]}"
            )
        if side == "high" and width <= budget.widths[-1]:
            raise ValueError(
                f"High extension width {width} must be > {budget_label} max core width {budget.widths[-1]}"
            )
    else:
        width = (
            budget.widths[0] - WIDTH_STRIDE if side == "low" else budget.widths[-1] + WIDTH_STRIDE
        )
    if width < WIDTH_STRIDE:
        raise ValueError(f"Cannot extend {budget_label} low to invalid width {width}")
    approved_multi_epoch = (
        allow_multi_epoch and (budget_label, width) in APPROVED_MULTI_EPOCH_EXTENSIONS
    )
    if not approved_multi_epoch and budget_label == "3e19" and width < MIN_ALLOWED_WIDTH_3E19:
        raise ValueError(
            f"Refusing 3e19 low extension to d={width}: spec forbids extending 3e19 below "
            f"d={MIN_ALLOWED_WIDTH_3E19} (>300B tokens)"
        )
    rec = ScalingHeuristic().recommend(hidden_size=width, target_flops=budget.target_flops)
    realized = rec.train_config.num_steps * rec.train_config.batch_size * rec.train_config.seq_len
    if not approved_multi_epoch and realized > int(SINGLE_EPOCH_MAX_TOKENS):
        raise ValueError(
            f"Refusing {budget_label} {side} extension d={width}: realized tokens "
            f"({realized / 1e9:.2f}B) exceed single-epoch 300B cap"
        )
    return _build_recommended_run_spec(
        budget=budget,
        hidden_size=width,
        run_kind=RunKind.ENDPOINT_EXT,
        world_size_override=world_size_override,
        ep_override=ep_override,
        microbatch_override=microbatch_override,
        grad_accum_override=grad_accum_override,
        tmp_root=tmp_root,
        data_prefix=data_prefix,
        val_prefix=val_prefix,
        enable_wandb=enable_wandb,
        allow_multi_epoch=approved_multi_epoch,
        timeout_seconds_override=timeout_seconds_override,
    )


def build_narrow_width_extension_specs(
    *,
    tmp_root: str = PINNED_TMP_ROOT,
    data_prefix: str = PINNED_DATA_PREFIX,
    val_prefix: str = PINNED_VAL_PREFIX,
    enable_wandb: bool = True,
) -> list[IsoFlopRunSpec]:
    """Build the four approved narrower-width extension runs for 1e19 and 3e19."""
    return [
        build_endpoint_extension_spec(
            budget_label="1e19",
            side="low",
            width_override=320,
            allow_multi_epoch=False,
            timeout_seconds_override=28800,
            ep_override=1,
            tmp_root=tmp_root,
            data_prefix=data_prefix,
            val_prefix=val_prefix,
            enable_wandb=enable_wandb,
        ),
        build_endpoint_extension_spec(
            budget_label="1e19",
            side="low",
            width_override=256,
            allow_multi_epoch=False,
            timeout_seconds_override=28800,
            world_size_override=32,
            ep_override=1,
            microbatch_override=24,
            grad_accum_override=1,
            tmp_root=tmp_root,
            data_prefix=data_prefix,
            val_prefix=val_prefix,
            enable_wandb=enable_wandb,
        ),
        build_endpoint_extension_spec(
            budget_label="3e19",
            side="low",
            width_override=384,
            allow_multi_epoch=True,
            timeout_seconds_override=36000,
            ep_override=1,
            tmp_root=tmp_root,
            data_prefix=data_prefix,
            val_prefix=val_prefix,
            enable_wandb=enable_wandb,
        ),
        build_endpoint_extension_spec(
            budget_label="3e19",
            side="low",
            width_override=320,
            allow_multi_epoch=True,
            timeout_seconds_override=43200,
            ep_override=1,
            tmp_root=tmp_root,
            data_prefix=data_prefix,
            val_prefix=val_prefix,
            enable_wandb=enable_wandb,
        ),
    ]


def build_deeper_holdout_d640_l8_spec(
    *,
    tmp_root: str = PINNED_TMP_ROOT,
    data_prefix: str = PINNED_DATA_PREFIX,
    val_prefix: str = PINNED_VAL_PREFIX,
    enable_wandb: bool = True,
    timeout_seconds: int = 36000,
) -> IsoFlopRunSpec:
    """Build the single-epoch deeper-aspect-ratio (d=640, L=8, d/L=80.0) holdout spec."""
    hidden_size = 640
    num_hidden_layers = 8
    total_steps = 40800
    expected_batch_size = 896
    world_size = 128
    microbatch_size = 7
    grad_accum_steps = 1
    seq_len = DEFAULT_SEQ_LEN
    target_tokens = float(total_steps * expected_batch_size * seq_len)

    heuristic = ScalingHeuristic()
    rec = heuristic.recommend(hidden_size=hidden_size, tokens=target_tokens, seq_len=seq_len)
    tc = rec.train_config
    assert tc.decay_steps is not None
    if tc.batch_size != expected_batch_size:
        raise ValueError(
            f"Expected capped batch_size={expected_batch_size} for ext-c1p46e20-d640-l8, "
            f"got {tc.batch_size}"
        )
    if tc.num_steps != total_steps:
        raise ValueError(
            f"Expected num_steps={total_steps} for ext-c1p46e20-d640-l8, got {tc.num_steps}"
        )

    # Intentional deeper aspect-ratio deviation: override ONLY num_hidden_layers (7 -> 8).
    ms = replace(rec.model_spec, num_hidden_layers=num_hidden_layers)
    fb = compute_flops(ms)
    realized_tokens = tc.num_steps * tc.batch_size * tc.seq_len
    realized_flops = float(realized_tokens) * float(fb.train_flops_per_token)
    decay_start = tc.num_steps - tc.decay_steps
    capped = is_bcrit_capped(
        heuristic,
        tokens=tc.tokens,
        batch_size=tc.batch_size,
        seq_len=tc.seq_len,
    )

    run_id = "ext-c1p46e20-d640-l8"
    tmp_norm = tmp_root.rstrip("/")
    return IsoFlopRunSpec(
        run_id=run_id,
        budget_label="1p46e20",
        target_flops=realized_flops,
        is_held_out_budget=True,
        run_kind=RunKind.HOLDOUT_EVAL.value,
        hidden_size=ms.hidden_size,
        num_hidden_layers=ms.num_hidden_layers,
        moe_intermediate_size=ms.moe_intermediate_size,
        shared_expert_intermediate_size=ms.shared_expert_intermediate_size,
        num_experts=ms.num_experts,
        num_experts_per_token=ms.num_experts_per_token,
        initializer_range=ms.initializer_range,
        conv_initializer_range=ms.conv_initializer_range,
        total_params=fb.census.total_params,
        active_params=fb.census.active_params,
        train_flops_per_token=fb.train_flops_per_token,
        target_tokens=tc.tokens,
        realized_tokens=realized_tokens,
        seq_len=tc.seq_len,
        global_batch_size=tc.batch_size,
        bcrit_capped=capped,
        world_size=world_size,
        ep=1,
        activation_checkpointing=False,
        microbatch_size=microbatch_size,
        grad_accum_steps=grad_accum_steps,
        total_steps=tc.num_steps,
        warmup_steps=tc.warmup_steps,
        decay_steps=tc.decay_steps,
        decay_start_step=decay_start,
        muonh_lr=tc.muonh_lr,
        adam_lr=tc.adam_lr,
        beta1=tc.beta1,
        beta2=tc.beta2,
        epsilon=tc.epsilon,
        muon_momentum=tc.muon_momentum,
        max_grad_norm=MAX_GRAD_NORM,
        seed=TRAIN_SEED,
        repeat_weight=REPEAT_WEIGHT,
        mask_prob=MASK_PROB,
        data_prefix=data_prefix,
        val_prefix=val_prefix,
        temporary_checkpoint_root=f"{tmp_norm}/tmp/{run_id}",
        final_eval_checkpoint_root=f"{tmp_norm}/final_eval/{run_id}",
        temporary_checkpoint_every=2500,
        enable_validation=True,
        enable_pre_cooldown_eval=True,
        enable_seed42_bridge=True,
        verify_reload_parity=False,
        enable_lr_diagnostic=True,
        enable_wandb=enable_wandb,
        wandb_entity=WANDB_ENTITY,
        wandb_project=WANDB_PROJECT,
        wandb_run_id=f"{WANDB_RUN_PREFIX}{run_id}",
        schedule_tier=1,
        timeout_seconds=timeout_seconds,
        is_smoke=False,
        allow_multi_epoch=False,
    )


def build_smoke_a_specs(
    *,
    total_steps: int = 20,
    microbatch_size: int = 8,
    grad_accum_steps: int = 1,
    activation_checkpointing: bool = False,
    tag: str = "r1",
    enable_wandb: bool = True,
) -> list[IsoFlopRunSpec]:
    """Build Smoke A specs comparing EP=1 vs EP=8 for 3e19 d=832 on 32 H100s."""
    heuristic = ScalingHeuristic()
    rec = heuristic.recommend(hidden_size=832, target_flops=3.0e19)
    tc = rec.train_config
    ms = rec.model_spec
    fb = rec.flop_breakdown
    warmup = max(1, min(2, total_steps // 5))
    decay = max(1, total_steps // 5)
    decay_start = total_steps - decay
    specs: list[IsoFlopRunSpec] = []
    for ep in (1, 8):
        run_id = f"smoke-a-d832-ep{ep}-mb{microbatch_size}ga{grad_accum_steps}-{tag}"
        specs.append(
            IsoFlopRunSpec(
                run_id=run_id,
                budget_label="3e19",
                target_flops=3.0e19,
                is_held_out_budget=True,
                run_kind=RunKind.SMOKE_D832.value,
                hidden_size=ms.hidden_size,
                num_hidden_layers=ms.num_hidden_layers,
                moe_intermediate_size=ms.moe_intermediate_size,
                shared_expert_intermediate_size=ms.shared_expert_intermediate_size,
                num_experts=ms.num_experts,
                num_experts_per_token=ms.num_experts_per_token,
                initializer_range=ms.initializer_range,
                conv_initializer_range=ms.conv_initializer_range,
                total_params=fb.census.total_params,
                active_params=fb.census.active_params,
                train_flops_per_token=fb.train_flops_per_token,
                target_tokens=float(total_steps * tc.batch_size * tc.seq_len),
                realized_tokens=total_steps * tc.batch_size * tc.seq_len,
                seq_len=tc.seq_len,
                global_batch_size=tc.batch_size,
                bcrit_capped=False,
                world_size=32,
                ep=ep,
                activation_checkpointing=activation_checkpointing,
                microbatch_size=microbatch_size,
                grad_accum_steps=grad_accum_steps,
                total_steps=total_steps,
                warmup_steps=warmup,
                decay_steps=decay,
                decay_start_step=decay_start,
                muonh_lr=tc.muonh_lr,
                adam_lr=tc.adam_lr,
                beta1=tc.beta1,
                beta2=tc.beta2,
                epsilon=tc.epsilon,
                muon_momentum=tc.muon_momentum,
                max_grad_norm=MAX_GRAD_NORM,
                seed=TRAIN_SEED,
                repeat_weight=REPEAT_WEIGHT,
                mask_prob=MASK_PROB,
                data_prefix=PINNED_DATA_PREFIX,
                val_prefix=PINNED_VAL_PREFIX,
                temporary_checkpoint_root=None,
                final_eval_checkpoint_root=None,
                temporary_checkpoint_every=0,
                enable_validation=False,
                enable_pre_cooldown_eval=False,
                enable_seed42_bridge=False,
                verify_reload_parity=False,
                enable_lr_diagnostic=False,
                enable_wandb=enable_wandb,
                wandb_entity=WANDB_ENTITY,
                wandb_project=WANDB_PROJECT,
                wandb_run_id=f"{WANDB_RUN_PREFIX}{run_id}",
                schedule_tier=1,
                timeout_seconds=1800,
                is_smoke=True,
            )
        )
    return specs


def build_smoke_b_spec(
    *,
    total_steps: int = 40,
    tag: str = "r1",
    tmp_root: str = PINNED_SMOKE_TMP_ROOT,
    enable_wandb: bool = True,
) -> IsoFlopRunSpec:
    """Build Smoke B end-to-end 8-H100 spec verifying 0.8T eval, seed-42 bridge, LR diag, and W&B."""
    heuristic = ScalingHeuristic()
    rec = heuristic.recommend(hidden_size=384, target_flops=1.0e18)
    tc = rec.train_config
    ms = rec.model_spec
    fb = rec.flop_breakdown
    warmup = max(1, min(2, total_steps // 10))
    decay = max(1, round(total_steps * 0.20))
    decay_start = total_steps - decay
    run_id = f"smoke-b-e2e-d384-{tag}"
    tmp_norm = tmp_root.rstrip("/")
    batch_size = 64
    return IsoFlopRunSpec(
        run_id=run_id,
        budget_label="1e18",
        target_flops=1.0e18,
        is_held_out_budget=False,
        run_kind=RunKind.SMOKE_E2E.value,
        hidden_size=ms.hidden_size,
        num_hidden_layers=ms.num_hidden_layers,
        moe_intermediate_size=ms.moe_intermediate_size,
        shared_expert_intermediate_size=ms.shared_expert_intermediate_size,
        num_experts=ms.num_experts,
        num_experts_per_token=ms.num_experts_per_token,
        initializer_range=ms.initializer_range,
        conv_initializer_range=ms.conv_initializer_range,
        total_params=fb.census.total_params,
        active_params=fb.census.active_params,
        train_flops_per_token=fb.train_flops_per_token,
        target_tokens=float(total_steps * batch_size * tc.seq_len),
        realized_tokens=total_steps * batch_size * tc.seq_len,
        seq_len=tc.seq_len,
        global_batch_size=batch_size,
        bcrit_capped=False,
        world_size=8,
        ep=1,
        activation_checkpointing=False,
        microbatch_size=8,
        grad_accum_steps=1,
        total_steps=total_steps,
        warmup_steps=warmup,
        decay_steps=decay,
        decay_start_step=decay_start,
        muonh_lr=tc.muonh_lr,
        adam_lr=tc.adam_lr,
        beta1=tc.beta1,
        beta2=tc.beta2,
        epsilon=tc.epsilon,
        muon_momentum=tc.muon_momentum,
        max_grad_norm=MAX_GRAD_NORM,
        seed=TRAIN_SEED,
        repeat_weight=REPEAT_WEIGHT,
        mask_prob=MASK_PROB,
        data_prefix=PINNED_DATA_PREFIX,
        val_prefix=PINNED_VAL_PREFIX,
        temporary_checkpoint_root=f"{tmp_norm}/recovery/{run_id}",
        final_eval_checkpoint_root=f"{tmp_norm}/final_eval/{run_id}",
        temporary_checkpoint_every=max(1, total_steps // 2),
        enable_validation=True,
        enable_pre_cooldown_eval=True,
        enable_seed42_bridge=True,
        verify_reload_parity=True,
        enable_lr_diagnostic=True,
        enable_wandb=enable_wandb,
        wandb_entity=WANDB_ENTITY,
        wandb_project=WANDB_PROJECT,
        wandb_run_id=f"{WANDB_RUN_PREFIX}{run_id}",
        schedule_tier=3,
        timeout_seconds=1800,
        is_smoke=True,
    )


def format_manifest_table(specs: list[IsoFlopRunSpec]) -> str:
    """Render a compact ASCII audit table of all scheduled runs."""
    header = (
        f"{'run_id':<14} {'bud':<4} {'d':>4} {'L':>2} {'dff':>3} "
        f"{'T_tgt(B)':>8} {'B':>4} {'cap':>3} {'steps':>6} {'d0.8T':>6} "
        f"{'muon_lr':>9} {'adam_lr':>9} {'b2':>6} {'eps':>9} "
        f"{'gpu':>3} {'EP':>2} {'AC':>2} {'mb':>2} {'ga':>2}"
    )
    lines = [header, "-" * len(header)]
    for s in specs:
        cap_s = "YES" if s.bcrit_capped else "no"
        ac_s = "Y" if s.activation_checkpointing else "N"
        lines.append(
            f"{s.run_id:<14} {s.budget_label:<4} {s.hidden_size:>4d} {s.num_hidden_layers:>2d} "
            f"{s.moe_intermediate_size:>3d} {s.target_tokens / 1e9:>8.2f} {s.global_batch_size:>4d} "
            f"{cap_s:>3} {s.total_steps:>6d} {s.decay_start_step:>6d} "
            f"{s.muonh_lr:>9.6f} {s.adam_lr:>9.6f} {s.beta2:>6.4f} {s.epsilon:>9.3e} "
            f"{s.world_size:>3d} {s.ep:>2d} {ac_s:>2} {s.microbatch_size:>2d} {s.grad_accum_steps:>2d}"
        )
    capped_count = sum(1 for s in specs if s.bcrit_capped)
    lines.append(
        f"Total runs: {len(specs)} | B_crit capped: {capped_count} | "
        f"max realized tokens: {max(s.realized_tokens for s in specs) / 1e9:.2f}B"
    )
    return "\n".join(lines)
