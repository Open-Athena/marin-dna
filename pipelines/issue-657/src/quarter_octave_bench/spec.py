"""Pinned 12-run H100 steady-state benchmark grid and parity spec for Issue #657."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.data import PINNED_PHASE1_DATA_PREFIX
from marin_dna.training.lr_schedule import LrScheduleConfig, LrScheduleKind
from marin_dna.training.optimizer_config import HyperballOptimizerConfig, OptimizerKind
from marin_dna.training.validation_config import DEFAULT_SOFTMASK_REPEAT_WEIGHT

PINNED_DATA_PREFIX = PINNED_PHASE1_DATA_PREFIX
PINNED_BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp657/bus-v1"
TARGET_FLOPS = 3.0e19
SEQ_LEN = 8192
BENCH_TOTAL_STEPS = 50
STEADY_STATE_START_STEP = 15
STEADY_STATE_END_STEP = 50
BENCH_WARMUP_STEPS = 5
BENCH_DECAY_STEPS = 10
BENCH_SEED = 42
PINNED_REPEAT_WEIGHT = DEFAULT_SOFTMASK_REPEAT_WEIGHT
PINNED_MAX_GRAD_NORM = 1.0
MAX_HBM_BUDGET_GB = 78.0
ADOPTION_MAX_REGRESSION_FRACTION = 0.05

WIDTH_ORDER: tuple[int, ...] = (640, 768, 960, 1024)


@dataclass(frozen=True)
class BenchRunSpec:
    """Complete deterministic specification of one 50-step H100 benchmark run."""

    run_id: str
    hidden_size: int
    ep: int
    cp: int
    world_size: int
    global_batch_size: int
    microbatch_size: int
    grad_accum_steps: int
    variant_kind: str
    odd_factor: str
    regime: str
    is_fallback: bool
    seq_len: int
    target_flops: float
    total_steps: int
    steady_state_start_step: int
    steady_state_end_step: int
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
    activation_checkpointing: bool
    seed: int
    repeat_weight: float
    data_prefix: str

    def __post_init__(self) -> None:
        dp = self.world_size // self.cp
        if self.world_size <= 0 or self.cp <= 0 or self.world_size % self.cp != 0:
            raise ValueError(
                f"Invalid world_size={self.world_size}, cp={self.cp} for {self.run_id}"
            )
        if self.ep <= 0 or self.world_size % self.ep != 0:
            raise ValueError(
                f"Invalid world_size={self.world_size}, ep={self.ep} for {self.run_id}"
            )
        expected_gbs = dp * self.microbatch_size * self.grad_accum_steps
        if expected_gbs != self.global_batch_size:
            raise ValueError(
                f"{self.run_id}: dp({dp}) * mb({self.microbatch_size}) * "
                f"ga({self.grad_accum_steps}) = {expected_gbs} != "
                f"global_batch_size({self.global_batch_size})"
            )
        if self.variant_kind not in (
            "pow2_baseline",
            "odd_microbatch",
            "odd_grad_accum",
            "odd_microbatch_large",
        ):
            raise ValueError(f"Unsupported variant_kind={self.variant_kind!r}")
        if self.steady_state_start_step < 1 or self.steady_state_end_step > self.total_steps:
            raise ValueError(
                f"Invalid steady-state window [{self.steady_state_start_step}, "
                f"{self.steady_state_end_step}] for total_steps={self.total_steps}"
            )

    @property
    def factorization_label(self) -> str:
        return f"{self.microbatch_size}x{self.grad_accum_steps}"

    def build_model_spec(self) -> BiMamba2MoeSpec:
        heuristic = ScalingHeuristic(init_scale_mult=self.init_scale_mult)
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
        return LrScheduleConfig(
            kind=LrScheduleKind.WSD,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BenchRunSpec:
        return cls(**payload)


def _make_bench_spec(
    *,
    hidden_size: int,
    ep: int,
    world_size: int,
    global_batch_size: int,
    microbatch_size: int,
    grad_accum_steps: int,
    variant_kind: str,
    odd_factor: str,
    regime: str,
    is_fallback: bool = False,
    total_steps: int = BENCH_TOTAL_STEPS,
    steady_state_start_step: int = STEADY_STATE_START_STEP,
    steady_state_end_step: int = STEADY_STATE_END_STEP,
    data_prefix: str = PINNED_DATA_PREFIX,
) -> BenchRunSpec:
    heuristic = ScalingHeuristic()
    rec = heuristic.recommend(
        hidden_size=hidden_size,
        target_flops=TARGET_FLOPS,
        batch_size=global_batch_size,
        seq_len=SEQ_LEN,
    )
    tc = rec.train_config
    tag = "pow2" if variant_kind == "pow2_baseline" else "qo"
    run_id = (
        f"d{hidden_size}-ep{ep}-{tag}-b{global_batch_size}-mb{microbatch_size}-ga{grad_accum_steps}"
    )
    return BenchRunSpec(
        run_id=run_id,
        hidden_size=hidden_size,
        ep=ep,
        cp=1,
        world_size=world_size,
        global_batch_size=global_batch_size,
        microbatch_size=microbatch_size,
        grad_accum_steps=grad_accum_steps,
        variant_kind=variant_kind,
        odd_factor=odd_factor,
        regime=regime,
        is_fallback=is_fallback,
        seq_len=SEQ_LEN,
        target_flops=TARGET_FLOPS,
        total_steps=total_steps,
        steady_state_start_step=steady_state_start_step,
        steady_state_end_step=steady_state_end_step,
        warmup_steps=min(BENCH_WARMUP_STEPS, max(1, total_steps // 10)),
        decay_steps=min(BENCH_DECAY_STEPS, max(1, total_steps // 5)),
        muonh_lr=tc.muonh_lr,
        adam_lr=tc.adam_lr,
        beta1=tc.beta1,
        beta2=tc.beta2,
        epsilon=tc.epsilon,
        muon_momentum=tc.muon_momentum,
        init_scale_mult=heuristic.init_scale_mult,
        max_grad_norm=PINNED_MAX_GRAD_NORM,
        activation_checkpointing=False,
        seed=BENCH_SEED,
        repeat_weight=PINNED_REPEAT_WEIGHT,
        data_prefix=data_prefix,
    )


def build_benchmark_grid(
    *,
    d960_pow2_layout: str = "mb8_ga2",
    total_steps: int = BENCH_TOTAL_STEPS,
    steady_state_start_step: int = STEADY_STATE_START_STEP,
    steady_state_end_step: int = STEADY_STATE_END_STEP,
    data_prefix: str = PINNED_DATA_PREFIX,
) -> list[BenchRunSpec]:
    """Build the exact 12-run post-#656 3e19 benchmark grid."""
    if d960_pow2_layout == "mb8_ga2":
        d960_base_mb, d960_base_ga = 8, 2
    elif d960_pow2_layout == "mb4_ga4":
        d960_base_mb, d960_base_ga = 4, 4
    else:
        raise ValueError(
            f"Unsupported d960_pow2_layout={d960_pow2_layout!r}; expected mb8_ga2 or mb4_ga4"
        )

    rows: list[tuple[int, int, int, int, int, int, str, str, str]] = [
        # Width 640 (EP=1, 32 GPUs, capped, x7)
        (640, 1, 32, 256, 8, 1, "pow2_baseline", "pow2", "capped"),
        (640, 1, 32, 448, 7, 2, "odd_microbatch", "x7", "capped"),
        (640, 1, 32, 448, 2, 7, "odd_grad_accum", "x7", "capped"),
        # Width 768 (EP=1, 16 GPUs, capped, x5)
        (768, 1, 16, 256, 8, 2, "pow2_baseline", "pow2", "capped"),
        (768, 1, 16, 320, 5, 4, "odd_microbatch", "x5", "capped"),
        (768, 1, 16, 320, 4, 5, "odd_grad_accum", "x5", "capped"),
        # Width 960 (EP=8, 16 GPUs, uncapped, x3)
        (960, 8, 16, 256, d960_base_mb, d960_base_ga, "pow2_baseline", "pow2", "uncapped"),
        (960, 8, 16, 192, 6, 2, "odd_microbatch", "x3", "uncapped"),
        (960, 8, 16, 192, 4, 3, "odd_grad_accum", "x3", "uncapped"),
        # Width 1024 (EP=8, 16 GPUs, uncapped, x5)
        (1024, 8, 16, 128, 4, 2, "pow2_baseline", "pow2", "uncapped"),
        (1024, 8, 16, 160, 5, 2, "odd_microbatch", "x5", "uncapped"),
        (1024, 8, 16, 160, 2, 5, "odd_grad_accum", "x5", "uncapped"),
    ]
    return [
        _make_bench_spec(
            hidden_size=d,
            ep=ep,
            world_size=ws,
            global_batch_size=gbs,
            microbatch_size=mb,
            grad_accum_steps=ga,
            variant_kind=vkind,
            odd_factor=factor,
            regime=regime,
            total_steps=total_steps,
            steady_state_start_step=steady_state_start_step,
            steady_state_end_step=steady_state_end_step,
            data_prefix=data_prefix,
        )
        for d, ep, ws, gbs, mb, ga, vkind, factor, regime in rows
    ]


def build_d960_fallback_baseline_spec(
    *,
    total_steps: int = BENCH_TOTAL_STEPS,
    steady_state_start_step: int = STEADY_STATE_START_STEP,
    steady_state_end_step: int = STEADY_STATE_END_STEP,
    data_prefix: str = PINNED_DATA_PREFIX,
) -> BenchRunSpec:
    """Build the d=960 EP=8 mb=4, ga=4 baseline used if mb=8 approaches HBM limits."""
    return _make_bench_spec(
        hidden_size=960,
        ep=8,
        world_size=16,
        global_batch_size=256,
        microbatch_size=4,
        grad_accum_steps=4,
        variant_kind="pow2_baseline",
        odd_factor="pow2",
        regime="uncapped",
        is_fallback=True,
        total_steps=total_steps,
        steady_state_start_step=steady_state_start_step,
        steady_state_end_step=steady_state_end_step,
        data_prefix=data_prefix,
    )


def group_specs_by_width(specs: list[BenchRunSpec]) -> dict[int, list[BenchRunSpec]]:
    grouped: dict[int, list[BenchRunSpec]] = {w: [] for w in WIDTH_ORDER}
    for s in specs:
        grouped.setdefault(s.hidden_size, []).append(s)
    return grouped


def build_d768_mb10_followup_spec(
    *,
    total_steps: int = BENCH_TOTAL_STEPS,
    steady_state_start_step: int = STEADY_STATE_START_STEP,
    steady_state_end_step: int = STEADY_STATE_END_STEP,
    data_prefix: str = PINNED_DATA_PREFIX,
) -> BenchRunSpec:
    """Build follow-up d=768 EP=1 B=320 mb=10, ga=2 spec lifting the mb<=8 cap."""
    return _make_bench_spec(
        hidden_size=768,
        ep=1,
        world_size=16,
        global_batch_size=320,
        microbatch_size=10,
        grad_accum_steps=2,
        variant_kind="odd_microbatch_large",
        odd_factor="x5",
        regime="capped",
        total_steps=total_steps,
        steady_state_start_step=steady_state_start_step,
        steady_state_end_step=steady_state_end_step,
        data_prefix=data_prefix,
    )
