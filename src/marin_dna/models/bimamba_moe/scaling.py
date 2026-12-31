"""Calibrated ScalingHeuristic for Bi-Mamba-2 MoE (Complete(d) MuonH WSD, Issues #628, #653, #655, #657, and #659)."""

import math
from dataclasses import dataclass

from marin_dna.models.bimamba_moe.flops import FlopBreakdown, compute_flops
from marin_dna.models.bimamba_moe.spec import (
    DEFAULT_CONV_INITIALIZER_RANGE,
    BiMamba2MoeSpec,
    default_initializer_range,
    default_moe_intermediate_size,
    default_num_layers,
)
from marin_dna.models.bimamba_moe.tokenization import VOCAB_SIZE

DEFAULT_SEQ_LEN = 8192
DEFAULT_MIN_BATCH_SIZE = 32
DEFAULT_TARGET_STEPS = 2**14
DEFAULT_WSM_WINDOW_FRACTION = 0.20
DEFAULT_WSD_DECAY_FRACTION = 0.20
DEFAULT_BCRIT_REF_TPB = 1743.5 * DEFAULT_SEQ_LEN
DEFAULT_BCRIT_REF_TOKENS = 41.2e9
DEFAULT_BCRIT_TOKENS_EXP = 0.4763
DEFAULT_BCRIT_CAP_FRACTION = 0.20
_SUPPORTED_LR_SCHEDULES = ("wsm", "wsd")


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_finite_real(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _ceil_to_quarter_octave(x: float) -> int:
    """Round up to the nearest quarter-octave grid point {4, 5, 6, 7} * 2^(k-2)."""
    if x <= 1.0:
        return 1
    _, exp = math.frexp(x)
    k = exp - 1
    if k < 2:
        return math.ceil(x)
    step = 1 << (k - 2)
    return math.ceil(x / step) * step


def _floor_to_quarter_octave(x: float) -> int:
    """Round down to the nearest quarter-octave grid point {4, 5, 6, 7} * 2^(k-2)."""
    if x <= 1.0:
        return 1
    _, exp = math.frexp(x)
    k = exp - 1
    if k < 2:
        return math.floor(x)
    step = 1 << (k - 2)
    return math.floor(x / step) * step


@dataclass(frozen=True)
class ScaledTrainConfig:
    """Training hyperparameters derived by the calibrated MuonH ScalingHeuristic."""

    target_flops: float
    tokens: float
    seq_len: int
    batch_size: int
    tokens_per_batch: int
    num_steps: int
    adam_lr: float
    muonh_lr: float
    beta1: float
    beta2: float
    epsilon: float
    muon_momentum: float
    warmup_steps: int
    lr_schedule: str
    wsm_window_steps: int | None = None
    wsm_window_fraction: float | None = None
    decay_steps: int | None = None


@dataclass(frozen=True)
class ScalingRecommendation:
    """Complete deterministic output of ScalingHeuristic."""

    model_spec: BiMamba2MoeSpec
    flop_breakdown: FlopBreakdown
    train_config: ScaledTrainConfig


@dataclass(frozen=True)
class ScalingHeuristic:
    """Deterministic (hidden_size, budget) -> Bi-Mamba-2 MoE spec and MuonH recipe.

    Calibrated empirically across small-batch BO/grid sweeps (Issue #628),
    large-batch Adam beta2 sweeps at batch sizes 512, 1,024, and 2,048 (Issue #653),
    critical batch size sweeps across 10.3B, 41.2B, and 123.5B tokens (Issue #655),
    and multi-scale horizon/width/batch LR sweeps across 8B to 256B tokens and
    widths 384 to 1,024 (Issue #659):
    - Architecture: E=256, k=4, d_ff=ceil((d/2)/32)*32, d_shared=d,
      L=round(d / (64 + 4*log2(d) - 9)), head_dim=64, expand=2, d_state=128,
      ngroups=1, d_conv=4, chunk_size=128, vocab_size=64,
      initializer_range = init_scale_mult * (0.5 / sqrt(d)), conv_initializer_range = 0.02.
    - Schedule/LR (Complete(d) MuonH WSD default with 20% linear cooldown; WSM selectable):
      uncapped_batch = max(min_batch_size, qoct_ceil(tokens / (target_steps * seq_len)))
      cap_batch = max(min_batch_size, qoct_floor(bcrit_cap_fraction * bcrit_ref_tpb
                      * (tokens / bcrit_ref_tokens)^bcrit_tokens_exp / seq_len))
      batch_size = batch_size or min(uncapped_batch, cap_batch)
      muonh_lr = min(max_lr, lr_coeff * tokens^lr_tokens_exp * tpb^lr_tpb_exp * d^lr_dim_exp)
               = min(max_lr, 0.041114 * tokens^-0.299155 * tpb^0.5 * d^-0.306341)
      adam_lr = min(max_lr, adam_to_muon_ratio * muonh_lr)
      beta2 = clip(beta2_base^(tpb / beta2_ref_tpb), min_beta2, max_beta2)
      epsilon = epsilon_coeff * sqrt(tokens / tpb)
    """

    num_experts: int = 256
    num_experts_per_token: int = 4
    head_dim: int = 64
    expand: int = 2
    d_state: int = 128
    ngroups: int = 1
    d_conv: int = 4
    chunk_size: int = 128
    vocab_size: int = VOCAB_SIZE
    init_scale_mult: float = 3.2170

    lr_coeff: float = 0.041114
    lr_tokens_exp: float = -0.299155
    lr_tpb_exp: float = 0.5
    lr_dim_exp: float = -0.306341
    adam_to_muon_ratio: float = 1.2474
    epsilon_coeff: float = 8.6545e-9
    beta1: float = 0.9426
    beta2_base: float = 0.98
    beta2_reference_tpb: int = 262_144
    min_beta2: float = 0.98
    max_beta2: float = 0.9999
    muon_momentum: float = 0.8887
    max_learning_rate: float = 0.05
    warmup_fraction: float = 0.01
    lr_schedule: str = "wsd"
    wsm_window_fraction: float | None = None
    decay_fraction: float | None = None

    target_steps: int = DEFAULT_TARGET_STEPS
    min_batch_size: int = DEFAULT_MIN_BATCH_SIZE
    bcrit_ref_tpb: float = DEFAULT_BCRIT_REF_TPB
    bcrit_ref_tokens: float = DEFAULT_BCRIT_REF_TOKENS
    bcrit_tokens_exp: float = DEFAULT_BCRIT_TOKENS_EXP
    bcrit_cap_fraction: float | None = DEFAULT_BCRIT_CAP_FRACTION

    def __post_init__(self) -> None:
        if not math.isfinite(self.init_scale_mult) or self.init_scale_mult <= 0.0:
            raise ValueError(
                f"init_scale_mult must be positive and finite, got {self.init_scale_mult!r}"
            )
        if not math.isfinite(self.lr_coeff) or self.lr_coeff <= 0.0:
            raise ValueError(
                f"lr_coeff must be positive and finite, got {self.lr_coeff!r}"
            )
        for exp_name in ("lr_tokens_exp", "lr_tpb_exp", "lr_dim_exp"):
            exp_val = getattr(self, exp_name)
            if not _is_finite_real(exp_val):
                raise ValueError(f"{exp_name} must be finite, got {exp_val!r}")
        if not math.isfinite(self.adam_to_muon_ratio) or self.adam_to_muon_ratio <= 0.0:
            raise ValueError(
                "adam_to_muon_ratio must be positive and finite, got "
                f"{self.adam_to_muon_ratio!r}"
            )
        if not math.isfinite(self.epsilon_coeff) or self.epsilon_coeff < 0.0:
            raise ValueError(
                f"epsilon_coeff must be non-negative and finite, got {self.epsilon_coeff!r}"
            )
        if not math.isfinite(self.max_learning_rate) or self.max_learning_rate <= 0.0:
            raise ValueError(
                f"max_learning_rate must be positive and finite, got {self.max_learning_rate!r}"
            )
        if not (0.0 < self.beta1 < 1.0):
            raise ValueError(f"beta1 must be in (0.0, 1.0), got {self.beta1!r}")
        if not (0.0 < self.beta2_base < 1.0):
            raise ValueError(
                f"beta2_base must be in (0.0, 1.0), got {self.beta2_base!r}"
            )
        if not _is_positive_int(self.beta2_reference_tpb):
            raise ValueError(
                f"beta2_reference_tpb must be a positive integer, got {self.beta2_reference_tpb!r}"
            )
        if not (0.0 < self.min_beta2 <= self.max_beta2 < 1.0):
            raise ValueError(
                "min_beta2 and max_beta2 must satisfy 0 < min_beta2 <= max_beta2 < 1, "
                f"got ({self.min_beta2!r}, {self.max_beta2!r})"
            )
        if not (0.0 < self.muon_momentum < 1.0):
            raise ValueError(
                f"muon_momentum must be in (0.0, 1.0), got {self.muon_momentum!r}"
            )
        if not _is_finite_real(self.bcrit_ref_tpb) or self.bcrit_ref_tpb <= 0.0:
            raise ValueError(
                f"bcrit_ref_tpb must be positive and finite, got {self.bcrit_ref_tpb!r}"
            )
        if not _is_finite_real(self.bcrit_ref_tokens) or self.bcrit_ref_tokens <= 0.0:
            raise ValueError(
                "bcrit_ref_tokens must be positive and finite, got "
                f"{self.bcrit_ref_tokens!r}"
            )
        if not _is_finite_real(self.bcrit_tokens_exp) or self.bcrit_tokens_exp < 0.0:
            raise ValueError(
                "bcrit_tokens_exp must be non-negative and finite, got "
                f"{self.bcrit_tokens_exp!r}"
            )
        if self.bcrit_cap_fraction is not None and (
            not _is_finite_real(self.bcrit_cap_fraction)
            or self.bcrit_cap_fraction <= 0.0
        ):
            raise ValueError(
                "bcrit_cap_fraction must be positive and finite when set, got "
                f"{self.bcrit_cap_fraction!r}"
            )
        if self.lr_schedule not in _SUPPORTED_LR_SCHEDULES:
            raise ValueError(
                f"lr_schedule must be one of {_SUPPORTED_LR_SCHEDULES}, got {self.lr_schedule!r}"
            )
        if not (0.0 <= self.warmup_fraction < 1.0):
            raise ValueError(
                f"warmup_fraction must be in [0.0, 1.0), got {self.warmup_fraction!r}"
            )

        if self.lr_schedule == "wsm":
            if self.decay_fraction is not None:
                raise ValueError("WSM schedule does not accept decay_fraction")
            if self.wsm_window_fraction is None:
                object.__setattr__(
                    self, "wsm_window_fraction", DEFAULT_WSM_WINDOW_FRACTION
                )
            elif not (
                math.isfinite(self.wsm_window_fraction)
                and 0.0 < self.wsm_window_fraction <= 1.0
            ):
                raise ValueError(
                    "wsm_window_fraction must be in (0.0, 1.0], got "
                    f"{self.wsm_window_fraction!r}"
                )
            return

        if self.wsm_window_fraction is not None:
            raise ValueError("WSD schedule does not accept wsm_window_fraction")
        if self.decay_fraction is None:
            object.__setattr__(self, "decay_fraction", DEFAULT_WSD_DECAY_FRACTION)
        elif not (
            math.isfinite(self.decay_fraction) and 0.0 < self.decay_fraction <= 1.0
        ):
            raise ValueError(
                f"WSD schedule requires decay_fraction in (0.0, 1.0], got {self.decay_fraction!r}"
            )
        if self.warmup_fraction + self.decay_fraction > 1.0:
            raise ValueError(
                f"WSD warmup_fraction ({self.warmup_fraction}) + decay_fraction "
                f"({self.decay_fraction}) cannot exceed 1.0"
            )

    def build_model_spec(self, hidden_size: int) -> BiMamba2MoeSpec:
        """Construct the deterministic BiMamba2MoeSpec for a given hidden dimension."""
        if not _is_positive_int(hidden_size):
            raise ValueError(
                f"hidden_size must be a positive integer, got {hidden_size!r}"
            )
        d_inner = self.expand * hidden_size
        if d_inner % self.head_dim != 0:
            raise ValueError(
                f"expand * hidden_size ({d_inner}) must be divisible by head_dim ({self.head_dim})"
            )
        num_heads = d_inner // self.head_dim
        return BiMamba2MoeSpec(
            vocab_size=self.vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=default_num_layers(hidden_size),
            num_heads=num_heads,
            head_dim=self.head_dim,
            expand=self.expand,
            d_state=self.d_state,
            ngroups=self.ngroups,
            d_conv=self.d_conv,
            chunk_size=self.chunk_size,
            num_experts=self.num_experts,
            num_experts_per_token=self.num_experts_per_token,
            moe_intermediate_size=default_moe_intermediate_size(hidden_size),
            shared_expert_intermediate_size=hidden_size,
            initializer_range=self.init_scale_mult
            * default_initializer_range(hidden_size),
            conv_initializer_range=DEFAULT_CONV_INITIALIZER_RANGE,
        )

    def recommend(
        self,
        *,
        hidden_size: int,
        target_flops: float | None = None,
        tokens: float | None = None,
        batch_size: int | None = None,
        seq_len: int = DEFAULT_SEQ_LEN,
    ) -> ScalingRecommendation:
        """Map an explicit hidden_size and training budget to ModelSpec + ScaledTrainConfig."""
        if not _is_positive_int(hidden_size):
            raise ValueError(
                f"hidden_size must be a positive integer, got {hidden_size!r}"
            )
        if not _is_positive_int(seq_len):
            raise ValueError(f"seq_len must be a positive integer, got {seq_len!r}")
        if (target_flops is None) == (tokens is None):
            raise ValueError(
                "Specify exactly one of target_flops or tokens (they are mutually exclusive)"
            )
        if batch_size is not None and not _is_positive_int(batch_size):
            raise ValueError(
                f"batch_size must be a positive integer when provided, got {batch_size!r}"
            )

        model_spec = self.build_model_spec(hidden_size)
        flop_breakdown = compute_flops(model_spec)

        if target_flops is not None:
            resolved_target_flops = float(target_flops)
            if not math.isfinite(resolved_target_flops) or resolved_target_flops <= 0.0:
                raise ValueError(
                    f"target_flops must be positive and finite, got {target_flops!r}"
                )
            resolved_tokens = (
                resolved_target_flops / flop_breakdown.train_flops_per_token
            )
        else:
            assert tokens is not None
            resolved_tokens = float(tokens)
            if not math.isfinite(resolved_tokens) or resolved_tokens <= 0.0:
                raise ValueError(f"tokens must be positive and finite, got {tokens!r}")
            resolved_target_flops = (
                resolved_tokens * flop_breakdown.train_flops_per_token
            )

        if batch_size is not None:
            resolved_batch_size = batch_size
        else:
            batch_exact = resolved_tokens / (self.target_steps * seq_len)
            uncapped_batch = max(
                self.min_batch_size, _ceil_to_quarter_octave(batch_exact)
            )
            if self.bcrit_cap_fraction is not None:
                max_tpb = (
                    self.bcrit_cap_fraction
                    * self.bcrit_ref_tpb
                    * (
                        (resolved_tokens / self.bcrit_ref_tokens)
                        ** self.bcrit_tokens_exp
                    )
                )
                cap_batch = max(
                    self.min_batch_size,
                    _floor_to_quarter_octave(max_tpb / seq_len),
                )
                resolved_batch_size = min(uncapped_batch, cap_batch)
            else:
                resolved_batch_size = uncapped_batch

        tokens_per_batch = resolved_batch_size * seq_len
        num_steps = max(1, round(resolved_tokens / tokens_per_batch))

        muonh_lr = min(
            self.max_learning_rate,
            self.lr_coeff
            * (resolved_tokens**self.lr_tokens_exp)
            * (tokens_per_batch**self.lr_tpb_exp)
            * (hidden_size**self.lr_dim_exp),
        )
        adam_lr = min(self.max_learning_rate, self.adam_to_muon_ratio * muonh_lr)
        beta2 = max(
            self.min_beta2,
            min(
                self.max_beta2,
                self.beta2_base ** (tokens_per_batch / self.beta2_reference_tpb),
            ),
        )
        epsilon = self.epsilon_coeff * math.sqrt(resolved_tokens / tokens_per_batch)

        warmup_steps = (
            max(1, round(num_steps * self.warmup_fraction))
            if self.warmup_fraction > 0.0
            else 0
        )
        wsm_window_steps: int | None = None
        decay_steps: int | None = None
        if self.lr_schedule == "wsm":
            assert self.wsm_window_fraction is not None
            wsm_window_steps = max(
                1, min(num_steps, round(num_steps * self.wsm_window_fraction))
            )
        else:
            assert self.decay_fraction is not None
            decay_steps = max(1, round(num_steps * self.decay_fraction))
            if warmup_steps + decay_steps > num_steps:
                decay_steps = max(1, num_steps - warmup_steps)
                warmup_steps = min(warmup_steps, num_steps - decay_steps)

        train_config = ScaledTrainConfig(
            target_flops=resolved_target_flops,
            tokens=resolved_tokens,
            seq_len=seq_len,
            batch_size=resolved_batch_size,
            tokens_per_batch=tokens_per_batch,
            num_steps=num_steps,
            adam_lr=adam_lr,
            muonh_lr=muonh_lr,
            beta1=self.beta1,
            beta2=beta2,
            epsilon=epsilon,
            muon_momentum=self.muon_momentum,
            warmup_steps=warmup_steps,
            lr_schedule=self.lr_schedule,
            wsm_window_steps=wsm_window_steps,
            wsm_window_fraction=self.wsm_window_fraction,
            decay_steps=decay_steps,
        )
        return ScalingRecommendation(
            model_spec=model_spec,
            flop_breakdown=flop_breakdown,
            train_config=train_config,
        )
