"""Pure-Python configuration, domain grouping, and metric monikers for decontaminated validation."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

PINNED_DECONTAM_VAL_PREFIX = (
    "s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-decontam-v1"
)

# ==============================================================================
# !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
# WARNING: NEVER CHANGE THIS SEED WITHOUT EXPLICIT HUMAN APPROVAL!
# !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
# `PINNED_VALIDATION_EVAL_SEED` is the SINGLE shared fixed-mask seed for ALL
# MLM validation datasets (current and future). Every validation loader and
# training run must route through this constant.
#
# Changing this value draws a different 15% MLM mask (and subsampling order)
# across validation windows, introducing a silent vertical loss offset
# (~0.3–1.0 mnat on `val/loss`, ~1.5–3.0 mnat on `val/novel_loss`) that breaks
# cross-experiment comparability (as happened when PR #643 overrode eval_seed
# to 42).
#
# - NEVER re-expose `eval_seed` as a configurable field on `ValidationConfig`.
# - NEVER introduce a separate per-dataset or per-harness validation seed.
# - NEVER change `PINNED_VALIDATION_EVAL_SEED` without explicit sign-off.
# ==============================================================================
PINNED_VALIDATION_EVAL_SEED: int = 2026

# Pinned PR #610 Phase 1 300B realized training token counts per stratum.
PHASE1_STRATA_TOKENS: dict[str, int] = {
    "gtdb_v220_imgpr": 53_720_689_585,
    "metagenomes": 71_627_535_260,
    "imgvr_untagged": 8_953_443_054,
    "mrna_splice_promoter": 26_860_327_276,
    "mrna": 26_860_328_601,
    "eukaryotic_genic_windows": 104_429_268_533,
    "organelle": 1_492_292_824,
    "ncrna": 5_968_971_761,
    "promoters": 59_690_118,
}

_PHASE1_TOTAL_TOKENS = sum(PHASE1_STRATA_TOKENS.values())
PHASE1_STRATA_TOKEN_SHARES: dict[str, float] = {
    stratum: float(tokens) / float(_PHASE1_TOTAL_TOKENS)
    for stratum, tokens in PHASE1_STRATA_TOKENS.items()
}

BIOLOGICAL_DOMAINS: tuple[str, ...] = ("prokaryotes", "eukaryotes", "viruses")

PHASE1_DOMAIN_STRATA: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "prokaryotes": ("gtdb_v220_imgpr", "metagenomes"),
        "eukaryotes": (
            "eukaryotic_genic_windows",
            "mrna",
            "mrna_splice_promoter",
            "ncrna",
            "promoters",
            "organelle",
        ),
        "viruses": ("imgvr_untagged",),
    }
)

PHASE1_STRATUM_TO_DOMAIN: Mapping[str, str] = MappingProxyType(
    {
        stratum: domain
        for domain, strata in PHASE1_DOMAIN_STRATA.items()
        for stratum in strata
    }
)

assert set(PHASE1_STRATUM_TO_DOMAIN.keys()) == set(PHASE1_STRATA_TOKENS.keys())

DEFAULT_SOFTMASK_REPEAT_WEIGHT = 0.1
REPEAT_RATIO_10TO1 = "10to1"
REPEAT_RATIO_1TO1 = "1to1"
REPEAT_RATIOS: tuple[str, ...] = (REPEAT_RATIO_10TO1, REPEAT_RATIO_1TO1)


def is_10to1_repeat_weight(repeat_weight: float) -> bool:
    """Return whether ``repeat_weight`` matches the canonical 10:1 softmask ratio (0.1)."""
    return math.isfinite(repeat_weight) and math.isclose(
        repeat_weight,
        DEFAULT_SOFTMASK_REPEAT_WEIGHT,
        rel_tol=0.0,
        abs_tol=1e-9,
    )


HOMOLOGY_TIERS: tuple[str, ...] = ("novel", "homologous")
VALIDATION_TIERS: tuple[str, ...] = ("combined", *HOMOLOGY_TIERS)

# Single 1:1 short moniker registry strictly scoped to val/ headline metrics.
VAL_METRIC_MONIKERS: Mapping[str, str] = MappingProxyType(
    {
        "phase1": "val/loss",
        "domain": "val/domain_loss",
        "novel": "val/novel_loss",
        "homologous": "val/homologous_loss",
    }
)


def resolve_val_metric_moniker(moniker: str) -> str:
    """Resolve a headline validation moniker strictly 1:1 to its ``val/`` metric key."""
    try:
        return VAL_METRIC_MONIKERS[moniker]
    except KeyError as exc:
        valid = ", ".join(VAL_METRIC_MONIKERS)
        raise ValueError(
            f"Unknown validation metric moniker {moniker!r}; expected one of: {valid}"
        ) from exc


@dataclass(frozen=True)
class ValidationConfig:
    """Configuration for deterministic fixed-mask MLM validation on decontaminated Phase 1."""

    data_prefix: str = PINNED_DECONTAM_VAL_PREFIX
    mask_prob: float = 0.15
    repeat_weight: float = DEFAULT_SOFTMASK_REPEAT_WEIGHT
    eval_every: int = 0
    eval_final: bool = False
    eval_merged_windows: bool = True
    max_windows_per_stratum: int | None = None
    batch_size: int = 8
    require_all_phase1_strata: bool = True

    @property
    def eval_seed(self) -> int:
        """Read-only pinned validation mask seed shared across all validation datasets."""
        return PINNED_VALIDATION_EVAL_SEED

    def __post_init__(self) -> None:
        if not isinstance(self.data_prefix, str) or not self.data_prefix.strip():
            raise ValueError(
                "ValidationConfig.data_prefix must be a non-empty path or s3:// URI"
            )
        if not (0.0 < self.mask_prob <= 1.0):
            raise ValueError(f"mask_prob must be in (0, 1], got {self.mask_prob}")
        if not is_10to1_repeat_weight(self.repeat_weight):
            raise ValueError(
                "ValidationConfig.repeat_weight must equal "
                f"{DEFAULT_SOFTMASK_REPEAT_WEIGHT} (10:1 softmask repeat ratio), "
                f"got {self.repeat_weight}"
            )
        if self.eval_every < 0:
            raise ValueError(f"eval_every must be >= 0, got {self.eval_every}")
        if (
            self.max_windows_per_stratum is not None
            and self.max_windows_per_stratum < 1
        ):
            raise ValueError(
                "max_windows_per_stratum must be >= 1 when set, "
                f"got {self.max_windows_per_stratum}"
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
