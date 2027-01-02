"""Canonical schema constants and exact RC-equivariant window slicers for the CDS eval ladder."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from marin_dna.data.dna import reverse_complement

DEFAULT_DATASET_REPO = "marin-dna/evals-cds-ladder-v1"
WINDOW_LEN = 16_383
WINDOW_CENTER = 8_191
MLM_WINDOW_LEN = 8_192
MLM_CENTER_INDEX = 4_096
CLM_HALF_SPAN_16KB = 8_192
CLM_HALF_SPAN_8KB = 4_097

MIN_PAIRS_PER_SPECIES = 50
MIN_SPECIES_PER_CLADE = 2
NUM_CV_FOLDS = 5


class TrackId(StrEnum):
    """Top-level evaluation tracks kept strictly separate in reporting."""

    PUBLISHED = "published"
    LADDER = "ladder"
    BOUNDARY = "boundary"


class TaskId(StrEnum):
    """Canonical task IDs spanning published anchors, CDS decoy ladder, and boundaries."""

    P1 = "P1"
    P2 = "P2"
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    L4 = "L4"
    L5 = "L5"
    L6 = "L6"
    B3 = "B3"
    B4 = "B4"


class DomainGroup(StrEnum):
    """Two-domain split used for domain-specific probes and 50/50 cross-domain weighting."""

    EUKARYOTA = "eukaryota"
    PROKARYOTA = "prokaryota"


class ProbeFamily(StrEnum):
    """Supported linear, MLP, and GBDT frozen-representation probe families."""

    LOGREG = "logreg"
    MLP_1H = "mlp_1h"
    GBDT = "gbdt"


TASK_ORDER: tuple[str, ...] = (
    TaskId.P1,
    TaskId.P2,
    TaskId.L1,
    TaskId.L2,
    TaskId.L3,
    TaskId.L4,
    TaskId.L5,
    TaskId.L6,
    TaskId.B3,
    TaskId.B4,
)

LADDER_TASKS: tuple[str, ...] = (
    TaskId.L1,
    TaskId.L2,
    TaskId.L3,
    TaskId.L4,
    TaskId.L5,
    TaskId.L6,
)

BOUNDARY_TASKS: tuple[str, ...] = (TaskId.B3, TaskId.B4)
BOUNDARY_ZONES: tuple[str, ...] = ("midpoint", "boundary_5p", "boundary_3p")

EUK_MACRO_TASKS: tuple[str, ...] = (
    TaskId.P1,
    TaskId.L1,
    TaskId.L2,
    TaskId.L3,
    TaskId.L4,
    TaskId.L5,
    TaskId.L6,
)
PROK_MACRO_TASKS: tuple[str, ...] = (
    TaskId.P1,
    TaskId.L1,
    TaskId.L2,
    TaskId.L3,
    TaskId.L6,
)

EUK_TASKS: tuple[str, ...] = (
    TaskId.P1,
    TaskId.P2,
    TaskId.L1,
    TaskId.L2,
    TaskId.L3,
    TaskId.L4,
    TaskId.L5,
    TaskId.L6,
    TaskId.B3,
    TaskId.B4,
)
PROK_TASKS: tuple[str, ...] = (
    TaskId.P1,
    TaskId.L1,
    TaskId.L2,
    TaskId.L3,
    TaskId.L6,
    TaskId.B3,
)

TRACK_BY_TASK: dict[str, str] = {
    TaskId.P1: TrackId.PUBLISHED,
    TaskId.P2: TrackId.PUBLISHED,
    TaskId.L1: TrackId.LADDER,
    TaskId.L2: TrackId.LADDER,
    TaskId.L3: TrackId.LADDER,
    TaskId.L4: TrackId.LADDER,
    TaskId.L5: TrackId.LADDER,
    TaskId.L6: TrackId.LADDER,
    TaskId.B3: TrackId.BOUNDARY,
    TaskId.B4: TrackId.BOUNDARY,
}

EUK_CLADES: tuple[str, ...] = (
    "mammal",
    "other_vertebrate",
    "invertebrate",
    "plant",
    "fungi",
    "protozoa",
)
PROK_CLADES: tuple[str, ...] = ("bacteria", "archaea")
ANIMAL_CLADES: tuple[str, ...] = ("mammal", "other_vertebrate", "invertebrate")

L6_IDENTITY_BINS: tuple[tuple[str, float, float], ...] = (
    ("<75%", 0.0, 0.75),
    ("75-85%", 0.75, 0.85),
    ("85-95%", 0.85, 0.95),
    (">95%", 0.95, 1.0001),
)

POSITIONS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "position_id",
    "pair_id",
    "role",
    "track",
    "task_id",
    "stratum",
    "pos_zone",
    "boundary_type",
    "domain",
    "clade",
    "species",
    "species_tax_id",
    "assembly",
    "source_split",
    "pretrain_novelty",
    "cv_fold",
    "seq_id",
    "pos_0based",
    "cds_plus",
    "cds_minus",
    "feature_strand",
    "gene_id",
    "neg_subtype",
    "codon_table",
    "dist_to_boundary_bp",
    "local_gc_100bp",
    "repeat_frac_50bp",
)

PAIRS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "task_id",
    "pos_position_id",
    "neg_position_id",
    "pair_strategy",
    "pair_distance_bp",
    "aln_status",
    "aln_identity",
    "aln_length",
    "aln_pseudo_cov",
    "aln_local_identity_50bp",
    "aln_score",
    "aln_same_contig",
)


def domain_to_group(domain: str) -> str:
    """Map fine-grained taxonomic domain (eukaryota/bacteria/archaea) to probe domain group."""
    if domain == "eukaryota":
        return DomainGroup.EUKARYOTA
    if domain in ("bacteria", "archaea"):
        return DomainGroup.PROKARYOTA
    raise ValueError(f"Unsupported domain: {domain!r}")


def slice_mlm_windows(seq_16383: str) -> tuple[str, str]:
    """Slice a centered 16,383-bp window into RC-equivariant 8,192-bp MLM fwd and RC passes.

    Given ``w = ref[pos - 8191 : pos + 8192]`` (so ``w[8191] == ref[pos]``):
    - ``seq_fwd = w[4095 : 12287]`` (``ref[pos - 4096 : pos + 4096]``)
    - ``seq_rc  = rc(w[4096 : 12288])`` (``rc(ref[pos - 4095 : pos + 4097])``)

    Both passes place the target base at index 4,096 with 4,096 bp upstream and
    4,095 bp downstream, preserving exact equivariance ``slice(rc(w)) == (rc, fwd)``.
    """
    if len(seq_16383) != WINDOW_LEN:
        raise ValueError(
            f"Expected {WINDOW_LEN}-bp centered window, got length {len(seq_16383)}"
        )
    seq_fwd = seq_16383[4095:12287]
    seq_rc = reverse_complement(seq_16383[4096:12288])
    return seq_fwd, seq_rc


def slice_clm_windows(
    seq_16383: str,
    *,
    half_span: int = CLM_HALF_SPAN_16KB,
) -> tuple[str, str]:
    """Slice a centered 16,383-bp window into RC-equivariant CLM left and RC-right passes.

    - ``half_span=8192`` (16 kb): ``w[0:8192]`` and ``rc(w[8191:16383])``
    - ``half_span=4097`` (8 kb control): ``w[4095:8192]`` and ``rc(w[8191:12288])``

    Both passes place the target base at the final token ``[-1]`` and satisfy
    exact equivariance ``slice(rc(w)) == (rc, fwd)``.
    """
    if len(seq_16383) != WINDOW_LEN:
        raise ValueError(
            f"Expected {WINDOW_LEN}-bp centered window, got length {len(seq_16383)}"
        )
    if not (1 <= half_span <= CLM_HALF_SPAN_16KB):
        raise ValueError(
            f"half_span must be in [1, {CLM_HALF_SPAN_16KB}], got {half_span}"
        )
    seq_fwd = seq_16383[WINDOW_CENTER + 1 - half_span : WINDOW_CENTER + 1]
    seq_rc = reverse_complement(seq_16383[WINDOW_CENTER : WINDOW_CENTER + half_span])
    return seq_fwd, seq_rc


def default_candidate_block_indices(num_hidden_layers: int) -> list[int]:
    """Return 0-based block indices at 50%, 75%, 87.5%, and 100% of backbone depth."""
    if num_hidden_layers <= 0:
        raise ValueError(f"num_hidden_layers must be positive, got {num_hidden_layers}")
    indices = {
        min(num_hidden_layers - 1, max(0, round(num_hidden_layers * frac) - 1))
        for frac in (0.50, 0.75, 0.875, 1.00)
    }
    return sorted(indices)


def assert_embeddings_finite(arr: Any, *, label: str = "embeddings") -> None:
    """Raise ValueError if a float or raw-bfloat16 (uint16) array contains NaN or Inf."""
    import numpy as np

    a = np.asarray(arr)
    if a.size == 0:
        return
    if a.dtype == np.uint16:
        # IEEE 754 bfloat16: exponent bits 0x7F80 all 1s indicates Inf or NaN.
        n_bad = int(np.sum((a & np.uint16(0x7F80)) == np.uint16(0x7F80)))
    else:
        n_bad = int(np.sum(~np.isfinite(a)))
    if n_bad > 0:
        raise ValueError(
            f"Non-finite values detected in {label}: {n_bad}/{a.size} entries are NaN/Inf "
            f"(dtype={a.dtype}, shape={a.shape})"
        )


def encode_bf16_u16(arr: Any, *, label: str = "embeddings") -> Any:
    """Encode finite float array as exact round-to-nearest-even IEEE bfloat16 in uint16."""
    import numpy as np

    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    assert_embeddings_finite(f32, label=label)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    assert_embeddings_finite(bf16, label=f"{label}[bf16]")
    return bf16


def decode_bf16_u16(arr: Any) -> Any:
    """Decode uint16 raw bfloat16 storage (or cast any numeric array) to float32."""
    import numpy as np

    a = np.asarray(arr)
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return np.asarray(a, dtype=np.float32)
