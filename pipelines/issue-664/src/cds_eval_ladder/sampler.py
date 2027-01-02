"""Deterministic per-genome sampler across P1-P2, L1-L6, and B3-B4 with strict invariant checks."""

from __future__ import annotations

import bisect
import hashlib
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import requests
from marin_dna.evals.cds_ladder.schema import (
    TRACK_BY_TASK,
    WINDOW_CENTER,
    WINDOW_LEN,
    TaskId,
)

from cds_eval_ladder.gff_masks import (
    AdjacentPairCandidate,
    ContigMasks,
    FeatureInterval,
    ParsedGenomeAnnotations,
    subtract_mask_from_interval,
)
from cds_eval_ladder.homolog_l6 import align_and_sample_l6_pseudogenes
from cds_eval_ladder.roster import EVO2_GIT_REVISION, GenomeEntry

logger = logging.getLogger(__name__)

_VALID_BASES = frozenset({"A", "C", "G", "T", "a", "c", "g", "t"})
_GC_BASES = frozenset({"G", "C", "g", "c"})

POSITIONS_SCHEMA: dict[str, Any] = {
    "position_id": pl.String,
    "pair_id": pl.String,
    "role": pl.String,
    "track": pl.String,
    "task_id": pl.String,
    "stratum": pl.String,
    "pos_zone": pl.String,
    "boundary_type": pl.String,
    "domain": pl.String,
    "clade": pl.String,
    "species": pl.String,
    "species_tax_id": pl.Int64,
    "assembly": pl.String,
    "source_split": pl.String,
    "pretrain_novelty": pl.String,
    "cv_fold": pl.Int8,
    "seq_id": pl.String,
    "pos_0based": pl.Int64,
    "cds_plus": pl.Int8,
    "cds_minus": pl.Int8,
    "gener_label_plus": pl.Int8,
    "gener_label_minus": pl.Int8,
    "feature_strand": pl.String,
    "gene_id": pl.String,
    "neg_subtype": pl.String,
    "codon_table": pl.Int16,
    "dist_to_boundary_bp": pl.Int32,
    "local_gc_100bp": pl.Float32,
    "repeat_frac_50bp": pl.Float32,
}

PAIRS_SCHEMA: dict[str, Any] = {
    "pair_id": pl.String,
    "task_id": pl.String,
    "pos_position_id": pl.String,
    "neg_position_id": pl.String,
    "pair_strategy": pl.String,
    "pair_distance_bp": pl.Int64,
    "aln_status": pl.String,
    "aln_identity": pl.Float32,
    "aln_length": pl.Int32,
    "aln_pseudo_cov": pl.Float32,
    "aln_local_identity_50bp": pl.Float32,
    "aln_score": pl.Int32,
    "aln_same_contig": pl.Boolean,
}

SEQUENCES_SCHEMA: dict[str, Any] = {
    "position_id": pl.String,
    "sequence": pl.String,
}


def genome_rng(assembly: str, *, base_seed: int = 20260664) -> np.random.Generator:
    """Deterministic per-genome RNG derived from assembly accession and base seed."""
    digest = hashlib.sha256(f"{base_seed}:{assembly}".encode()).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed_int)


def extract_centered_window(seq: str, pos: int, *, is_circular: bool) -> str:
    """Extract exact 16,383-bp window centered at 0-based ``pos`` (index 8,191 == seq[pos])."""
    length = len(seq)
    if length < WINDOW_LEN:
        raise ValueError(f"Contig shorter than {WINDOW_LEN}: {length}")
    if not is_circular:
        start = pos - WINDOW_CENTER
        end = pos + WINDOW_CENTER + 1
        if start < 0 or end > length:
            raise ValueError(
                f"Linear pos {pos} out of valid window bounds [{WINDOW_CENTER}, {length - WINDOW_CENTER - 1}]"
            )
        return seq[start:end]

    start = (pos - WINDOW_CENTER) % length
    end = start + WINDOW_LEN
    if end <= length:
        return seq[start:end]
    return seq[start:] + seq[: end - length]


def compute_window_stats(window_16383: str) -> tuple[float, float]:
    """Compute (local_gc_100bp, repeat_frac_50bp) around center index 8,191."""
    c = WINDOW_CENTER
    w100 = window_16383[c - 50 : c + 50]
    acgt = sum(1 for ch in w100 if ch in _VALID_BASES)
    gc = sum(1 for ch in w100 if ch in _GC_BASES)
    local_gc = float(gc / acgt) if acgt > 0 else 0.0
    w50 = window_16383[c - 25 : c + 25]
    lower = sum(1 for ch in w50 if "a" <= ch <= "z")
    repeat_frac = float(lower / len(w50)) if w50 else 0.0
    return local_gc, repeat_frac


def _p1_target_for_entry(entry: GenomeEntry) -> int:
    if entry.clade in ("mammal", "other_vertebrate"):
        return 25_000
    if entry.domain == "eukaryota":
        return 10_000
    return 2_000


def _valid_bounds(length: int, is_circular: bool) -> tuple[int, int]:
    if is_circular:
        return 0, length
    return WINDOW_CENTER, length - WINDOW_CENTER


def _sample_valid_base_in_interval(
    seq: str,
    start: int,
    end: int,
    *,
    is_circular: bool,
    rng: np.random.Generator,
    exclude_mask: np.ndarray | None = None,
    used_positions: set[int] | None = None,
) -> int | None:
    lo_b, hi_b = _valid_bounds(len(seq), is_circular)
    s = max(start, lo_b)
    e = min(end, hi_b)
    if e <= s:
        return None
    span = e - s
    # Fast rejection sampling for large intervals, exact enumeration for small intervals.
    if span > 64:
        for _ in range(32):
            pos = int(rng.integers(s, e))
            if used_positions is not None and pos in used_positions:
                continue
            if exclude_mask is not None and exclude_mask[pos] != 0:
                continue
            if seq[pos] in _VALID_BASES:
                return pos
    candidates = [
        p
        for p in range(s, e)
        if (used_positions is None or p not in used_positions)
        and (exclude_mask is None or exclude_mask[p] == 0)
        and seq[p] in _VALID_BASES
    ]
    if not candidates:
        return None
    return int(candidates[int(rng.integers(0, len(candidates)))])


def _sample_straddling_base(
    seq: str,
    junction: int,
    direction: int,
    interval: tuple[int, int],
    *,
    is_circular: bool,
    rng: np.random.Generator,
    exclude_mask: np.ndarray | None = None,
    used_positions: set[int] | None = None,
) -> int | None:
    """Sample a valid base 4..15 bp from ``junction`` in ``direction`` (+1 or -1) within interval."""
    lo_b, hi_b = _valid_bounds(len(seq), is_circular)
    length = len(seq)
    cands: list[int] = []
    for offset in range(4, 16):
        if direction > 0:
            raw_p = junction + offset - 1
            pos = raw_p % length if is_circular else raw_p
            if not is_circular and not (interval[0] <= pos < interval[1]):
                continue
        else:
            raw_p = junction - offset
            pos = raw_p % length if is_circular else raw_p
            if not is_circular and not (interval[0] <= pos < interval[1]):
                continue
        if not is_circular and not (lo_b <= pos < hi_b):
            continue
        if used_positions is not None and pos in used_positions:
            continue
        if exclude_mask is not None and exclude_mask[pos] != 0:
            continue
        if seq[pos] in _VALID_BASES:
            cands.append(pos)
    if not cands:
        return None
    return int(cands[int(rng.integers(0, len(cands)))])


def _pick_midpoint_base(
    seq: str,
    start: int,
    end: int,
    *,
    is_circular: bool,
    exclude_mask: np.ndarray | None = None,
    used_positions: set[int] | None = None,
) -> int | None:
    """Pick exact midpoint of [start, end), nudging minimally if N or excluded."""
    lo_b, hi_b = _valid_bounds(len(seq), is_circular)
    s = max(start, lo_b)
    e = min(end, hi_b)
    if e <= s:
        return None
    mid = (s + e) // 2
    max_delta = max(mid - s, e - 1 - mid)
    for delta in range(max_delta + 1):
        for p in (mid + delta, mid - delta) if delta > 0 else (mid,):
            if not (s <= p < e):
                continue
            if used_positions is not None and p in used_positions:
                continue
            if exclude_mask is not None and exclude_mask[p] != 0:
                continue
            if seq[p] in _VALID_BASES:
                return p
    return None


def _build_intergenic_index(
    masks: dict[str, ContigMasks],
    *,
    buffer_bp: int,
    is_circular: bool,
) -> dict[str, tuple[list[int], list[tuple[int, int]]]]:
    """Build sorted buffered intergenic intervals per contig for O(log M) nearest lookup."""
    by_contig: dict[str, tuple[list[int], list[tuple[int, int]]]] = {}
    for cid, cm in masks.items():
        raw_gaps = subtract_mask_from_interval(0, cm.length, cm.all_gene_mask, min_len=1)
        buffered: list[tuple[int, int]] = []
        lo_b, hi_b = _valid_bounds(cm.length, is_circular)
        for s, e in raw_gaps:
            bs = s + buffer_bp
            be = e - buffer_bp
            if not is_circular:
                bs = max(bs, lo_b)
                be = min(be, hi_b)
            if be > bs:
                buffered.append((bs, be))
        mids = [(s + e) // 2 for s, e in buffered]
        by_contig[cid] = (mids, buffered)
    return by_contig


def _nearest_interval(
    target_mid: int,
    mids: list[int],
    intervals: list[tuple[int, int]],
    *,
    contig_len: int,
    is_circular: bool,
) -> tuple[int, int] | None:
    if not mids:
        return None
    idx = bisect.bisect_left(mids, target_mid)
    cand_idxs = [i for i in (idx - 1, idx) if 0 <= i < len(mids)]
    if is_circular and len(mids) > 1:
        cand_idxs.extend([0, len(mids) - 1])

    def _dist(i: int) -> int:
        d = abs(mids[i] - target_mid)
        return min(d, contig_len - d) if is_circular else d

    best_i = min(set(cand_idxs), key=_dist)
    return intervals[best_i]


def sample_genome_tracks(
    entry: GenomeEntry,
    annotations: ParsedGenomeAnnotations,
    seqs_by_contig: dict[str, str],
    *,
    base_seed: int = 20260664,
    p1_target_override: int | None = None,
    pair_target: int = 250,
    boundary_loci_target: int = 100,
    minimap2_bin: Path | None = None,
    minimap2_threads: int = 4,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Sample all applicable tracks for one genome and strictly assert every spec invariant."""
    rng = genome_rng(entry.assembly, base_seed=base_seed)
    is_circ = annotations.is_circular
    is_prok = entry.domain != "eukaryota"
    masks = annotations.masks

    pos_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    seq_rows: list[dict[str, Any]] = []
    seen_pos_ids: set[str] = set()
    used_by_task_role: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    pair_counter: dict[str, int] = defaultdict(int)

    def _emit_position(
        *,
        task_id: str,
        stratum: str,
        role: str,
        pair_id: str | None,
        pos_zone: str,
        boundary_type: str,
        seq_id: str,
        pos_0based: int,
        feature_strand: str,
        gene_id: str | None,
        neg_subtype: str,
        dist_to_boundary_bp: int,
        use_p1_mask: bool = False,
    ) -> str:
        cm = masks[seq_id]
        seq = seqs_by_contig[seq_id]
        # Strict negative-exclusion assertions before emitting any row.
        if role == "neg":
            if task_id == TaskId.L6:
                assert cm.l6_guard_any[pos_0based] == 0, (
                    f"L6 negative hit CDS guard: {seq_id}:{pos_0based}"
                )
            elif task_id != TaskId.P2:
                assert cm.non_cds_guard_any[pos_0based] == 0, (
                    f"{task_id} negative hit CDS guard: {seq_id}:{pos_0based}"
                )
            if task_id == TaskId.L1:
                assert cm.all_gene_mask[pos_0based] == 0, (
                    f"L1 negative hit gene mask: {seq_id}:{pos_0based}"
                )
            if (not is_prok) and task_id in (TaskId.L3, TaskId.B3, TaskId.P2):
                assert cm.all_exon_ncrna_mask[pos_0based] == 0, (
                    f"{task_id} intron negative hit exon/ncRNA mask: {seq_id}:{pos_0based}"
                )

        window = extract_centered_window(seq, pos_0based, is_circular=is_circ)
        assert len(window) == WINDOW_LEN
        assert window[WINDOW_CENTER] in _VALID_BASES, f"Center base is N at {seq_id}:{pos_0based}"
        local_gc, repeat_frac = compute_window_stats(window)

        if use_p1_mask:
            cds_p = int(cm.cds_p1_plus[pos_0based])
            cds_m = int(cm.cds_p1_minus[pos_0based])
        else:
            cds_p = int(cm.cds_union_plus[pos_0based])
            cds_m = int(cm.cds_union_minus[pos_0based])
            if role == "neg" and task_id != TaskId.P2:
                assert cds_p == 0 and cds_m == 0

        g_p = (
            int(cm.gener_label_plus[pos_0based])
            if (task_id == TaskId.P1 and cm.gener_label_plus is not None)
            else None
        )
        g_m = (
            int(cm.gener_label_minus[pos_0based])
            if (task_id == TaskId.P1 and cm.gener_label_minus is not None)
            else None
        )

        # Include pos_zone when B3/B4 so midpoint/5p/3p never collide on position_id.
        role_tag = f"{role}_{pos_zone}" if task_id in (TaskId.B3, TaskId.B4) else role
        pos_id = f"{entry.assembly}:{seq_id}:{pos_0based}:{task_id}:{role_tag}"
        if pos_id in seen_pos_ids:
            raise RuntimeError(f"Duplicate position_id generated: {pos_id}")
        seen_pos_ids.add(pos_id)
        used_by_task_role[(task_id, role_tag, seq_id)].add(pos_0based)

        pos_rows.append(
            {
                "position_id": pos_id,
                "pair_id": pair_id,
                "role": role,
                "track": TRACK_BY_TASK[task_id],
                "task_id": task_id,
                "stratum": stratum,
                "pos_zone": pos_zone,
                "boundary_type": boundary_type,
                "domain": entry.domain,
                "clade": entry.clade,
                "species": entry.species,
                "species_tax_id": entry.species_tax_id,
                "assembly": entry.assembly,
                "source_split": entry.source_split,
                "pretrain_novelty": entry.pretrain_novelty,
                "cv_fold": entry.cv_fold,
                "seq_id": seq_id,
                "pos_0based": int(pos_0based),
                "cds_plus": cds_p,
                "cds_minus": cds_m,
                "gener_label_plus": g_p,
                "gener_label_minus": g_m,
                "feature_strand": feature_strand,
                "gene_id": gene_id,
                "neg_subtype": neg_subtype,
                "codon_table": entry.codon_table,
                "dist_to_boundary_bp": int(dist_to_boundary_bp),
                "local_gc_100bp": float(local_gc),
                "repeat_frac_50bp": float(repeat_frac),
            }
        )
        seq_rows.append({"position_id": pos_id, "sequence": window})
        return pos_id

    def _emit_pair(
        *,
        task_id: str,
        stratum: str,
        pos_zone: str,
        boundary_type: str,
        pair_strategy: str,
        pos_seq_id: str,
        pos_0based: int,
        pos_strand: str,
        pos_dist: int,
        neg_seq_id: str,
        neg_0based: int,
        neg_strand: str,
        neg_dist: int,
        gene_id: str | None,
        neg_subtype: str,
        pair_distance_bp: int,
        aln_status: str = "n/a",
        aln_identity: float | None = None,
        aln_length: int | None = None,
        aln_pseudo_cov: float | None = None,
        aln_local_identity_50bp: float | None = None,
        aln_score: int | None = None,
        aln_same_contig: bool | None = None,
    ) -> None:
        idx = pair_counter[task_id]
        pair_counter[task_id] += 1
        pair_id = f"{entry.assembly}:{task_id}:{idx:06d}"
        pos_pid = _emit_position(
            task_id=task_id,
            stratum=stratum,
            role="pos",
            pair_id=pair_id,
            pos_zone=pos_zone,
            boundary_type=boundary_type,
            seq_id=pos_seq_id,
            pos_0based=pos_0based,
            feature_strand=pos_strand,
            gene_id=gene_id,
            neg_subtype="none",
            dist_to_boundary_bp=pos_dist,
        )
        neg_pid = _emit_position(
            task_id=task_id,
            stratum=stratum,
            role="neg",
            pair_id=pair_id,
            pos_zone=pos_zone,
            boundary_type=boundary_type,
            seq_id=neg_seq_id,
            pos_0based=neg_0based,
            feature_strand=neg_strand,
            gene_id=gene_id,
            neg_subtype=neg_subtype,
            dist_to_boundary_bp=neg_dist,
        )
        pair_rows.append(
            {
                "pair_id": pair_id,
                "task_id": task_id,
                "pos_position_id": pos_pid,
                "neg_position_id": neg_pid,
                "pair_strategy": pair_strategy,
                "pair_distance_bp": int(pair_distance_bp),
                "aln_status": aln_status,
                "aln_identity": aln_identity,
                "aln_length": aln_length,
                "aln_pseudo_cov": aln_pseudo_cov,
                "aln_local_identity_50bp": aln_local_identity_50bp,
                "aln_score": aln_score,
                "aln_same_contig": aln_same_contig,
            }
        )

    # ------------------------------------------------------------------
    # Track P2 (evo2_exon) — Eukaryotes (including evo2_a39_extra)
    # ------------------------------------------------------------------
    if not is_prok and annotations.p2_pairs:
        by_gene: dict[str, list[AdjacentPairCandidate]] = defaultdict(list)
        for cand in annotations.p2_pairs:
            by_gene[cand.gene_id].append(cand)
        gene_keys = list(by_gene.keys())
        rng.shuffle(gene_keys)
        p2_emitted = 0
        for pass_idx in range(2):
            if p2_emitted >= pair_target:
                break
            cands_pool = (
                [by_gene[g][int(rng.integers(0, len(by_gene[g])))] for g in gene_keys]
                if pass_idx == 0
                else [c for g in gene_keys for c in by_gene[g]]
            )
            if pass_idx == 1:
                rng.shuffle(cands_pool)
            for cand in cands_pool:
                if p2_emitted >= pair_target:
                    break
                seq = seqs_by_contig[cand.seq_id]
                cm = masks[cand.seq_id]
                p_pos = _sample_valid_base_in_interval(
                    seq,
                    cand.pos_interval[0],
                    cand.pos_interval[1],
                    is_circular=False,
                    rng=rng,
                    used_positions=used_by_task_role[(TaskId.P2, "pos", cand.seq_id)],
                )
                n_pos = _sample_valid_base_in_interval(
                    seq,
                    cand.neg_interval[0],
                    cand.neg_interval[1],
                    is_circular=False,
                    rng=rng,
                    exclude_mask=cm.all_exon_ncrna_mask,
                    used_positions=used_by_task_role[(TaskId.P2, "neg", cand.seq_id)],
                )
                if p_pos is None or n_pos is None:
                    continue
                p_dist = min(p_pos - cand.pos_interval[0], cand.pos_interval[1] - 1 - p_pos)
                n_dist = min(n_pos - cand.neg_interval[0], cand.neg_interval[1] - 1 - n_pos)
                _emit_pair(
                    task_id=TaskId.P2,
                    stratum="evo2_exon",
                    pos_zone="uniform",
                    boundary_type="none",
                    pair_strategy="same_gene_feature",
                    pos_seq_id=cand.seq_id,
                    pos_0based=p_pos,
                    pos_strand=cand.strand,
                    pos_dist=p_dist,
                    neg_seq_id=cand.seq_id,
                    neg_0based=n_pos,
                    neg_strand=cand.strand,
                    neg_dist=n_dist,
                    gene_id=cand.gene_id,
                    neg_subtype="intron",
                    pair_distance_bp=abs(p_pos - n_pos),
                )
                p2_emitted += 1

    # evo2_a39_extra plants are strictly P2 test-only.
    l6_stats: dict[str, Any] = {}
    if entry.source_split == "evo2_a39_extra":
        return _finalize_tables(entry, pos_rows, pair_rows, seq_rows, annotations, l6_stats)

    # ------------------------------------------------------------------
    # Track P1 (gener_natural)
    # ------------------------------------------------------------------
    p1_target = (
        p1_target_override if p1_target_override is not None else _p1_target_for_entry(entry)
    )
    contig_ids = annotations.retained_contigs
    valid_spans = []
    for cid in contig_ids:
        lo_b, hi_b = _valid_bounds(masks[cid].length, is_circ)
        valid_spans.append(max(0, hi_b - lo_b))
    total_valid_span = sum(valid_spans)
    if total_valid_span > 0 and p1_target > 0:
        probs = np.array(valid_spans, dtype=np.float64) / float(total_valid_span)
        p1_emitted = 0
        attempts = 0
        max_attempts = p1_target * 20
        while p1_emitted < p1_target and attempts < max_attempts:
            batch_n = min((p1_target - p1_emitted) * 2 + 64, max_attempts - attempts)
            chosen_cidxs = rng.choice(len(contig_ids), size=batch_n, p=probs)
            for cidx in chosen_cidxs.tolist():
                if p1_emitted >= p1_target:
                    break
                attempts += 1
                cid = contig_ids[cidx]
                lo_b, hi_b = _valid_bounds(masks[cid].length, is_circ)
                pos = int(rng.integers(lo_b, hi_b))
                if pos in used_by_task_role[(TaskId.P1, "natural", cid)]:
                    continue
                if seqs_by_contig[cid][pos] not in _VALID_BASES:
                    continue
                cm = masks[cid]
                cp = int(cm.cds_p1_plus[pos])
                cm_v = int(cm.cds_p1_minus[pos])
                fstrand = (
                    "+" if (cp == 1 and cm_v == 0) else ("-" if (cm_v == 1 and cp == 0) else ".")
                )
                _emit_position(
                    task_id=TaskId.P1,
                    stratum="gener_natural",
                    role="natural",
                    pair_id=None,
                    pos_zone="uniform",
                    boundary_type="none",
                    seq_id=cid,
                    pos_0based=pos,
                    feature_strand=fstrand,
                    gene_id=None,
                    neg_subtype="none",
                    dist_to_boundary_bp=-1,
                    use_p1_mask=True,
                )
                p1_emitted += 1

    # Index canonical CDS exons per contig for nearest-CDS pairing (L2, L5).
    cds_exons_by_contig: dict[str, tuple[list[int], list[tuple[int, int, str, str]]]] = {}
    raw_cds_by_c: dict[str, list[tuple[int, int, str, str]]] = defaultdict(list)
    for feat in annotations.canonical_cds:
        for s, e in feat.blocks:
            raw_cds_by_c[feat.seq_id].append((s, e, feat.strand, feat.gene_id))
    for cid, items in raw_cds_by_c.items():
        items.sort(key=lambda x: (x[0] + x[1]) // 2)
        mids = [(x[0] + x[1]) // 2 for x in items]
        cds_exons_by_contig[cid] = (mids, items)

    def _nearest_cds_exon(cid: str, target_mid: int) -> tuple[int, int, str, str] | None:
        entry_c = cds_exons_by_contig.get(cid)
        if not entry_c or not entry_c[0]:
            return None
        mids, items = entry_c
        clen = masks[cid].length
        idx = bisect.bisect_left(mids, target_mid)
        cand_idxs = [i for i in (idx - 1, idx) if 0 <= i < len(mids)]
        if is_circ and len(mids) > 1:
            cand_idxs.extend([0, len(mids) - 1])

        def _d(i: int) -> int:
            d = abs(mids[i] - target_mid)
            return min(d, clen - d) if is_circ else d

        return items[min(set(cand_idxs), key=_d)]

    # ------------------------------------------------------------------
    # Track L1 (intergenic)
    # ------------------------------------------------------------------
    intergenic_buf = 50 if is_prok else 2_000
    intergenic_idx = _build_intergenic_index(masks, buffer_bp=intergenic_buf, is_circular=is_circ)
    cds_order = list(range(len(annotations.canonical_cds)))
    rng.shuffle(cds_order)
    l1_emitted = 0
    for c_i in cds_order:
        if l1_emitted >= pair_target:
            break
        feat = annotations.canonical_cds[c_i]
        mids, intervals = intergenic_idx.get(feat.seq_id, ([], []))
        if not intervals:
            continue
        blk = feat.blocks[int(rng.integers(0, len(feat.blocks)))]
        blk_mid = (blk[0] + blk[1]) // 2
        ig = _nearest_interval(
            blk_mid, mids, intervals, contig_len=masks[feat.seq_id].length, is_circular=is_circ
        )
        if ig is None:
            continue
        seq = seqs_by_contig[feat.seq_id]
        cm = masks[feat.seq_id]
        p_pos = _sample_valid_base_in_interval(
            seq,
            blk[0],
            blk[1],
            is_circular=is_circ,
            rng=rng,
            used_positions=used_by_task_role[(TaskId.L1, "pos", feat.seq_id)],
        )
        n_pos = _sample_valid_base_in_interval(
            seq,
            ig[0],
            ig[1],
            is_circular=is_circ,
            rng=rng,
            exclude_mask=np.bitwise_or(cm.non_cds_guard_any, cm.all_gene_mask),
            used_positions=used_by_task_role[(TaskId.L1, "neg", feat.seq_id)],
        )
        if p_pos is None or n_pos is None:
            continue
        clen = cm.length
        raw_d = abs(p_pos - n_pos)
        pdist = min(raw_d, clen - raw_d) if is_circ else raw_d
        _emit_pair(
            task_id=TaskId.L1,
            stratum="intergenic",
            pos_zone="uniform",
            boundary_type="none",
            pair_strategy="same_contig_feature",
            pos_seq_id=feat.seq_id,
            pos_0based=p_pos,
            pos_strand=feat.strand,
            pos_dist=min(p_pos - blk[0], blk[1] - 1 - p_pos),
            neg_seq_id=feat.seq_id,
            neg_0based=n_pos,
            neg_strand=".",
            neg_dist=min(n_pos - ig[0], ig[1] - 1 - n_pos),
            gene_id=None,
            neg_subtype="intergenic",
            pair_distance_bp=pdist,
        )
        l1_emitted += 1

    # ------------------------------------------------------------------
    # Track L2 (structural_ncrna)
    # ------------------------------------------------------------------
    if annotations.l2_structural_ncrnas:
        nc_by_gene: dict[str, list[FeatureInterval]] = defaultdict(list)
        for nc in annotations.l2_structural_ncrnas:
            nc_by_gene[nc.gene_id].append(nc)
        nc_genes = list(nc_by_gene.keys())
        rng.shuffle(nc_genes)
        l2_emitted = 0
        for pass_idx in range(2):
            if l2_emitted >= pair_target:
                break
            pool = (
                [nc_by_gene[g][int(rng.integers(0, len(nc_by_gene[g])))] for g in nc_genes]
                if pass_idx == 0
                else [f for g in nc_genes for f in nc_by_gene[g]]
            )
            if pass_idx == 1:
                rng.shuffle(pool)
            for nc in pool:
                if l2_emitted >= pair_target:
                    break
                cds_match = _nearest_cds_exon(nc.seq_id, (nc.start + nc.end) // 2)
                if cds_match is None:
                    continue
                c_s, c_e, c_st, _c_gid = cds_match
                seq = seqs_by_contig[nc.seq_id]
                cm = masks[nc.seq_id]
                p_pos = _sample_valid_base_in_interval(
                    seq,
                    c_s,
                    c_e,
                    is_circular=is_circ,
                    rng=rng,
                    used_positions=used_by_task_role[(TaskId.L2, "pos", nc.seq_id)],
                )
                n_pos = _sample_valid_base_in_interval(
                    seq,
                    nc.start,
                    nc.end,
                    is_circular=is_circ,
                    rng=rng,
                    exclude_mask=cm.non_cds_guard_any,
                    used_positions=used_by_task_role[(TaskId.L2, "neg", nc.seq_id)],
                )
                if p_pos is None or n_pos is None:
                    continue
                raw_d = abs(p_pos - n_pos)
                pdist = min(raw_d, cm.length - raw_d) if is_circ else raw_d
                _emit_pair(
                    task_id=TaskId.L2,
                    stratum="structural_ncrna",
                    pos_zone="uniform",
                    boundary_type="none",
                    pair_strategy="same_contig_feature",
                    pos_seq_id=nc.seq_id,
                    pos_0based=p_pos,
                    pos_strand=c_st,
                    pos_dist=min(p_pos - c_s, c_e - 1 - p_pos),
                    neg_seq_id=nc.seq_id,
                    neg_0based=n_pos,
                    neg_strand=nc.strand,
                    neg_dist=min(n_pos - nc.start, nc.end - 1 - n_pos),
                    gene_id=nc.gene_id,
                    neg_subtype=nc.subtype,
                    pair_distance_bp=pdist,
                )
                l2_emitted += 1

    # ------------------------------------------------------------------
    # Track L3 (intron Euk / cds_flank Prok) & B3 (boundary_intron_flank)
    # ------------------------------------------------------------------
    if not is_prok and annotations.l3_pairs:
        l3_by_gene: dict[str, list[AdjacentPairCandidate]] = defaultdict(list)
        for cand in annotations.l3_pairs:
            l3_by_gene[cand.gene_id].append(cand)
        gkeys = list(l3_by_gene.keys())
        rng.shuffle(gkeys)
        l3_emitted = 0
        for pass_idx in range(2):
            if l3_emitted >= pair_target:
                break
            l3_pool: list[AdjacentPairCandidate] = (
                [l3_by_gene[g][int(rng.integers(0, len(l3_by_gene[g])))] for g in gkeys]
                if pass_idx == 0
                else [c for g in gkeys for c in l3_by_gene[g]]
            )
            if pass_idx == 1:
                rng.shuffle(l3_pool)
            for cand in l3_pool:
                if l3_emitted >= pair_target:
                    break
                seq = seqs_by_contig[cand.seq_id]
                cm = masks[cand.seq_id]
                p_pos = _sample_valid_base_in_interval(
                    seq,
                    cand.pos_interval[0],
                    cand.pos_interval[1],
                    is_circular=False,
                    rng=rng,
                    used_positions=used_by_task_role[(TaskId.L3, "pos", cand.seq_id)],
                )
                n_pos = _sample_valid_base_in_interval(
                    seq,
                    cand.neg_interval[0],
                    cand.neg_interval[1],
                    is_circular=False,
                    rng=rng,
                    exclude_mask=np.bitwise_or(cm.non_cds_guard_any, cm.all_exon_ncrna_mask),
                    used_positions=used_by_task_role[(TaskId.L3, "neg", cand.seq_id)],
                )
                if p_pos is None or n_pos is None:
                    continue
                _emit_pair(
                    task_id=TaskId.L3,
                    stratum="intron",
                    pos_zone="uniform",
                    boundary_type="none",
                    pair_strategy="same_gene_feature",
                    pos_seq_id=cand.seq_id,
                    pos_0based=p_pos,
                    pos_strand=cand.strand,
                    pos_dist=min(p_pos - cand.pos_interval[0], cand.pos_interval[1] - 1 - p_pos),
                    neg_seq_id=cand.seq_id,
                    neg_0based=n_pos,
                    neg_strand=cand.strand,
                    neg_dist=min(n_pos - cand.neg_interval[0], cand.neg_interval[1] - 1 - n_pos),
                    gene_id=cand.gene_id,
                    neg_subtype="intron",
                    pair_distance_bp=abs(p_pos - n_pos),
                )
                l3_emitted += 1

        # B3 Eukaryota: midpoint, boundary_5p (splice_donor), boundary_3p (splice_acceptor).
        _sample_euk_boundary_track(
            task_id=TaskId.B3,
            stratum="boundary_intron_flank",
            candidates_by_gene=l3_by_gene,
            seqs_by_contig=seqs_by_contig,
            masks=masks,
            rng=rng,
            target_loci=boundary_loci_target,
            used_by_task_role=used_by_task_role,
            emit_pair=_emit_pair,
            neg_extra_exclude=lambda cm: cm.all_exon_ncrna_mask,
        )
    elif is_prok and annotations.canonical_cds:
        # Prok L3 (1-50 bp CDS flank) and B3 (midpoint vs 16-50 bp flank, 5p start, 3p stop).
        cds_idx_l3 = list(range(len(annotations.canonical_cds)))
        rng.shuffle(cds_idx_l3)
        l3_emitted = 0
        for ci in cds_idx_l3:
            if l3_emitted >= pair_target:
                break
            feat = annotations.canonical_cds[ci]
            if len(feat.blocks) != 1:
                continue
            s, e = feat.blocks[0]
            seq = seqs_by_contig[feat.seq_id]
            cm = masks[feat.seq_id]
            clen = cm.length
            flank_cands = [
                p % clen
                for p in (list(range(s - 50, s)) + list(range(e, e + 50)))
                if cm.non_cds_guard_any[p % clen] == 0
                and seq[p % clen] in _VALID_BASES
                and (p % clen) not in used_by_task_role[(TaskId.L3, "neg", feat.seq_id)]
            ]
            if not flank_cands:
                continue
            p_pos = _sample_valid_base_in_interval(
                seq,
                s,
                e,
                is_circular=True,
                rng=rng,
                used_positions=used_by_task_role[(TaskId.L3, "pos", feat.seq_id)],
            )
            if p_pos is None:
                continue
            n_pos = int(flank_cands[int(rng.integers(0, len(flank_cands)))])
            raw_d = abs(p_pos - n_pos)
            pdist = min(raw_d, clen - raw_d)
            d_s = min((s - 1 - n_pos) % clen, (n_pos - e) % clen)
            _emit_pair(
                task_id=TaskId.L3,
                stratum="cds_flank",
                pos_zone="uniform",
                boundary_type="none",
                pair_strategy="same_gene_feature",
                pos_seq_id=feat.seq_id,
                pos_0based=p_pos,
                pos_strand=feat.strand,
                pos_dist=min(p_pos - s, e - 1 - p_pos),
                neg_seq_id=feat.seq_id,
                neg_0based=n_pos,
                neg_strand=feat.strand,
                neg_dist=int(d_s),
                gene_id=feat.gene_id,
                neg_subtype="cds_flank",
                pair_distance_bp=pdist,
            )
            l3_emitted += 1

        # B3 Prokaryota: midpoint (CDS mid vs 16-50 bp flank), boundary_5p (start), boundary_3p (stop).
        b3_counts = {"midpoint": 0, "boundary_5p": 0, "boundary_3p": 0}
        cds_idx_b3 = list(range(len(annotations.canonical_cds)))
        rng.shuffle(cds_idx_b3)
        for ci in cds_idx_b3:
            if all(v >= boundary_loci_target for v in b3_counts.values()):
                break
            feat = annotations.canonical_cds[ci]
            if len(feat.blocks) != 1:
                continue
            s, e = feat.blocks[0]
            if (e - s) < 40:
                continue
            seq = seqs_by_contig[feat.seq_id]
            cm = masks[feat.seq_id]
            clen = cm.length
            # 5' start junction and 3' stop junction coordinates in transcript direction:
            if feat.strand == "+":
                j5, dir5_pos, dir5_neg = s, +1, -1
                j3, dir3_pos, dir3_neg = e, -1, +1
            else:
                j5, dir5_pos, dir5_neg = e, -1, +1
                j3, dir3_pos, dir3_neg = s, +1, -1

            if b3_counts["boundary_5p"] < boundary_loci_target:
                p5 = _sample_straddling_base(
                    seq,
                    j5,
                    dir5_pos,
                    (s, e),
                    is_circular=True,
                    rng=rng,
                    used_positions=used_by_task_role[(TaskId.B3, "pos_boundary_5p", feat.seq_id)],
                )
                n5 = _sample_straddling_base(
                    seq,
                    j5,
                    dir5_neg,
                    (0, clen),
                    is_circular=True,
                    rng=rng,
                    exclude_mask=cm.non_cds_guard_any,
                    used_positions=used_by_task_role[(TaskId.B3, "neg_boundary_5p", feat.seq_id)],
                )
                if p5 is not None and n5 is not None:
                    raw_d = abs(p5 - n5)
                    _emit_pair(
                        task_id=TaskId.B3,
                        stratum="boundary_intron_flank",
                        pos_zone="boundary_5p",
                        boundary_type="start_codon",
                        pair_strategy="straddling_boundary",
                        pos_seq_id=feat.seq_id,
                        pos_0based=p5,
                        pos_strand=feat.strand,
                        pos_dist=min(abs(p5 - s), abs(e - 1 - p5)),
                        neg_seq_id=feat.seq_id,
                        neg_0based=n5,
                        neg_strand=feat.strand,
                        neg_dist=min(abs(n5 - j5), clen - abs(n5 - j5)),
                        gene_id=feat.gene_id,
                        neg_subtype="cds_flank_5p",
                        pair_distance_bp=min(raw_d, clen - raw_d),
                    )
                    b3_counts["boundary_5p"] += 1

            if b3_counts["boundary_3p"] < boundary_loci_target:
                p3 = _sample_straddling_base(
                    seq,
                    j3,
                    dir3_pos,
                    (s, e),
                    is_circular=True,
                    rng=rng,
                    used_positions=used_by_task_role[(TaskId.B3, "pos_boundary_3p", feat.seq_id)],
                )
                n3 = _sample_straddling_base(
                    seq,
                    j3,
                    dir3_neg,
                    (0, clen),
                    is_circular=True,
                    rng=rng,
                    exclude_mask=cm.non_cds_guard_any,
                    used_positions=used_by_task_role[(TaskId.B3, "neg_boundary_3p", feat.seq_id)],
                )
                if p3 is not None and n3 is not None:
                    raw_d = abs(p3 - n3)
                    _emit_pair(
                        task_id=TaskId.B3,
                        stratum="boundary_intron_flank",
                        pos_zone="boundary_3p",
                        boundary_type="stop_codon",
                        pair_strategy="straddling_boundary",
                        pos_seq_id=feat.seq_id,
                        pos_0based=p3,
                        pos_strand=feat.strand,
                        pos_dist=min(abs(p3 - s), abs(e - 1 - p3)),
                        neg_seq_id=feat.seq_id,
                        neg_0based=n3,
                        neg_strand=feat.strand,
                        neg_dist=min(abs(n3 - j3), clen - abs(n3 - j3)),
                        gene_id=feat.gene_id,
                        neg_subtype="cds_flank_3p",
                        pair_distance_bp=min(raw_d, clen - raw_d),
                    )
                    b3_counts["boundary_3p"] += 1

            if b3_counts["midpoint"] < boundary_loci_target:
                pm = _pick_midpoint_base(
                    seq,
                    s,
                    e,
                    is_circular=True,
                    used_positions=used_by_task_role[(TaskId.B3, "pos_midpoint", feat.seq_id)],
                )
                neg_used = used_by_task_role[(TaskId.B3, "neg_midpoint", feat.seq_id)]
                up_flank = [
                    p % clen
                    for p in range(s - 50, s - 15)
                    if cm.non_cds_guard_any[p % clen] == 0
                    and seq[p % clen] in _VALID_BASES
                    and (p % clen) not in neg_used
                ]
                dn_flank = [
                    p % clen
                    for p in range(e + 15, e + 50)
                    if cm.non_cds_guard_any[p % clen] == 0
                    and seq[p % clen] in _VALID_BASES
                    and (p % clen) not in neg_used
                ]
                non_empty_flanks = [fl for fl in (up_flank, dn_flank) if fl]
                if pm is not None and non_empty_flanks:
                    chosen_flank = non_empty_flanks[int(rng.integers(0, len(non_empty_flanks)))]
                    nm = chosen_flank[len(chosen_flank) // 2]
                    raw_d = abs(pm - nm)
                    _emit_pair(
                        task_id=TaskId.B3,
                        stratum="boundary_intron_flank",
                        pos_zone="midpoint",
                        boundary_type="none",
                        pair_strategy="same_gene_feature",
                        pos_seq_id=feat.seq_id,
                        pos_0based=pm,
                        pos_strand=feat.strand,
                        pos_dist=min(pm - s, e - 1 - pm),
                        neg_seq_id=feat.seq_id,
                        neg_0based=nm,
                        neg_strand=feat.strand,
                        neg_dist=min((s - 1 - nm) % clen, (nm - e) % clen),
                        gene_id=feat.gene_id,
                        neg_subtype="cds_flank_far",
                        pair_distance_bp=min(raw_d, clen - raw_d),
                    )
                    b3_counts["midpoint"] += 1

    # ------------------------------------------------------------------
    # Track L4 (mrna_utr) & B4 (boundary_utr) — Eukaryotes only
    # ------------------------------------------------------------------
    if not is_prok and annotations.l4_pairs:
        l4_by_gene: dict[str, list[AdjacentPairCandidate]] = defaultdict(list)
        for cand in annotations.l4_pairs:
            l4_by_gene[cand.gene_id].append(cand)
        gkeys = list(l4_by_gene.keys())
        rng.shuffle(gkeys)
        l4_emitted = 0
        for pass_idx in range(2):
            if l4_emitted >= pair_target:
                break
            l4_pool: list[AdjacentPairCandidate] = (
                [l4_by_gene[g][int(rng.integers(0, len(l4_by_gene[g])))] for g in gkeys]
                if pass_idx == 0
                else [c for g in gkeys for c in l4_by_gene[g]]
            )
            if pass_idx == 1:
                rng.shuffle(l4_pool)
            for cand in l4_pool:
                if l4_emitted >= pair_target:
                    break
                seq = seqs_by_contig[cand.seq_id]
                cm = masks[cand.seq_id]
                p_pos = _sample_valid_base_in_interval(
                    seq,
                    cand.pos_interval[0],
                    cand.pos_interval[1],
                    is_circular=False,
                    rng=rng,
                    used_positions=used_by_task_role[(TaskId.L4, "pos", cand.seq_id)],
                )
                n_pos = _sample_valid_base_in_interval(
                    seq,
                    cand.neg_interval[0],
                    cand.neg_interval[1],
                    is_circular=False,
                    rng=rng,
                    exclude_mask=cm.non_cds_guard_any,
                    used_positions=used_by_task_role[(TaskId.L4, "neg", cand.seq_id)],
                )
                if p_pos is None or n_pos is None:
                    continue
                _emit_pair(
                    task_id=TaskId.L4,
                    stratum="mrna_utr",
                    pos_zone="uniform",
                    boundary_type="none",
                    pair_strategy="same_gene_feature",
                    pos_seq_id=cand.seq_id,
                    pos_0based=p_pos,
                    pos_strand=cand.strand,
                    pos_dist=min(p_pos - cand.pos_interval[0], cand.pos_interval[1] - 1 - p_pos),
                    neg_seq_id=cand.seq_id,
                    neg_0based=n_pos,
                    neg_strand=cand.strand,
                    neg_dist=min(n_pos - cand.neg_interval[0], cand.neg_interval[1] - 1 - n_pos),
                    gene_id=cand.gene_id,
                    neg_subtype=cand.subtype,
                    pair_distance_bp=abs(p_pos - n_pos),
                )
                l4_emitted += 1

        _sample_euk_boundary_track(
            task_id=TaskId.B4,
            stratum="boundary_utr",
            candidates_by_gene=l4_by_gene,
            seqs_by_contig=seqs_by_contig,
            masks=masks,
            rng=rng,
            target_loci=boundary_loci_target,
            used_by_task_role=used_by_task_role,
            emit_pair=_emit_pair,
            neg_extra_exclude=None,
        )

    # ------------------------------------------------------------------
    # Track L5 (lncrna_exon) — Eukaryotes only
    # ------------------------------------------------------------------
    if not is_prok and annotations.l5_lncrna_exons:
        l5_by_gene: dict[str, list[FeatureInterval]] = defaultdict(list)
        for ex in annotations.l5_lncrna_exons:
            l5_by_gene[ex.gene_id].append(ex)
        gkeys = list(l5_by_gene.keys())
        rng.shuffle(gkeys)
        l5_emitted = 0
        for pass_idx in range(2):
            if l5_emitted >= pair_target:
                break
            pool = (
                [l5_by_gene[g][int(rng.integers(0, len(l5_by_gene[g])))] for g in gkeys]
                if pass_idx == 0
                else [e for g in gkeys for e in l5_by_gene[g]]
            )
            if pass_idx == 1:
                rng.shuffle(pool)
            for ex in pool:
                if l5_emitted >= pair_target:
                    break
                cds_match = _nearest_cds_exon(ex.seq_id, (ex.start + ex.end) // 2)
                if cds_match is None:
                    continue
                c_s, c_e, c_st, _ = cds_match
                seq = seqs_by_contig[ex.seq_id]
                cm = masks[ex.seq_id]
                p_pos = _sample_valid_base_in_interval(
                    seq,
                    c_s,
                    c_e,
                    is_circular=False,
                    rng=rng,
                    used_positions=used_by_task_role[(TaskId.L5, "pos", ex.seq_id)],
                )
                n_pos = _sample_valid_base_in_interval(
                    seq,
                    ex.start,
                    ex.end,
                    is_circular=False,
                    rng=rng,
                    exclude_mask=cm.non_cds_guard_any,
                    used_positions=used_by_task_role[(TaskId.L5, "neg", ex.seq_id)],
                )
                if p_pos is None or n_pos is None:
                    continue
                _emit_pair(
                    task_id=TaskId.L5,
                    stratum="lncrna_exon",
                    pos_zone="uniform",
                    boundary_type="none",
                    pair_strategy="same_contig_feature",
                    pos_seq_id=ex.seq_id,
                    pos_0based=p_pos,
                    pos_strand=c_st,
                    pos_dist=min(p_pos - c_s, c_e - 1 - p_pos),
                    neg_seq_id=ex.seq_id,
                    neg_0based=n_pos,
                    neg_strand=ex.strand,
                    neg_dist=min(n_pos - ex.start, ex.end - 1 - n_pos),
                    gene_id=ex.gene_id,
                    neg_subtype="lnc_RNA",
                    pair_distance_bp=abs(p_pos - n_pos),
                )
                l5_emitted += 1

    # ------------------------------------------------------------------
    # Track L6 (pseudogene, homology-matched only via minimap2)
    # ------------------------------------------------------------------
    l6_used_pos: dict[str, set[int]] = {
        cid: set(used_by_task_role[(TaskId.L6, "pos", cid)]) for cid in seqs_by_contig
    }
    l6_used_neg: dict[str, set[int]] = {
        cid: set(used_by_task_role[(TaskId.L6, "neg", cid)]) for cid in seqs_by_contig
    }
    l6_matches, l6_stats = align_and_sample_l6_pseudogenes(
        canonical_cds=annotations.canonical_cds,
        pseudogenes=annotations.l6_pseudogenes,
        seqs_by_contig=seqs_by_contig,
        masks=masks,
        is_prokaryote=is_prok,
        rng=rng,
        target_pairs=pair_target,
        minimap2_bin=minimap2_bin,
        threads=minimap2_threads,
        used_pos_by_contig=l6_used_pos,
        used_neg_by_contig=l6_used_neg,
    )
    for m in l6_matches:
        _emit_pair(
            task_id=TaskId.L6,
            stratum="pseudogene",
            pos_zone="uniform",
            boundary_type="none",
            pair_strategy="homolog_alignment",
            pos_seq_id=m.pos_seq_id,
            pos_0based=m.pos_0based,
            pos_strand=m.pos_strand,
            pos_dist=m.pos_dist_to_boundary_bp,
            neg_seq_id=m.neg_seq_id,
            neg_0based=m.neg_0based,
            neg_strand=m.neg_strand,
            neg_dist=m.neg_dist_to_boundary_bp,
            gene_id=m.pseudo_gene_id,
            neg_subtype=m.neg_subtype,
            pair_distance_bp=m.pair_distance_bp,
            aln_status="matched",
            aln_identity=m.aln_identity,
            aln_length=m.aln_length,
            aln_pseudo_cov=m.aln_pseudo_cov,
            aln_local_identity_50bp=m.aln_local_identity_50bp,
            aln_score=m.aln_score,
            aln_same_contig=m.aln_same_contig,
        )

    return _finalize_tables(entry, pos_rows, pair_rows, seq_rows, annotations, l6_stats)


def _sample_euk_boundary_track(
    *,
    task_id: str,
    stratum: str,
    candidates_by_gene: dict[str, list[AdjacentPairCandidate]],
    seqs_by_contig: dict[str, str],
    masks: dict[str, ContigMasks],
    rng: np.random.Generator,
    target_loci: int,
    used_by_task_role: dict[tuple[str, str, str], set[int]],
    emit_pair: Any,
    neg_extra_exclude: Any | None,
) -> None:
    """Sample structured midpoint, boundary_5p (4-15 bp), and boundary_3p (4-15 bp) pairs."""
    gkeys = list(candidates_by_gene.keys())
    rng.shuffle(gkeys)
    counts = {"midpoint": 0, "boundary_5p": 0, "boundary_3p": 0}

    for g in gkeys:
        if all(v >= target_loci for v in counts.values()):
            break
        cands = candidates_by_gene[g]
        c_5p = [c for c in cands if c.junction_side == "boundary_5p" and c.junction_pos is not None]
        c_3p = [c for c in cands if c.junction_side == "boundary_3p" and c.junction_pos is not None]

        # Midpoint pair
        if counts["midpoint"] < target_loci and cands:
            c = cands[int(rng.integers(0, len(cands)))]
            seq = seqs_by_contig[c.seq_id]
            cm = masks[c.seq_id]
            neg_excl = (
                np.bitwise_or(cm.non_cds_guard_any, neg_extra_exclude(cm))
                if neg_extra_exclude is not None
                else cm.non_cds_guard_any
            )
            pm = _pick_midpoint_base(
                seq,
                c.pos_interval[0],
                c.pos_interval[1],
                is_circular=False,
                used_positions=used_by_task_role[(task_id, "pos_midpoint", c.seq_id)],
            )
            nm = _pick_midpoint_base(
                seq,
                c.neg_interval[0],
                c.neg_interval[1],
                is_circular=False,
                exclude_mask=neg_excl,
                used_positions=used_by_task_role[(task_id, "neg_midpoint", c.seq_id)],
            )
            if pm is not None and nm is not None:
                emit_pair(
                    task_id=task_id,
                    stratum=stratum,
                    pos_zone="midpoint",
                    boundary_type="none",
                    pair_strategy="same_gene_feature",
                    pos_seq_id=c.seq_id,
                    pos_0based=pm,
                    pos_strand=c.strand,
                    pos_dist=min(pm - c.pos_interval[0], c.pos_interval[1] - 1 - pm),
                    neg_seq_id=c.seq_id,
                    neg_0based=nm,
                    neg_strand=c.strand,
                    neg_dist=min(nm - c.neg_interval[0], c.neg_interval[1] - 1 - nm),
                    gene_id=c.gene_id,
                    neg_subtype=c.subtype,
                    pair_distance_bp=abs(pm - nm),
                )
                counts["midpoint"] += 1

        # 5' and 3' straddling boundary pairs (4-15 bp from junction)
        for zone, pool in (("boundary_5p", c_5p), ("boundary_3p", c_3p)):
            if counts[zone] >= target_loci or not pool:
                continue
            c = pool[int(rng.integers(0, len(pool)))]
            assert c.junction_pos is not None
            j = c.junction_pos
            seq = seqs_by_contig[c.seq_id]
            cm = masks[c.seq_id]
            neg_excl = (
                np.bitwise_or(cm.non_cds_guard_any, neg_extra_exclude(cm))
                if neg_extra_exclude is not None
                else cm.non_cds_guard_any
            )
            # Determine which side of junction j holds pos_interval vs neg_interval.
            dir_pos = -1 if c.pos_interval[1] == j else +1
            dir_neg = +1 if c.neg_interval[0] == j else -1
            p_b = _sample_straddling_base(
                seq,
                j,
                dir_pos,
                c.pos_interval,
                is_circular=False,
                rng=rng,
                used_positions=used_by_task_role[(task_id, f"pos_{zone}", c.seq_id)],
            )
            n_b = _sample_straddling_base(
                seq,
                j,
                dir_neg,
                c.neg_interval,
                is_circular=False,
                rng=rng,
                exclude_mask=neg_excl,
                used_positions=used_by_task_role[(task_id, f"neg_{zone}", c.seq_id)],
            )
            if p_b is not None and n_b is not None:
                emit_pair(
                    task_id=task_id,
                    stratum=stratum,
                    pos_zone=zone,
                    boundary_type=c.boundary_type,
                    pair_strategy="straddling_boundary",
                    pos_seq_id=c.seq_id,
                    pos_0based=p_b,
                    pos_strand=c.strand,
                    pos_dist=min(p_b - c.pos_interval[0], c.pos_interval[1] - 1 - p_b),
                    neg_seq_id=c.seq_id,
                    neg_0based=n_b,
                    neg_strand=c.strand,
                    neg_dist=min(n_b - c.neg_interval[0], c.neg_interval[1] - 1 - n_b),
                    gene_id=c.gene_id,
                    neg_subtype=c.subtype,
                    pair_distance_bp=abs(p_b - n_b),
                )
                counts[zone] += 1


def _finalize_tables(
    entry: GenomeEntry,
    pos_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    seq_rows: list[dict[str, Any]],
    annotations: ParsedGenomeAnnotations,
    l6_stats: dict[str, Any],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    positions_df = (
        pl.DataFrame(pos_rows, schema=POSITIONS_SCHEMA)
        if pos_rows
        else pl.DataFrame(schema=POSITIONS_SCHEMA)
    )
    pairs_df = (
        pl.DataFrame(pair_rows, schema=PAIRS_SCHEMA)
        if pair_rows
        else pl.DataFrame(schema=PAIRS_SCHEMA)
    )
    sequences_df = (
        pl.DataFrame(seq_rows, schema=SEQUENCES_SCHEMA)
        if seq_rows
        else pl.DataFrame(schema=SEQUENCES_SCHEMA)
    )
    task_counts = (
        {
            str(r["task_id"]): int(r["len"])
            for r in positions_df.group_by("task_id").len().sort("task_id").iter_rows(named=True)
        }
        if not positions_df.is_empty()
        else {}
    )
    pair_counts = (
        {
            str(r["task_id"]): int(r["len"])
            for r in pairs_df.group_by("task_id").len().sort("task_id").iter_rows(named=True)
        }
        if not pairs_df.is_empty()
        else {}
    )
    summary = {
        "assembly": entry.assembly,
        "species": entry.species,
        "species_tax_id": entry.species_tax_id,
        "domain": entry.domain,
        "clade": entry.clade,
        "source_split": entry.source_split,
        "cv_fold": entry.cv_fold,
        "num_retained_contigs": len(annotations.retained_contigs),
        "num_positions": positions_df.height,
        "num_pairs": pairs_df.height,
        "positions_by_task": task_counts,
        "pairs_by_task": pair_counts,
        "l6_alignment_stats": l6_stats,
        "reconciliation_stats": annotations.reconciliation_stats,
        "excluded_short_replicons": annotations.excluded_short_replicons,
    }
    return positions_df, pairs_df, sequences_df, summary


def fetch_evo2_sample_positions_parquet(out_path: Path) -> pl.DataFrame:
    """Download pinned ArcInstitute/evo2 samplePositions.tsv (122 rows) and save Parquet."""
    url = (
        f"https://raw.githubusercontent.com/ArcInstitute/evo2/{EVO2_GIT_REVISION}/"
        "notebooks/exon_classifier/samplePositions.tsv"
    )
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    df = pl.read_csv(r.content, separator="\t")
    if df.height != 122:
        raise RuntimeError(f"Expected 122 rows in samplePositions.tsv, got {df.height}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path, compression="zstd")
    return df
