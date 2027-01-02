"""L6 matched-only pseudogene-to-parent-CDS alignment via static minimap2."""

from __future__ import annotations

import logging
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from marin_dna.data.dna import reverse_complement
from marin_dna.evals.cds_ladder.schema import WINDOW_CENTER

from cds_eval_ladder.gff_masks import ContigMasks, SplicedFeature

logger = logging.getLogger(__name__)

MINIMAP2_VERSION = "2.31"
MIN_L6_ALN_LENGTH_BP = 50
MINIMAP2_EUK_L6_FLAGS: tuple[str, ...] = ("-x", "splice", "--secondary=yes", "-N", "500", "-c")
MINIMAP2_PROK_L6_FLAGS: tuple[str, ...] = (
    "-x",
    "asm20",
    "-k",
    "11",
    "-w",
    "5",
    "-m",
    "20",
    "-n",
    "2",
    "--secondary=yes",
    "-N",
    "500",
    "-c",
)
MINIMAP2_RELEASE_URL = (
    f"https://github.com/lh3/minimap2/releases/download/v{MINIMAP2_VERSION}/"
    f"minimap2-{MINIMAP2_VERSION}_x64-linux.tar.bz2"
)
_CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")
_VALID_BASES = frozenset({"A", "C", "G", "T", "a", "c", "g", "t"})
_COMP_UPPER = {"A": "T", "T": "A", "C": "G", "G": "C"}


@dataclass(frozen=True)
class MatchedL6Pair:
    """One verified homology-matched (parent CDS, pseudogene) coordinate pair."""

    gene_id: str
    pseudo_gene_id: str
    neg_subtype: str
    pos_seq_id: str
    pos_0based: int
    pos_strand: str
    pos_dist_to_boundary_bp: int
    neg_seq_id: str
    neg_0based: int
    neg_strand: str
    neg_dist_to_boundary_bp: int
    pair_distance_bp: int
    aln_identity: float
    aln_length: int
    aln_pseudo_cov: float
    aln_local_identity_50bp: float
    aln_score: int
    aln_same_contig: bool


def ensure_minimap2_binary(cache_dir: Path | None = None) -> Path:
    """Return a working minimap2 executable, staging the official Linux x64 release if needed."""
    existing = shutil.which("minimap2")
    if existing:
        return Path(existing)
    root = cache_dir or (Path.home() / ".cache" / "cds_eval_ladder" / "bin")
    root.mkdir(parents=True, exist_ok=True)
    bin_path = root / f"minimap2-{MINIMAP2_VERSION}"
    if bin_path.exists() and bin_path.stat().st_size > 100_000:
        return bin_path

    logger.info("Staging static minimap2 v%s from %s", MINIMAP2_VERSION, MINIMAP2_RELEASE_URL)
    with tempfile.TemporaryDirectory(prefix="mm2_stage_") as tmp:
        tar_path = Path(tmp) / "minimap2.tar.bz2"
        with requests.get(MINIMAP2_RELEASE_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with tar_path.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    fh.write(chunk)
        with tarfile.open(tar_path, "r:bz2") as tf:
            member = next(
                (m for m in tf.getmembers() if m.name.endswith("/minimap2") and m.isfile()),
                None,
            )
            if member is None:
                raise RuntimeError("Could not locate minimap2 binary in release archive")
            extracted = tf.extractfile(member)
            assert extracted is not None
            tmp_bin = bin_path.with_suffix(".tmp")
            with tmp_bin.open("wb") as out_fh:
                shutil.copyfileobj(extracted, out_fh)
            tmp_bin.chmod(tmp_bin.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
            tmp_bin.replace(bin_path)
    return bin_path


def extract_spliced_sequence(feat: SplicedFeature, contig_seq: str) -> str:
    """Extract strand-oriented spliced DNA sequence for a SplicedFeature."""
    raw = "".join(contig_seq[s:e] for s, e in feat.blocks)
    return reverse_complement(raw) if feat.strand == "-" else raw


def _extract_locus_target_seq_and_coords(
    feat: SplicedFeature,
    contig_seq: str,
    *,
    is_prokaryote: bool,
) -> tuple[str, np.ndarray, np.ndarray]:
    """Extract pseudogene target sequence and exact genomic coordinate map.

    For circular prokaryotic features (including origin-spanning wrapped features
    whose blocks are [(L-k, L), (0, m)]), concatenate feat.blocks directly instead
    of slicing [feat.start:feat.end] (which would span the entire replicon).
    """
    is_wrapped = len(feat.blocks) > 1 and feat.blocks[0][0] > feat.blocks[-1][0]
    if is_prokaryote or is_wrapped:
        seq = "".join(contig_seq[s:e] for s, e in feat.blocks)
        coords = np.concatenate([np.arange(s, e, dtype=np.int64) for s, e in feat.blocks])
        n = coords.size
        offs = np.arange(n, dtype=np.int32)
        dists = np.minimum(offs, (n - 1) - offs).astype(np.int32)
        return seq, coords, dists
    s, e = feat.start, feat.end
    seq = contig_seq[s:e]
    coords = np.arange(s, e, dtype=np.int64)
    dists = np.minimum(coords - s, (e - 1) - coords).astype(np.int32)
    return seq, coords, dists


def build_query_offset_to_genomic(feat: SplicedFeature) -> tuple[np.ndarray, np.ndarray]:
    """Map spliced query offset -> (genomic 0-based pos, dist to nearest block boundary)."""
    pos_chunks: list[np.ndarray] = []
    dist_chunks: list[np.ndarray] = []
    for s, e in feat.blocks:
        coords = np.arange(s, e, dtype=np.int64)
        dists = np.minimum(coords - s, (e - 1) - coords).astype(np.int32)
        pos_chunks.append(coords)
        dist_chunks.append(dists)
    fwd_pos = np.concatenate(pos_chunks)
    fwd_dist = np.concatenate(dist_chunks)
    if feat.strand == "-":
        return fwd_pos[::-1].copy(), fwd_dist[::-1].copy()
    return fwd_pos, fwd_dist


def _parse_paf_best_hits(
    paf_text: str,
    cds_by_id: dict[str, SplicedFeature],
    pseudo_by_id: dict[str, SplicedFeature],
    *,
    min_aln_length: int = MIN_L6_ALN_LENGTH_BP,
) -> dict[str, dict[str, Any]]:
    """Select the single highest-scoring parent CDS hit per pseudogene (tie-break same contig)."""
    best: dict[str, dict[str, Any]] = {}
    for line in paf_text.splitlines():
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        qname = parts[0]
        qstart, qend = int(parts[2]), int(parts[3])
        paf_strand = parts[4]
        tname = parts[5]
        tlen, tstart, tend = int(parts[6]), int(parts[7]), int(parts[8])
        nmatch, blen = int(parts[9]), int(parts[10])
        if qname not in cds_by_id or tname not in pseudo_by_id or blen <= 0:
            continue
        aln_score = 0
        cigar = ""
        for tag in parts[12:]:
            if tag.startswith("AS:i:"):
                aln_score = int(tag[5:])
            elif tag.startswith("cg:Z:"):
                cigar = tag[5:]
        if not cigar:
            continue
        # Exclude splice-intron N skips from alignment length so spliced pseudogene identity is exonic.
        exon_blen = sum(
            int(length_s)
            for length_s, op in _CIGAR_RE.findall(cigar)
            if op in ("M", "=", "X", "I", "D")
        )
        if exon_blen > 0:
            blen = exon_blen
        if blen < min_aln_length:
            continue
        cds = cds_by_id[qname]
        pseudo = pseudo_by_id[tname]
        same_contig = cds.seq_id == pseudo.seq_id
        dist = abs(cds.start - pseudo.start) if same_contig else 10**12
        rank_key = (aln_score, nmatch, 1 if same_contig else 0, -dist)
        prev = best.get(tname)
        if prev is None or rank_key > prev["rank_key"]:
            best[tname] = {
                "rank_key": rank_key,
                "qname": qname,
                "tname": tname,
                "qstart": qstart,
                "qend": qend,
                "paf_strand": paf_strand,
                "tlen": tlen,
                "tstart": tstart,
                "tend": tend,
                "nmatch": nmatch,
                "blen": blen,
                "aln_score": aln_score,
                "cigar": cigar,
                "same_contig": same_contig,
            }
    return best


def _extract_aligned_pairs_from_hit(
    hit: dict[str, Any],
    *,
    cds: SplicedFeature,
    pseudo: SplicedFeature,
    target_coords: np.ndarray,
    target_dists: np.ndarray,
    seqs_by_contig: dict[str, str],
    masks: dict[str, ContigMasks],
    is_circular: bool,
) -> list[tuple[int, int, int, int, int]]:
    """Project PAF CIGAR to aligned base pairs (t_gpos, t_dist, q_gpos, q_dist, is_match)."""
    q_coords, q_dists = build_query_offset_to_genomic(cds)
    q_seq = extract_spliced_sequence(cds, seqs_by_contig[cds.seq_id])
    p_seq = seqs_by_contig[pseudo.seq_id]
    p_mask = masks[pseudo.seq_id]
    c_len = len(seqs_by_contig[cds.seq_id])
    p_len = len(p_seq)

    t_pos = int(hit["tstart"])
    if hit["paf_strand"] == "+":
        q_pos = int(hit["qstart"])
        q_step = 1
    else:
        q_pos = int(hit["qend"]) - 1
        q_step = -1

    aligned_cols: list[tuple[int, int, int, int, int]] = []
    for length_str, op in _CIGAR_RE.findall(hit["cigar"]):
        oplen = int(length_str)
        if op in ("M", "=", "X"):
            for _ in range(oplen):
                if 0 <= t_pos < target_coords.size and 0 <= q_pos < q_coords.size:
                    tg = int(target_coords[t_pos])
                    td = int(target_dists[t_pos])
                    qg = int(q_coords[q_pos])
                    qd = int(q_dists[q_pos])
                    qb = q_seq[q_pos].upper()
                    if hit["paf_strand"] == "-":
                        qb = _COMP_UPPER.get(qb, "N")
                    tb = p_seq[tg].upper()
                    is_match = 1 if (qb == tb and qb in "ACGT") else 0
                    aligned_cols.append((tg, td, qg, qd, is_match))
                t_pos += 1
                q_pos += q_step
        elif op == "I":
            q_pos += q_step * oplen
        elif op in ("D", "N"):
            t_pos += oplen

    if not aligned_cols:
        return []

    # Filter to valid positions (non-N, within window bounds, l6_guard_any == 0 on pseudogene).
    c_seq = seqs_by_contig[cds.seq_id]
    match_arr = np.array([c[4] for c in aligned_cols], dtype=np.float32)
    valid_with_local_id: list[tuple[int, int, int, int, int]] = []
    n_cols = len(aligned_cols)
    # Prefix sum for O(1) +/-25 bp local identity around each aligned column.
    csum = np.concatenate(([0.0], np.cumsum(match_arr)))
    for idx, (tg, td, qg, qd, _m) in enumerate(aligned_cols):
        if p_mask.l6_guard_any[tg] != 0:
            continue
        if p_seq[tg] not in _VALID_BASES or c_seq[qg] not in _VALID_BASES:
            continue
        if not is_circular:
            if tg < WINDOW_CENTER or tg > p_len - WINDOW_CENTER - 1:
                continue
            if qg < WINDOW_CENTER or qg > c_len - WINDOW_CENTER - 1:
                continue
        lo = max(0, idx - 25)
        hi = min(n_cols, idx + 26)
        local_id_bp = round(10000.0 * float((csum[hi] - csum[lo]) / max(hi - lo, 1)))
        valid_with_local_id.append((tg, td, qg, qd, local_id_bp))
    return valid_with_local_id


def align_and_sample_l6_pseudogenes(
    *,
    canonical_cds: list[SplicedFeature],
    pseudogenes: list[SplicedFeature],
    seqs_by_contig: dict[str, str],
    masks: dict[str, ContigMasks],
    is_prokaryote: bool,
    rng: np.random.Generator,
    target_pairs: int = 250,
    minimap2_bin: Path | None = None,
    threads: int = 4,
    used_pos_by_contig: dict[str, set[int]] | None = None,
    used_neg_by_contig: dict[str, set[int]] | None = None,
) -> tuple[list[MatchedL6Pair], dict[str, Any]]:
    """Align canonical spliced CDS queries against pseudogene targets and sample matched pairs."""
    stats: dict[str, Any] = {
        "n_canonical_cds": len(canonical_cds),
        "n_pseudogenes_total": len(pseudogenes),
        "n_matched_primary": 0,
        "n_matched_exon_fallback": 0,
        "n_no_hit": 0,
        "no_hit_rate": 0.0,
        "n_sampled_pairs": 0,
    }
    if not canonical_cds or not pseudogenes:
        stats["n_no_hit"] = len(pseudogenes)
        stats["no_hit_rate"] = 1.0 if pseudogenes else 0.0
        return [], stats

    mm2 = minimap2_bin or ensure_minimap2_binary()
    cds_by_id = {f"cds_{i}": feat for i, feat in enumerate(canonical_cds)}
    pseudo_by_id = {f"pseudo_{i}": feat for i, feat in enumerate(pseudogenes)}

    with tempfile.TemporaryDirectory(prefix="l6_mm2_") as tmp_str:
        tmp = Path(tmp_str)
        query_fa = tmp / "canonical_cds.fa"
        target_fa = tmp / "pseudogenes_locus.fa"

        with query_fa.open("w", encoding="utf-8") as qf:
            for qid, feat in cds_by_id.items():
                seq = extract_spliced_sequence(feat, seqs_by_contig[feat.seq_id])
                if len(seq) >= 30:
                    qf.write(f">{qid}\n{seq}\n")

        locus_target_coords: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        with target_fa.open("w", encoding="utf-8") as tf:
            for tid, feat in pseudo_by_id.items():
                seq, coords, dists = _extract_locus_target_seq_and_coords(
                    feat, seqs_by_contig[feat.seq_id], is_prokaryote=is_prokaryote
                )
                if len(seq) >= 30:
                    tf.write(f">{tid}\n{seq}\n")
                    locus_target_coords[tid] = (coords, dists)

        flags = MINIMAP2_PROK_L6_FLAGS if is_prokaryote else MINIMAP2_EUK_L6_FLAGS
        cmd = [
            str(mm2),
            *flags,
            "-t",
            str(threads),
            str(target_fa),
            str(query_fa),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        best_hits = _parse_paf_best_hits(proc.stdout, cds_by_id, pseudo_by_id)
        stats["n_matched_primary"] = len(best_hits)

        # Exon-level fallback for unaligned multi-exon eukaryotic pseudogenes.
        exon_target_coords: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        fallback_hits: dict[str, dict[str, Any]] = {}
        if not is_prokaryote:
            unmatched_multi = [
                tid
                for tid, feat in pseudo_by_id.items()
                if tid not in best_hits and len(feat.blocks) >= 2
            ]
            if unmatched_multi:
                exon_fa = tmp / "pseudogenes_exons.fa"
                with exon_fa.open("w", encoding="utf-8") as ef:
                    for tid in unmatched_multi:
                        feat = pseudo_by_id[tid]
                        cseq = seqs_by_contig[feat.seq_id]
                        seq = "".join(cseq[s:e] for s, e in feat.blocks)
                        if len(seq) >= 30:
                            ef.write(f">{tid}\n{seq}\n")
                            pos_c = np.concatenate(
                                [np.arange(s, e, dtype=np.int64) for s, e in feat.blocks]
                            )
                            dist_c = np.concatenate(
                                [
                                    np.minimum(
                                        np.arange(s, e, dtype=np.int64) - s,
                                        (e - 1) - np.arange(s, e, dtype=np.int64),
                                    ).astype(np.int32)
                                    for s, e in feat.blocks
                                ]
                            )
                            exon_target_coords[tid] = (pos_c, dist_c)
                if exon_target_coords:
                    cmd_fb = [
                        str(mm2),
                        "-x",
                        "asm20",
                        "--secondary=yes",
                        "-N",
                        "500",
                        "-c",
                        "-t",
                        str(threads),
                        str(exon_fa),
                        str(query_fa),
                    ]
                    proc_fb = subprocess.run(cmd_fb, capture_output=True, text=True, check=True)
                    fallback_hits = _parse_paf_best_hits(proc_fb.stdout, cds_by_id, pseudo_by_id)
                    stats["n_matched_exon_fallback"] = len(fallback_hits)

    all_hits: list[tuple[str, dict[str, Any], bool]] = [
        (tid, h, False) for tid, h in sorted(best_hits.items())
    ] + [(tid, h, True) for tid, h in sorted(fallback_hits.items())]

    matched_count = len(all_hits)
    stats["n_no_hit"] = len(pseudogenes) - matched_count
    stats["no_hit_rate"] = round(float(stats["n_no_hit"]) / max(len(pseudogenes), 1), 4)

    if not all_hits:
        return [], stats

    perm = rng.permutation(len(all_hits)).tolist()
    sampled: list[MatchedL6Pair] = []
    for idx in perm:
        if len(sampled) >= target_pairs:
            break
        tid, hit, is_exon_fb = all_hits[idx]
        cds = cds_by_id[hit["qname"]]
        pseudo = pseudo_by_id[tid]
        t_coords, t_dists = exon_target_coords[tid] if is_exon_fb else locus_target_coords[tid]
        valid_pairs = _extract_aligned_pairs_from_hit(
            hit,
            cds=cds,
            pseudo=pseudo,
            target_coords=t_coords,
            target_dists=t_dists,
            seqs_by_contig=seqs_by_contig,
            masks=masks,
            is_circular=is_prokaryote,
        )
        if used_pos_by_contig is not None or used_neg_by_contig is not None:
            u_pos = used_pos_by_contig.get(cds.seq_id, set()) if used_pos_by_contig else set()
            u_neg = used_neg_by_contig.get(pseudo.seq_id, set()) if used_neg_by_contig else set()
            valid_pairs = [vp for vp in valid_pairs if vp[2] not in u_pos and vp[0] not in u_neg]
        if not valid_pairs:
            continue
        chosen_i = int(rng.integers(0, len(valid_pairs)))
        tg, td, qg, qd, local_id_bp = valid_pairs[chosen_i]
        if used_pos_by_contig is not None:
            used_pos_by_contig.setdefault(cds.seq_id, set()).add(qg)
        if used_neg_by_contig is not None:
            used_neg_by_contig.setdefault(pseudo.seq_id, set()).add(tg)
        same_contig = bool(hit["same_contig"])
        pair_dist = abs(tg - qg) if same_contig else -1
        sampled.append(
            MatchedL6Pair(
                gene_id=cds.gene_id,
                pseudo_gene_id=pseudo.gene_id,
                neg_subtype=pseudo.subtype,
                pos_seq_id=cds.seq_id,
                pos_0based=qg,
                pos_strand=cds.strand,
                pos_dist_to_boundary_bp=qd,
                neg_seq_id=pseudo.seq_id,
                neg_0based=tg,
                neg_strand=pseudo.strand,
                neg_dist_to_boundary_bp=td,
                pair_distance_bp=pair_dist,
                aln_identity=float(hit["nmatch"]) / float(hit["blen"]),
                aln_length=int(hit["blen"]),
                aln_pseudo_cov=min(
                    1.0, float(hit["tend"] - hit["tstart"]) / max(float(hit["tlen"]), 1.0)
                ),
                aln_local_identity_50bp=float(local_id_bp) / 10000.0,
                aln_score=int(hit["aln_score"]),
                aln_same_contig=same_contig,
            )
        )

    stats["n_sampled_pairs"] = len(sampled)
    return sampled, stats
