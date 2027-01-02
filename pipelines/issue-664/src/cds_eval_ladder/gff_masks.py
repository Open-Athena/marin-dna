"""Streaming GFF3 mask builders, nuclear record filtering, and prokaryotic GFF reconciliation."""

from __future__ import annotations

import gzip
import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
import requests
from marin_dna.evals.cds_ladder.schema import WINDOW_LEN

logger = logging.getLogger(__name__)

PROK_MAX_ONLY_IN_GENER_PCT = 0.5
NON_NUCLEAR_ASSEMBLY_UNIT = "non-nuclear"
STRUCTURAL_NCRNA_TYPES = frozenset({"tRNA", "rRNA", "snRNA", "snoRNA", "miRNA"})
EXON_OR_NCRNA_TYPES = frozenset(
    {
        "exon",
        "CDS",
        "tRNA",
        "rRNA",
        "snRNA",
        "snoRNA",
        "miRNA",
        "lnc_RNA",
        "ncRNA",
        "RNase_P_RNA",
        "SRP_RNA",
        "tmRNA",
    }
)


@dataclass(frozen=True)
class FeatureInterval:
    """0-based half-open genomic interval with feature metadata."""

    seq_id: str
    start: int
    end: int
    strand: str
    gene_id: str
    subtype: str = "none"


@dataclass(frozen=True)
class SplicedFeature:
    """Ordered 0-based half-open blocks of one gene/transcript or pseudogene."""

    gene_id: str
    seq_id: str
    strand: str
    blocks: tuple[tuple[int, int], ...]
    subtype: str = "none"

    @property
    def start(self) -> int:
        return min(s for s, _ in self.blocks)

    @property
    def end(self) -> int:
        return max(e for _, e in self.blocks)

    @property
    def spliced_length(self) -> int:
        return sum(e - s for s, e in self.blocks)


@dataclass(frozen=True)
class AdjacentPairCandidate:
    """Same-gene/same-transcript paired positive and negative intervals."""

    gene_id: str
    seq_id: str
    strand: str
    pos_interval: tuple[int, int]
    neg_interval: tuple[int, int]
    subtype: str
    junction_pos: int | None = None
    junction_side: str | None = None  # "boundary_5p" | "boundary_3p"
    boundary_type: str = "none"


@dataclass
class ContigMasks:
    """Per-contig dense uint8 masks (length == contig_len)."""

    seq_id: str
    length: int
    cds_p1_plus: np.ndarray
    cds_p1_minus: np.ndarray
    cds_union_plus: np.ndarray
    cds_union_minus: np.ndarray
    non_cds_guard_any: np.ndarray
    l6_guard_any: np.ndarray
    all_gene_mask: np.ndarray
    all_exon_ncrna_mask: np.ndarray
    gener_label_plus: np.ndarray | None = None
    gener_label_minus: np.ndarray | None = None


@dataclass
class ParsedGenomeAnnotations:
    """All masks, feature tables, and reconciliation stats for one genome."""

    is_circular: bool
    retained_contigs: list[str]
    masks: dict[str, ContigMasks]
    canonical_cds: list[SplicedFeature]
    p2_pairs: list[AdjacentPairCandidate] = field(default_factory=list)
    l3_pairs: list[AdjacentPairCandidate] = field(default_factory=list)
    l4_pairs: list[AdjacentPairCandidate] = field(default_factory=list)
    l5_lncrna_exons: list[FeatureInterval] = field(default_factory=list)
    l2_structural_ncrnas: list[FeatureInterval] = field(default_factory=list)
    l6_pseudogenes: list[SplicedFeature] = field(default_factory=list)
    reconciliation_stats: dict[str, Any] = field(default_factory=dict)
    excluded_short_replicons: list[dict[str, Any]] = field(default_factory=list)


def load_nuclear_evaluation_accessions(sequence_report_path: Path | None) -> set[str] | None:
    """Match Carbon-A evaluation.py nuclear assembled-molecule record selection."""
    if sequence_report_path is None or not sequence_report_path.exists():
        return None
    assembled_chr: set[str] = set()
    assembled_lg: set[str] = set()
    chr_scaffolds: set[str] = set()
    with sequence_report_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            acc = row.get("refseqAccession") or row.get("genbankAccession")
            if not acc:
                continue
            if row.get("assemblyUnit") == NON_NUCLEAR_ASSEMBLY_UNIT:
                continue
            role = row.get("role") or ""
            loc = row.get("assignedMoleculeLocationType")
            if role == "assembled-molecule":
                if loc == "Chromosome":
                    assembled_chr.add(str(acc))
                elif loc == "Linkage Group":
                    assembled_lg.add(str(acc))
            elif loc == "Chromosome" and role.endswith("-scaffold"):
                chr_scaffolds.add(str(acc))
    selected = assembled_chr or assembled_lg or chr_scaffolds
    return selected if selected else None


def parse_gff_attrs(attr_text: str) -> dict[str, str]:
    """Parse GFF3 key=value attributes cleanly."""
    attrs: dict[str, str] = {}
    for item in attr_text.split(";"):
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        attrs[k.strip()] = unquote(v.strip())
    return attrs


def _open_text_maybe_gz(path: Path) -> Any:
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("rt", encoding="utf-8")


def merge_intervals_list(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent 0-based half-open intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def subtract_mask_from_interval(
    start: int,
    end: int,
    exclude_mask: np.ndarray,
    *,
    min_len: int = 1,
) -> list[tuple[int, int]]:
    """Split [start, end) into maximal contiguous subintervals where exclude_mask == 0."""
    if end <= start:
        return []
    sub = exclude_mask[start:end]
    valid = sub == 0
    if not np.any(valid):
        return []
    if np.all(valid):
        return [(start, end)] if (end - start) >= min_len else []
    padded = np.concatenate(([False], valid, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1) + start
    ends = np.flatnonzero(diffs == -1) + start
    return [
        (int(s), int(e))
        for s, e in zip(starts.tolist(), ends.tolist(), strict=True)
        if (e - s) >= min_len
    ]


def parse_eukaryote_gff(
    gff_path: Path,
    contig_lengths: dict[str, int],
    *,
    sequence_report_path: Path | None = None,
) -> ParsedGenomeAnnotations:
    """Parse eukaryotic RefSeq GFF3 into Carbon-A-parity P1 masks and L1-L6/P2/B3-B4 features."""
    retained = load_nuclear_evaluation_accessions(sequence_report_path)
    if retained is not None:
        retained_contigs = sorted(
            cid for cid in contig_lengths if cid in retained and contig_lengths[cid] >= WINDOW_LEN
        )
    else:
        retained_contigs = sorted(
            cid for cid, length in contig_lengths.items() if length >= WINDOW_LEN
        )
    if retained is not None and not retained_contigs:
        raise RuntimeError(
            f"sequence_report.jsonl selected {len(retained)} nuclear accessions, "
            f"but 0 matched FASTA contigs (sample FASTA IDs: {sorted(contig_lengths)[:5]})"
        )
    retained_set = set(retained_contigs)

    masks: dict[str, ContigMasks] = {}
    for cid in retained_contigs:
        length = contig_lengths[cid]
        masks[cid] = ContigMasks(
            seq_id=cid,
            length=length,
            cds_p1_plus=np.zeros(length, dtype=np.uint8),
            cds_p1_minus=np.zeros(length, dtype=np.uint8),
            cds_union_plus=np.zeros(length, dtype=np.uint8),
            cds_union_minus=np.zeros(length, dtype=np.uint8),
            non_cds_guard_any=np.zeros(length, dtype=np.uint8),
            l6_guard_any=np.zeros(length, dtype=np.uint8),
            all_gene_mask=np.zeros(length, dtype=np.uint8),
            all_exon_ncrna_mask=np.zeros(length, dtype=np.uint8),
        )

    gene_info: dict[tuple[str, str], tuple[int, int, str, str, bool]] = {}
    tx_to_gene: dict[tuple[str, str], str] = {}
    tx_type: dict[tuple[str, str], str] = {}
    tx_strand: dict[tuple[str, str], str] = {}
    tx_cds: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
    tx_exons: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    pseudo_exons: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    raw_ncrnas: list[FeatureInterval] = []

    with _open_text_maybe_gz(gff_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            seq_id, _, ftype, s_str, e_str, _, strand, _, attr_text = parts
            if seq_id not in retained_set:
                continue
            length = contig_lengths[seq_id]
            start = max(0, int(s_str) - 1)
            end = min(length, int(e_str))
            if end <= start:
                continue
            cm = masks[seq_id]
            if ftype in ("gene", "pseudogene") or ftype in EXON_OR_NCRNA_TYPES:
                cm.all_gene_mask[start:end] = 1
            if ftype in EXON_OR_NCRNA_TYPES:
                cm.all_exon_ncrna_mask[start:end] = 1

            attrs = parse_gff_attrs(attr_text)
            is_pseudo = (
                ftype == "pseudogene"
                or attrs.get("pseudo", "").lower() == "true"
                or "pseudogene" in attrs.get("gene_biotype", "").lower()
                or "pseudogene" in attrs
            )

            if ftype in ("gene", "pseudogene"):
                gid = attrs.get("ID") or f"{seq_id}:{start}:{end}"
                biotype = attrs.get("gene_biotype") or attrs.get("pseudogene") or ftype
                gene_info[(seq_id, gid)] = (start, end, strand, biotype, is_pseudo)
            elif ftype in ("mRNA", "transcript", "lnc_RNA", "pseudogenic_transcript"):
                tid = attrs.get("ID")
                parent = (attrs.get("Parent") or "").split(",", 1)[0]
                if tid and parent:
                    tx_to_gene[(seq_id, tid)] = parent
                    tx_type[(seq_id, tid)] = ftype
                    tx_strand[(seq_id, tid)] = strand
            elif ftype == "CDS":
                if is_pseudo:
                    parent = (attrs.get("Parent") or "").split(",", 1)[0]
                    if parent:
                        pseudo_exons[(seq_id, parent)].append((start, end))
                    continue
                if strand == "+":
                    cm.cds_union_plus[start:end] = 1
                elif strand == "-":
                    cm.cds_union_minus[start:end] = 1
                parent = (
                    attrs.get("Parent") or attrs.get("ID") or f"{seq_id}:{start}:{end}"
                ).split(",", 1)[0]
                tx_cds[(seq_id, parent)].append((start, end, strand))
            elif ftype == "exon":
                parent = (attrs.get("Parent") or "").split(",", 1)[0]
                if parent:
                    tx_exons[(seq_id, parent)].append((start, end))
                    if (seq_id, parent) in gene_info and gene_info[(seq_id, parent)][4]:
                        pseudo_exons[(seq_id, parent)].append((start, end))
            elif ftype in STRUCTURAL_NCRNA_TYPES:
                gid = attrs.get("Parent") or attrs.get("ID") or f"{seq_id}:{start}:{end}"
                raw_ncrnas.append(
                    FeatureInterval(
                        seq_id=seq_id,
                        start=start,
                        end=end,
                        strand=strand if strand in ("+", "-") else ".",
                        gene_id=gid.split(",", 1)[0],
                        subtype=ftype,
                    )
                )

    for cm in masks.values():
        union_any = np.bitwise_or(cm.cds_union_plus, cm.cds_union_minus)
        cm.non_cds_guard_any[:] = union_any
        cm.l6_guard_any[:] = union_any

    gene_isoforms: dict[tuple[str, str], dict[str, list[tuple[int, int, str]]]] = defaultdict(dict)
    for (seq_id, tx_id), blocks in tx_cds.items():
        gid = tx_to_gene.get((seq_id, tx_id), tx_id)
        gene_isoforms[(seq_id, gid)][tx_id] = blocks

    canonical_cds: list[SplicedFeature] = []
    p2_pairs: list[AdjacentPairCandidate] = []
    l3_pairs: list[AdjacentPairCandidate] = []
    l4_pairs: list[AdjacentPairCandidate] = []

    for (seq_id, gid), isoforms in gene_isoforms.items():
        longest_tx = max(
            isoforms.keys(),
            key=lambda tid: (
                sum(e - s for s, e, _ in isoforms[tid]),
                len(isoforms[tid]),
                tid,
            ),
        )
        raw_blocks = isoforms[longest_tx]
        cm = masks[seq_id]
        plus_blocks: list[tuple[int, int]] = []
        minus_blocks: list[tuple[int, int]] = []
        for s, e, st in raw_blocks:
            if st == "+":
                cm.cds_p1_plus[s:e] = 1
                plus_blocks.append((s, e))
            elif st == "-":
                cm.cds_p1_minus[s:e] = 1
                minus_blocks.append((s, e))

        plus_len = sum(e - s for s, e in plus_blocks)
        minus_len = sum(e - s for s, e in minus_blocks)
        dom_strand = "+" if plus_len >= minus_len else "-"
        cds_blocks = merge_intervals_list(plus_blocks if dom_strand == "+" else minus_blocks)
        if not cds_blocks:
            continue
        canonical_cds.append(
            SplicedFeature(
                gene_id=gid,
                seq_id=seq_id,
                strand=dom_strand,
                blocks=tuple(cds_blocks),
                subtype="protein_coding",
            )
        )

        # L3 / B3: adjacent CDS exon and cleaned intron within longest CDS isoform.
        for i in range(len(cds_blocks) - 1):
            left_cds = cds_blocks[i]
            right_cds = cds_blocks[i + 1]
            intron_s, intron_e = left_cds[1], right_cds[0]
            if intron_e <= intron_s:
                continue
            clean_introns = subtract_mask_from_interval(
                intron_s, intron_e, cm.all_exon_ncrna_mask, min_len=1
            )
            if not clean_introns:
                continue
            first_clean = clean_introns[0]
            last_clean = clean_introns[-1]
            if dom_strand == "+":
                if first_clean[0] == intron_s:
                    l3_pairs.append(
                        AdjacentPairCandidate(
                            gene_id=gid,
                            seq_id=seq_id,
                            strand=dom_strand,
                            pos_interval=left_cds,
                            neg_interval=first_clean,
                            subtype="intron",
                            junction_pos=intron_s,
                            junction_side="boundary_5p",
                            boundary_type="splice_donor",
                        )
                    )
                if last_clean[1] == intron_e:
                    l3_pairs.append(
                        AdjacentPairCandidate(
                            gene_id=gid,
                            seq_id=seq_id,
                            strand=dom_strand,
                            pos_interval=right_cds,
                            neg_interval=last_clean,
                            subtype="intron",
                            junction_pos=intron_e,
                            junction_side="boundary_3p",
                            boundary_type="splice_acceptor",
                        )
                    )
            else:
                if last_clean[1] == intron_e:
                    l3_pairs.append(
                        AdjacentPairCandidate(
                            gene_id=gid,
                            seq_id=seq_id,
                            strand=dom_strand,
                            pos_interval=right_cds,
                            neg_interval=last_clean,
                            subtype="intron",
                            junction_pos=intron_e,
                            junction_side="boundary_5p",
                            boundary_type="splice_donor",
                        )
                    )
                if first_clean[0] == intron_s:
                    l3_pairs.append(
                        AdjacentPairCandidate(
                            gene_id=gid,
                            seq_id=seq_id,
                            strand=dom_strand,
                            pos_interval=left_cds,
                            neg_interval=first_clean,
                            subtype="intron",
                            junction_pos=intron_s,
                            junction_side="boundary_3p",
                            boundary_type="splice_acceptor",
                        )
                    )

        # P2 & L4/B4 from the longest isoform's annotated exons (pooling CDS + UTR for P2).
        exons = merge_intervals_list(tx_exons.get((seq_id, longest_tx), []))
        for i in range(len(exons) - 1):
            ex_l, ex_r = exons[i], exons[i + 1]
            intr_s, intr_e = ex_l[1], ex_r[0]
            if intr_e <= intr_s:
                continue
            clean_introns = subtract_mask_from_interval(
                intr_s, intr_e, cm.all_exon_ncrna_mask, min_len=1
            )
            if clean_introns:
                longest_clean = max(clean_introns, key=lambda iv: iv[1] - iv[0])
                p2_pairs.append(
                    AdjacentPairCandidate(
                        gene_id=gid,
                        seq_id=seq_id,
                        strand=dom_strand,
                        pos_interval=ex_l,
                        neg_interval=longest_clean,
                        subtype="intron",
                    )
                )

        # L4 / B4: mRNA 5'/3' UTR exons (subtracting cds_union_any) paired with CDS of same transcript.
        cds_min = cds_blocks[0][0]
        cds_max = cds_blocks[-1][1]
        for ex_s, ex_e in exons:
            utr_pieces = subtract_mask_from_interval(ex_s, ex_e, cm.non_cds_guard_any, min_len=1)
            for u_s, u_e in utr_pieces:
                if u_e <= cds_min:
                    utr_kind = "5_prime_utr" if dom_strand == "+" else "3_prime_utr"
                    partner_cds = cds_blocks[0]
                    is_adjacent = u_e == cds_min
                    j_pos = cds_min if is_adjacent else None
                elif u_s >= cds_max:
                    utr_kind = "3_prime_utr" if dom_strand == "+" else "5_prime_utr"
                    partner_cds = cds_blocks[-1]
                    is_adjacent = u_s == cds_max
                    j_pos = cds_max if is_adjacent else None
                else:
                    continue
                j_side = (
                    ("boundary_5p" if utr_kind == "5_prime_utr" else "boundary_3p")
                    if j_pos is not None
                    else None
                )
                b_type = (
                    ("start_codon" if utr_kind == "5_prime_utr" else "stop_codon")
                    if j_pos is not None
                    else "none"
                )
                l4_pairs.append(
                    AdjacentPairCandidate(
                        gene_id=gid,
                        seq_id=seq_id,
                        strand=dom_strand,
                        pos_interval=partner_cds,
                        neg_interval=(u_s, u_e),
                        subtype=utr_kind,
                        junction_pos=j_pos,
                        junction_side=j_side,
                        boundary_type=b_type,
                    )
                )

    # L5: spliced lnc_RNA exons (>= 2 exons in transcript), subtracted by cds_union_any.
    l5_lncrna_exons: list[FeatureInterval] = []
    for (seq_id, tid), ftype in tx_type.items():
        if ftype != "lnc_RNA":
            continue
        exons = merge_intervals_list(tx_exons.get((seq_id, tid), []))
        if len(exons) < 2:
            continue
        gid = tx_to_gene.get((seq_id, tid), tid)
        st = tx_strand.get((seq_id, tid), ".")
        cm = masks[seq_id]
        for ex_s, ex_e in exons:
            for c_s, c_e in subtract_mask_from_interval(
                ex_s, ex_e, cm.non_cds_guard_any, min_len=1
            ):
                l5_lncrna_exons.append(
                    FeatureInterval(
                        seq_id=seq_id,
                        start=c_s,
                        end=c_e,
                        strand=st,
                        gene_id=gid,
                        subtype="lnc_RNA",
                    )
                )

    # L2: structural ncRNAs subtracted by cds_union_any.
    l2_structural_ncrnas: list[FeatureInterval] = []
    for feat in raw_ncrnas:
        cm = masks[feat.seq_id]
        for c_s, c_e in subtract_mask_from_interval(
            feat.start, feat.end, cm.non_cds_guard_any, min_len=1
        ):
            l2_structural_ncrnas.append(
                FeatureInterval(
                    seq_id=feat.seq_id,
                    start=c_s,
                    end=c_e,
                    strand=feat.strand,
                    gene_id=feat.gene_id,
                    subtype=feat.subtype,
                )
            )

    # L6: pseudogene loci (collecting any annotated pseudogene exons for exon-level fallback).
    l6_pseudogenes: list[SplicedFeature] = []
    tx_by_gene: dict[tuple[str, str], list[str]] = defaultdict(list)
    for (seq_id, tid), gid in tx_to_gene.items():
        tx_by_gene[(seq_id, gid)].append(tid)

    for (seq_id, gid), (g_s, g_e, g_st, biotype, is_pseudo) in gene_info.items():
        if not is_pseudo:
            continue
        pg_blocks: list[tuple[int, int]] = list(pseudo_exons.get((seq_id, gid), []))
        for tid in tx_by_gene.get((seq_id, gid), []):
            pg_blocks.extend(tx_exons.get((seq_id, tid), []))
        merged_blocks = merge_intervals_list(pg_blocks) if pg_blocks else [(g_s, g_e)]
        l6_pseudogenes.append(
            SplicedFeature(
                gene_id=gid,
                seq_id=seq_id,
                strand=g_st if g_st in ("+", "-") else "+",
                blocks=tuple(merged_blocks),
                subtype=biotype,
            )
        )

    return ParsedGenomeAnnotations(
        is_circular=False,
        retained_contigs=retained_contigs,
        masks=masks,
        canonical_cds=canonical_cds,
        p2_pairs=p2_pairs,
        l3_pairs=l3_pairs,
        l4_pairs=l4_pairs,
        l5_lncrna_exons=l5_lncrna_exons,
        l2_structural_ncrnas=l2_structural_ncrnas,
        l6_pseudogenes=l6_pseudogenes,
    )


def _circular_intervals(raw_start_0: int, raw_end_0: int, length: int) -> list[tuple[int, int]]:
    """Wrap 0-based half-open circular GFF3 intervals (including origin-spanning raw_end > length)."""
    if length <= 0 or raw_end_0 <= raw_start_0:
        return []
    span = raw_end_0 - raw_start_0
    if span >= length:
        return [(0, length)]
    s = raw_start_0 % length
    e = s + span
    if e <= length:
        return [(s, e)]
    return [(s, length), (0, e - length)]


def fetch_refseq_replicon_gff3(accession: str, *, session: requests.Session | None = None) -> str:
    """Fetch live NCBI RefSeq GFF3 text for one prokaryotic replicon accession with retries."""
    sess = session or requests.Session()
    url = f"https://www.ncbi.nlm.nih.gov/sviewer/viewer.cgi?id={accession}&db=nuccore&report=gff3"
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            r = sess.get(url, timeout=90)
            if r.status_code == 200 and "##gff-version" in r.text[:200]:
                return r.text
            last_exc = RuntimeError(f"HTTP {r.status_code} fetching GFF3 for {accession}")
        except requests.RequestException as exc:
            last_exc = exc
        time.sleep(2.0**attempt)
    raise RuntimeError(f"Failed to fetch RefSeq GFF3 for {accession}: {last_exc}")


def fetch_refseq_replicon_fasta(accession: str, *, session: requests.Session | None = None) -> str:
    """Fetch live NCBI RefSeq FASTA sequence in-memory for exact nucleotide verification."""
    sess = session or requests.Session()
    url = (
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=nuccore&id={accession}&rettype=fasta&retmode=text"
    )
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            r = sess.get(url, timeout=90)
            if r.status_code == 200 and r.text.startswith(">"):
                lines = [ln.strip() for ln in r.text.splitlines() if ln and not ln.startswith(">")]
                seq = "".join(lines)
                if seq:
                    return seq
            last_exc = RuntimeError(f"HTTP {r.status_code} fetching FASTA for {accession}")
        except requests.RequestException as exc:
            last_exc = exc
        time.sleep(2.0**attempt)
    raise RuntimeError(f"Failed to fetch RefSeq FASTA for {accession}: {last_exc}")


def reconcile_prokaryote_replicons(
    replicons: list[dict[str, Any]],
    *,
    gff3_texts: dict[str, str] | None = None,
    refseq_seqs: dict[str, str] | None = None,
    max_only_in_gener_pct: float = PROK_MAX_ONLY_IN_GENER_PCT,
) -> ParsedGenomeAnnotations:
    """Build Option A prokaryotic RefSeq GFF3 masks with exact sequence check & 2.0% per-replicon gate."""
    session = requests.Session() if (gff3_texts is None or refseq_seqs is None) else None
    total_raw_bp = sum(len(r["sequence"]) for r in replicons)
    retained_contigs: list[str] = []
    excluded_short: list[dict[str, Any]] = []
    masks: dict[str, ContigMasks] = {}
    canonical_cds: list[SplicedFeature] = []
    l2_structural_ncrnas: list[FeatureInterval] = []
    l6_pseudogenes: list[SplicedFeature] = []

    total_retained_bp = 0
    total_only_gener = 0
    total_only_gener_in_pseudo = 0
    total_only_gener_unexplained = 0
    total_only_gff = 0
    total_hyp_bp = 0
    per_replicon_stats: list[dict[str, Any]] = []

    for rep in replicons:
        acc = str(rep["accession"])
        seq = str(rep["sequence"])
        length = len(seq)
        if length < WINDOW_LEN:
            excluded_short.append(
                {
                    "accession": acc,
                    "type": str(rep.get("type", "plasmid")),
                    "length_bp": length,
                    "pct_of_genome_bp": round(100.0 * length / max(total_raw_bp, 1), 4),
                }
            )
            continue

        lbl = np.asarray(rep["label_cds"], dtype=np.uint8)
        if lbl.size != 2 * length:
            raise ValueError(
                f"Expected strand-specific GenerTeam label_cds length {2 * length} for {acc}, got {lbl.size}"
            )
        gener_plus = lbl[:length].copy()
        gener_minus = lbl[length:].copy()

        gff_text = (
            gff3_texts[acc]
            if gff3_texts is not None
            else fetch_refseq_replicon_gff3(acc, session=session)
        )

        gff_region_len: int | None = None
        for line in gff_text.splitlines():
            if line.startswith("##sequence-region"):
                toks = line.split()
                if len(toks) >= 4 and toks[1] == acc:
                    gff_region_len = int(toks[3])
                    break
        if gff_region_len is not None and gff_region_len != length:
            raise ValueError(
                f"Sequence length mismatch for {acc}: GenerTeam={length}, RefSeq GFF3={gff_region_len}"
            )

        # Verify exact uppercase nucleotide identity against live RefSeq FASTA (in-memory only).
        ref_seq = (
            refseq_seqs[acc]
            if refseq_seqs is not None
            else fetch_refseq_replicon_fasta(acc, session=session)
        )
        seq_u = seq.upper()
        ref_u = ref_seq.upper()
        if len(ref_u) != length:
            raise ValueError(
                f"RefSeq FASTA length mismatch for {acc}: GenerTeam={length}, RefSeq={len(ref_u)}"
            )
        if seq_u != ref_u:
            mismatch_idx = next(
                i for i, (a, b) in enumerate(zip(seq_u, ref_u, strict=True)) if a != b
            )
            raise ValueError(
                f"RefSeq nucleotide mismatch for {acc} at 0-based pos {mismatch_idx}: "
                f"GenerTeam={seq_u[mismatch_idx]!r} vs RefSeq={ref_u[mismatch_idx]!r}"
            )
        del ref_seq, seq_u, ref_u

        cds_p1_plus = np.zeros(length, dtype=np.uint8)
        cds_p1_minus = np.zeros(length, dtype=np.uint8)
        pseudo_cds_plus = np.zeros(length, dtype=np.uint8)
        pseudo_cds_minus = np.zeros(length, dtype=np.uint8)
        pseudo_cds_any = np.zeros(length, dtype=np.uint8)
        hyp_cds_plus = np.zeros(length, dtype=np.uint8)
        hyp_cds_minus = np.zeros(length, dtype=np.uint8)
        all_gene_mask = np.zeros(length, dtype=np.uint8)
        all_exon_ncrna_mask = np.zeros(length, dtype=np.uint8)

        raw_ncrnas: list[FeatureInterval] = []
        seen_pseudo_spans: set[tuple[int, int]] = set()
        seen_cds_spans: set[tuple[int, int, str]] = set()

        for line in gff_text.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 9:
                continue
            seq_id, _, ftype, s_str, e_str, _, strand, _, attr_text = parts
            if seq_id != acc:
                continue
            raw_start = max(0, int(s_str) - 1)
            raw_end = int(e_str)
            segs = _circular_intervals(raw_start, raw_end, length)
            if not segs:
                continue
            span_key = (segs[0][0], segs[-1][1])
            attrs = parse_gff_attrs(attr_text)
            is_pseudo = (
                ftype == "pseudogene"
                or attrs.get("pseudo", "").lower() == "true"
                or "pseudogene" in attrs.get("gene_biotype", "").lower()
                or "pseudogene" in attrs
            )

            if ftype in ("gene", "pseudogene"):
                for s_i, e_i in segs:
                    all_gene_mask[s_i:e_i] = 1
                if is_pseudo and span_key not in seen_pseudo_spans:
                    seen_pseudo_spans.add(span_key)
                    gid = attrs.get("ID") or f"{acc}:pseudo:{span_key[0]}:{span_key[1]}"
                    l6_pseudogenes.append(
                        SplicedFeature(
                            gene_id=gid,
                            seq_id=acc,
                            strand=strand if strand in ("+", "-") else "+",
                            blocks=tuple(segs),
                            subtype=attrs.get("gene_biotype", "pseudogene"),
                        )
                    )
            elif ftype == "CDS":
                for s_i, e_i in segs:
                    all_gene_mask[s_i:e_i] = 1
                    all_exon_ncrna_mask[s_i:e_i] = 1
                if is_pseudo:
                    for s_i, e_i in segs:
                        pseudo_cds_any[s_i:e_i] = 1
                        if strand == "+":
                            pseudo_cds_plus[s_i:e_i] = 1
                        elif strand == "-":
                            pseudo_cds_minus[s_i:e_i] = 1
                    if span_key not in seen_pseudo_spans:
                        seen_pseudo_spans.add(span_key)
                        gid = (
                            attrs.get("Parent")
                            or attrs.get("ID")
                            or f"{acc}:pcds:{span_key[0]}:{span_key[1]}"
                        )
                        l6_pseudogenes.append(
                            SplicedFeature(
                                gene_id=gid.split(",", 1)[0],
                                seq_id=acc,
                                strand=strand if strand in ("+", "-") else "+",
                                blocks=tuple(segs),
                                subtype="pseudo_cds",
                            )
                        )
                else:
                    for s_i, e_i in segs:
                        if strand == "+":
                            cds_p1_plus[s_i:e_i] = 1
                        elif strand == "-":
                            cds_p1_minus[s_i:e_i] = 1
                        if "hypothetical protein" in attr_text.lower():
                            if strand == "+":
                                hyp_cds_plus[s_i:e_i] = 1
                            elif strand == "-":
                                hyp_cds_minus[s_i:e_i] = 1
                    cds_key = (span_key[0], span_key[1], strand)
                    if strand in ("+", "-") and cds_key not in seen_cds_spans:
                        seen_cds_spans.add(cds_key)
                        gid = (
                            attrs.get("Parent")
                            or attrs.get("ID")
                            or f"{acc}:cds:{span_key[0]}:{span_key[1]}"
                        )
                        canonical_cds.append(
                            SplicedFeature(
                                gene_id=gid.split(",", 1)[0],
                                seq_id=acc,
                                strand=strand,
                                blocks=tuple(segs),
                                subtype="protein_coding",
                            )
                        )
            elif ftype in STRUCTURAL_NCRNA_TYPES:
                gid = (
                    attrs.get("Parent")
                    or attrs.get("ID")
                    or f"{acc}:ncrna:{span_key[0]}:{span_key[1]}"
                )
                for s_i, e_i in segs:
                    all_gene_mask[s_i:e_i] = 1
                    all_exon_ncrna_mask[s_i:e_i] = 1
                    raw_ncrnas.append(
                        FeatureInterval(
                            seq_id=acc,
                            start=s_i,
                            end=e_i,
                            strand=strand if strand in ("+", "-") else ".",
                            gene_id=gid.split(",", 1)[0],
                            subtype=ftype,
                        )
                    )
            elif ftype in EXON_OR_NCRNA_TYPES:
                for s_i, e_i in segs:
                    all_gene_mask[s_i:e_i] = 1
                    all_exon_ncrna_mask[s_i:e_i] = 1

        # Decompose GenerTeam label_cds bases outside RefSeq non-pseudo CDS into:
        #   (1) bases inside RefSeq CDS;pseudo=true (GenerTeam included pseudo=true CDSs), and
        #   (2) truly unexplained bases outside ALL RefSeq CDSs (strict 0.5% fail-fast gate).
        # True strand-pooled denominator (2 * length, matching label_cds length and P1 strand metrics).
        only_gener_plus = (gener_plus == 1) & (cds_p1_plus == 0)
        only_gener_minus = (gener_minus == 1) & (cds_p1_minus == 0)
        only_gener_bp = int(only_gener_plus.sum()) + int(only_gener_minus.sum())
        only_gener_in_pseudo_bp = int((only_gener_plus & (pseudo_cds_plus == 1)).sum()) + int(
            (only_gener_minus & (pseudo_cds_minus == 1)).sum()
        )
        only_gener_unexplained_bp = int((only_gener_plus & (pseudo_cds_plus == 0)).sum()) + int(
            (only_gener_minus & (pseudo_cds_minus == 0)).sum()
        )
        only_gff_bp = int(((gener_plus == 0) & (cds_p1_plus == 1)).sum()) + int(
            ((gener_minus == 0) & (cds_p1_minus == 1)).sum()
        )
        hyp_bp = int(hyp_cds_plus.sum()) + int(hyp_cds_minus.sum())

        strand_denom = float(2 * length)
        only_gener_pct = 100.0 * only_gener_bp / strand_denom
        only_gener_in_pseudo_pct = 100.0 * only_gener_in_pseudo_bp / strand_denom
        only_gener_unexplained_pct = 100.0 * only_gener_unexplained_bp / strand_denom
        only_gff_pct = 100.0 * only_gff_bp / strand_denom
        hyp_pct = 100.0 * hyp_bp / strand_denom

        if only_gener_unexplained_pct > max_only_in_gener_pct:
            raise RuntimeError(
                f"Prokaryotic PGAP unexplained drift exceeded {max_only_in_gener_pct:.2f}% gate "
                f"on replicon {acc}: only_in_gener_unexplained={only_gener_unexplained_pct:.4f}% bp "
                f"(in_pseudo_cds={only_gener_in_pseudo_pct:.4f}%, total_only_in_gener={only_gener_pct:.4f}%, "
                f"only_in_refseq_gff={only_gff_pct:.4f}%, hypothetical_cds={hyp_pct:.4f}%)"
            )
        per_replicon_stats.append(
            {
                "accession": acc,
                "length_bp": length,
                "only_in_gener_lbl_pct": round(only_gener_pct, 4),
                "only_in_gener_in_pseudo_cds_pct": round(only_gener_in_pseudo_pct, 4),
                "only_in_gener_unexplained_pct": round(only_gener_unexplained_pct, 4),
                "only_in_refseq_gff_pct": round(only_gff_pct, 4),
                "hypothetical_cds_bp_pct": round(hyp_pct, 4),
            }
        )
        total_retained_bp += length
        total_only_gener += only_gener_bp
        total_only_gener_in_pseudo += only_gener_in_pseudo_bp
        total_only_gener_unexplained += only_gener_unexplained_bp
        total_only_gff += only_gff_bp
        total_hyp_bp += hyp_bp

        # Option A-refined negative guards:
        # - L1-L3/B3 negatives exclude RefSeq CDS (incl. pseudo) | GenerTeam label_cds.
        # - L6 (pseudogene) negatives exclude RefSeq non-pseudo CDS | (GenerTeam label_cds & ~RefSeq pseudo=true CDS),
        #   preventing functional CDS or unexplained leakage while unblocking genuine RefSeq pseudo=true pseudogenes.
        gener_non_pseudo_any = ((gener_plus == 1) & (pseudo_cds_plus == 0)) | (
            (gener_minus == 1) & (pseudo_cds_minus == 0)
        )
        l6_guard_any = ((cds_p1_plus == 1) | (cds_p1_minus == 1) | gener_non_pseudo_any).astype(
            np.uint8
        )
        non_cds_guard_any = (
            (cds_p1_plus == 1)
            | (cds_p1_minus == 1)
            | (gener_plus == 1)
            | (gener_minus == 1)
            | (pseudo_cds_any == 1)
        ).astype(np.uint8)

        for feat in raw_ncrnas:
            for c_s, c_e in subtract_mask_from_interval(
                feat.start, feat.end, non_cds_guard_any, min_len=1
            ):
                l2_structural_ncrnas.append(
                    FeatureInterval(
                        seq_id=feat.seq_id,
                        start=c_s,
                        end=c_e,
                        strand=feat.strand,
                        gene_id=feat.gene_id,
                        subtype=feat.subtype,
                    )
                )

        retained_contigs.append(acc)
        masks[acc] = ContigMasks(
            seq_id=acc,
            length=length,
            cds_p1_plus=cds_p1_plus,
            cds_p1_minus=cds_p1_minus,
            cds_union_plus=cds_p1_plus.copy(),
            cds_union_minus=cds_p1_minus.copy(),
            non_cds_guard_any=non_cds_guard_any,
            l6_guard_any=l6_guard_any,
            all_gene_mask=all_gene_mask,
            all_exon_ncrna_mask=all_exon_ncrna_mask,
            gener_label_plus=gener_plus,
            gener_label_minus=gener_minus,
        )

    genome_strand_denom = float(max(2 * total_retained_bp, 1))
    genome_only_gener_pct = 100.0 * total_only_gener / genome_strand_denom
    genome_only_gener_in_pseudo_pct = 100.0 * total_only_gener_in_pseudo / genome_strand_denom
    genome_only_gener_unexplained_pct = 100.0 * total_only_gener_unexplained / genome_strand_denom
    genome_only_gff_pct = 100.0 * total_only_gff / genome_strand_denom
    genome_hyp_pct = 100.0 * total_hyp_bp / genome_strand_denom

    if genome_only_gener_unexplained_pct > max_only_in_gener_pct:
        raise RuntimeError(
            f"Prokaryotic PGAP unexplained drift exceeded {max_only_in_gener_pct:.2f}% gate: "
            f"only_in_gener_unexplained={genome_only_gener_unexplained_pct:.4f}% bp "
            f"(in_pseudo_cds={genome_only_gener_in_pseudo_pct:.4f}%, per_replicon={per_replicon_stats})"
        )

    return ParsedGenomeAnnotations(
        is_circular=True,
        retained_contigs=retained_contigs,
        masks=masks,
        canonical_cds=canonical_cds,
        l2_structural_ncrnas=l2_structural_ncrnas,
        l6_pseudogenes=l6_pseudogenes,
        reconciliation_stats={
            "denominator": "2*length_strand_pooled",
            "only_in_gener_lbl_pct": round(genome_only_gener_pct, 4),
            "only_in_gener_in_pseudo_cds_pct": round(genome_only_gener_in_pseudo_pct, 4),
            "only_in_gener_unexplained_pct": round(genome_only_gener_unexplained_pct, 4),
            "only_in_refseq_gff_pct": round(genome_only_gff_pct, 4),
            "hypothetical_cds_bp_pct": round(genome_hyp_pct, 4),
            "per_replicon": per_replicon_stats,
        },
        excluded_short_replicons=excluded_short,
    )
