"""Unit and integration tests for pipelines/issue-664 dataset builder & baseline adapters."""

from __future__ import annotations

import types
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import pytest
import torch
from marin_dna.evals.cds_ladder.schema import (
    CLM_HALF_SPAN_8KB,
    CLM_HALF_SPAN_16KB,
    WINDOW_CENTER,
    WINDOW_LEN,
    DomainGroup,
    TaskId,
)

from cds_eval_ladder.baselines.carbon_a import (
    build_carbon_a_command,
    index_carbon_a_raw_probs,
    run_carbon_a_for_genome,
)
from cds_eval_ladder.baselines.evo2_runner import (
    extract_evo2_endpoint_embeddings,
    verify_schmojo_on_sample_positions,
)
from cds_eval_ladder.baselines.generanno_prok import tile_sequence_probabilities_generanno
from cds_eval_ladder.build_dataset import merge_genome_shards
from cds_eval_ladder.gff_masks import (
    parse_eukaryote_gff,
    reconcile_prokaryote_replicons,
)
from cds_eval_ladder.homolog_l6 import (
    MIN_L6_ALN_LENGTH_BP,
    MINIMAP2_PROK_L6_FLAGS,
    _extract_locus_target_seq_and_coords,
    align_and_sample_l6_pseudogenes,
    ensure_minimap2_binary,
)
from cds_eval_ladder.report_figures import render_cds_ladder_report_figure
from cds_eval_ladder.roster import (
    RAW_EUKARYOTIC_ASSEMBLIES,
    GenomeEntry,
    deduplicate_and_assign_folds,
    save_roster_json,
)
from cds_eval_ladder.sampler import (
    PAIRS_SCHEMA,
    POSITIONS_SCHEMA,
    SEQUENCES_SCHEMA,
    sample_genome_tracks,
)


def _make_synthetic_dna(length: int, seed: int = 42) -> str:
    rng = np.random.default_rng(seed)
    bases = np.array(["A", "C", "G", "T"])
    return "".join(rng.choice(bases, size=length).tolist())


def test_parse_eukaryote_gff_and_option_a_prokaryote_reconciliation(tmp_path: Path) -> None:
    """Verify eukaryotic GFF3 masks, Option A exact sequence check, circular wrap, and per-replicon gate."""
    L = 30_000
    gff_path = tmp_path / "euk.gff"
    gff_lines = [
        "##gff-version 3",
        f"##sequence-region chr1 1 {L}",
        # Protein-coding gene on + strand with 2 CDS exons + 5' UTR + 3' UTR + intron
        "chr1\tRefSeq\tgene\t10001\t13000\t.\t+\t.\tID=g1;gene_biotype=protein_coding",
        "chr1\tRefSeq\tmRNA\t10001\t13000\t.\t+\t.\tID=t1;Parent=g1",
        "chr1\tRefSeq\texon\t10001\t11000\t.\t+\t.\tID=e1;Parent=t1",
        "chr1\tRefSeq\texon\t12001\t13000\t.\t+\t.\tID=e2;Parent=t1",
        "chr1\tRefSeq\tCDS\t10201\t11000\t.\t+\t0\tID=c1;Parent=t1;product=kinase",
        "chr1\tRefSeq\tCDS\t12001\t12700\t.\t+\t0\tID=c2;Parent=t1;product=kinase",
        # Hypothetical protein CDS on - strand
        "chr1\tRefSeq\tgene\t15001\t16000\t.\t-\t.\tID=g2;gene_biotype=protein_coding",
        "chr1\tRefSeq\tCDS\t15001\t16000\t.\t-\t0\tID=c3;Parent=g2;product=hypothetical protein",
        # Pseudogene with pseudo=true CDS (RefSeq PGAP style)
        "chr1\tRefSeq\tpseudogene\t18001\t19000\t.\t+\t.\tID=pg1;gene_biotype=pseudogene;pseudo=true",
        "chr1\tRefSeq\tCDS\t18001\t19000\t.\t+\t0\tID=c_pseudo;Parent=pg1;pseudo=true",
        # Spliced lncRNA
        "chr1\tRefSeq\tgene\t21001\t23000\t.\t+\t.\tID=g_lnc;gene_biotype=lncRNA",
        "chr1\tRefSeq\tlnc_RNA\t21001\t23000\t.\t+\t.\tID=t_lnc;Parent=g_lnc",
        "chr1\tRefSeq\texon\t21001\t21500\t.\t+\t.\tID=le1;Parent=t_lnc",
        "chr1\tRefSeq\texon\t22001\t22500\t.\t+\t.\tID=le2;Parent=t_lnc",
        # Standalone rRNA (must enter both l2_structural_ncrnas and all_gene_mask!)
        "chr1\tRefSeq\trRNA\t25001\t25500\t.\t+\t.\tID=rr1",
    ]
    gff_text = "\n".join(gff_lines) + "\n"
    gff_path.write_text(gff_text, encoding="utf-8")

    ann = parse_eukaryote_gff(gff_path, {"chr1": L})
    cm = ann.masks["chr1"]

    # Non-pseudo CDS: 800 + 700 = 1500 on '+', 1000 on '-'
    assert int(cm.cds_p1_plus.sum()) == 1500
    assert int(cm.cds_p1_minus.sum()) == 1000
    assert not bool(cm.cds_p1_plus[18000:19000].any())
    # Standalone rRNA enters eukaryotic all_gene_mask (Fix #11)
    assert bool(cm.all_gene_mask[25000:25500].all())
    assert len(ann.l2_structural_ncrnas) >= 1
    assert len(ann.l3_pairs) >= 1
    assert len(ann.l4_pairs) >= 1
    assert len(ann.l5_lncrna_exons) >= 1
    assert len(ann.l6_pseudogenes) >= 1

    # Option A prokaryotic reconciliation with origin-spanning circular CDS (29901..30200 wraps to 0..200)!
    prok_seq = _make_synthetic_dna(L, seed=11)
    prok_gff = (
        gff_text + "chr1\tRefSeq\tCDS\t29901\t30200\t.\t+\t0\tID=c_wrap;product=origin_wrap\n"
    )
    gener_plus = cm.cds_p1_plus.copy()
    gener_plus[29900:30000] = 1
    gener_plus[0:200] = 1
    gener_plus[500:510] = 1  # 10 bp unexplained PGAP drift (0.033% <= 0.5%)
    gener_plus[18000:19000] = 1  # GenerTeam includes RefSeq CDS;pseudo=true (3.33% > 0.5%!)
    gener_minus = np.zeros(L, dtype=np.uint8)
    label_cds = np.concatenate([gener_plus, gener_minus])

    prok_ann = reconcile_prokaryote_replicons(
        [{"accession": "chr1", "sequence": prok_seq, "label_cds": label_cds}],
        gff3_texts={"chr1": prok_gff},
        refseq_seqs={"chr1": prok_seq},
        max_only_in_gener_pct=0.5,
    )
    rec = prok_ann.reconciliation_stats
    assert rec["only_in_gener_in_pseudo_cds_pct"] > 1.5
    assert rec["only_in_gener_unexplained_pct"] < 0.1
    assert rec["only_in_refseq_gff_pct"] > 1.5
    assert rec["hypothetical_cds_bp_pct"] > 1.5
    pcm = prok_ann.masks["chr1"]
    # Origin-spanning circular CDS wrapped cleanly across both ends!
    assert bool(pcm.cds_p1_plus[29900:30000].all())
    assert bool(pcm.cds_p1_plus[0:200].all())
    assert bool(pcm.non_cds_guard_any[500:510].all())
    assert bool(pcm.non_cds_guard_any[18000:19000].all())
    assert bool(pcm.l6_guard_any[500:510].all())
    assert not bool(pcm.l6_guard_any[18000:19000].any())

    # Exact nucleotide mismatch against RefSeq FASTA must fail fast (Fix #2)!
    mutated_ref = ("C" if prok_seq[0] == "A" else "A") + prok_seq[1:]
    with pytest.raises(ValueError, match="RefSeq nucleotide mismatch"):
        reconcile_prokaryote_replicons(
            [{"accession": "chr1", "sequence": prok_seq, "label_cds": label_cds}],
            gff3_texts={"chr1": prok_gff},
            refseq_seqs={"chr1": mutated_ref},
        )

    # Per-replicon >2.0% drift must fail fast even if a larger replicon keeps genome-wide <2.0%!
    big_L = 100_000
    big_seq = _make_synthetic_dna(big_L, seed=12)
    big_gff = f"##gff-version 3\n##sequence-region chr_big 1 {big_L}\n"
    big_lbl = np.zeros(2 * big_L, dtype=np.uint8)
    bad_plasmid_lbl = np.concatenate([np.ones(L, dtype=np.uint8), np.zeros(L, dtype=np.uint8)])
    # Genome-wide only_in_gener would be 30000/130000 -> test 1000 bp drift on 20 kb plasmid (5% > 2%) vs 200 kb main (0.45% total)!
    p_len = 20_000
    p_seq = _make_synthetic_dna(p_len, seed=13)
    p_gff = f"##gff-version 3\n##sequence-region pl1 1 {p_len}\n"
    p_lbl = np.zeros(2 * p_len, dtype=np.uint8)
    p_lbl[:1000] = 1  # 5.0% on plasmid (>2%), but 1000/(100000+20000)=0.83% genome-wide!
    with pytest.raises(RuntimeError, match="on replicon pl1"):
        reconcile_prokaryote_replicons(
            [
                {"accession": "chr_big", "sequence": big_seq, "label_cds": big_lbl},
                {"accession": "pl1", "sequence": p_seq, "label_cds": p_lbl},
            ],
            gff3_texts={"chr_big": big_gff, "pl1": p_gff},
            refseq_seqs={"chr_big": big_seq, "pl1": p_seq},
            max_only_in_gener_pct=0.5,
        )
    del bad_plasmid_lbl


def test_real_minimap2_l6_and_full_sampler_invariants(tmp_path: Path) -> None:
    """End-to-end test: real static minimap2 L6 alignment + 10-track sampling + B3 midpoint + dedup."""
    mm2 = ensure_minimap2_binary(tmp_path / "bin")

    flank = _make_synthetic_dna(10_000, seed=103)
    cds1 = _make_synthetic_dna(1_500, seed=101)
    cds2 = _make_synthetic_dna(1_500, seed=104)
    rng = np.random.default_rng(102)
    pg_chars = list(cds1)
    for pos in rng.choice(len(pg_chars), size=120, replace=False):
        pg_chars[pos] = {"A": "G", "G": "A", "C": "T", "T": "C"}[pg_chars[pos]]
    pg_seq = "".join(pg_chars)

    utr5 = _make_synthetic_dna(500, seed=105)
    intron = _make_synthetic_dna(2_000, seed=106)
    utr3 = _make_synthetic_dna(500, seed=107)
    mid_pad = _make_synthetic_dna(3_000, seed=108)
    lnc_region = _make_synthetic_dna(3_000, seed=109)
    rrna_region = _make_synthetic_dna(1_500, seed=110)

    chr_seq = (
        flank
        + utr5
        + cds1
        + intron
        + cds2
        + utr3
        + mid_pad
        + lnc_region
        + mid_pad
        + rrna_region
        + mid_pad
        + pg_seq
        + flank
        + flank
    )
    L = len(chr_seq)
    gff_path = tmp_path / "full_euk.gff"
    gff_text = (
        "\n".join(
            [
                "##gff-version 3",
                f"##sequence-region chr1 1 {L}",
                "chr1\tRefSeq\tgene\t10001\t16000\t.\t+\t.\tID=g1;gene_biotype=protein_coding",
                "chr1\tRefSeq\tmRNA\t10001\t16000\t.\t+\t.\tID=t1;Parent=g1",
                "chr1\tRefSeq\texon\t10001\t12000\t.\t+\t.\tID=e1;Parent=t1",
                "chr1\tRefSeq\texon\t14001\t16000\t.\t+\t.\tID=e2;Parent=t1",
                "chr1\tRefSeq\tCDS\t10501\t12000\t.\t+\t0\tID=c1;Parent=t1",
                "chr1\tRefSeq\tCDS\t14001\t15500\t.\t+\t0\tID=c2;Parent=t1",
                "chr1\tRefSeq\tgene\t19001\t22000\t.\t+\t.\tID=glnc;gene_biotype=lncRNA",
                "chr1\tRefSeq\tlnc_RNA\t19001\t22000\t.\t+\t.\tID=tlnc;Parent=glnc",
                "chr1\tRefSeq\texon\t19001\t20000\t.\t+\t.\tID=le1;Parent=tlnc",
                "chr1\tRefSeq\texon\t21001\t22000\t.\t+\t.\tID=le2;Parent=tlnc",
                "chr1\tRefSeq\trRNA\t25001\t26500\t.\t+\t.\tID=rr1",
                "chr1\tRefSeq\tpseudogene\t29501\t31000\t.\t+\t.\tID=pg1;gene_biotype=pseudogene;pseudo=true",
            ]
        )
        + "\n"
    )
    gff_path.write_text(gff_text, encoding="utf-8")

    ann = parse_eukaryote_gff(gff_path, {"chr1": L})
    l6_pairs, l6_stats = align_and_sample_l6_pseudogenes(
        canonical_cds=ann.canonical_cds,
        pseudogenes=ann.l6_pseudogenes,
        seqs_by_contig={"chr1": chr_seq},
        masks=ann.masks,
        is_prokaryote=False,
        rng=np.random.default_rng(7),
        target_pairs=10,
        minimap2_bin=mm2,
        threads=2,
    )
    assert l6_stats["n_matched_primary"] >= 1
    assert len(l6_pairs) >= 1
    assert 0.85 <= l6_pairs[0].aln_identity <= 0.96
    assert l6_pairs[0].aln_length >= MIN_L6_ALN_LENGTH_BP
    assert MINIMAP2_PROK_L6_FLAGS == (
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

    euk_entry = GenomeEntry(
        genome_id="GCF_999999999.1",
        assembly="GCF_999999999.1",
        species="Synth euk",
        species_tax_id=999991,
        domain="eukaryota",
        clade="fungi",
        source_split="carbon_a_unseen",
        pretrain_novelty="unseen",
        codon_table=1,
        cv_fold=0,
        source_kind="carbon_a_bucket",
    )
    pos_df, pairs_df, seqs_df, stats = sample_genome_tracks(
        euk_entry,
        ann,
        {"chr1": chr_seq},
        p1_target_override=400,
        pair_target=20,
        boundary_loci_target=10,
        minimap2_bin=mm2,
        minimap2_threads=2,
    )
    assert dict(pos_df.schema) == POSITIONS_SCHEMA
    assert dict(pairs_df.schema) == PAIRS_SCHEMA
    assert dict(seqs_df.schema) == SEQUENCES_SCHEMA
    assert stats["l6_alignment_stats"]["n_sampled_pairs"] == stats["pairs_by_task"]["L6"]

    cm = ann.masks["chr1"]
    seq_map = dict(
        zip(seqs_df["position_id"].to_list(), seqs_df["sequence"].to_list(), strict=True)
    )
    for row in pos_df.iter_rows(named=True):
        w = seq_map[row["position_id"]]
        assert len(w) == WINDOW_LEN
        assert w[WINDOW_CENTER] == chr_seq[row["pos_0based"]]
        assert row["gener_label_plus"] is None
        if row["task_id"] not in (TaskId.P1, TaskId.P2) and row["role"] == "neg":
            assert (cm.cds_union_plus | cm.cds_union_minus)[row["pos_0based"]] == 0

    # Prokaryote test: verify Option A columns + B3 midpoint flank distance (~33 bp, not 16 bp)!
    label_cds = np.concatenate([cm.cds_p1_plus, cm.cds_p1_minus])
    prok_ann = reconcile_prokaryote_replicons(
        [{"accession": "chr1", "sequence": chr_seq, "label_cds": label_cds}],
        gff3_texts={"chr1": gff_text},
        refseq_seqs={"chr1": chr_seq},
    )
    prok_entry = GenomeEntry(
        genome_id="NC_999999.1",
        assembly="NC_999999.1",
        species="Synth prok",
        species_tax_id=999992,
        domain="bacteria",
        clade="bacteria",
        source_split="generanno_prok",
        pretrain_novelty="prok",
        codon_table=11,
        cv_fold=1,
        source_kind="generteam_prok",
    )
    p_pos, _p_pairs, _p_seqs, _ = sample_genome_tracks(
        prok_entry,
        prok_ann,
        {"chr1": chr_seq},
        p1_target_override=200,
        pair_target=10,
        boundary_loci_target=5,
        minimap2_bin=mm2,
        minimap2_threads=2,
    )
    p1_rows = p_pos.filter(pl.col("task_id") == TaskId.P1)
    assert p1_rows["gener_label_plus"].null_count() == 0
    assert p1_rows["gener_label_minus"].null_count() == 0
    b3_mid_neg = p_pos.filter(
        (pl.col("task_id") == TaskId.B3)
        & (pl.col("pos_zone") == "midpoint")
        & (pl.col("role") == "neg")
    )
    assert not b3_mid_neg.is_empty()
    # Midpoint of 35-bp far flank (16..50 bp away) lands ~32-33 bp from boundary!
    for d in b3_mid_neg["dist_to_boundary_bp"].to_list():
        assert 28 <= int(d) <= 38


def test_roster_dedup_sus_scrofa_and_all_clades_span_5_folds() -> None:
    """Verify Sus scrofa dedup, fold=-1 diagnostics, and every >=5-species clade spans folds 0..4."""
    assert len(RAW_EUKARYOTIC_ASSEMBLIES) == 46
    synth_prok = [
        {
            "assembly": f"NC_000{i:03d}.1",
            "species": f"Prok {i}",
            "species_tax_id": 50000 + i,
            "domain": "bacteria" if i < 10 else "archaea",
            "clade": "bacteria" if i < 10 else "archaea",
            "source_split": "generanno_prok",
            "pretrain_novelty": "prok",
            "codon_table": 11,
            "source_kind": "generteam_prok",
        }
        for i in range(20)
    ]
    entries, dropped = deduplicate_and_assign_folds(RAW_EUKARYOTIC_ASSEMBLIES, synth_prok)
    assert len(entries) == 65
    assert "GCF_054392235.1" in {d["dropped_assembly"] for d in dropped}

    # Verify EVERY clade with >=5 CV species spans all 5 folds {0, 1, 2, 3, 4} (Fix #1)!
    cv_entries = [e for e in entries if e.cv_fold >= 0]
    by_clade: dict[str, list[int]] = {}
    for e in cv_entries:
        by_clade.setdefault(e.clade, []).append(e.cv_fold)
    for clade, folds in by_clade.items():
        if len(folds) >= 5:
            assert set(folds) == {0, 1, 2, 3, 4}, f"Clade {clade} missing folds: {Counter(folds)}"
    # Mammals (6 species) must distribute 2, 1, 1, 1, 1 across folds 0..4!
    mammal_counts = sorted(Counter(by_clade["mammal"]).values())
    assert mammal_counts == [1, 1, 1, 1, 2]


def test_carbon_a_contig_by_contig_streaming_and_cleanup(tmp_path: Path) -> None:
    """Verify exact Carbon-A CLI flags, multi-contig streaming, and per-contig scratch deletion."""
    cmd = build_carbon_a_command(
        python_executable="/opt/ca/bin/python",
        script_path=Path("/tmp/model_inference.py"),
        fasta_path=Path("/tmp/g.fa"),
        output_dir=Path("/tmp/out"),
        batch_size=4,
        gpu_count=1,
    )
    assert "--output_path" in cmd and "--model_name" in cmd and "--gpu_count" in cmd

    # Create a 3-contig FASTA + 1 unused contig; cap max_batch_bp=22 so [chr1, chr2] batch together and [chr3] runs next!
    fasta = tmp_path / "genome.fna"
    fasta.write_text(
        ">chr1 desc\nACGTACGTAC\n>unused\nAAAAAAAAAA\n>chr2 desc\nTTTTGGGGAA\n>chr3 desc\nCCCCAAAATT\n",
        encoding="utf-8",
    )
    pos_df = pl.DataFrame(
        {
            "position_id": ["p1", "p2", "p3", "p4_p2"],
            "task_id": [TaskId.P1, TaskId.L1, TaskId.L2, TaskId.P2],
            "seq_id": ["chr1", "chr2", "chr3", "chr1"],
            "pos_0based": [2, 4, 3, 5],
        }
    )

    seen_batches: list[list[str]] = []

    def _mock_runner(run_cmd: list[str]) -> None:
        in_fa = Path(run_cmd[run_cmd.index("--input") + 1])
        out_dir = Path(run_cmd[run_cmd.index("--output_path") + 1])
        # Verify ONLY ONE batch FASTA exists and ZERO leftover *.raw_probs.arrow from earlier batches!
        assert len(list(in_fa.parent.glob("*.fa"))) == 1
        assert len(list(in_fa.parent.rglob("*.raw_probs.arrow"))) == 0

        headers = [
            ln for ln in in_fa.read_text(encoding="utf-8").splitlines() if ln.startswith(">")
        ]
        cids = [h[1:].split()[0] for h in headers]
        seen_batches.append(cids)
        schema = pa.schema(
            [
                ("record_name", pa.large_string()),
                ("sequence", pa.large_string()),
                ("pred_prob_positive_strand_cds", pa.large_list(pa.float16())),
                ("pred_prob_negative_strand_cds", pa.large_list(pa.float16())),
            ]
        )
        probs_map = {
            "chr1": [0.1 * i for i in range(10)],
            "chr2": [0.9 - 0.1 * i for i in range(10)],
            "chr3": [0.25 + 0.05 * i for i in range(10)],
        }
        batch = pa.RecordBatch.from_arrays(
            [
                pa.array(headers, type=pa.large_string()),
                pa.array(["ACGTACGTAC"] * len(cids), type=pa.large_string()),
                pa.array([probs_map[c] for c in cids], type=pa.large_list(pa.float16())),
                pa.array(
                    [[1.0 - v for v in probs_map[c]] for c in cids],
                    type=pa.large_list(pa.float16()),
                ),
            ],
            schema=schema,
        )
        with pa_ipc.new_file(out_dir / "batch.raw_probs.arrow", schema) as writer:
            writer.write_batch(batch)

    out_df = run_carbon_a_for_genome(
        fasta_path=fasta,
        positions=pos_df,
        python_executable="/fake/python",
        scripts_cache_dir=tmp_path / "scripts",
        max_batch_bp=22,
        runner=_mock_runner,
    )
    assert seen_batches == [["chr1", "chr2"], ["chr3"]]
    assert sorted(out_df["position_id"].to_list()) == ["p1", "p2", "p3"]
    by_id = dict(zip(out_df["position_id"].to_list(), out_df["p_plus"].to_list(), strict=True))
    assert by_id["p1"] == pytest.approx(0.2, abs=1e-2)
    assert by_id["p2"] == pytest.approx(0.5, abs=1e-2)
    assert by_id["p3"] == pytest.approx(0.4, abs=1e-2)

    # Also verify Parquet reader directly
    pq_path = tmp_path / "single.raw_probs.parquet"
    schema = pa.schema(
        [
            ("record_name", pa.large_string()),
            ("sequence", pa.large_string()),
            ("pred_prob_positive_strand_cds", pa.large_list(pa.float16())),
            ("pred_prob_negative_strand_cds", pa.large_list(pa.float16())),
        ]
    )
    pq.write_table(
        pa.Table.from_arrays(
            [
                pa.array(["chr1"], type=pa.large_string()),
                pa.array(["ACGTACGTAC"], type=pa.large_string()),
                pa.array([[0.3] * 10], type=pa.large_list(pa.float16())),
                pa.array([[0.7] * 10], type=pa.large_list(pa.float16())),
            ],
            schema=schema,
        ),
        pq_path,
    )
    pq_out = index_carbon_a_raw_probs(pq_path, pos_df.filter(pl.col("seq_id") == "chr1"))
    assert pq_out["position_id"].to_list() == ["p1"]


def test_generanno_prok_flattened_head_tiling_and_padded_batch() -> None:
    """Verify GENERanno-prok flattened 2-head tiling including variable-length padded batch & -inf tail."""

    class _MockTok:
        k = 1
        pad_token_id = 3

        def __call__(self, text: str, add_special_tokens: bool = False):
            table = {"A": 4, "C": 5, "G": 6, "T": 7}
            return {"input_ids": [table.get(ch, 4) for ch in text]}

    class _MockModel:
        num_prediction_heads = 2
        config = types.SimpleNamespace(k=1)

        def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            B, T = input_ids.shape
            # Match modeling_generanno.py: pack [0:L_valid] head 0, [L_valid:2*L_valid] head 1, -inf tail!
            logits = torch.full((B, 2 * T, 2), float("-inf"), dtype=torch.float32)
            for b in range(B):
                L_valid = int(attention_mask[b].sum().item())
                ids = input_ids[b, :L_valid]
                is_ac = ((ids == 4) | (ids == 5)).float()
                is_gt = ((ids == 6) | (ids == 7)).float()
                logits[b, :L_valid, 0] = 0.0
                logits[b, :L_valid, 1] = 4.0 * is_ac - 4.0 * (1.0 - is_ac)
                logits[b, L_valid : 2 * L_valid, 0] = 0.0
                logits[b, L_valid : 2 * L_valid, 1] = 4.0 * is_gt - 4.0 * (1.0 - is_gt)
            return types.SimpleNamespace(logits=logits)

    # Sequence longer than 1 chunk + short padded sequence test
    seq = "ACGT" * 25
    pp, pm = tile_sequence_probabilities_generanno(
        _MockModel(),
        _MockTok(),
        seq,
        context_tokens=32,
        overlap_tokens=8,
        batch_size=2,
        device="cpu",
    )
    assert pp.shape == (100,) and pm.shape == (100,)
    assert np.all(np.isfinite(pp)) and np.all(np.isfinite(pm))
    assert pp[0] > 0.95 and pm[0] < 0.05
    assert pp[2] < 0.05 and pm[2] > 0.95

    # Short sequence (< context_tokens) with mismatched config.k raises ValueError
    bad_model = _MockModel()
    bad_model.config = types.SimpleNamespace(k=6)
    with pytest.raises(ValueError, match="config.k=6 != tokenizer.k=1"):
        tile_sequence_probabilities_generanno(
            bad_model, _MockTok(), "ACGTACGT", context_tokens=32, overlap_tokens=8, device="cpu"
        )


def test_evo2_runner_empty_spans_and_schmojo_sample_positions(tmp_path: Path) -> None:
    """Verify Evo 2 runner empty guard, 16 kb & 8 kb window spans, and samplePositions.tsv parity."""

    class _MockEvo2Tok:
        def tokenize(self, s: str) -> list[int]:
            table = {"A": 65, "C": 67, "G": 71, "T": 84}
            return [table.get(ch.upper(), 78) for ch in s]

    class _MockEvo2:
        tokenizer = _MockEvo2Tok()

        def __init__(self) -> None:
            self.seen_lengths: list[int] = []

        def __call__(self, ids_t: torch.Tensor, return_embeddings: bool = True, layer_names=None):
            B, T = ids_t.shape
            self.seen_lengths.append(T)
            embs = {}
            for lname in layer_names or []:
                # Encode last token id in channel 0 so endpoint embedding is informative!
                vec = torch.zeros((B, T, 4), dtype=torch.float32)
                vec[:, -1, 0] = (ids_t[:, -1].float() - 70.0) / 10.0
                embs[lname] = vec
            return None, embs

    m = _MockEvo2()
    # 1. Empty sequence guard
    empty = extract_evo2_endpoint_embeddings(m, [], layer_names=["blocks.26"], device="cpu")
    assert empty["blocks.26"][0].shape == (0, 0)

    # 2. 16 kb and 8 kb half-span lengths verified
    w = _make_synthetic_dna(WINDOW_LEN, seed=55)
    out_16k = extract_evo2_endpoint_embeddings(
        m, [w], layer_names=["blocks.26"], half_span=CLM_HALF_SPAN_16KB, device="cpu"
    )
    assert out_16k["blocks.26"][0].shape == (1, 4)
    assert m.seen_lengths[-2:] == [8192, 8192]

    out_8k = extract_evo2_endpoint_embeddings(
        m, [w], layer_names=["blocks.26"], half_span=CLM_HALF_SPAN_8KB, device="cpu"
    )
    assert out_8k["blocks.26"][0].shape == (1, 4)
    assert m.seen_lengths[-2:] == [4097, 4097]

    # 3. verify_schmojo_on_sample_positions matching verified samplePositions.tsv schema
    sample_pq = tmp_path / "sample_positions_evo2.parquet"
    pl.DataFrame(
        {
            "organism": ["Homo_sapiens", "Homo_sapiens"],
            "assembly": ["GCF_000001405.40", "GCF_000001405.40"],
            "gene_name": ["PRORP", "CLCN7"],
            "sequence_record": ["NC_000014.9", "NC_000016.10"],
            "strand": ["+", "-"],
            "position": [100.0, 200.0],
            "label": [1.0, 0.0],
            "forward_seq": ["AAAAT", "CCCCA"],  # ends with T (84) vs A (65)
            "reverse_seq": ["AAAAT", "CCCCA"],
        }
    ).write_parquet(sample_pq)

    class _MockClf:
        def eval(self) -> _MockClf:
            return self

        def __call__(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
            assert feat.ndim == 3 and feat.shape[1] == 1
            return {"logits": torch.sigmoid(feat[:, 0, 0] + feat[:, 0, 4]).unsqueeze(1)}

    res = verify_schmojo_on_sample_positions(m, sample_pq, device="cpu", classifier=_MockClf())
    assert res["n_rows"] == 2
    assert res["auroc"] == pytest.approx(1.0)
    assert res["accuracy_at_0p5"] == pytest.approx(1.0)


def test_merge_genome_shards_enforces_complete_roster_by_default(tmp_path: Path) -> None:
    """merge_genome_shards must reject incomplete roster unless allow_partial=True (Fix #9)."""
    entries = [
        GenomeEntry(
            genome_id="GCF_1",
            assembly="GCF_1",
            species="Sp 1",
            species_tax_id=1,
            domain="eukaryota",
            clade="fungi",
            source_split="carbon_a_seen",
            pretrain_novelty="seen_in_og2",
            codon_table=1,
            cv_fold=0,
            source_kind="carbon_a_bucket",
        ),
        GenomeEntry(
            genome_id="GCF_2",
            assembly="GCF_2",
            species="Sp 2",
            species_tax_id=2,
            domain="eukaryota",
            clade="fungi",
            source_split="carbon_a_seen",
            pretrain_novelty="seen_in_og2",
            codon_table=1,
            cv_fold=1,
            source_kind="carbon_a_bucket",
        ),
    ]
    roster_path = tmp_path / "roster.json"
    save_roster_json(entries, [], roster_path)
    shards_dir = tmp_path / "shards"
    (shards_dir / "GCF_1").mkdir(parents=True)
    (shards_dir / "GCF_1" / "summary.json").write_text("{}", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Incomplete dataset build: 1/2"):
        merge_genome_shards(shards_dir, tmp_path / "merged", roster_path=roster_path)


def test_report_figures_render_real_schema_with_zero_warnings(tmp_path: Path) -> None:
    """Render report figure with real aggregate_hierarchy/diagnostic schema and zero warnings."""
    summaries = {}
    for key, offset in [("mdna2", 0.0), ("carbon_a_1.2b", 0.05), ("generanno_prok_0.5b", 0.03)]:
        domain_rows = []
        if key != "generanno_prok_0.5b":
            domain_rows.append(
                {
                    "domain_group": DomainGroup.EUKARYOTA,
                    "task_id": TaskId.P1,
                    "pos_zone": "uniform",
                    "strand_nt_f1": 0.78 + offset,
                    "strand_nt_f1_se": 0.02,
                }
            )
            for idx, tid in enumerate(["L1", "L2", "L3", "L4", "L5", "L6"]):
                domain_rows.append(
                    {
                        "domain_group": DomainGroup.EUKARYOTA,
                        "task_id": tid,
                        "pos_zone": "uniform",
                        "paired_win_rate": 0.92 - 0.03 * idx + offset,
                        "paired_win_rate_se": 0.01,
                    }
                )
            for tid in (TaskId.B3, TaskId.B4):
                for z_idx, zone in enumerate(("midpoint", "boundary_5p", "boundary_3p")):
                    domain_rows.append(
                        {
                            "domain_group": DomainGroup.EUKARYOTA,
                            "task_id": tid,
                            "pos_zone": zone,
                            "paired_win_rate": 0.85 - 0.03 * z_idx + offset,
                            "paired_win_rate_se": 0.01,
                        }
                    )
        if key != "carbon_a_1.2b":
            domain_rows.append(
                {
                    "domain_group": DomainGroup.PROKARYOTA,
                    "task_id": TaskId.P1,
                    "pos_zone": "uniform",
                    "strand_nt_f1": 0.88 + offset,
                    "strand_nt_f1_se": 0.01,
                }
            )
            for idx, tid in enumerate(["L1", "L2", "L3", "L6"]):
                domain_rows.append(
                    {
                        "domain_group": DomainGroup.PROKARYOTA,
                        "task_id": tid,
                        "pos_zone": "uniform",
                        "paired_win_rate": 0.94 - 0.02 * idx + offset,
                        "paired_win_rate_se": 0.01,
                    }
                )
        summaries[key] = {
            "domain_summary": domain_rows,
            "diagnostics": {
                "l6_by_local_identity": [
                    {
                        "domain_group": DomainGroup.EUKARYOTA,
                        "identity_bin": b,
                        "paired_win_rate": val + offset,
                    }
                    for b, val in [
                        ("<75%", 0.88),
                        ("75-85%", 0.83),
                        ("85-95%", 0.72),
                        (">95%", 0.59),
                    ]
                ]
            },
        }
    out_svg = tmp_path / "overview.svg"
    out_png = tmp_path / "overview.png"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        render_cds_ladder_report_figure(
            summaries,
            display_labels={
                "mdna2": "mdna2 #659",
                "carbon_a_1.2b": "Carbon-A-1.2B (98 kb)",
                "generanno_prok_0.5b": "GENERanno-prok-0.5b (8 kb, 1-bp)",
            },
            out_svg=out_svg,
            out_png=out_png,
        )
    assert not caught, f"Unexpected figure rendering warnings: {[str(w.message) for w in caught]}"
    svg_text = out_svg.read_text(encoding="utf-8")
    assert out_svg.stat().st_size > 15_000
    assert out_png.exists() and out_png.stat().st_size > 10_000
    # Verify plotted labels from both domains and Panel D appear in SVG!
    assert "mdna2 #659" in svg_text
    assert "Carbon-A-1.2B" in svg_text
    assert "GENERanno-prok-0.5b" in svg_text


def test_origin_spanning_prokaryotic_pseudogene_and_cds_handling(tmp_path: Path) -> None:
    """Verify origin-spanning circular prokaryotic pseudogene extracts exact wrapped sequence & coords."""
    mm2 = ensure_minimap2_binary(tmp_path / "bin")
    cds_seq = _make_synthetic_dna(1_200, seed=701)
    rng = np.random.default_rng(702)
    pg_chars = list(cds_seq)
    for idx in rng.choice(len(pg_chars), size=84, replace=False):
        pg_chars[idx] = {"A": "G", "G": "A", "C": "T", "T": "C"}[pg_chars[idx]]
    pg_seq = "".join(pg_chars)
    pg_tail = pg_seq[:600]
    pg_head = pg_seq[600:]

    mid1 = _make_synthetic_dna(15_000, seed=703)
    mid2 = _make_synthetic_dna(15_000, seed=704)
    rep_seq = pg_head + mid1 + cds_seq + mid2 + pg_tail
    L = len(rep_seq)
    assert L == 32_400

    gff_text = (
        "\n".join(
            [
                "##gff-version 3",
                f"##sequence-region rep1 1 {L}",
                "rep1\tRefSeq\tgene\t15601\t16800\t.\t+\t.\tID=g_cds;gene_biotype=protein_coding",
                "rep1\tRefSeq\tCDS\t15601\t16800\t.\t+\t0\tID=c1;Parent=g_cds",
                "rep1\tRefSeq\tpseudogene\t31801\t33000\t.\t+\t.\tID=pg_wrap;gene_biotype=pseudogene;pseudo=true",
            ]
        )
        + "\n"
    )
    lbl_plus = np.zeros(L, dtype=np.uint8)
    lbl_plus[15600:16800] = 1
    lbl = np.concatenate([lbl_plus, np.zeros(L, dtype=np.uint8)])

    ann = reconcile_prokaryote_replicons(
        [{"accession": "rep1", "sequence": rep_seq, "label_cds": lbl}],
        gff3_texts={"rep1": gff_text},
        refseq_seqs={"rep1": rep_seq},
    )
    assert len(ann.l6_pseudogenes) == 1
    pg_feat = ann.l6_pseudogenes[0]
    assert pg_feat.blocks == ((31800, 32400), (0, 600))

    # Extract target seq: MUST be 1,200 bp (NOT 32,400 bp)!
    t_seq, t_coords, t_dists = _extract_locus_target_seq_and_coords(
        pg_feat, rep_seq, is_prokaryote=True
    )
    assert len(t_seq) == 1_200
    assert t_seq == pg_seq
    assert int(t_coords[0]) == 31_800 and int(t_coords[599]) == 32_399
    assert int(t_coords[600]) == 0 and int(t_coords[1199]) == 599
    assert int(t_dists[0]) == 0 and int(t_dists[1199]) == 0

    pairs, stats = align_and_sample_l6_pseudogenes(
        canonical_cds=ann.canonical_cds,
        pseudogenes=ann.l6_pseudogenes,
        seqs_by_contig={"rep1": rep_seq},
        masks=ann.masks,
        is_prokaryote=True,
        rng=np.random.default_rng(705),
        target_pairs=5,
        minimap2_bin=mm2,
        threads=2,
    )
    assert stats["n_matched_primary"] == 1
    assert len(pairs) == 1
    assert pairs[0].aln_length >= MIN_L6_ALN_LENGTH_BP
    assert 15600 <= pairs[0].pos_0based < 16800
    assert pairs[0].neg_0based >= 31800 or pairs[0].neg_0based < 600
