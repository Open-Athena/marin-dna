"""High-signal tests for marin_dna.evals.cds_ladder schema, metrics, probes, and evaluator."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from marin_dna.data.dna import reverse_complement
from marin_dna.evals.cds_ladder.metrics import (
    aggregate_hierarchy,
    compute_auroc,
    compute_average_precision,
    compute_diagnostic_slices,
    compute_paired_win_rate,
    compute_strand_nt_metrics,
    evaluate_predictions_table,
    tune_f1_threshold,
    tune_weighted_accuracy_threshold,
)
from marin_dna.evals.cds_ladder.probes import (
    ProbeConfig,
    compute_equal_clade_species_weights,
    evaluate_probe_run,
    run_nested_cv_probes,
)
from marin_dna.evals.cds_ladder.schema import (
    CLM_HALF_SPAN_8KB,
    CLM_HALF_SPAN_16KB,
    MLM_CENTER_INDEX,
    MLM_WINDOW_LEN,
    WINDOW_CENTER,
    WINDOW_LEN,
    ProbeFamily,
    TaskId,
    default_candidate_block_indices,
    slice_clm_windows,
    slice_mlm_windows,
)


def test_cds_ladder_importable_without_heavy_optional_dependencies() -> None:
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    script = """
import sys

class _BlockOptional:
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".", 1)[0]
        if top in {"torch", "transformers", "sklearn", "huggingface_hub", "wandb"}:
            raise ModuleNotFoundError(f"Blocked optional dep: {fullname}")
        return None

sys.meta_path.insert(0, _BlockOptional())
import numpy as np
from marin_dna.evals.cds_ladder import (
    compute_auroc,
    compute_average_precision,
    compute_paired_win_rate,
    slice_clm_windows,
    slice_mlm_windows,
)

w = ("ACGTT" * 3277)[:16383]
fwd, rc = slice_mlm_windows(w)
assert len(fwd) == 8192 and len(rc) == 8192
c_fwd, c_rc = slice_clm_windows(w, half_span=4097)
assert len(c_fwd) == 4097 and len(c_rc) == 4097
assert compute_auroc(np.array([0.1, 0.9]), np.array([0, 1])) == 1.0
assert compute_average_precision(np.array([0.1, 0.9]), np.array([0, 1])) == 1.0
assert compute_paired_win_rate(np.array([0.9, 0.5]), np.array([0.2, 0.5])) == 0.75
assert "torch" not in sys.modules
assert "sklearn" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": repo_src},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_window_slicers_exact_rc_equivariance_and_center_alignment() -> None:
    rng = np.random.default_rng(7)
    bases = np.array(["A", "C", "G", "T"])
    seq = "".join(rng.choice(bases, size=WINDOW_LEN).tolist())
    # Force an asymmetric non-palindromic motif around the center so any 1-bp shift fails.
    seq = seq[: WINDOW_CENTER - 3] + "AAACGGG" + seq[WINDOW_CENTER + 4 :]
    assert len(seq) == WINDOW_LEN
    assert seq[WINDOW_CENTER] == "C"

    rc_seq = reverse_complement(seq)
    assert rc_seq[WINDOW_CENTER] == "G"

    mlm_fwd, mlm_rc = slice_mlm_windows(seq)
    mlm_fwd_of_rc, mlm_rc_of_rc = slice_mlm_windows(rc_seq)
    assert len(mlm_fwd) == MLM_WINDOW_LEN
    assert len(mlm_rc) == MLM_WINDOW_LEN
    assert mlm_fwd[MLM_CENTER_INDEX] == "C"
    assert mlm_rc[MLM_CENTER_INDEX] == "G"
    assert mlm_fwd_of_rc == mlm_rc
    assert mlm_rc_of_rc == mlm_fwd

    for half_span in (CLM_HALF_SPAN_16KB, CLM_HALF_SPAN_8KB):
        clm_fwd, clm_rc = slice_clm_windows(seq, half_span=half_span)
        clm_fwd_of_rc, clm_rc_of_rc = slice_clm_windows(rc_seq, half_span=half_span)
        assert len(clm_fwd) == half_span
        assert len(clm_rc) == half_span
        assert clm_fwd[-1] == "C"
        assert clm_rc[-1] == "G"
        assert clm_fwd_of_rc == clm_rc
        assert clm_rc_of_rc == clm_fwd

    assert default_candidate_block_indices(8) == [3, 5, 6, 7]
    assert default_candidate_block_indices(11) == [5, 7, 9, 10]


def test_metrics_match_independent_oracles_including_ties() -> None:
    scores = np.array([0.9, 0.7, 0.7, 0.4, 0.4, 0.1], dtype=np.float64)
    labels = np.array([1, 1, 0, 1, 0, 0], dtype=np.int8)

    # Independent O(N^2) Mann-Whitney U AUROC oracle.
    pos_s = scores[labels == 1]
    neg_s = scores[labels == 0]
    expected_auc = float(
        np.mean(
            (pos_s[:, None] > neg_s[None, :]).astype(np.float64)
            + 0.5 * (pos_s[:, None] == neg_s[None, :]).astype(np.float64)
        )
    )
    assert compute_auroc(scores, labels) == pytest.approx(expected_auc, abs=1e-12)

    # Manual exact AP at distinct thresholds 0.9, 0.7, 0.4, 0.1:
    # t=0.9: tp=1, n=1 -> P=1.0, dR=1/3
    # t=0.7: tp=2, n=3 -> P=2/3, dR=1/3
    # t=0.4: tp=3, n=5 -> P=3/5, dR=1/3
    # t=0.1: tp=3, n=6 -> P=3/6, dR=0
    expected_ap = (1.0 + 2.0 / 3.0 + 3.0 / 5.0) / 3.0
    assert compute_average_precision(scores, labels) == pytest.approx(
        expected_ap, abs=1e-12
    )

    nt = compute_strand_nt_metrics(
        p_plus=np.array([0.9, 0.2, 0.6]),
        p_minus=np.array([0.1, 0.8, 0.4]),
        cds_plus=np.array([1, 0, 0]),
        cds_minus=np.array([0, 1, 1]),
        threshold=0.5,
    )
    # Predictions >= 0.5: plus=[1,0,1], minus=[0,1,0] vs true plus=[1,0,0], minus=[0,1,1]
    # TP=2, FP=1, FN=1 -> prec=2/3, rec=2/3, f1=2/3
    assert nt.precision == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert nt.recall == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert nt.f1 == pytest.approx(2.0 / 3.0, abs=1e-12)

    assert compute_paired_win_rate(
        np.array([0.8, 0.5, 0.2]), np.array([0.3, 0.5, 0.9])
    ) == pytest.approx(0.5, abs=1e-12)

    best_f1_t = tune_f1_threshold(scores, labels)
    # At t=0.4: TP=3, FP=2, FN=0 -> F1=6/8=0.75; at t=0.7: TP=2, FP=1, FN=1 -> F1=4/6=0.667
    assert best_f1_t == pytest.approx(0.4, abs=1e-12)

    # Weighted accuracy: give massive weight to negative at 0.7 so cutoff moves above 0.7.
    w = np.array([1.0, 1.0, 100.0, 1.0, 1.0, 1.0])
    best_acc_t = tune_weighted_accuracy_threshold(scores, labels, w)
    assert best_acc_t == pytest.approx(0.9, abs=1e-12)


def _make_synthetic_dataset(
    *,
    pairs_per_species: int = 60,
    p1_per_species: int = 80,
    dim: int = 16,
    seed: int = 101,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Create a multi-clade 5-fold synthetic benchmark with 1 informative and 1 noise layer."""
    rng = np.random.default_rng(seed)
    # 5 folds x (2 mammals, 2 plants, 2 protozoa, 2 bacteria, 2 archaea) = 50 CV species
    # plus 1 nonstandard T. thermophila (cv_fold=-1) and 1 evo2_a39_extra plant (cv_fold=-1).
    species_roster: list[tuple[str, str, str, int, str, int]] = []
    tax_counter = 1000
    for fold in range(5):
        for dom, clade, split in (
            (
                "eukaryota",
                "mammal",
                "carbon_a_seen" if fold % 2 == 0 else "carbon_a_unseen",
            ),
            ("eukaryota", "plant", "carbon_a_seen"),
            ("eukaryota", "protozoa", "carbon_a_seen"),
            ("bacteria", "bacteria", "generanno_prok"),
            ("archaea", "archaea", "generanno_prok"),
        ):
            for rep in range(2):
                tax_counter += 1
                species_roster.append(
                    (
                        dom,
                        clade,
                        f"{clade}_sp_f{fold}_{rep}",
                        tax_counter,
                        split,
                        fold,
                    )
                )
    species_roster.append(
        (
            "eukaryota",
            "protozoa",
            "Tetrahymena thermophila",
            5911,
            "carbon_a_nonstandard",
            -1,
        )
    )
    species_roster.append(
        ("eukaryota", "plant", "Hordeum vulgare", 4513, "evo2_a39_extra", -1)
    )

    pos_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []

    for dom, clade, sp, tax_id, split, fold in species_roster:
        if split == "evo2_a39_extra":
            tasks = (TaskId.P2,)
        elif dom == "eukaryota":
            tasks = (TaskId.P1, TaskId.P2, TaskId.L1, TaskId.L4, TaskId.L6)
        else:
            tasks = (TaskId.P1, TaskId.L1, TaskId.L6)

        for tid in tasks:
            if tid == TaskId.P1:
                for i in range(p1_per_species):
                    is_cds = i % 5 == 0
                    strand = "+" if (i % 2 == 0) else "-"
                    pos_rows.append(
                        {
                            "position_id": f"{sp}:{tid}:{i}",
                            "pair_id": None,
                            "role": "natural",
                            "track": "published",
                            "task_id": tid,
                            "stratum": "gener_natural",
                            "pos_zone": "uniform",
                            "boundary_type": "none",
                            "domain": dom,
                            "clade": clade,
                            "species": sp,
                            "species_tax_id": tax_id,
                            "assembly": f"GCF_{tax_id}",
                            "source_split": split,
                            "pretrain_novelty": "post_og2_2026"
                            if split == "carbon_a_unseen"
                            else "seen_in_og2",
                            "cv_fold": fold,
                            "seq_id": "chr1",
                            "pos_0based": 10000 + i * 10,
                            "cds_plus": 1 if (is_cds and strand == "+") else 0,
                            "cds_minus": 1 if (is_cds and strand == "-") else 0,
                            "feature_strand": strand if is_cds else ".",
                            "gene_id": None,
                            "neg_subtype": "none",
                            "codon_table": 6 if split == "carbon_a_nonstandard" else 1,
                            "dist_to_boundary_bp": 50,
                            "local_gc_100bp": 0.5,
                            "repeat_frac_50bp": 0.0,
                        }
                    )
                continue

            # Give one protozoa species <50 L6 pairs to exercise eligibility floor.
            n_pairs = (
                20
                if (tid == TaskId.L6 and sp == "protozoa_sp_f0_0")
                else pairs_per_species
            )
            for i in range(n_pairs):
                pair_id = f"{sp}:{tid}:p{i}"
                pos_id = f"{sp}:{tid}:{i}:pos"
                neg_id = f"{sp}:{tid}:{i}:neg"
                strand = "+" if (i % 2 == 0) else "-"
                for role, pid in (("pos", pos_id), ("neg", neg_id)):
                    is_pos = role == "pos"
                    pos_rows.append(
                        {
                            "position_id": pid,
                            "pair_id": pair_id,
                            "role": role,
                            "track": "published" if tid == TaskId.P2 else "ladder",
                            "task_id": tid,
                            "stratum": "evo2_exon" if tid == TaskId.P2 else tid.lower(),
                            "pos_zone": "uniform",
                            "boundary_type": "none",
                            "domain": dom,
                            "clade": clade,
                            "species": sp,
                            "species_tax_id": tax_id,
                            "assembly": f"GCF_{tax_id}",
                            "source_split": split,
                            "pretrain_novelty": "post_og2_2026"
                            if split == "carbon_a_unseen"
                            else "seen_in_og2",
                            "cv_fold": fold,
                            "seq_id": "chr1",
                            "pos_0based": 20000 + i * 20 + (0 if is_pos else 5),
                            "cds_plus": 1 if (is_pos and strand == "+") else 0,
                            "cds_minus": 1 if (is_pos and strand == "-") else 0,
                            "feature_strand": strand,
                            "gene_id": f"g{i}",
                            "neg_subtype": "pseudo" if tid == TaskId.L6 else "other",
                            "codon_table": 6 if split == "carbon_a_nonstandard" else 1,
                            "dist_to_boundary_bp": 40,
                            "local_gc_100bp": 0.5,
                            "repeat_frac_50bp": 0.0,
                        }
                    )
                local_id = (
                    float(0.65 + 0.34 * ((i % 4) / 3.0)) if tid == TaskId.L6 else None
                )
                pair_rows.append(
                    {
                        "pair_id": pair_id,
                        "task_id": tid,
                        "pos_position_id": pos_id,
                        "neg_position_id": neg_id,
                        "pair_strategy": "homolog_alignment"
                        if tid == TaskId.L6
                        else "same_gene_feature",
                        "pair_distance_bp": -1
                        if (tid == TaskId.L6 and i % 2 == 1)
                        else 500,
                        "aln_status": "matched" if tid == TaskId.L6 else "n/a",
                        "aln_identity": local_id,
                        "aln_length": 400 if tid == TaskId.L6 else None,
                        "aln_pseudo_cov": 0.8 if tid == TaskId.L6 else None,
                        "aln_local_identity_50bp": local_id,
                        "aln_score": 500 if tid == TaskId.L6 else None,
                        "aln_same_contig": (i % 2 == 0) if tid == TaskId.L6 else None,
                    }
                )

    positions = pl.DataFrame(pos_rows, infer_schema_length=None)
    pairs = pl.DataFrame(pair_rows, infer_schema_length=None)
    n = positions.height

    # Informative layer encodes +strand CDS in u[:, 0] and -strand CDS in v[:, 0]
    # (exact RC symmetry: swapping u <-> v swaps strand signal).
    cds_p = positions["cds_plus"].to_numpy().astype(np.float32)
    cds_m = positions["cds_minus"].to_numpy().astype(np.float32)
    u_good = rng.normal(0.0, 0.5, size=(n, dim)).astype(np.float32)
    v_good = rng.normal(0.0, 0.5, size=(n, dim)).astype(np.float32)
    u_good[:, 0] += 2.5 * cds_p - 1.0 * cds_m
    v_good[:, 0] += 2.5 * cds_m - 1.0 * cds_p

    u_noise = rng.normal(0.0, 1.0, size=(n, dim)).astype(np.float32)
    v_noise = rng.normal(0.0, 1.0, size=(n, dim)).astype(np.float32)
    return (
        positions,
        pairs,
        {"blocks.noise": (u_noise, v_noise), "blocks.good": (u_good, v_good)},
    )


def test_equal_clade_species_weights_balance_clades_and_species() -> None:
    clades = ["mammal", "mammal", "mammal", "plant", "plant"]
    species = ["human", "human", "mouse", "arabidopsis", "arabidopsis"]
    w = compute_equal_clade_species_weights(clades, species)
    # Clade totals must be equal: mammal (indices 0,1,2) == plant (indices 3,4).
    assert float(np.sum(w[:3])) == pytest.approx(float(np.sum(w[3:])), rel=1e-12)
    # Within mammal, human (2 rows) and mouse (1 row) must have equal species weight.
    assert float(np.sum(w[:2])) == pytest.approx(float(w[2]), rel=1e-12)


def test_aggregation_hierarchy_eligibility_floors_and_diagnostics() -> None:
    positions, pairs, _ = _make_synthetic_dataset(
        pairs_per_species=55, p1_per_species=60, dim=8
    )
    # Construct deterministic near-perfect predictions directly.
    p_plus = np.where(positions["cds_plus"].to_numpy() == 1, 0.92, 0.08).astype(
        np.float32
    )
    p_minus = np.where(positions["cds_minus"].to_numpy() == 1, 0.92, 0.08).astype(
        np.float32
    )
    preds = pl.DataFrame(
        {
            "position_id": positions["position_id"],
            "p_plus": p_plus,
            "p_minus": p_minus,
            "p_plus_p1_zs": p_plus,
            "p_minus_p1_zs": p_minus,
        }
    )
    metrics_df = evaluate_predictions_table(
        positions,
        pairs,
        preds,
        model_name="oracle",
        layer_name="blocks.good",
        probe_name="logreg",
    )
    # protozoa_sp_f0_0 had 20 L6 pairs (<50) -> ineligible.
    inelig = metrics_df.filter(
        (pl.col("species") == "protozoa_sp_f0_0") & (pl.col("task_id") == TaskId.L6)
    )
    assert inelig.height == 1
    assert inelig["eligible"][0] is False
    assert inelig["n_pairs"][0] == 20

    rollups = aggregate_hierarchy(metrics_df)
    # Protozoa clade L6 has 9 eligible standard species (excluding protozoa_sp_f0_0 & T. thermophila).
    proto_l6 = [
        r
        for r in rollups["clade_summary"]
        if r["clade"] == "protozoa" and r["task_id"] == TaskId.L6
    ]
    assert len(proto_l6) == 1
    assert proto_l6[0]["n_eligible_species"] == 9

    # Level 5 domain-balanced scalar averages 0.5 * euk_macro + 0.5 * prok_macro.
    overall = rollups["overall"]
    assert overall["domain_balanced_scalar"] == pytest.approx(
        0.5 * overall["euk_macro"] + 0.5 * overall["prok_macro"], abs=1e-12
    )
    assert overall["domain_balanced_scalar"] == pytest.approx(1.0, abs=1e-12)

    diag = compute_diagnostic_slices(positions, pairs, preds, metrics_df)
    assert len(diag["nonstandard_code_t_thermophila"]) > 0
    assert all(
        r["species"] == "Tetrahymena thermophila"
        for r in diag["nonstandard_code_t_thermophila"]
    )
    assert len(diag["l6_by_local_identity"]) >= 4
    assert len(diag["l6_by_same_contig"]) == 4  # Euk/Prok x True/False
    assert diag["p2_slices"]["evo2_8_species"]["n_species"] == 1  # Hordeum vulgare


@pytest.mark.parametrize(
    "family", [ProbeFamily.LOGREG, ProbeFamily.MLP_1H, ProbeFamily.GBDT]
)
def test_nested_cv_probes_select_informative_layer_and_preserve_rc_symmetry(
    family: ProbeFamily,
) -> None:
    pytest.importorskip("sklearn")
    if family == ProbeFamily.MLP_1H:
        pytest.importorskip("torch")

    positions, pairs, emb = _make_synthetic_dataset(
        pairs_per_species=55, p1_per_species=60, dim=12, seed=42
    )
    cfg = ProbeConfig(
        family=family,
        reg_grid=(0.1, 1.0) if family != ProbeFamily.MLP_1H else (1e-3, 1e-2),
        seed=42,
        mlp_hidden_dim=16,
        mlp_epochs=8,
        mlp_device="cpu",
        gbdt_max_iter=20,
    )
    res = run_nested_cv_probes(positions, pairs, emb, cfg=cfg)

    # Every outer fold must choose the informative layer over the pure-noise layer.
    assert res.consensus_layer == "blocks.good"
    assert all(v == "blocks.good" for v in res.selected_layers_by_fold.values())

    metrics_df, rollups = evaluate_probe_run(
        positions, pairs, res, model_name="synth", probe_name=str(family)
    )
    assert rollups["overall"]["domain_balanced_scalar"] > 0.90

    # Zero-shot P1 scores populated on all L1/L4/L6 rows and achieve strong win-rate.
    l1_rows = metrics_df.filter(
        (pl.col("task_id") == TaskId.L1) & (pl.col("cv_fold") >= 0)
    )
    assert l1_rows["p1_zs_win_rate"].null_count() == 0
    assert float(l1_rows["p1_zs_win_rate"].mean()) > 0.85

    # Test-only diagnostics (cv_fold == -1) receive finite ensemble predictions.
    diag_preds = positions.filter(pl.col("cv_fold") == -1).join(
        res.predictions, on="position_id", how="inner"
    )
    assert diag_preds["p_plus"].null_count() == 0
    assert bool(np.all(np.isfinite(diag_preds["p_plus"].to_numpy())))

    # Exact RC symmetry check for logreg (deterministic closed-form convex optimizer).
    if family == ProbeFamily.LOGREG:
        swapped_emb = {k: (v, u) for k, (u, v) in emb.items()}
        swapped_pos = positions.with_columns(
            pl.col("cds_minus").alias("cds_plus"),
            pl.col("cds_plus").alias("cds_minus"),
            pl.when(pl.col("feature_strand") == "+")
            .then(pl.lit("-"))
            .when(pl.col("feature_strand") == "-")
            .then(pl.lit("+"))
            .otherwise(pl.col("feature_strand"))
            .alias("feature_strand"),
        )
        res_swap = run_nested_cv_probes(swapped_pos, pairs, swapped_emb, cfg=cfg)
        p1_mask = (positions["task_id"] == TaskId.P1).to_numpy()
        np.testing.assert_allclose(
            res_swap.predictions["p_plus"].to_numpy()[p1_mask],
            res.predictions["p_minus"].to_numpy()[p1_mask],
            atol=1e-4,
        )


def test_mdna2_evaluator_end_to_end_cpu_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("sklearn")

    from marin_dna.evals.cds_ladder.evaluator import evaluate_mdna2_checkpoint
    from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
    from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec

    # Build a tiny 2-layer mdna2 checkpoint on disk.
    spec = BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_heads=2,
        head_dim=32,
        expand=2,
        d_state=16,
        ngroups=1,
        d_conv=4,
        chunk_size=128,
        num_experts=4,
        num_experts_per_token=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    torch.manual_seed(0)
    model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    ckpt_dir = tmp_path / "tiny_mdna2"
    model.save_pretrained(ckpt_dir)

    # Tiny 2-fold dataset with real 16,383-bp windows (12 total positions so CPU runs in <1s).
    rng = np.random.default_rng(11)
    bases = np.array(["A", "C", "G", "T"])
    pos_rows = []
    seq_rows = []
    for fold in range(2):
        for rep in range(2):
            sp = f"mammal_{fold}_{rep}"
            for i in range(3):
                pid = f"{sp}:P1:{i}"
                is_cds = i == 0
                pos_rows.append(
                    {
                        "position_id": pid,
                        "pair_id": None,
                        "role": "natural",
                        "track": "published",
                        "task_id": TaskId.P1,
                        "stratum": "gener_natural",
                        "pos_zone": "uniform",
                        "boundary_type": "none",
                        "domain": "eukaryota",
                        "clade": "mammal",
                        "species": sp,
                        "species_tax_id": 100 + fold * 10 + rep,
                        "assembly": f"GCF_{fold}_{rep}",
                        "source_split": "carbon_a_seen",
                        "pretrain_novelty": "seen_in_og2",
                        "cv_fold": fold,
                        "seq_id": "chr1",
                        "pos_0based": 10000 + i,
                        "cds_plus": 1 if is_cds else 0,
                        "cds_minus": 0,
                        "feature_strand": "+" if is_cds else ".",
                        "gene_id": None,
                        "neg_subtype": "none",
                        "codon_table": 1,
                        "dist_to_boundary_bp": 50,
                        "local_gc_100bp": 0.5,
                        "repeat_frac_50bp": 0.0,
                    }
                )
                seq_rows.append(
                    {
                        "position_id": pid,
                        "sequence": "".join(
                            rng.choice(bases, size=WINDOW_LEN).tolist()
                        ),
                    }
                )

    ds_dir = tmp_path / "dataset"
    ds_dir.mkdir()
    pl.DataFrame(pos_rows).write_parquet(ds_dir / "positions.parquet")
    pl.DataFrame(
        schema={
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
    ).write_parquet(ds_dir / "pairs.parquet")
    pl.DataFrame(seq_rows).write_parquet(ds_dir / "sequences.parquet")

    out_dir = tmp_path / "eval_out"
    summary = evaluate_mdna2_checkpoint(
        checkpoint=ckpt_dir,
        dataset_repo_or_dir=ds_dir,
        output_dir=out_dir,
        model_name="tiny-mdna2",
        probe_cfg=ProbeConfig(family=ProbeFamily.LOGREG, reg_grid=(1.0,), seed=0),
        block_indices=[1],
        batch_size=4,
        device="cpu",
        save_predictions=True,
    )
    assert (out_dir / "predictions.parquet").exists()
    assert (out_dir / "metrics.parquet").exists()
    assert (out_dir / "summary.json").exists()
    assert summary["consensus_layer"] == "blocks.1"
    preds_df = pl.read_parquet(out_dir / "predictions.parquet")
    assert preds_df.height == len(pos_rows)
    assert bool(np.all(np.isfinite(preds_df["p_plus"].to_numpy())))
    saved_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved_summary["model"] == "tiny-mdna2"


def test_nan_predictions_and_single_domain_overall_scalar_guards() -> None:
    """NaN predictions must yield nan/None (never bogus finite scores); single-domain scalar is None."""
    import numpy as np
    import polars as pl

    from marin_dna.evals.cds_ladder.metrics import (
        aggregate_hierarchy,
        compute_auroc,
        compute_average_precision,
        compute_diagnostic_slices,
        compute_paired_win_rate,
        compute_pos_acc,
        compute_strand_nt_metrics,
        evaluate_predictions_table,
    )
    from marin_dna.evals.cds_ladder.probes import _fit_standardizer

    nan_scores = np.array([0.2, np.nan, 0.8, 0.9], dtype=np.float64)
    labels = np.array([0, 1, 1, 0], dtype=np.int8)
    assert np.isnan(compute_auroc(nan_scores, labels))
    assert np.isnan(compute_average_precision(nan_scores, labels))
    assert np.isnan(compute_pos_acc(nan_scores, labels, threshold=0.5))
    assert np.isnan(
        compute_paired_win_rate(np.array([0.9, np.nan]), np.array([0.1, 0.2]))
    )
    nt = compute_strand_nt_metrics(
        nan_scores, nan_scores, labels, labels, threshold=0.5
    )
    assert np.isnan(nt.f1) and np.isnan(nt.auprc)

    # Single-domain aggregate_hierarchy must set domain_balanced_scalar = None.
    positions = pl.DataFrame(
        {
            "position_id": ["p1", "p2", "p3", "p4"],
            "assembly": ["GCF_1", "GCF_1", "GCF_2", "GCF_2"],
            "species": ["Sp1", "Sp1", "Sp2", "Sp2"],
            "species_tax_id": [1, 1, 2, 2],
            "domain": ["eukaryota"] * 4,
            "clade": ["mammal"] * 4,
            "source_split": ["carbon_a_seen"] * 4,
            "cv_fold": [0, 0, 1, 1],
            "task_id": ["P1"] * 4,
            "pos_zone": ["uniform"] * 4,
            "role": ["natural"] * 4,
            "cds_plus": [1, 0, 1, 0],
            "cds_minus": [0, 0, 0, 0],
            "feature_strand": ["+"] * 4,
        }
    )
    empty_pairs = pl.DataFrame(
        schema={
            "pair_id": pl.String,
            "task_id": pl.String,
            "pos_position_id": pl.String,
            "neg_position_id": pl.String,
            "aln_local_identity_50bp": pl.Float32,
            "aln_same_contig": pl.Boolean,
        }
    )
    preds_clean = pl.DataFrame(
        {
            "position_id": ["p1", "p2", "p3", "p4"],
            "p_plus": [0.9, 0.1, 0.8, 0.2],
            "p_minus": [0.1, 0.1, 0.1, 0.1],
        }
    )
    sp_metrics = evaluate_predictions_table(
        positions,
        empty_pairs,
        preds_clean,
        model_name="euk_only",
        layer_name="L0",
        probe_name="native",
    )
    rollups = aggregate_hierarchy(sp_metrics)
    assert rollups["overall"]["euk_macro"] is not None
    assert rollups["overall"]["prok_macro"] is None
    assert rollups["overall"]["domain_balanced_scalar"] is None

    # NaN prediction row maps to None in metrics table.
    preds_nan = pl.DataFrame(
        {
            "position_id": ["p1", "p2", "p3", "p4"],
            "p_plus": [0.9, float("nan"), 0.8, 0.2],
            "p_minus": [0.1, 0.1, 0.1, 0.1],
        }
    )
    sp_nan = evaluate_predictions_table(
        positions,
        empty_pairs,
        preds_nan,
        model_name="nan_model",
        layer_name="L0",
        probe_name="native",
    )
    sp1_row = sp_nan.filter(pl.col("species") == "Sp1").to_dicts()[0]
    assert sp1_row["strand_nt_f1"] is None
    assert sp1_row["pos_auroc"] is None
    _ = compute_diagnostic_slices(positions, empty_pairs, preds_nan, sp_nan)

    # Chunked float64 standardizer matches numpy exact mean/std across multiple chunks.
    rng = np.random.default_rng(19)
    arr = rng.normal(loc=3.5, scale=2.2, size=(500, 16)).astype(np.float32)
    m_c, s_c = _fit_standardizer(arr, chunk_size=64)
    np.testing.assert_allclose(
        m_c, arr.astype(np.float64).mean(axis=0), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        s_c, arr.astype(np.float64).std(axis=0), rtol=1e-5, atol=1e-5
    )


def test_torch_l2_logreg_matches_sklearn() -> None:
    """Verify CUDA/torch L2 logistic regression matches sklearn LogisticRegression objective."""
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    from marin_dna.evals.cds_ladder.probes import (
        _fit_standardizer,
        _fit_torch_l2_logreg,
        _standardize_in_place,
    )

    rng = np.random.default_rng(7)
    x = rng.standard_normal((1200, 16)).astype(np.float32)
    true_w = rng.standard_normal(16).astype(np.float32)
    logits = x @ true_w - 0.5
    y = (1.0 / (1.0 + np.exp(-logits)) > rng.random(1200)).astype(np.int64)
    w = np.ones(1200, dtype=np.float64)

    mean, scale = _fit_standardizer(x)
    torch_probe = _fit_torch_l2_logreg(
        x=x,
        y_bin=y,
        w=w,
        mean=mean,
        scale=scale,
        reg_c=1.0,
        seed=42,
        device="cpu",
        batch_size=256,
    )
    p_torch = torch_probe.predict_proba(x)

    xs = _standardize_in_place(x.copy(), mean, scale)
    import inspect

    reg_kw = (
        {"alpha": 1.0}
        if "alpha" in inspect.signature(LogisticRegression).parameters
        else {"C": 1.0}
    )
    sk = LogisticRegression(**reg_kw, max_iter=500, solver="lbfgs", random_state=42)
    sk.fit(xs, y, sample_weight=w)
    p_sk = sk.predict_proba(xs)[:, 1].astype(np.float32)

    assert np.all(np.isfinite(p_torch))
    assert float(np.corrcoef(p_torch, p_sk)[0, 1]) > 0.999
    assert float(np.mean(np.abs(p_torch - p_sk))) < 0.015


def test_bfloat16_u16_high_magnitude_activations_no_overflow() -> None:
    """High-magnitude (>1e15) StripedHyena/Evo 2 activations must survive bfloat16 caching & probing."""
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from marin_dna.evals.cds_ladder.metrics import compute_auroc
    from marin_dna.evals.cds_ladder.probes import ProbeConfig, _fit_binary_probe
    from marin_dna.evals.cds_ladder.schema import (
        ProbeFamily,
        assert_embeddings_finite,
        decode_bf16_u16,
        encode_bf16_u16,
    )

    rng = np.random.default_rng(19)
    n, d = 600, 16
    y = (rng.random(n) > 0.5).astype(np.int64)
    # Magnitudes ~1.5e15 (far above float16 max 65504, matching real Evo 2 activations).
    x_f32 = (rng.standard_normal((n, d)) * 1.5e15).astype(np.float32)
    x_f32[:, 0] += np.where(y == 1, 3.0e15, -3.0e15).astype(np.float32)

    bf16_u16 = encode_bf16_u16(x_f32, label="high_mag")
    assert bf16_u16.dtype == np.uint16
    assert_embeddings_finite(bf16_u16, label="high_mag")
    decoded = decode_bf16_u16(bf16_u16)
    assert np.all(np.isfinite(decoded))
    rel_err = np.max(np.abs(decoded - x_f32) / np.maximum(np.abs(x_f32), 1.0))
    assert float(rel_err) < 0.01

    # Finite guard must reject NaN and Inf in both float32 and uint16 bf16 storage.
    bad_f32 = x_f32.copy()
    bad_f32[0, 0] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        encode_bf16_u16(bad_f32, label="inf_f32")
    bad_u16 = bf16_u16.copy()
    bad_u16[0, 0] = np.uint16(0x7F80)  # +inf in bfloat16
    with pytest.raises(ValueError, match="Non-finite"):
        assert_embeddings_finite(bad_u16, label="inf_bf16")

    w = np.ones(n, dtype=np.float64)
    for fam, reg in (
        (ProbeFamily.LOGREG, 1.0),
        (ProbeFamily.MLP_1H, 1e-3),
        (ProbeFamily.GBDT, 1.0),
    ):
        cfg = ProbeConfig(family=fam, mlp_epochs=6, mlp_device="cpu", gbdt_max_iter=30)
        probe = _fit_binary_probe(bf16_u16, y, w, cfg=cfg, reg=reg, seed=42)
        probs = probe.predict_proba(bf16_u16)
        assert np.all(np.isfinite(probs)), f"Non-finite probs for {fam}"
        assert compute_auroc(probs, y) > 0.90


def test_default_probe_family_locked_logreg_and_outer_fold_merge_exact() -> None:
    """Verify locked LOGREG default and bit-exact outer-fold split merging."""
    pytest.importorskip("polars")
    pytest.importorskip("sklearn")
    import polars as pl

    from marin_dna.evals.cds_ladder.probes import (
        ProbeConfig,
        merge_probe_run_results,
        run_nested_cv_probes,
    )
    from marin_dna.evals.cds_ladder.schema import encode_bf16_u16

    assert ProbeConfig().family == ProbeFamily.LOGREG

    rng = np.random.default_rng(11)
    rows = []
    pid = 0
    for fold in (0, 1, 2, -1):
        sp = f"sp_{fold}"
        for i in range(60):
            pos_id = f"p_{pid}"
            pid += 1
            y = 1 if i < 30 else 0
            rows.append(
                {
                    "position_id": pos_id,
                    "domain": "eukaryota",
                    "clade": "protozoa",
                    "species": sp,
                    "cv_fold": fold,
                    "task_id": "P1",
                    "role": "pos" if y else "neg",
                    "pos_zone": "uniform",
                    "feature_strand": "+",
                    "cds_plus": y,
                    "cds_minus": 0,
                }
            )
    positions = pl.DataFrame(rows)
    pairs = pl.DataFrame(
        schema={
            "pair_id": pl.String,
            "task_id": pl.String,
            "pos_position_id": pl.String,
            "neg_position_id": pl.String,
            "species": pl.String,
            "clade": pl.String,
            "domain": pl.String,
            "pos_zone": pl.String,
        }
    )
    u = encode_bf16_u16(
        rng.normal(size=(positions.height, 8)).astype(np.float32)
        + positions["cds_plus"].to_numpy()[:, None] * 1.5
    )
    v = encode_bf16_u16(rng.normal(size=(positions.height, 8)).astype(np.float32))
    cfg = ProbeConfig(reg_grid=(1.0,), mlp_device="cpu", seed=42)
    full = run_nested_cv_probes(positions, pairs, {"l0": (u, v)}, cfg=cfg)
    parts = [
        run_nested_cv_probes(
            positions, pairs, {"l0": (u, v)}, cfg=cfg, outer_fold_subset=[k]
        )
        for k in (0, 1, 2)
    ]
    merged = merge_probe_run_results(positions, parts)
    assert merged.consensus_layer == full.consensus_layer
    assert merged.selected_layers_by_fold == full.selected_layers_by_fold
    diff = float(
        np.nanmax(
            np.abs(
                merged.predictions["p_plus"].to_numpy()
                - full.predictions["p_plus"].to_numpy()
            )
        )
    )
    assert diff < 1e-6


def test_extract_mdna2_embeddings_sets_cuda_device_for_nonzero_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from marin_dna.evals.cds_ladder.evaluator import extract_mdna2_embeddings
    from marin_dna.evals.cds_ladder.schema import MLM_CENTER_INDEX

    set_device_calls: list[Any] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "set_device", lambda dev: set_device_calls.append(dev)
    )

    class _DummyLayer(torch.nn.Module):
        def forward(self, x: Any) -> Any:
            return x

    class _DummyInner(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([_DummyLayer(), _DummyLayer()])

        def forward(self, input_ids: Any, exec_hooks: Any = None) -> Any:
            h = torch.zeros(
                (input_ids.shape[0], MLM_CENTER_INDEX + 2, 4), dtype=torch.float32
            )
            for layer in self.layers:
                h = layer(h)
            return h

    class _DummyConfig:
        num_hidden_layers = 2
        hidden_size = 4

    class _DummyModel:
        def __init__(self) -> None:
            self.config = _DummyConfig()
            self.model = _DummyInner()

        def to(self, _device: Any) -> _DummyModel:
            return self

        def eval(self) -> _DummyModel:
            return self

    # Redirect tensor.to(cuda:3) onto CPU so the test runs without physical GPUs.
    orig_to = torch.Tensor.to

    def _cpu_safe_to(self: Any, *args: Any, **kwargs: Any) -> Any:
        dev = kwargs.get("device", args[0] if args else None)
        if isinstance(dev, torch.device) and dev.type == "cuda":
            kwargs = dict(kwargs)
            if "device" in kwargs:
                kwargs["device"] = torch.device("cpu")
            else:
                args = (torch.device("cpu"), *args[1:])
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _cpu_safe_to)
    import contextlib

    monkeypatch.setattr(
        torch.amp,
        "autocast",
        lambda **_kw: contextlib.nullcontext(),
    )

    seq = "ACGT" * (16383 // 4) + "ACG"
    embs = extract_mdna2_embeddings(
        _DummyModel(),
        [seq],
        block_indices=[1],
        batch_size=1,
        device="cuda:3",
    )
    assert set_device_calls == [torch.device("cuda:3")]
    assert "blocks.1" in embs
    assert embs["blocks.1"][0].shape == (1, 4)


def test_multi_gpu_extraction_terminates_siblings_fast_on_worker_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import time

    from marin_dna.evals.cds_ladder import evaluator as ev_mod

    terminated: list[int] = []

    class _FakeProc:
        def __init__(self, target: Any, args: tuple[Any, ...]) -> None:
            self.rank = int(args[0])
            self._alive = False
            self.exitcode: int | None = None

        def start(self) -> None:
            if self.rank == 1:
                self._alive = False
                self.exitcode = 1
            else:
                self._alive = True
                self.exitcode = None

        def is_alive(self) -> bool:
            return self._alive

        def terminate(self) -> None:
            terminated.append(self.rank)
            self._alive = False
            self.exitcode = -15

        def kill(self) -> None:
            self._alive = False
            self.exitcode = -9

        def join(self, timeout: float | None = None) -> None:
            return None

    class _FakeCtx:
        def Process(self, target: Any, args: tuple[Any, ...]) -> _FakeProc:
            return _FakeProc(target, args)

    monkeypatch.setattr(
        ev_mod.multiprocessing, "get_context", lambda _method: _FakeCtx()
    )

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="rank=1 failed with exitcode=1"):
        ev_mod._extract_mdna2_embeddings_multi_gpu(
            tmp_path,
            ["A" * 16383, "C" * 16383, "G" * 16383],
            num_gpus=3,
            block_indices=[0],
            batch_size=1,
        )
    assert time.monotonic() - t0 < 2.0
    assert sorted(terminated) == [0, 2]


@pytest.mark.parametrize("family", [ProbeFamily.LOGREG, ProbeFamily.GBDT])
def test_cpu_multi_reg_grid_does_not_restandardize_float32_inputs(
    family: ProbeFamily,
) -> None:
    pytest.importorskip("sklearn")
    from marin_dna.evals.cds_ladder.probes import (
        _fit_binary_probe,
        merge_probe_run_results,
    )

    rng = np.random.default_rng(77)
    rows = []
    pid = 0
    for fold in (0, 1, 2):
        sp = f"sp_f{fold}"
        for i in range(40):
            y = 1 if i < 20 else 0
            rows.append(
                {
                    "position_id": f"p_{pid}",
                    "domain": "eukaryota",
                    "clade": "protozoa",
                    "species": sp,
                    "cv_fold": fold,
                    "task_id": "P1",
                    "role": "pos" if y else "neg",
                    "pos_zone": "uniform",
                    "feature_strand": "+",
                    "cds_plus": y,
                    "cds_minus": 0,
                }
            )
            pid += 1
    # Add a cv_fold == -1 diagnostic species to also test uneven-chunk merge weighting.
    for i in range(20):
        y = 1 if i < 10 else 0
        rows.append(
            {
                "position_id": f"p_{pid}",
                "domain": "eukaryota",
                "clade": "protozoa",
                "species": "diag_sp",
                "cv_fold": -1,
                "task_id": "P1",
                "role": "pos" if y else "neg",
                "pos_zone": "uniform",
                "feature_strand": "+",
                "cds_plus": y,
                "cds_minus": 0,
            }
        )
        pid += 1

    positions = pl.DataFrame(rows)
    pairs = pl.DataFrame(
        schema={
            "pair_id": pl.String,
            "task_id": pl.String,
            "pos_position_id": pl.String,
            "neg_position_id": pl.String,
            "species": pl.String,
            "clade": pl.String,
            "domain": pl.String,
            "pos_zone": pl.String,
        }
    )
    y_arr = positions["cds_plus"].to_numpy().astype(np.float32)
    # Non-zero mean (10.0) and non-unit scale (0.25) float32 features expose repeated standardization immediately.
    u = (10.0 + 0.25 * rng.normal(size=(positions.height, 6))).astype(np.float32)
    u[:, 0] += 0.6 * y_arr
    v = (10.0 + 0.25 * rng.normal(size=(positions.height, 6))).astype(np.float32)
    u_orig = u.copy()
    v_orig = v.copy()

    # 1. Direct _fit_binary_probe must never mutate caller float32 inputs.
    x_direct = np.concatenate([u, v], axis=1)
    x_direct_orig = x_direct.copy()
    cfg_single = ProbeConfig(
        family=family,
        reg_grid=(1.0,),
        mlp_device="cpu",
        gbdt_max_iter=15,
        seed=42,
    )
    _fit_binary_probe(
        x_direct,
        y_arr.astype(np.int8),
        np.ones(positions.height, dtype=np.float64),
        cfg=cfg_single,
        reg=1.0,
        seed=42,
    )
    assert np.array_equal(x_direct, x_direct_orig)

    # 2. Multi-value reg_grid must match single-reg fit identically at the chosen reg.
    multi_grid = (0.01, 0.1, 1.0) if family == ProbeFamily.LOGREG else (0.0, 1.0, 10.0)
    cfg_multi = ProbeConfig(
        family=family,
        reg_grid=multi_grid,
        mlp_device="cpu",
        gbdt_max_iter=15,
        seed=42,
    )
    res_multi = run_nested_cv_probes(positions, pairs, {"l0": (u, v)}, cfg=cfg_multi)
    assert np.array_equal(u, u_orig)
    assert np.array_equal(v, v_orig)

    # Reversing reg_grid order must yield identical inner-CV scores (catches sequential in-place mutation).
    cfg_rev = ProbeConfig(
        family=family,
        reg_grid=tuple(reversed(multi_grid)),
        mlp_device="cpu",
        gbdt_max_iter=15,
        seed=42,
    )
    res_rev = run_nested_cv_probes(
        positions, pairs, {"l0": (u, v)}, cfg=cfg_rev, outer_fold_subset=[0]
    )
    assert res_multi.inner_layer_scores_by_fold[0]["l0"] == pytest.approx(
        res_rev.inner_layer_scores_by_fold[0]["l0"], abs=1e-4
    )

    # Verify outer fold 0 inner-OOF score at the LAST reg in multi_grid matches a standalone 1-element reg_grid.
    last_reg = multi_grid[-1]
    cfg_last = ProbeConfig(
        family=family,
        reg_grid=(last_reg,),
        mlp_device="cpu",
        gbdt_max_iter=15,
        seed=42,
    )
    res_last = run_nested_cv_probes(
        positions, pairs, {"l0": (u, v)}, cfg=cfg_last, outer_fold_subset=[0]
    )
    # Multi-reg inner-CV score must be >= single-reg score at last_reg (it searches over last_reg too).
    assert (
        res_multi.inner_layer_scores_by_fold[0]["l0"]
        >= res_last.inner_layer_scores_by_fold[0]["l0"] - 1e-6
    )
    # When multi_grid picks last_reg on fold 0, predictions match; regardless, test exact parity with chosen reg on fold 0.
    chosen_f0 = res_multi.selected_regs["fold0:eukaryota:P1"]
    res_chosen = run_nested_cv_probes(
        positions,
        pairs,
        {"l0": (u, v)},
        cfg=ProbeConfig(
            family=family,
            reg_grid=(chosen_f0,),
            mlp_device="cpu",
            gbdt_max_iter=15,
            seed=42,
        ),
        outer_fold_subset=[0],
    )
    f0_mask = (positions["cv_fold"] == 0).to_numpy()
    np.testing.assert_allclose(
        res_multi.predictions["p_plus"].to_numpy()[f0_mask],
        res_chosen.predictions["p_plus"].to_numpy()[f0_mask],
        atol=1e-5,
    )

    # 3. Uneven outer-fold subset merge ([0, 1] + [2]) must match full run on cv_fold == -1 diagnostics.
    if family == ProbeFamily.LOGREG:
        p01 = run_nested_cv_probes(
            positions, pairs, {"l0": (u, v)}, cfg=cfg_multi, outer_fold_subset=[0, 1]
        )
        p2 = run_nested_cv_probes(
            positions, pairs, {"l0": (u, v)}, cfg=cfg_multi, outer_fold_subset=[2]
        )
        merged = merge_probe_run_results(positions, [p01, p2])
        diag_mask = (positions["cv_fold"] == -1).to_numpy()
        np.testing.assert_allclose(
            merged.predictions["p_plus"].to_numpy()[diag_mask],
            res_multi.predictions["p_plus"].to_numpy()[diag_mask],
            atol=1e-6,
        )
