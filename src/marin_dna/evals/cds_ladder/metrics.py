"""Exact CDS evaluation metrics, 5-level aggregation hierarchy, and diagnostic slices."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from marin_dna.evals.cds_ladder.schema import (
    ANIMAL_CLADES,
    EUK_CLADES,
    EUK_MACRO_TASKS,
    L6_IDENTITY_BINS,
    LADDER_TASKS,
    MIN_PAIRS_PER_SPECIES,
    MIN_SPECIES_PER_CLADE,
    PROK_CLADES,
    PROK_MACRO_TASKS,
    DomainGroup,
    TaskId,
    domain_to_group,
)

EVO2_PAPER_EIGHT_SPECIES: frozenset[str] = frozenset(
    {
        "Homo sapiens",
        "Mus musculus",
        "Danio rerio",
        "Hordeum vulgare",
        "Spinacia oleracea",
        "Vitis vinifera",
        "Theobroma cacao",
        "Selaginella moellendorffii",
    }
)


@dataclass(frozen=True)
class StrandNtMetrics:
    """Micro strand-pooled nucleotide precision, recall, F1, and AUPRC."""

    f1: float
    precision: float
    recall: float
    auprc: float


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    val = float(value)
    return val if np.isfinite(val) else None


def compute_average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute exact non-interpolated average precision (matching sklearn)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels).reshape(-1) > 0).astype(np.int8)
    if s.size == 0 or not bool(np.all(np.isfinite(s))) or int(np.sum(y)) == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.flatnonzero(np.diff(s_sorted))
    thresh_idx = np.concatenate(
        [distinct, np.array([s_sorted.size - 1], dtype=np.int64)]
    )
    tps = np.cumsum(y_sorted, dtype=np.float64)[thresh_idx]
    totals = (thresh_idx + 1).astype(np.float64)
    total_pos = float(tps[-1])
    recalls = tps / total_pos
    precisions = tps / totals
    prev_recalls = np.concatenate([np.array([0.0]), recalls[:-1]])
    return float(np.sum((recalls - prev_recalls) * precisions))


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute exact rank-based ROC-AUC with mid-ranks for ties."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels).reshape(-1) > 0).astype(np.int8)
    if s.size == 0 or not bool(np.all(np.isfinite(s))):
        return float("nan")
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    changes = np.flatnonzero(np.diff(s_sorted))
    starts = np.concatenate([np.array([0], dtype=np.int64), changes + 1])
    ends = np.concatenate([changes + 1, np.array([s_sorted.size], dtype=np.int64)])
    avg_ranks = 0.5 * (starts + 1.0 + ends)
    sorted_ranks = np.repeat(avg_ranks, ends - starts)
    ranks = np.empty(s.size, dtype=np.float64)
    ranks[order] = sorted_ranks
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def compute_strand_nt_metrics(
    p_plus: np.ndarray,
    p_minus: np.ndarray,
    cds_plus: np.ndarray,
    cds_minus: np.ndarray,
    *,
    threshold: float,
) -> StrandNtMetrics:
    """Compute strand-pooled 2N micro precision, recall, F1, and AUPRC."""
    scores = np.concatenate(
        [
            np.asarray(p_plus, dtype=np.float64).reshape(-1),
            np.asarray(p_minus, dtype=np.float64).reshape(-1),
        ]
    )
    labels = np.concatenate(
        [
            (np.asarray(cds_plus).reshape(-1) > 0).astype(np.int8),
            (np.asarray(cds_minus).reshape(-1) > 0).astype(np.int8),
        ]
    )
    if (
        scores.size == 0
        or not bool(np.all(np.isfinite(scores)))
        or not np.isfinite(float(threshold))
    ):
        nan = float("nan")
        return StrandNtMetrics(f1=nan, precision=nan, recall=nan, auprc=nan)
    pred = scores >= float(threshold)
    pos = labels == 1
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & ~pos))
    fn = int(np.sum(~pred & pos))
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    auprc = compute_average_precision(scores, labels)
    return StrandNtMetrics(f1=f1, precision=prec, recall=rec, auprc=auprc)


def compute_paired_win_rate(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Compute exact 1:1 paired win-rate with 0.5 credit for ties."""
    pos = np.asarray(pos_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_scores, dtype=np.float64).reshape(-1)
    if pos.shape != neg.shape:
        raise ValueError(f"Mismatched pair score shapes: {pos.shape} vs {neg.shape}")
    if (
        pos.size == 0
        or not bool(np.all(np.isfinite(pos)))
        or not bool(np.all(np.isfinite(neg)))
    ):
        return float("nan")
    wins = (pos > neg).astype(np.float64) + 0.5 * (pos == neg).astype(np.float64)
    return float(np.mean(wins))


def compute_pos_acc(
    p_cds: np.ndarray,
    labels: np.ndarray,
    *,
    threshold: float,
) -> float:
    """Compute binary position accuracy at scalar cutoff ``threshold``."""
    scores = np.asarray(p_cds, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels).reshape(-1) > 0).astype(np.int8)
    if (
        scores.size == 0
        or not bool(np.all(np.isfinite(scores)))
        or not np.isfinite(float(threshold))
    ):
        return float("nan")
    return float(np.mean((scores >= float(threshold)) == (y == 1)))


def tune_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Find the exact scalar threshold maximizing micro F1 on pooled binary scores."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels).reshape(-1) > 0).astype(np.int8)
    finite = np.isfinite(s)
    s = s[finite]
    y = y[finite]
    total_pos = int(np.sum(y))
    if s.size == 0 or total_pos == 0:
        return 0.5
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.flatnonzero(np.diff(s_sorted))
    thresh_idx = np.concatenate(
        [distinct, np.array([s_sorted.size - 1], dtype=np.int64)]
    )
    tps = np.cumsum(y_sorted, dtype=np.float64)[thresh_idx]
    preds = (thresh_idx + 1).astype(np.float64)
    f1s = (2.0 * tps) / np.maximum(preds + float(total_pos), 1.0)
    best_i = int(np.argmax(f1s))
    return float(s_sorted[thresh_idx[best_i]])


def tune_weighted_accuracy_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> float:
    """Find the exact scalar threshold maximizing sample-weighted binary accuracy."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels).reshape(-1) > 0).astype(np.int8)
    w = (
        np.ones(s.size, dtype=np.float64)
        if sample_weights is None
        else np.asarray(sample_weights, dtype=np.float64).reshape(-1)
    )
    finite = np.isfinite(s) & np.isfinite(w)
    s = s[finite]
    y = y[finite]
    w = w[finite]
    if s.size == 0:
        return 0.5
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    w_sorted = w[order]
    distinct = np.flatnonzero(np.diff(s_sorted))
    thresh_idx = np.concatenate(
        [distinct, np.array([s_sorted.size - 1], dtype=np.int64)]
    )

    cum_pos_w = np.cumsum(w_sorted * y_sorted, dtype=np.float64)[thresh_idx]
    cum_neg_w = np.cumsum(w_sorted * (1 - y_sorted), dtype=np.float64)[thresh_idx]
    total_neg_w = float(cum_neg_w[-1])
    # Accuracy when predicting >= s_sorted[k]: TP_w + TN_w = cum_pos_w + (total_neg_w - cum_neg_w).
    correct_w = cum_pos_w + (total_neg_w - cum_neg_w)
    best_i = int(np.argmax(correct_w))
    return float(s_sorted[thresh_idx[best_i]])


def _nanmean_and_se(values: list[float]) -> tuple[float | None, float | None, int]:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    n = len(clean)
    if n == 0:
        return None, None, 0
    arr = np.asarray(clean, dtype=np.float64)
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(n)) if n >= 2 else None
    return mean, se, n


def evaluate_predictions_table(
    positions: pl.DataFrame,
    pairs: pl.DataFrame,
    predictions: pl.DataFrame,
    *,
    model_name: str,
    layer_name: str,
    probe_name: str,
    p1_thresholds_by_clade: Mapping[str, float] | None = None,
    p1_thresholds_by_fold_clade: Mapping[tuple[int, str], float] | None = None,
    ladder_thresholds_by_domain_task: Mapping[tuple[str, str], float] | None = None,
    ladder_thresholds_by_fold_domain_task: Mapping[tuple[int, str, str], float]
    | None = None,
    p1_default_threshold: float = 0.5,
    ladder_default_threshold: float = 0.5,
) -> pl.DataFrame:
    """Compute Level-1 atomic (species, task_id, pos_zone) rows matching metrics.parquet."""
    has_zs = (
        "p_plus_p1_zs" in predictions.columns and "p_minus_p1_zs" in predictions.columns
    )
    pred_cols = ["position_id", "p_plus", "p_minus"] + (
        ["p_plus_p1_zs", "p_minus_p1_zs"] if has_zs else []
    )
    joined = positions.join(
        predictions.select(pred_cols),
        on="position_id",
        how="inner",
    )
    if joined.is_empty():
        raise ValueError(
            "No overlapping position_id rows between positions and predictions"
        )

    p_plus_col = pl.col("p_plus").cast(pl.Float64)
    p_minus_col = pl.col("p_minus").cast(pl.Float64)
    joined = joined.with_columns(
        pl.when(p_plus_col.is_finite() & p_minus_col.is_finite())
        .then(pl.max_horizontal(p_plus_col, p_minus_col))
        .otherwise(float("nan"))
        .alias("p_cds")
    )
    if has_zs:
        zs_p = pl.col("p_plus_p1_zs").cast(pl.Float64)
        zs_m = pl.col("p_minus_p1_zs").cast(pl.Float64)
        joined = joined.with_columns(
            pl.when(zs_p.is_finite() & zs_m.is_finite())
            .then(pl.max_horizontal(zs_p, zs_m))
            .otherwise(float("nan"))
            .alias("p_cds_p1_zs")
        )

    # Index p_cds (and optional p_cds_p1_zs) by position_id for exact 1:1 pair lookup.
    pos_score_map: dict[str, float] = dict(
        zip(
            joined["position_id"].to_list(),
            joined["p_cds"].to_list(),
            strict=True,
        )
    )
    zs_score_map: dict[str, float] | None = None
    if has_zs:
        zs_score_map = dict(
            zip(
                joined["position_id"].to_list(),
                joined["p_cds_p1_zs"].to_list(),
                strict=True,
            )
        )

    # Pre-index pairs by (species, task_id, pos_zone) via positive position metadata.
    pos_meta_cols = [
        "position_id",
        "species",
        "species_tax_id",
        "domain",
        "clade",
        "source_split",
        "cv_fold",
        "pos_zone",
    ]
    pair_meta = pairs.join(
        joined.select(pos_meta_cols),
        left_on="pos_position_id",
        right_on="position_id",
        how="inner",
    )
    pairs_by_group: dict[tuple[str, str, str], tuple[list[str], list[str]]] = {}
    if not pair_meta.is_empty():
        for (sp, tid, zone), grp in pair_meta.group_by(
            ["species", "task_id", "pos_zone"], maintain_order=False
        ):
            pos_ids = grp["pos_position_id"].to_list()
            neg_ids = grp["neg_position_id"].to_list()
            pairs_by_group[(str(sp), str(tid), str(zone))] = (pos_ids, neg_ids)

    rows: list[dict[str, Any]] = []
    group_cols = [
        "domain",
        "clade",
        "species",
        "species_tax_id",
        "source_split",
        "cv_fold",
        "task_id",
        "pos_zone",
    ]
    for key, grp in joined.group_by(group_cols, maintain_order=False):
        domain, clade, species, tax_id, source_split, cv_fold, task_id, pos_zone = key
        domain_s = str(domain)
        clade_s = str(clade)
        species_s = str(species)
        task_s = str(task_id)
        zone_s = str(pos_zone)
        dom_group = domain_to_group(domain_s)

        n_positions = grp.height
        p_plus = grp["p_plus"].to_numpy().astype(np.float64)
        p_minus = grp["p_minus"].to_numpy().astype(np.float64)
        p_cds = grp["p_cds"].to_numpy().astype(np.float64)
        cds_plus = grp["cds_plus"].to_numpy().astype(np.int8)
        cds_minus = grp["cds_minus"].to_numpy().astype(np.int8)

        paired_win_rate: float | None = None
        p1_zs_win_rate: float | None = None
        pos_auroc: float | None = None
        pos_acc: float | None = None
        strand_nt_f1: float | None = None
        strand_nt_prec: float | None = None
        strand_nt_rec: float | None = None
        strand_auprc: float | None = None
        n_pairs = 0
        eligible = True

        if task_s == TaskId.P1:
            fold_i = int(cv_fold)
            if (
                p1_thresholds_by_fold_clade is not None
                and (fold_i, clade_s) in p1_thresholds_by_fold_clade
            ):
                t_c = float(p1_thresholds_by_fold_clade[(fold_i, clade_s)])
            elif (
                p1_thresholds_by_clade is not None and clade_s in p1_thresholds_by_clade
            ):
                t_c = float(p1_thresholds_by_clade[clade_s])
            else:
                t_c = p1_default_threshold
            nt = compute_strand_nt_metrics(
                p_plus, p_minus, cds_plus, cds_minus, threshold=t_c
            )
            strand_nt_f1 = nt.f1
            strand_nt_prec = nt.precision
            strand_nt_rec = nt.recall
            strand_auprc = nt.auprc
            is_cds = ((cds_plus > 0) | (cds_minus > 0)).astype(np.int8)
            auroc_val = compute_auroc(p_cds, is_cds)
            pos_auroc = auroc_val if np.isfinite(auroc_val) else None
        else:
            pair_entry = pairs_by_group.get((species_s, task_s, zone_s))
            if pair_entry is not None:
                pos_ids, neg_ids = pair_entry
                valid_pairs = [
                    (pid, nid)
                    for pid, nid in zip(pos_ids, neg_ids, strict=True)
                    if pid in pos_score_map and nid in pos_score_map
                ]
                n_pairs = len(valid_pairs)
                if n_pairs > 0:
                    pos_s = np.array(
                        [pos_score_map[p] for p, _ in valid_pairs], dtype=np.float64
                    )
                    neg_s = np.array(
                        [pos_score_map[n] for _, n in valid_pairs], dtype=np.float64
                    )
                    if task_s != TaskId.P2:
                        paired_win_rate = compute_paired_win_rate(pos_s, neg_s)
                    if task_s in LADDER_TASKS and zs_score_map is not None:
                        zs_valid = [
                            (zs_score_map[p], zs_score_map[n])
                            for p, n in valid_pairs
                            if zs_score_map.get(p) is not None
                            and zs_score_map.get(n) is not None
                            and np.isfinite(zs_score_map[p])
                            and np.isfinite(zs_score_map[n])
                        ]
                        if zs_valid:
                            z_pos = np.array([a for a, _ in zs_valid], dtype=np.float64)
                            z_neg = np.array([b for _, b in zs_valid], dtype=np.float64)
                            p1_zs_win_rate = compute_paired_win_rate(z_pos, z_neg)

            eligible = n_pairs >= MIN_PAIRS_PER_SPECIES
            is_pos = (grp["role"] == "pos").to_numpy().astype(np.int8)
            # For P2 (gene-oriented exon vs intron), p_plus holds f_P2(x_gene) when
            # feature_strand==+ and p_minus holds it when -, so p_cds recovers the
            # gene-strand score cleanly for both probes and symmetric evaluators.
            if task_s == TaskId.P2:
                feat_strand = grp["feature_strand"].to_list()
                p2_scores = np.where(
                    np.array([s == "+" for s in feat_strand]),
                    p_plus,
                    p_minus,
                )
                auroc_val = compute_auroc(p2_scores, is_pos)
            else:
                auroc_val = compute_auroc(p_cds, is_pos)
            pos_auroc = auroc_val if np.isfinite(auroc_val) else None

            if task_s in LADDER_TASKS:
                fold_i = int(cv_fold)
                if (
                    ladder_thresholds_by_fold_domain_task is not None
                    and (fold_i, dom_group, task_s)
                    in ladder_thresholds_by_fold_domain_task
                ):
                    t_gd = float(
                        ladder_thresholds_by_fold_domain_task[
                            (fold_i, dom_group, task_s)
                        ]
                    )
                elif (
                    ladder_thresholds_by_domain_task is not None
                    and (dom_group, task_s) in ladder_thresholds_by_domain_task
                ):
                    t_gd = float(ladder_thresholds_by_domain_task[(dom_group, task_s)])
                else:
                    t_gd = ladder_default_threshold
                pos_acc = compute_pos_acc(p_cds, is_pos, threshold=t_gd)

        rows.append(
            {
                "model": model_name,
                "layer": layer_name,
                "probe": probe_name,
                "domain": domain_s,
                "domain_group": dom_group,
                "clade": clade_s,
                "species": species_s,
                "species_tax_id": int(tax_id),
                "source_split": str(source_split),
                "cv_fold": int(cv_fold),
                "task_id": task_s,
                "pos_zone": zone_s,
                "n_positions": int(n_positions),
                "n_pairs": int(n_pairs),
                "eligible": bool(eligible),
                "paired_win_rate": _finite_or_none(paired_win_rate),
                "p1_zs_win_rate": _finite_or_none(p1_zs_win_rate),
                "pos_auroc": _finite_or_none(pos_auroc),
                "pos_acc": _finite_or_none(pos_acc),
                "strand_nt_f1": _finite_or_none(strand_nt_f1),
                "strand_nt_prec": _finite_or_none(strand_nt_prec),
                "strand_nt_rec": _finite_or_none(strand_nt_rec),
                "strand_auprc": _finite_or_none(strand_auprc),
            }
        )

    return pl.DataFrame(rows, infer_schema_length=None).sort(
        ["domain_group", "clade", "species", "task_id", "pos_zone"]
    )


def _primary_metric_col(task_id: str) -> str:
    if task_id == TaskId.P1:
        return "strand_nt_f1"
    if task_id == TaskId.P2:
        return "pos_auroc"
    return "paired_win_rate"


def aggregate_hierarchy(species_metrics: pl.DataFrame) -> dict[str, Any]:
    """Compute Levels 2-5 rollups strictly on eligible standard-code CV species (cv_fold >= 0)."""
    cv_eligible = species_metrics.filter((pl.col("cv_fold") >= 0) & pl.col("eligible"))

    metric_cols = (
        "paired_win_rate",
        "p1_zs_win_rate",
        "pos_auroc",
        "pos_acc",
        "strand_nt_f1",
        "strand_nt_prec",
        "strand_nt_rec",
        "strand_auprc",
    )

    clade_rows: list[dict[str, Any]] = []
    for key, grp in cv_eligible.group_by(
        ["domain_group", "clade", "task_id", "pos_zone"], maintain_order=False
    ):
        dom_group, clade, task_id, pos_zone = key
        n_spp = grp.height
        row: dict[str, Any] = {
            "domain_group": str(dom_group),
            "clade": str(clade),
            "task_id": str(task_id),
            "pos_zone": str(pos_zone),
            "n_eligible_species": int(n_spp),
            "enters_domain_rollup": bool(n_spp >= MIN_SPECIES_PER_CLADE),
        }
        for col in metric_cols:
            mean, se, _ = _nanmean_and_se(grp[col].to_list())
            row[col] = mean
            row[f"{col}_se"] = se
        clade_rows.append(row)

    clade_df = (
        pl.DataFrame(clade_rows, infer_schema_length=None).sort(
            ["domain_group", "clade", "task_id", "pos_zone"]
        )
        if clade_rows
        else pl.DataFrame()
    )

    domain_rows: list[dict[str, Any]] = []
    if not clade_df.is_empty():
        eligible_clades = clade_df.filter(pl.col("enters_domain_rollup"))
        for key, grp in eligible_clades.group_by(
            ["domain_group", "task_id", "pos_zone"], maintain_order=False
        ):
            dom_group, task_id, pos_zone = key
            expected_clades = (
                EUK_CLADES if str(dom_group) == DomainGroup.EUKARYOTA else PROK_CLADES
            )
            present_clades = sorted(grp["clade"].to_list())
            missing_clades = [c for c in expected_clades if c not in present_clades]
            row = {
                "domain_group": str(dom_group),
                "task_id": str(task_id),
                "pos_zone": str(pos_zone),
                "n_eligible_clades": int(grp.height),
                "present_clades": present_clades,
                "missing_clades": missing_clades,
            }
            for col in metric_cols:
                mean, se, _ = _nanmean_and_se(grp[col].to_list())
                row[col] = mean
                row[f"{col}_se"] = se
            domain_rows.append(row)

    domain_df = (
        pl.DataFrame(domain_rows, infer_schema_length=None).sort(
            ["domain_group", "task_id", "pos_zone"]
        )
        if domain_rows
        else pl.DataFrame()
    )

    # Level 5: domain-balanced 0.5 * Euk_macro + 0.5 * Prok_macro over P1 + L1..L6 / L1..L3,L6.
    def _domain_macro(
        dom_group: str, tasks: tuple[str, ...]
    ) -> tuple[float | None, dict[str, float]]:
        if domain_df.is_empty():
            return None, {}
        per_task: dict[str, float] = {}
        sub = domain_df.filter(
            (pl.col("domain_group") == dom_group) & (pl.col("pos_zone") == "uniform")
        )
        for tid in tasks:
            col = _primary_metric_col(tid)
            match = sub.filter(pl.col("task_id") == tid)
            if not match.is_empty():
                val = match[col][0]
                if val is not None and np.isfinite(val):
                    per_task[tid] = float(val)
        if not per_task:
            return None, {}
        return float(np.mean(list(per_task.values()))), per_task

    euk_macro, euk_task_scores = _domain_macro(DomainGroup.EUKARYOTA, EUK_MACRO_TASKS)
    prok_macro, prok_task_scores = _domain_macro(
        DomainGroup.PROKARYOTA, PROK_MACRO_TASKS
    )
    domain_balanced: float | None = (
        0.5 * euk_macro + 0.5 * prok_macro
        if (euk_macro is not None and prok_macro is not None)
        else None
    )

    euk_ladder_vals = [euk_task_scores[t] for t in LADDER_TASKS if t in euk_task_scores]
    prok_ladder_vals = [
        prok_task_scores[t]
        for t in (TaskId.L1, TaskId.L2, TaskId.L3, TaskId.L6)
        if t in prok_task_scores
    ]

    overall = {
        "euk_macro": euk_macro,
        "prok_macro": prok_macro,
        "domain_balanced_scalar": domain_balanced,
        "euk_ladder_macro": float(np.mean(euk_ladder_vals))
        if euk_ladder_vals
        else None,
        "prok_ladder_macro": float(np.mean(prok_ladder_vals))
        if prok_ladder_vals
        else None,
        "euk_task_scores": euk_task_scores,
        "prok_task_scores": prok_task_scores,
    }
    return {
        "clade_summary": clade_rows,
        "domain_summary": domain_rows,
        "overall": overall,
    }


def compute_diagnostic_slices(
    positions: pl.DataFrame,
    pairs: pl.DataFrame,
    predictions: pl.DataFrame,
    species_metrics: pl.DataFrame,
) -> dict[str, Any]:
    """Compute the required Dropdown 5 diagnostic slices (table 6, L6 identity, seen/unseen, P2)."""
    # 1. Non-standard genetic code (T. thermophila, table 6) isolated from Protozoa.
    nonstandard_rows = species_metrics.filter(
        pl.col("source_split") == "carbon_a_nonstandard"
    ).to_dicts()

    # 2. L6 sliced by aln_local_identity_50bp bins and aln_same_contig (tandem vs retrocopy).
    pred_p_cds = predictions.with_columns(
        pl.when(pl.col("p_plus").is_finite() & pl.col("p_minus").is_finite())
        .then(
            pl.max_horizontal(
                pl.col("p_plus").cast(pl.Float64),
                pl.col("p_minus").cast(pl.Float64),
            )
        )
        .otherwise(float("nan"))
        .alias("p_cds")
    ).select(["position_id", "p_cds"])
    l6_pairs = (
        pairs.filter(pl.col("task_id") == TaskId.L6)
        .join(
            positions.select(["position_id", "domain", "clade", "species", "cv_fold"]),
            left_on="pos_position_id",
            right_on="position_id",
            how="inner",
        )
        .join(
            pred_p_cds.rename({"position_id": "pos_position_id", "p_cds": "pos_score"}),
            on="pos_position_id",
            how="inner",
        )
        .join(
            pred_p_cds.rename({"position_id": "neg_position_id", "p_cds": "neg_score"}),
            on="neg_position_id",
            how="inner",
        )
        .filter(pl.col("cv_fold") >= 0)
    )
    l6_by_identity: list[dict[str, Any]] = []
    l6_by_contig: list[dict[str, Any]] = []
    if not l6_pairs.is_empty():
        for dom_group in (DomainGroup.EUKARYOTA, DomainGroup.PROKARYOTA):
            dom_sub = l6_pairs.filter(
                pl.col("domain") == "eukaryota"
                if dom_group == DomainGroup.EUKARYOTA
                else pl.col("domain").is_in(["bacteria", "archaea"])
            )
            if dom_sub.is_empty():
                continue
            for bin_label, lo, hi in L6_IDENTITY_BINS:
                sub = dom_sub.filter(
                    (pl.col("aln_local_identity_50bp") >= lo)
                    & (pl.col("aln_local_identity_50bp") < hi)
                )
                if sub.is_empty():
                    continue
                wr = compute_paired_win_rate(
                    sub["pos_score"].to_numpy(),
                    sub["neg_score"].to_numpy(),
                )
                l6_by_identity.append(
                    {
                        "domain_group": dom_group,
                        "identity_bin": bin_label,
                        "n_pairs": int(sub.height),
                        "paired_win_rate": _finite_or_none(wr),
                    }
                )
            for same_contig in (True, False):
                sub = dom_sub.filter(pl.col("aln_same_contig") == same_contig)
                if sub.is_empty():
                    continue
                wr = compute_paired_win_rate(
                    sub["pos_score"].to_numpy(),
                    sub["neg_score"].to_numpy(),
                )
                l6_by_contig.append(
                    {
                        "domain_group": dom_group,
                        "aln_same_contig": same_contig,
                        "label": "tandem_same_contig"
                        if same_contig
                        else "retrocopy_cross_contig",
                        "n_pairs": int(sub.height),
                        "paired_win_rate": _finite_or_none(wr),
                    }
                )

    # 3. Source split consistency check (eval/unseen 2026 vs eval/seen across OOF animals).
    animal_sub = species_metrics.filter(
        (pl.col("cv_fold") >= 0)
        & pl.col("eligible")
        & pl.col("clade").is_in(list(ANIMAL_CLADES))
        & pl.col("source_split").is_in(["carbon_a_seen", "carbon_a_unseen"])
    )
    seen_vs_unseen: list[dict[str, Any]] = []
    if not animal_sub.is_empty():
        for (split_name, tid, zone), grp in animal_sub.group_by(
            ["source_split", "task_id", "pos_zone"], maintain_order=False
        ):
            col = _primary_metric_col(str(tid))
            mean, se, n_spp = _nanmean_and_se(grp[col].to_list())
            seen_vs_unseen.append(
                {
                    "source_split": str(split_name),
                    "task_id": str(tid),
                    "pos_zone": str(zone),
                    "metric": col,
                    "mean": mean,
                    "se": se,
                    "n_species": n_spp,
                }
            )

    # 4. P2 43-Euk and 8-Evo2-species slices.
    p2_all = species_metrics.filter(
        (pl.col("task_id") == TaskId.P2)
        & pl.col("eligible")
        & pl.col("source_split").is_in(
            ["carbon_a_seen", "carbon_a_unseen", "evo2_a39_extra"]
        )
    )
    p2_all_mean, p2_all_se, p2_all_n = _nanmean_and_se(
        p2_all["pos_auroc"].to_list() if not p2_all.is_empty() else []
    )
    p2_8 = p2_all.filter(pl.col("species").is_in(list(EVO2_PAPER_EIGHT_SPECIES)))
    p2_8_mean, p2_8_se, p2_8_n = _nanmean_and_se(
        p2_8["pos_auroc"].to_list() if not p2_8.is_empty() else []
    )

    return {
        "nonstandard_code_t_thermophila": nonstandard_rows,
        "l6_by_local_identity": l6_by_identity,
        "l6_by_same_contig": l6_by_contig,
        "animal_seen_vs_unseen": sorted(
            seen_vs_unseen,
            key=lambda r: (r["task_id"], r["pos_zone"], r["source_split"]),
        ),
        "p2_slices": {
            "all_euk": {
                "mean_auroc": p2_all_mean,
                "se": p2_all_se,
                "n_species": p2_all_n,
            },
            "evo2_8_species": {
                "mean_auroc": p2_8_mean,
                "se": p2_8_se,
                "n_species": p2_8_n,
                "per_species": p2_8.select(
                    ["species", "source_split", "n_pairs", "pos_auroc"]
                ).to_dicts()
                if not p2_8.is_empty()
                else [],
            },
        },
    }
