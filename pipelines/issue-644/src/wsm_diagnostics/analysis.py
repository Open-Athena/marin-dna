"""Statistical analysis, threshold selection, subset parity, and Stage 2 validation."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

FAITHFUL_MAX_MNATS = 1.5
UNTRUSTWORTHY_MIN_MNATS = 3.0
STAGE1_MIN_TOP_OVERSHOOT_MNATS = 5.0
STAGE1_MIN_ABS_SPEARMAN = 0.90


@dataclass(frozen=True)
class DiagnosticSpec:
    """Definition of one scalar diagnostic extracted from a run receipt."""

    key: str
    family: str
    label: str
    direction: str  # "higher_is_worse" or "lower_is_worse"
    is_baseline: bool = False


PRIMARY_DIAGNOSTICS: tuple[DiagnosticSpec, ...] = (
    DiagnosticSpec("r_shrink_global", "geometry", "r_shrink (global)", "higher_is_worse"),
    DiagnosticSpec("r_shrink_mamba", "geometry", "r_shrink (mamba_proj)", "higher_is_worse"),
    DiagnosticSpec("r_shrink_moe", "geometry", "r_shrink (moe_experts)", "higher_is_worse"),
    DiagnosticSpec("r_shrink_lm_head", "geometry", "r_shrink (lm_head)", "higher_is_worse"),
    DiagnosticSpec("delta_disp_global", "geometry", "delta_disp (global)", "higher_is_worse"),
    DiagnosticSpec("delta_disp_router", "geometry", "delta_disp (router)", "higher_is_worse"),
    DiagnosticSpec("delta_disp_embed", "geometry", "delta_disp (embed_tokens)", "higher_is_worse"),
    DiagnosticSpec(
        "delta_l_reproj_full_mnats", "reproj", "Delta L_reproj (full, mnats)", "higher_is_worse"
    ),
    DiagnosticSpec(
        "delta_l_reproj_subset_mnats",
        "reproj",
        "Delta L_reproj (2048 subset, mnats)",
        "higher_is_worse",
    ),
    DiagnosticSpec(
        "delta_l_win_full_mnats", "window", "Delta L_win (full, mnats)", "higher_is_worse"
    ),
    DiagnosticSpec(
        "delta_l_win_subset_mnats",
        "window",
        "Delta L_win (2048 subset, mnats)",
        "higher_is_worse",
    ),
    DiagnosticSpec("g_norm_full", "window", "g_norm (full)", "lower_is_worse"),
    DiagnosticSpec("g_norm_subset", "window", "g_norm (2048 subset)", "lower_is_worse"),
    DiagnosticSpec("tau_global", "coherence", "tau (global)", "lower_is_worse"),
    DiagnosticSpec("c_delta_global", "coherence", "c_delta (global)", "lower_is_worse"),
    DiagnosticSpec("j_drift_mean", "router_churn", "J_drift (mean)", "lower_is_worse"),
    DiagnosticSpec("j_drift_worst", "router_churn", "J_drift (worst layer)", "lower_is_worse"),
    DiagnosticSpec("j_merge_mean", "router_churn", "J_merge (mean)", "lower_is_worse"),
    DiagnosticSpec("j_merge_worst", "router_churn", "J_merge (worst layer)", "lower_is_worse"),
)

BASELINE_DIAGNOSTICS: tuple[DiagnosticSpec, ...] = (
    DiagnosticSpec(
        "baseline_router_rms_ratio",
        "baseline",
        "router_rms_final / init",
        "higher_is_worse",
        is_baseline=True,
    ),
    DiagnosticSpec(
        "baseline_embed_rms_ratio",
        "baseline",
        "embed_rms_final / init",
        "higher_is_worse",
        is_baseline=True,
    ),
    DiagnosticSpec(
        "baseline_mamba_decay_max",
        "baseline",
        "mamba/decay_rate_max (final)",
        "higher_is_worse",
        is_baseline=True,
    ),
    DiagnosticSpec(
        "baseline_moe_dead_experts",
        "baseline",
        "moe/dead_experts (win mean)",
        "higher_is_worse",
        is_baseline=True,
    ),
    DiagnosticSpec(
        "baseline_moe_max_load_worst",
        "baseline",
        "moe/max_load_ratio_worst (win mean)",
        "higher_is_worse",
        is_baseline=True,
    ),
    DiagnosticSpec(
        "baseline_train_loss_volatility",
        "baseline",
        "train/loss detrended std",
        "higher_is_worse",
        is_baseline=True,
    ),
)

ALL_DIAGNOSTICS: tuple[DiagnosticSpec, ...] = PRIMARY_DIAGNOSTICS + BASELINE_DIAGNOSTICS


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _get_geom_val(
    receipt: dict[str, Any],
    *,
    milestone: str,
    group: str,
    metric: str,
    stat: str = "rms_weighted_mean",
) -> float | None:
    ms = receipt.get("geometry_milestones", {}).get(milestone, {})
    return _safe_float(ms.get("summary", {}).get(group, {}).get(metric, {}).get(stat))


def extract_run_row(
    receipt: dict[str, Any], *, milestone: str = "100pct", weighting: str = "loss_10_1"
) -> dict[str, Any]:
    """Flatten one completed run receipt into a single tabular analysis record."""
    spec = receipt["spec"]
    ld_full = receipt["loss_diagnostics"]["full"][weighting]
    ld_sub = receipt["loss_diagnostics"]["subset"][weighting]
    rc = receipt.get("router_churn", {})
    bl = receipt.get("baselines", {})

    return {
        "run_id": str(receipt["run_id"]),
        "stage": str(receipt.get("stage", spec.get("stage", ""))),
        "scale_label": str(receipt.get("scale_label", spec.get("scale_label", ""))),
        "budget_flops": float(spec["budget_flops"]),
        "hidden_size": int(spec["hidden_size"]),
        "muonh_lr": float(spec["muonh_lr"]),
        "l_live_0p8t": float(ld_full["live_0p8t"]),
        "l_live_1p0t": float(ld_full["live_1p0t"]),
        "l_wsm_20": float(ld_full["wsm_20_noreproj"]),
        "l_wsm_20_reproj": float(ld_full["wsm_20_reproj"]),
        "l_wsm_05": float(ld_full["wsm_05_noreproj"]),
        "l_wsd": float(ld_full["wsd_1p0t"]),
        "overshoot_mnats": float(ld_full["l_wsm_minus_l_wsd_mnats"]),
        "overshoot_subset_mnats": float(ld_sub["l_wsm_minus_l_wsd_mnats"]),
        "wsm_recovery_mnats": 1000.0 * float(ld_full["wsm_recovery_from_live_1p0t"]),
        "wsd_recovery_mnats": 1000.0 * float(ld_full["wsd_recovery_from_live_1p0t"]),
        "r_shrink_global": _get_geom_val(
            receipt, milestone=milestone, group="global", metric="r_shrink"
        ),
        "r_shrink_mamba": _get_geom_val(
            receipt, milestone=milestone, group="mamba_proj", metric="r_shrink"
        ),
        "r_shrink_moe": _get_geom_val(
            receipt, milestone=milestone, group="moe_experts", metric="r_shrink"
        ),
        "r_shrink_lm_head": _get_geom_val(
            receipt, milestone=milestone, group="lm_head", metric="r_shrink"
        ),
        "delta_disp_global": _get_geom_val(
            receipt, milestone=milestone, group="global", metric="delta_disp"
        ),
        "delta_disp_router": _get_geom_val(
            receipt, milestone=milestone, group="router", metric="delta_disp"
        ),
        "delta_disp_embed": _get_geom_val(
            receipt, milestone=milestone, group="embed_tokens", metric="delta_disp"
        ),
        "tau_global": _get_geom_val(receipt, milestone=milestone, group="global", metric="tau"),
        "c_delta_global": _get_geom_val(
            receipt, milestone=milestone, group="global", metric="c_delta"
        ),
        "delta_l_reproj_full_mnats": _safe_float(ld_full["delta_l_reproj_mnats"]),
        "delta_l_reproj_subset_mnats": _safe_float(ld_sub["delta_l_reproj_mnats"]),
        "delta_l_win_full_mnats": _safe_float(ld_full["delta_l_win_mnats"]),
        "delta_l_win_subset_mnats": _safe_float(ld_sub["delta_l_win_mnats"]),
        "g_norm_full": _safe_float(ld_full.get("g_norm")),
        "g_norm_subset": _safe_float(ld_sub.get("g_norm")),
        "j_drift_mean": _safe_float(rc.get("j_drift", {}).get("mean_jaccard")),
        "j_drift_worst": _safe_float(rc.get("j_drift", {}).get("worst_layer_jaccard")),
        "j_merge_mean": _safe_float(rc.get("j_merge", {}).get("mean_jaccard")),
        "j_merge_worst": _safe_float(rc.get("j_merge", {}).get("worst_layer_jaccard")),
        "baseline_router_rms_ratio": _safe_float(bl.get("router_rms_ratio")),
        "baseline_embed_rms_ratio": _safe_float(bl.get("embed_rms_ratio")),
        "baseline_mamba_decay_max": _safe_float(bl.get("mamba_decay_rate_max_final")),
        "baseline_moe_dead_experts": _safe_float(bl.get("moe_dead_experts_win_mean")),
        "baseline_moe_max_load_worst": _safe_float(bl.get("moe_max_load_ratio_worst_win_mean")),
        "baseline_train_loss_volatility": _safe_float(bl.get("train_loss_detrended_std")),
    }


def classify_overshoot_mnats(overshoot_mnats: float) -> str:
    """Classify ground-truth WSM overshoot per Spec thresholds."""
    if overshoot_mnats <= FAITHFUL_MAX_MNATS:
        return "faithful"
    if overshoot_mnats > UNTRUSTWORTHY_MIN_MNATS:
        return "untrustworthy"
    return "borderline"


def _propose_threshold(
    faithful_vals: list[float],
    untrustworthy_vals: list[float],
    *,
    direction: str,
) -> tuple[bool, float | None, float | None]:
    """Return (cleanly_separated, threshold, separation_margin)."""
    if not faithful_vals or not untrustworthy_vals:
        return False, None, None
    if direction == "higher_is_worse":
        hi_f = max(faithful_vals)
        lo_u = min(untrustworthy_vals)
        margin = lo_u - hi_f
        if margin <= 0.0:
            return False, None, float(margin)
        if hi_f > 0.0 and lo_u > 0.0:
            thresh = math.sqrt(hi_f * lo_u)
        else:
            thresh = 0.5 * (hi_f + lo_u)
        return True, float(thresh), float(margin)

    lo_f = min(faithful_vals)
    hi_u = max(untrustworthy_vals)
    margin = lo_f - hi_u
    if margin <= 0.0:
        return False, None, float(margin)
    thresh = 0.5 * (lo_f + hi_u)
    return True, float(thresh), float(margin)


def evaluate_diagnostic_separation(
    rows: list[dict[str, Any]],
    diag: DiagnosticSpec,
    *,
    wsd_opt_lr: float,
) -> dict[str, Any]:
    """Score one diagnostic against Stage 1 Spec pass criteria."""
    valid_rows = [r for r in rows if r.get(diag.key) is not None]
    xs = [float(r[diag.key]) for r in valid_rows]
    ys = [float(r["overshoot_mnats"]) for r in valid_rows]

    rho: float | None = None
    p_val: float | None = None
    if len(xs) >= 3 and len(set(xs)) > 1 and len(set(ys)) > 1:
        res = spearmanr(xs, ys)
        rho = float(res.statistic)
        p_val = float(res.pvalue)

    faithful_vals = [
        float(r[diag.key])
        for r in valid_rows
        if classify_overshoot_mnats(float(r["overshoot_mnats"])) == "faithful"
    ]
    untrust_vals = [
        float(r[diag.key])
        for r in valid_rows
        if classify_overshoot_mnats(float(r["overshoot_mnats"])) == "untrustworthy"
    ]
    separated, threshold, margin = _propose_threshold(
        faithful_vals, untrust_vals, direction=diag.direction
    )

    fp_at_or_below_wsd_opt = 0
    if threshold is not None:
        for r in valid_rows:
            if float(r["muonh_lr"]) <= wsd_opt_lr * (1.0 + 1e-9):
                val = float(r[diag.key])
                flagged = (
                    (val > threshold) if diag.direction == "higher_is_worse" else (val < threshold)
                )
                if flagged:
                    fp_at_or_below_wsd_opt += 1

    sign_ok = rho is not None and (
        (rho > 0.0) if diag.direction == "higher_is_worse" else (rho < 0.0)
    )
    passes_stage1 = (
        rho is not None
        and sign_ok
        and abs(rho) >= STAGE1_MIN_ABS_SPEARMAN
        and separated
        and fp_at_or_below_wsd_opt == 0
    )
    return {
        "key": diag.key,
        "family": diag.family,
        "label": diag.label,
        "direction": diag.direction,
        "is_baseline": diag.is_baseline,
        "n_valid": len(valid_rows),
        "n_faithful": len(faithful_vals),
        "n_untrustworthy": len(untrust_vals),
        "spearman_rho": rho,
        "spearman_pvalue": p_val,
        "cleanly_separated": separated,
        "threshold": threshold,
        "separation_margin": margin,
        "fp_at_or_below_wsd_opt": fp_at_or_below_wsd_opt,
        "passes_stage1": passes_stage1,
    }


def check_stage1_boundary_extension(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Check Spec boundary extension trigger on Stage 1 LR grid."""
    ordered = sorted(rows, key=lambda r: float(r["muonh_lr"]))
    if len(ordered) < 2:
        return {"needs_extension": False, "reasons": [], "suggested_lrs": []}

    lrs = [float(r["muonh_lr"]) for r in ordered]
    wsm_losses = [float(r["l_wsm_20"]) for r in ordered]
    wsd_losses = [float(r["l_wsd"]) for r in ordered]
    wsm_min_idx = int(np.argmin(wsm_losses))
    wsd_min_idx = int(np.argmin(wsd_losses))
    top_overshoot = float(ordered[-1]["overshoot_mnats"])

    ratios = [lrs[i + 1] / lrs[i] for i in range(len(lrs) - 1)]
    step_ratio = float(np.exp(np.mean(np.log(ratios))))

    reasons: list[str] = []
    suggested: list[float] = []
    if wsm_min_idx == 0 or wsd_min_idx == 0:
        reasons.append("minimum_hit_lower_boundary")
        suggested.append(round(lrs[0] / step_ratio, 6))
    if wsm_min_idx == len(ordered) - 1 or wsd_min_idx == len(ordered) - 1:
        reasons.append("minimum_hit_upper_boundary")
        suggested.append(round(lrs[-1] * step_ratio, 6))
    if top_overshoot <= STAGE1_MIN_TOP_OVERSHOOT_MNATS:
        reasons.append(
            f"top_lr_overshoot_{top_overshoot:.2f}_mnats_leq_{STAGE1_MIN_TOP_OVERSHOOT_MNATS}"
        )
        cand_hi = round(lrs[-1] * step_ratio, 6)
        if cand_hi not in suggested:
            suggested.append(cand_hi)

    return {
        "needs_extension": bool(reasons),
        "reasons": reasons,
        "wsm_opt_lr": lrs[wsm_min_idx],
        "wsd_opt_lr": lrs[wsd_min_idx],
        "top_lr": lrs[-1],
        "top_overshoot_mnats": top_overshoot,
        "suggested_lrs": suggested,
    }


def analyze_subset_parity(
    rows: list[dict[str, Any]],
    *,
    full_key: str,
    subset_key: str,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Compare 2,048-window subset diagnostic vs all-35,399-window full diagnostic."""
    pairs = [
        (float(r[full_key]), float(r[subset_key]))
        for r in rows
        if r.get(full_key) is not None and r.get(subset_key) is not None
    ]
    if not pairs:
        return {"n": 0}
    full_a = np.asarray([p[0] for p in pairs], dtype=np.float64)
    sub_a = np.asarray([p[1] for p in pairs], dtype=np.float64)
    diffs = sub_a - full_a
    out: dict[str, Any] = {
        "n": len(pairs),
        "max_abs_diff": float(np.max(np.abs(diffs))),
        "rmse": float(np.sqrt(np.mean(diffs**2))),
        "mean_bias": float(np.mean(diffs)),
        "pearson_r": (float(pearsonr(full_a, sub_a).statistic) if len(pairs) >= 3 else None),
        "spearman_rho": (float(spearmanr(full_a, sub_a).statistic) if len(pairs) >= 3 else None),
    }
    if threshold is not None:
        agree = sum(1 for f_v, s_v in pairs if (f_v > threshold) == (s_v > threshold))
        out["threshold"] = float(threshold)
        out["threshold_agreement_count"] = agree
        out["threshold_agreement_rate"] = float(agree / len(pairs))
    return out


def analyze_stage1_receipts(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    """Run complete Stage 1 analysis across 10:1 primary and 1:1 companion weightings."""
    completed = [r for r in receipts if r.get("status") == "completed"]
    diverged = [
        {"run_id": r["run_id"], "muonh_lr": r["spec"]["muonh_lr"], "reason": r.get("reason")}
        for r in receipts
        if r.get("status") == "diverged"
    ]
    if not completed:
        raise ValueError("No completed Stage 1 receipts found")

    rows_10 = sorted(
        [extract_run_row(r, milestone="100pct", weighting="loss_10_1") for r in completed],
        key=lambda r: float(r["muonh_lr"]),
    )
    rows_1 = sorted(
        [extract_run_row(r, milestone="100pct", weighting="loss_1_1") for r in completed],
        key=lambda r: float(r["muonh_lr"]),
    )
    boundary = check_stage1_boundary_extension(rows_10)
    wsd_opt_lr = float(boundary["wsd_opt_lr"])

    scores_10 = [
        evaluate_diagnostic_separation(rows_10, d, wsd_opt_lr=wsd_opt_lr) for d in ALL_DIAGNOSTICS
    ]
    scores_1 = [
        evaluate_diagnostic_separation(rows_1, d, wsd_opt_lr=wsd_opt_lr) for d in ALL_DIAGNOSTICS
    ]

    # Early-detection evaluation at 25%, 50%, 75%, 100% of the 20% window.
    early_detection: dict[str, list[dict[str, Any]]] = {}
    geom_specs = [d for d in PRIMARY_DIAGNOSTICS if d.family in ("geometry", "coherence")]
    for ms in ("25pct", "50pct", "75pct", "100pct"):
        ms_rows = [extract_run_row(r, milestone=ms, weighting="loss_10_1") for r in completed]
        early_detection[ms] = [
            evaluate_diagnostic_separation(ms_rows, d, wsd_opt_lr=wsd_opt_lr) for d in geom_specs
        ]

    reproj_score = next(s for s in scores_10 if s["key"] == "delta_l_reproj_full_mnats")
    win_score = next(s for s in scores_10 if s["key"] == "delta_l_win_full_mnats")
    subset_parity = {
        "delta_l_reproj_10_1": analyze_subset_parity(
            rows_10,
            full_key="delta_l_reproj_full_mnats",
            subset_key="delta_l_reproj_subset_mnats",
            threshold=reproj_score["threshold"],
        ),
        "delta_l_win_10_1": analyze_subset_parity(
            rows_10,
            full_key="delta_l_win_full_mnats",
            subset_key="delta_l_win_subset_mnats",
            threshold=win_score["threshold"],
        ),
        "delta_l_reproj_1_1": analyze_subset_parity(
            rows_1,
            full_key="delta_l_reproj_full_mnats",
            subset_key="delta_l_reproj_subset_mnats",
        ),
        "delta_l_win_1_1": analyze_subset_parity(
            rows_1,
            full_key="delta_l_win_full_mnats",
            subset_key="delta_l_win_subset_mnats",
        ),
    }

    passing_primary = [s for s in scores_10 if (not s["is_baseline"]) and s["passes_stage1"]]
    return {
        "n_completed": len(completed),
        "n_diverged": len(diverged),
        "diverged_runs": diverged,
        "boundary_check": boundary,
        "rows_10_1": rows_10,
        "rows_1_1": rows_1,
        "diagnostic_scores_10_1": scores_10,
        "diagnostic_scores_1_1": scores_1,
        "passing_primary_diagnostics": [s["key"] for s in passing_primary],
        "early_detection": early_detection,
        "subset_parity": subset_parity,
    }


def verify_stage2_frozen_thresholds(
    receipts: list[dict[str, Any]],
    *,
    frozen_rules: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate frozen Stage 1 thresholds across Stage 2 scales without re-tuning.

    Each item in ``frozen_rules`` must contain ``key``, ``direction``, and ``threshold``.
    """
    completed = [r for r in receipts if r.get("status") == "completed"]
    rows = [extract_run_row(r, milestone="100pct", weighting="loss_10_1") for r in completed]
    per_rule: list[dict[str, Any]] = []

    for rule in frozen_rules:
        key = str(rule["key"])
        direction = str(rule["direction"])
        thresh = float(rule["threshold"])
        tp = fp = tn = fn = borderline_n = 0
        details: list[dict[str, Any]] = []
        for row in rows:
            val = row.get(key)
            if val is None:
                continue
            val_f = float(val)
            flagged = (val_f > thresh) if direction == "higher_is_worse" else (val_f < thresh)
            truth = classify_overshoot_mnats(float(row["overshoot_mnats"]))
            if truth == "untrustworthy":
                if flagged:
                    tp += 1
                else:
                    fn += 1
            elif truth == "faithful":
                if flagged:
                    fp += 1
                else:
                    tn += 1
            else:
                borderline_n += 1
            details.append(
                {
                    "run_id": row["run_id"],
                    "scale_label": row["scale_label"],
                    "muonh_lr": row["muonh_lr"],
                    "overshoot_mnats": row["overshoot_mnats"],
                    "truth": truth,
                    "metric_value": val_f,
                    "flagged": flagged,
                }
            )
        decisive = tp + fp + tn + fn
        per_rule.append(
            {
                "key": key,
                "direction": direction,
                "threshold": thresh,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "borderline": borderline_n,
                "accuracy_decisive": float((tp + tn) / decisive) if decisive > 0 else None,
                "passed_zero_errors": (decisive > 0 and fp == 0 and fn == 0),
                "details": details,
            }
        )
    return {"n_completed": len(completed), "rules": per_rule}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Issue #644 receipts")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    receipts = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.results_dir.glob("*.json"))
    ]
    report = analyze_stage1_receipts(receipts)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
