"""Statistical analysis, model selection, and diagnostic correlations for Issue #659."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from marin_dna.models.bimamba_moe.scaling import DEFAULT_SEQ_LEN
from scipy import stats

from lr_scaling_refit.spec import (
    ADAM_RATIO_CELL_ID,
    PRODUCTION_CELLS,
    WSM_MERGE_WINDOW_NAME,
    RunKind,
    baseline_658_heuristic,
)

VAL_METRICS: tuple[str, ...] = (
    "val/novel_loss",
    "val/loss",
    "val/domain_loss",
    "val/homologous_loss",
)
COPRIMARY_METRICS: tuple[str, ...] = ("val/novel_loss", "val/loss")
HERO_TOKENS = 4.0e12
HERO_WIDTHS: tuple[int, ...] = (1280, 2048)
HERO_INDIFFERENCE_REL = 0.20
UNDERPLAYED_DN_THRESHOLD = 10.0


@dataclass(frozen=True)
class BowlPoint:
    """One valid completed run inside a cell's LR bowl."""

    run_id: str
    lr_multiplier: float
    muonh_lr: float
    loss: float
    reproj_loss_penalty: float | None = None
    norm_shrinkage: float | None = None
    tail_residual_rms: float | None = None
    max_residual_rms: float | None = None
    tail_moe_bias_std: float | None = None


def _is_finite_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def fit_quadratic_bowl(
    points: list[BowlPoint],
    *,
    min_points: int = 3,
) -> dict[str, Any]:
    """Fit L(ln LR) = a * x^2 + b * x + c and check interior vs endpoint minimum."""
    valid = sorted(
        [
            p
            for p in points
            if math.isfinite(p.muonh_lr) and p.muonh_lr > 0 and math.isfinite(p.loss)
        ],
        key=lambda p: p.muonh_lr,
    )
    if len(valid) < min_points:
        return {
            "ok": False,
            "reason": f"insufficient_points:{len(valid)}<{min_points}",
            "n_points": len(valid),
        }

    xs = np.array([math.log(p.muonh_lr) for p in valid], dtype=np.float64)
    ys = np.array([p.loss for p in valid], dtype=np.float64)
    x_mean = float(np.mean(xs))
    xc = xs - x_mean

    design = np.column_stack([xc**2, xc, np.ones_like(xc)])
    coef, *_ = np.linalg.lstsq(design, ys, rcond=None)
    a, b, c = float(coef[0]), float(coef[1]), float(coef[2])
    y_hat = design @ coef
    resid = ys - y_hat
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    best_idx = int(np.argmin(ys))
    best_pt = valid[best_idx]
    discrete_at_low = best_idx == 0
    discrete_at_high = best_idx == (len(valid) - 1)

    convex = a > 1e-9
    raw_vertex_x: float | None = None
    interior_fit = False
    if convex:
        raw_vertex_x = float(x_mean - b / (2.0 * a))
        interior_fit = math.isfinite(raw_vertex_x) and (float(xs[0]) < raw_vertex_x < float(xs[-1]))

    if convex and interior_fit and raw_vertex_x is not None:
        lr_star = float(math.exp(raw_vertex_x))
        min_loss = float(c - (b * b) / (4.0 * a))
    else:
        # Flat, concave, or out-of-bracket vertex: fall back to discrete best point to prevent overflow/extrapolation.
        lr_star = float(best_pt.muonh_lr)
        min_loss = float(best_pt.loss)

    needs_ext: str | None = None
    if discrete_at_low or (raw_vertex_x is not None and raw_vertex_x <= float(xs[0])):
        needs_ext = "low"
    elif discrete_at_high or (raw_vertex_x is not None and raw_vertex_x >= float(xs[-1])):
        needs_ext = "high"

    curvature_mnat = float(a * 1000.0)
    flat_20pct_cost_mnat = float(curvature_mnat * (math.log(1.20) ** 2)) if convex else None

    return {
        "ok": True,
        "n_points": len(valid),
        "convex": convex,
        "interior_fit": interior_fit,
        "discrete_best_run_id": best_pt.run_id,
        "discrete_best_lr": float(best_pt.muonh_lr),
        "discrete_best_multiplier": float(best_pt.lr_multiplier),
        "discrete_best_loss": float(best_pt.loss),
        "discrete_at_boundary": discrete_at_low or discrete_at_high,
        "needs_boundary_extension": needs_ext,
        "lr_star": lr_star,
        "ln_lr_star": float(math.log(lr_star)),
        "min_loss": min_loss,
        "curvature_mnat": curvature_mnat,
        "flat_20pct_cost_mnat": flat_20pct_cost_mnat,
        "r2": float(r2),
        "rmse_mnat": float(math.sqrt(ss_res / len(valid)) * 1000.0),
        "poly_centered": {"x_mean": x_mean, "a": a, "b": b, "c": c},
        "points": [
            {
                "run_id": p.run_id,
                "lr_multiplier": p.lr_multiplier,
                "muonh_lr": p.muonh_lr,
                "loss": p.loss,
                "excess_mnat": (p.loss - min_loss) * 1000.0,
            }
            for p in valid
        ],
    }


def _ols_fit_with_ci(
    X: np.ndarray,
    y: np.ndarray,
    param_names: tuple[str, ...],
) -> dict[str, Any]:
    """Fit exact OLS y = X @ beta with Student-t 95% CIs, p-values, and BIC."""
    n, k = X.shape
    if n <= k:
        raise ValueError(f"Underdetermined OLS: n={n} <= k={k}")
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    y_hat = X @ beta
    resid = y - y_hat
    rss = float(np.sum(resid**2))
    dof = n - k
    sigma2 = rss / dof
    cov = sigma2 * xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t_crit = float(stats.t.ppf(0.975, df=dof))
    t_stats = np.where(se > 0, beta / se, np.nan)
    p_vals = np.where(se > 0, 2.0 * stats.t.sf(np.abs(t_stats), df=dof), np.nan)

    rmse_log = float(math.sqrt(rss / n))
    rmse_pct = float((math.exp(rmse_log) - 1.0) * 100.0)
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - rss / ss_tot if ss_tot > 0 else 1.0
    bic = float(n * math.log(max(rss / n, 1e-30)) + k * math.log(n))

    params: dict[str, dict[str, float]] = {}
    for i, name in enumerate(param_names):
        b_i = float(beta[i])
        s_i = float(se[i])
        params[name] = {
            "value": b_i,
            "se": s_i,
            "ci95_low": b_i - t_crit * s_i,
            "ci95_high": b_i + t_crit * s_i,
            "t_stat": float(t_stats[i]),
            "p_value": float(p_vals[i]),
        }

    return {
        "n": int(n),
        "k": int(k),
        "dof": int(dof),
        "params": params,
        "beta": [float(v) for v in beta],
        "cov": cov.tolist(),
        "rss": rss,
        "rmse_log": rmse_log,
        "rmse_pct": rmse_pct,
        "r2": float(r2),
        "bic": bic,
        "y_hat": [float(v) for v in y_hat],
        "residuals": [float(v) for v in resid],
    }


def _build_cell_regression_rows(
    cell_bowls: dict[str, dict[str, Any]],
    *,
    metric: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    heuristic = baseline_658_heuristic()
    for cell in PRODUCTION_CELLS:
        bowl = cell_bowls.get(cell.cell_id, {}).get(metric)
        if not bowl or not bowl.get("ok"):
            continue
        rec = heuristic.recommend(
            hidden_size=cell.hidden_size,
            tokens=cell.tokens,
            batch_size=cell.batch_size_override,
            seq_len=DEFAULT_SEQ_LEN,
        )
        tc = rec.train_config
        census = rec.flop_breakdown.census
        rows.append(
            {
                "cell_id": cell.cell_id,
                "hidden_size": int(cell.hidden_size),
                "tokens": float(cell.tokens),
                "batch_size": int(tc.batch_size),
                "tokens_per_batch": int(tc.tokens_per_batch),
                "is_ortho_b": bool(cell.is_ortho_b),
                "is_held_out_width": bool(cell.is_held_out_width),
                "tokens_per_total_param": float(cell.tokens / census.total_params),
                "lr_star": float(bowl["lr_star"]),
                "ln_lr_star": float(bowl["ln_lr_star"]),
                "curvature_mnat": float(max(0.0, bowl["curvature_mnat"])),
                "baseline_muonh_lr": float(tc.muonh_lr),
            }
        )
    return rows


def _fit_power_law_family(rows: list[dict[str, Any]], *, family: str) -> dict[str, Any]:
    ln_y = np.array([r["ln_lr_star"] for r in rows], dtype=np.float64)
    ln_b = np.array([math.log(r["tokens_per_batch"]) for r in rows], dtype=np.float64)
    ln_t = np.array([math.log(r["tokens"]) for r in rows], dtype=np.float64)
    ln_d = np.array([math.log(r["hidden_size"]) for r in rows], dtype=np.float64)
    ones = np.ones_like(ln_y)

    if family == "free_4p":
        X = np.column_stack([ones, ln_b, ln_t, ln_d])
        res = _ols_fit_with_ci(X, ln_y, ("c0", "alpha_B", "p", "q"))
        c0 = res["params"]["c0"]["value"]
        alpha_b = res["params"]["alpha_B"]["value"]
        p_val = res["params"]["p"]["value"]
        q_val = res["params"]["q"]["value"]
    elif family == "free_3p":
        y_adj = ln_y - 0.50 * ln_b
        X = np.column_stack([ones, ln_t, ln_d])
        res = _ols_fit_with_ci(X, y_adj, ("c0", "p", "q"))
        c0 = res["params"]["c0"]["value"]
        alpha_b = 0.50
        p_val = res["params"]["p"]["value"]
        q_val = res["params"]["q"]["value"]
    elif family == "complete_d_q0":
        y_adj = ln_y - 0.50 * ln_b
        X = np.column_stack([ones, ln_t])
        res = _ols_fit_with_ci(X, y_adj, ("c0", "p"))
        c0 = res["params"]["c0"]["value"]
        alpha_b = 0.50
        p_val = res["params"]["p"]["value"]
        q_val = 0.0
    elif family == "delphi":
        y_adj = ln_y - (0.50 * ln_b - 0.30 * ln_t)
        X = ones[:, None]
        res = _ols_fit_with_ci(X, y_adj, ("c0",))
        c0 = res["params"]["c0"]["value"]
        alpha_b = 0.50
        p_val = -0.30
        q_val = 0.0
    elif family == "mochi":
        y_adj = ln_y - (0.50 * ln_b - 0.346 * ln_t - 0.345 * ln_d)
        X = ones[:, None]
        res = _ols_fit_with_ci(X, y_adj, ("c0",))
        c0 = res["params"]["c0"]["value"]
        alpha_b = 0.50
        p_val = -0.346
        q_val = -0.345
    elif family == "active_629_refit_c0":
        y_adj = ln_y - (0.50 * ln_b - 0.50 * ln_t)
        X = ones[:, None]
        res = _ols_fit_with_ci(X, y_adj, ("c0",))
        c0 = res["params"]["c0"]["value"]
        alpha_b = 0.50
        p_val = -0.50
        q_val = 0.0
    elif family == "active_629_fixed":
        heuristic = baseline_658_heuristic()
        c0 = math.log(heuristic.lr_coeff)
        alpha_b = heuristic.lr_tpb_exp
        p_val = heuristic.lr_tokens_exp
        q_val = heuristic.lr_dim_exp
        pred = c0 + alpha_b * ln_b + p_val * ln_t + q_val * ln_d
        resid = ln_y - pred
        rss = float(np.sum(resid**2))
        n = len(rows)
        rmse_log = float(math.sqrt(rss / n))
        res = {
            "n": n,
            "k": 0,
            "dof": n,
            "params": {},
            "beta": [],
            "cov": [],
            "rss": rss,
            "rmse_log": rmse_log,
            "rmse_pct": float((math.exp(rmse_log) - 1.0) * 100.0),
            "r2": float(1.0 - rss / np.sum((ln_y - np.mean(ln_y)) ** 2))
            if np.sum((ln_y - np.mean(ln_y)) ** 2) > 0
            else 1.0,
            "bic": float(n * math.log(max(rss / n, 1e-30))),
            "y_hat": [float(v) for v in pred],
            "residuals": [float(v) for v in resid],
        }
    else:
        raise ValueError(f"Unknown scaling family {family!r}")

    # Normalize y_hat, residuals, and R^2 uniformly onto the ln(eta*) scale across all 7 families.
    y_hat_ln = c0 + alpha_b * ln_b + p_val * ln_t + q_val * ln_d
    resid_ln = ln_y - y_hat_ln
    rss_ln = float(np.sum(resid_ln**2))
    ss_tot_ln = float(np.sum((ln_y - np.mean(ln_y)) ** 2))
    res["y_hat"] = [float(v) for v in y_hat_ln]
    res["residuals"] = [float(v) for v in resid_ln]
    res["rss"] = rss_ln
    res["r2"] = float(1.0 - rss_ln / ss_tot_ln) if ss_tot_ln > 0 else 1.0
    res["family"] = family
    res["scaling_heuristic_params"] = {
        "lr_coeff": float(math.exp(c0)),
        "lr_tpb_exp": float(alpha_b),
        "lr_tokens_exp": float(p_val),
        "lr_dim_exp": float(q_val),
    }
    return res


def predict_ln_lr(
    fit: dict[str, Any], *, tokens_per_batch: float, tokens: float, hidden_size: int
) -> float:
    """Predict ln(muonh_lr) from a fitted scaling rule."""
    sp = fit["scaling_heuristic_params"]
    return (
        math.log(sp["lr_coeff"])
        + sp["lr_tpb_exp"] * math.log(tokens_per_batch)
        + sp["lr_tokens_exp"] * math.log(tokens)
        + sp["lr_dim_exp"] * math.log(hidden_size)
    )


def predict_with_ci(
    fit: dict[str, Any],
    *,
    tokens_per_batch: float,
    tokens: float,
    hidden_size: int,
) -> dict[str, float]:
    """Predict muonh_lr and 95% confidence interval for OLS scaling fits."""
    ln_pred = predict_ln_lr(
        fit, tokens_per_batch=tokens_per_batch, tokens=tokens, hidden_size=hidden_size
    )
    family = fit["family"]
    cov = np.array(fit.get("cov", []), dtype=np.float64)
    dof = int(fit.get("dof", 0))
    if cov.size == 0 or dof <= 0:
        lr_val = math.exp(ln_pred)
        return {"lr": lr_val, "ci95_low": lr_val, "ci95_high": lr_val, "se_log": 0.0}

    ln_b = math.log(tokens_per_batch)
    ln_t = math.log(tokens)
    ln_d = math.log(hidden_size)
    if family == "free_4p":
        x_vec = np.array([1.0, ln_b, ln_t, ln_d], dtype=np.float64)
    elif family == "free_3p":
        x_vec = np.array([1.0, ln_t, ln_d], dtype=np.float64)
    elif family == "complete_d_q0":
        x_vec = np.array([1.0, ln_t], dtype=np.float64)
    else:
        x_vec = np.array([1.0], dtype=np.float64)

    var_pred = float(x_vec @ cov @ x_vec)
    se_pred = math.sqrt(max(var_pred, 0.0))
    t_crit = float(stats.t.ppf(0.975, df=dof))
    return {
        "lr": float(math.exp(ln_pred)),
        "ci95_low": float(math.exp(ln_pred - t_crit * se_pred)),
        "ci95_high": float(math.exp(ln_pred + t_crit * se_pred)),
        "se_log": se_pred,
    }


def _score_family_on_rows(
    fit: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, float]:
    errs = np.array(
        [
            predict_ln_lr(
                fit,
                tokens_per_batch=r["tokens_per_batch"],
                tokens=r["tokens"],
                hidden_size=r["hidden_size"],
            )
            - r["ln_lr_star"]
            for r in rows
        ],
        dtype=np.float64,
    )
    regrets = np.array(
        [r["curvature_mnat"] * (float(errs[i]) ** 2) for i, r in enumerate(rows)],
        dtype=np.float64,
    )
    rmse_log = float(math.sqrt(float(np.mean(errs**2))))
    return {
        "rmse_log": rmse_log,
        "rmse_pct": float((math.exp(rmse_log) - 1.0) * 100.0),
        "max_abs_log_err": float(np.max(np.abs(errs))),
        "max_rel_err_pct": float((math.exp(float(np.max(np.abs(errs)))) - 1.0) * 100.0),
        "worst_case_regret_mnat": float(np.max(regrets)),
        "mean_regret_mnat": float(np.mean(regrets)),
    }


def analyze_scaling_for_metric(
    cell_bowls: dict[str, dict[str, Any]],
    *,
    metric: str,
) -> dict[str, Any]:
    """Run 4p/3p regressions, width-term decision bar, sensitivities, and prior-rule benchmark."""
    rows = _build_cell_regression_rows(cell_bowls, metric=metric)
    if len(rows) < 5:
        return {"ok": False, "metric": metric, "n_cells": len(rows)}

    train_rows = [r for r in rows if not r["is_held_out_width"]]
    held_out_rows = [r for r in rows if r["is_held_out_width"]]

    families = (
        "free_4p",
        "free_3p",
        "complete_d_q0",
        "delphi",
        "mochi",
        "active_629_refit_c0",
        "active_629_fixed",
    )
    heuristic = baseline_658_heuristic()
    hero_rec_by_d = {
        d: heuristic.recommend(hidden_size=d, tokens=HERO_TOKENS, seq_len=DEFAULT_SEQ_LEN)
        for d in HERO_WIDTHS
    }

    benchmarks: dict[str, dict[str, Any]] = {}
    for fam in families:
        full_fit = _fit_power_law_family(rows, family=fam)
        all_score = _score_family_on_rows(full_fit, rows)

        lwo_score: dict[str, float] | None = None
        if len(train_rows) >= 5 and held_out_rows:
            train_fit = _fit_power_law_family(train_rows, family=fam)
            lwo_score = _score_family_on_rows(train_fit, held_out_rows)

        hero_preds: dict[str, dict[str, float]] = {}
        for d in HERO_WIDTHS:
            tc = hero_rec_by_d[d].train_config
            pred_ci = predict_with_ci(
                full_fit,
                tokens_per_batch=tc.tokens_per_batch,
                tokens=HERO_TOKENS,
                hidden_size=d,
            )
            base_lr = tc.muonh_lr
            hero_preds[str(d)] = {
                **pred_ci,
                "active_rule_lr": base_lr,
                "ratio_vs_active": pred_ci["lr"] / base_lr,
                "ratio_ci95_low": pred_ci["ci95_low"] / base_lr,
                "ratio_ci95_high": pred_ci["ci95_high"] / base_lr,
            }

        benchmarks[fam] = {
            **full_fit,
            "all_cells_score": all_score,
            "leave_widest_out_1024_score": lwo_score,
            "hero_1e22_predictions": hero_preds,
        }

    best_bic = min(b["bic"] for b in benchmarks.values())
    for b in benchmarks.values():
        b["delta_bic"] = float(b["bic"] - best_bic)

    # Width-term decision bar (using 3p alpha_B=0.50 as canonical and reporting 4p alongside)
    d_mid_cells = float(math.exp(float(np.mean([math.log(r["hidden_size"]) for r in rows]))))
    unique_widths = sorted({int(r["hidden_size"]) for r in rows})
    d_mid_unique = float(math.exp(float(np.mean([math.log(d) for d in unique_widths]))))
    fit_3p = benchmarks["free_3p"]
    fit_q0 = benchmarks["complete_d_q0"]
    q_info = fit_3p["params"]["q"]
    q_val = q_info["value"]
    ci_excludes_zero = bool(q_info["ci95_low"] > 0.0 or q_info["ci95_high"] < 0.0)
    shift_1280 = float((1280.0 / d_mid_unique) ** q_val - 1.0)
    shift_2048 = float((2048.0 / d_mid_unique) ** q_val - 1.0)
    shift_cells_1280 = float((1280.0 / d_mid_cells) ** q_val - 1.0)
    shift_cells_2048 = float((2048.0 / d_mid_cells) ** q_val - 1.0)
    hero_shift_exceeds_20pct = bool(max(abs(shift_1280), abs(shift_2048)) > HERO_INDIFFERENCE_REL)
    lwo_3p = fit_3p["leave_widest_out_1024_score"]
    lwo_q0 = fit_q0["leave_widest_out_1024_score"]
    improves_1024 = bool(
        lwo_3p is not None and lwo_q0 is not None and lwo_3p["rmse_log"] < lwo_q0["rmse_log"]
    )
    width_decision = {
        "d_midpoint_geom": d_mid_unique,
        "d_midpoint_unique_widths_geom": d_mid_unique,
        "d_midpoint_cells_geom": d_mid_cells,
        "q_3p": q_info,
        "q_4p": benchmarks["free_4p"]["params"]["q"],
        "alpha_B_4p": benchmarks["free_4p"]["params"]["alpha_B"],
        "ci95_excludes_zero": ci_excludes_zero,
        "hero_shift_d1280_rel": shift_1280,
        "hero_shift_d2048_rel": shift_2048,
        "hero_shift_cells_geom_d1280_rel": shift_cells_1280,
        "hero_shift_cells_geom_d2048_rel": shift_cells_2048,
        "hero_shift_exceeds_20pct": hero_shift_exceeds_20pct,
        "lwo_1024_rmse_log_with_q": lwo_3p["rmse_log"] if lwo_3p else None,
        "lwo_1024_rmse_log_q0": lwo_q0["rmse_log"] if lwo_q0 else None,
        "improves_held_out_1024": improves_1024,
        "keep_nonzero_q": bool(ci_excludes_zero and hero_shift_exceeds_20pct and improves_1024),
    }

    # Sensitivity checks: drop d=384, (ln T)(ln d) interaction, drop D/N_total < 10
    sensitivities: dict[str, Any] = {}
    rows_no_384 = [r for r in rows if r["hidden_size"] != 384]
    if len(rows_no_384) >= 5:
        sensitivities["drop_width_384"] = {
            "n_cells": len(rows_no_384),
            "free_3p": _fit_power_law_family(rows_no_384, family="free_3p"),
            "free_4p": _fit_power_law_family(rows_no_384, family="free_4p"),
        }

    rows_dn_ge10 = [r for r in rows if r["tokens_per_total_param"] >= UNDERPLAYED_DN_THRESHOLD]
    if len(rows_dn_ge10) >= 5:
        sensitivities["drop_dn_lt_10"] = {
            "n_cells": len(rows_dn_ge10),
            "dropped_cells": [
                r["cell_id"] for r in rows if r["tokens_per_total_param"] < UNDERPLAYED_DN_THRESHOLD
            ],
            "free_3p": _fit_power_law_family(rows_dn_ge10, family="free_3p"),
            "free_4p": _fit_power_law_family(rows_dn_ge10, family="free_4p"),
        }

    # Centered (ln T)(ln d) interaction check
    ln_y = np.array([r["ln_lr_star"] for r in rows], dtype=np.float64)
    ln_b = np.array([math.log(r["tokens_per_batch"]) for r in rows], dtype=np.float64)
    ln_t = np.array([math.log(r["tokens"]) for r in rows], dtype=np.float64)
    ln_d = np.array([math.log(r["hidden_size"]) for r in rows], dtype=np.float64)
    lt_c = ln_t - float(np.mean(ln_t))
    ld_c = ln_d - float(np.mean(ln_d))
    X_int = np.column_stack([np.ones_like(ln_y), lt_c, ld_c, lt_c * ld_c])
    sensitivities["lnT_lnd_interaction"] = _ols_fit_with_ci(
        X_int, ln_y - 0.50 * ln_b, ("c0_centered", "p", "q", "gamma_lnT_lnd")
    )
    if len(rows) >= 6:
        lb_c = ln_b - float(np.mean(ln_b))
        X_int_4p = np.column_stack([np.ones_like(ln_y), lb_c, lt_c, ld_c, lt_c * ld_c])
        sensitivities["lnT_lnd_interaction_4p"] = _ols_fit_with_ci(
            X_int_4p, ln_y, ("c0_centered", "alpha_B", "p", "q", "gamma_lnT_lnd")
        )

    return {
        "ok": True,
        "metric": metric,
        "n_cells": len(rows),
        "cell_optima": rows,
        "benchmarks": benchmarks,
        "width_decision": width_decision,
        "sensitivities": sensitivities,
    }


def _analyze_wsm_branches(
    receipts: list[dict[str, Any]],
    cell_bowls: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    by_id = {str(r["run_id"]): r for r in receipts if r.get("status") == "completed"}
    wsm_runs = [r for r in by_id.values() if r.get("run_kind") == RunKind.WSM_BRANCH.value]
    pairs: list[dict[str, Any]] = []
    by_cell_metric: dict[str, dict[str, list[BowlPoint]]] = {}

    for wsm in sorted(wsm_runs, key=lambda r: (r["cell_id"], float(r["spec"]["lr_multiplier"]))):
        sp = wsm["spec"]
        parent_id = str(sp.get("parent_run_id", ""))
        parent = by_id.get(parent_id)
        if parent is None:
            continue
        wsm_val = wsm.get("final_wsm_val", {})
        wsd_val = parent.get("final_val", {})
        pair_entry: dict[str, Any] = {
            "wsm_run_id": wsm["run_id"],
            "wsd_run_id": parent_id,
            "cell_id": sp["cell_id"],
            "hidden_size": int(sp["hidden_size"]),
            "tokens": float(sp["tokens"]),
            "lr_multiplier": float(sp["lr_multiplier"]),
            "muonh_lr": float(sp["muonh_lr"]),
            "metrics": {},
        }
        for m in VAL_METRICS:
            suffix = m.split("/", 1)[1]
            wsm_key = f"val_wsm/{WSM_MERGE_WINDOW_NAME}/{suffix}"
            v_wsm = wsm_val.get(wsm_key)
            v_wsd = wsd_val.get(m)
            if _is_finite_real(v_wsm) and _is_finite_real(v_wsd):
                pair_entry["metrics"][m] = {
                    "wsm_loss": float(v_wsm),
                    "wsd_loss": float(v_wsd),
                    "wsm_minus_wsd_mnat": (float(v_wsm) - float(v_wsd)) * 1000.0,
                }
                by_cell_metric.setdefault(sp["cell_id"], {}).setdefault(m, []).append(
                    BowlPoint(
                        run_id=str(wsm["run_id"]),
                        lr_multiplier=float(sp["lr_multiplier"]),
                        muonh_lr=float(sp["muonh_lr"]),
                        loss=float(v_wsm),
                    )
                )
        pairs.append(pair_entry)

    cell_summaries: dict[str, dict[str, Any]] = {}
    for cell_id, m_map in sorted(by_cell_metric.items()):
        cell_summaries[cell_id] = {}
        for m, pts in m_map.items():
            wsm_bowl = fit_quadratic_bowl(pts, min_points=3)
            wsd_bowl = cell_bowls.get(cell_id, {}).get(m, {})
            summary: dict[str, Any] = {"wsm_bowl": wsm_bowl}
            if wsm_bowl.get("ok") and wsd_bowl.get("ok"):
                summary["wsm_to_wsd_lr_ratio"] = float(wsm_bowl["lr_star"] / wsd_bowl["lr_star"])
                summary["wsm_minus_wsd_min_loss_mnat"] = float(
                    (wsm_bowl["min_loss"] - wsd_bowl["min_loss"]) * 1000.0
                )
            cell_summaries[cell_id][m] = summary

    return {"pairs": pairs, "by_cell": cell_summaries}


def _analyze_adam_ratio(
    receipts: list[dict[str, Any]],
    cell_bowls: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    adam_runs = [
        r
        for r in receipts
        if r.get("status") == "completed" and r.get("run_kind") == RunKind.ADAM_RATIO.value
    ]
    baseline_bowls = cell_bowls.get(ADAM_RATIO_CELL_ID, {})
    entries: list[dict[str, Any]] = []
    for run in sorted(adam_runs, key=lambda r: float(r["spec"]["adam_ratio_multiplier"])):
        sp = run["spec"]
        fv = run.get("final_val", {})
        muon_lr = float(sp["muonh_lr"])
        ln_lr = math.log(muon_lr)
        m_out: dict[str, Any] = {}
        for m in VAL_METRICS:
            loss = fv.get(m)
            if not _is_finite_real(loss):
                continue
            bowl = baseline_bowls.get(m, {})
            base_loss = None
            if bowl.get("ok") and "poly_centered" in bowl:
                pc = bowl["poly_centered"]
                dx = ln_lr - float(pc["x_mean"])
                base_loss = float(pc["a"] * dx * dx + pc["b"] * dx + pc["c"])
            m_out[m] = {
                "loss": float(loss),
                "baseline_1x_bowl_loss": base_loss,
                "delta_vs_1x_mnat": (
                    (float(loss) - base_loss) * 1000.0 if base_loss is not None else None
                ),
            }
        entries.append(
            {
                "run_id": run["run_id"],
                "cell_id": sp["cell_id"],
                "adam_ratio_multiplier": float(sp["adam_ratio_multiplier"]),
                "muonh_lr": muon_lr,
                "adam_lr": float(sp["adam_lr"]),
                "metrics": m_out,
            }
        )
    return {"cell_id": ADAM_RATIO_CELL_ID, "runs": entries}


def _analyze_diagnostics_and_stability(
    receipts: list[dict[str, Any]],
    cell_bowls: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Correlate #652 passive LR diagnostics across bowls and audit residual_rms."""
    diag_rows: list[dict[str, Any]] = []
    rms_by_cell: dict[str, list[dict[str, Any]]] = {}

    for rec in receipts:
        if rec.get("status") != "completed":
            continue
        rk = str(rec.get("run_kind", ""))
        if rk not in (
            RunKind.CORE_WSD.value,
            RunKind.ORTHO_B_WSD.value,
            RunKind.BOUNDARY_EXT.value,
        ):
            continue
        sp = rec["spec"]
        cid = str(sp["cell_id"])
        tel = rec.get("telemetry", {})
        rms_entry = {
            "run_id": rec["run_id"],
            "lr_multiplier": float(sp["lr_multiplier"]),
            "tail_activations_residual_rms": tel.get("tail_activations_residual_rms"),
            "max_activations_residual_rms": tel.get("max_activations_residual_rms"),
            "tail_moe_bias_std": tel.get("tail_moe_bias_std"),
        }
        rms_by_cell.setdefault(cid, []).append(rms_entry)

        bowl = cell_bowls.get(cid, {}).get("val/novel_loss", {})
        lr_diag = tel.get("lr_diagnostic") or {}
        fv = rec.get("final_val", {})
        if (
            bowl.get("ok")
            and _is_finite_real(lr_diag.get("reproj_loss_penalty"))
            and _is_finite_real(lr_diag.get("norm_shrinkage"))
            and _is_finite_real(fv.get("val/novel_loss"))
        ):
            diag_rows.append(
                {
                    "run_id": rec["run_id"],
                    "cell_id": cid,
                    "ln_lr_rel_opt": math.log(float(sp["muonh_lr"]) / float(bowl["lr_star"])),
                    "excess_novel_mnat": (float(fv["val/novel_loss"]) - float(bowl["min_loss"]))
                    * 1000.0,
                    "reproj_loss_penalty_mnat": float(lr_diag["reproj_loss_penalty"]) * 1000.0,
                    "norm_shrinkage": float(lr_diag["norm_shrinkage"]),
                }
            )

    def _corr_pair(xs: list[float], ys: list[float]) -> dict[str, float | None]:
        if len(xs) < 3:
            return {"pearson_r": None, "pearson_p": None, "spearman_r": None, "spearman_p": None}
        pr, pp = stats.pearsonr(xs, ys)
        sr, sp_p = stats.spearmanr(xs, ys)
        return {
            "pearson_r": float(pr) if math.isfinite(float(pr)) else None,
            "pearson_p": float(pp) if math.isfinite(float(pp)) else None,
            "spearman_r": float(sr) if math.isfinite(float(sr)) else None,
            "spearman_p": float(sp_p) if math.isfinite(float(sp_p)) else None,
        }

    ln_rel = [r["ln_lr_rel_opt"] for r in diag_rows]
    exc = [r["excess_novel_mnat"] for r in diag_rows]
    reproj = [r["reproj_loss_penalty_mnat"] for r in diag_rows]
    shrink = [r["norm_shrinkage"] for r in diag_rows]

    return {
        "n_diagnostic_runs": len(diag_rows),
        "reproj_vs_ln_lr_rel_opt": _corr_pair(reproj, ln_rel),
        "reproj_vs_excess_novel_mnat": _corr_pair(reproj, exc),
        "shrinkage_vs_ln_lr_rel_opt": _corr_pair(shrink, ln_rel),
        "shrinkage_vs_excess_novel_mnat": _corr_pair(shrink, exc),
        "reproj_vs_shrinkage": _corr_pair(reproj, shrink),
        "diagnostic_runs": diag_rows,
        "stability_by_cell": rms_by_cell,
    }


def analyze_sweep(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    """Run full Issue #659 analysis from completed run receipts."""
    wsd_kinds = {
        RunKind.CORE_WSD.value,
        RunKind.ORTHO_B_WSD.value,
        RunKind.BOUNDARY_EXT.value,
    }
    by_cell_metric: dict[str, dict[str, list[BowlPoint]]] = {}
    excluded_runs: list[dict[str, Any]] = []

    for rec in receipts:
        if rec.get("is_smoke"):
            continue
        rk = str(rec.get("run_kind", ""))
        if rk not in wsd_kinds:
            continue
        if rec.get("status") != "completed":
            excluded_runs.append(
                {
                    "run_id": rec.get("run_id"),
                    "cell_id": rec.get("cell_id"),
                    "status": rec.get("status"),
                    "reason": rec.get("reason"),
                }
            )
            continue
        sp = rec["spec"]
        fv = rec.get("final_val", {})
        tel = rec.get("telemetry", {})
        lr_diag = tel.get("lr_diagnostic") or {}
        cid = str(sp["cell_id"])
        for m in VAL_METRICS:
            val = fv.get(m)
            if _is_finite_real(val):
                by_cell_metric.setdefault(cid, {}).setdefault(m, []).append(
                    BowlPoint(
                        run_id=str(rec["run_id"]),
                        lr_multiplier=float(sp["lr_multiplier"]),
                        muonh_lr=float(sp["muonh_lr"]),
                        loss=float(val),
                        reproj_loss_penalty=(
                            float(lr_diag["reproj_loss_penalty"])
                            if _is_finite_real(lr_diag.get("reproj_loss_penalty"))
                            else None
                        ),
                        norm_shrinkage=(
                            float(lr_diag["norm_shrinkage"])
                            if _is_finite_real(lr_diag.get("norm_shrinkage"))
                            else None
                        ),
                        tail_residual_rms=(
                            float(tel["tail_activations_residual_rms"])
                            if _is_finite_real(tel.get("tail_activations_residual_rms"))
                            else None
                        ),
                        max_residual_rms=(
                            float(tel["max_activations_residual_rms"])
                            if _is_finite_real(tel.get("max_activations_residual_rms"))
                            else None
                        ),
                        tail_moe_bias_std=(
                            float(tel["tail_moe_bias_std"])
                            if _is_finite_real(tel.get("tail_moe_bias_std"))
                            else None
                        ),
                    )
                )

    cell_bowls: dict[str, dict[str, Any]] = {}
    boundary_extensions_needed: list[dict[str, str]] = []
    homol_vs_novel: list[dict[str, Any]] = []

    for cell in PRODUCTION_CELLS:
        cid = cell.cell_id
        cell_bowls[cid] = {}
        for m in VAL_METRICS:
            pts = by_cell_metric.get(cid, {}).get(m, [])
            cell_bowls[cid][m] = fit_quadratic_bowl(pts)

        nov_b = cell_bowls[cid].get("val/novel_loss", {})
        all_b = cell_bowls[cid].get("val/loss", {})
        hom_b = cell_bowls[cid].get("val/homologous_loss", {})
        for primary_m, b in (("val/novel_loss", nov_b), ("val/loss", all_b)):
            if b.get("ok") and b.get("needs_boundary_extension"):
                boundary_extensions_needed.append(
                    {
                        "cell_id": cid,
                        "metric": primary_m,
                        "direction": str(b["needs_boundary_extension"]),
                    }
                )
        if nov_b.get("ok") and hom_b.get("ok"):
            rec_h = baseline_658_heuristic().recommend(
                hidden_size=cell.hidden_size,
                tokens=cell.tokens,
                batch_size=cell.batch_size_override,
            )
            dn = cell.tokens / rec_h.flop_breakdown.census.total_params
            homol_vs_novel.append(
                {
                    "cell_id": cid,
                    "tokens_per_total_param": float(dn),
                    "novel_lr_star": float(nov_b["lr_star"]),
                    "homologous_lr_star": float(hom_b["lr_star"]),
                    "homol_to_novel_ratio": float(hom_b["lr_star"] / nov_b["lr_star"]),
                    "ln_homol_minus_ln_novel": float(math.log(hom_b["lr_star"] / nov_b["lr_star"])),
                }
            )

    dn_divergence: dict[str, Any] = {"cells": homol_vs_novel}
    if len(homol_vs_novel) >= 3:
        xs = [math.log(x["tokens_per_total_param"]) for x in homol_vs_novel]
        ys = [x["ln_homol_minus_ln_novel"] for x in homol_vs_novel]
        sr, sp = stats.spearmanr(xs, ys)
        pr, pp = stats.pearsonr(xs, ys)
        dn_divergence["spearman_r"] = float(sr) if math.isfinite(float(sr)) else None
        dn_divergence["spearman_p"] = float(sp) if math.isfinite(float(sp)) else None
        dn_divergence["pearson_r"] = float(pr) if math.isfinite(float(pr)) else None
        dn_divergence["pearson_p"] = float(pp) if math.isfinite(float(pp)) else None
        dn_divergence["max_abs_shift_pct"] = float(
            max(abs(x["homol_to_novel_ratio"] - 1.0) * 100.0 for x in homol_vs_novel)
        )

    scaling_fits = {m: analyze_scaling_for_metric(cell_bowls, metric=m) for m in VAL_METRICS}
    wsm_analysis = _analyze_wsm_branches(receipts, cell_bowls)
    adam_ratio_analysis = _analyze_adam_ratio(receipts, cell_bowls)
    diag_analysis = _analyze_diagnostics_and_stability(receipts, cell_bowls)

    total_gpu_h = sum(
        float(r.get("gpu_hours", 0.0))
        for r in receipts
        if not r.get("is_smoke") and _is_finite_real(r.get("gpu_hours"))
    )

    return {
        "n_receipts": len([r for r in receipts if not r.get("is_smoke")]),
        "total_gpu_hours": total_gpu_h,
        "excluded_runs": excluded_runs,
        "boundary_extensions_needed": boundary_extensions_needed,
        "cell_bowls": cell_bowls,
        "homologous_vs_novel_dn_check": dn_divergence,
        "scaling_fits": scaling_fits,
        "wsm_vs_wsd": wsm_analysis,
        "adam_ratio": adam_ratio_analysis,
        "diagnostics_and_stability": diag_analysis,
    }


def load_receipts_from_dir(receipts_dir: Path) -> list[dict[str, Any]]:
    receipts: list[dict[str, Any]] = []
    for path in sorted(receipts_dir.glob("*.json")):
        receipts.append(dict(json.loads(path.read_text(encoding="utf-8"))))
    return receipts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze completed Issue #659 sweep receipts")
    parser.add_argument("--receipts-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)
    receipts = load_receipts_from_dir(args.receipts_dir)
    report = analyze_sweep(receipts)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Analyzed {report['n_receipts']} receipts -> {args.out_json} "
        f"(boundary_extensions={len(report['boundary_extensions_needed'])})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
