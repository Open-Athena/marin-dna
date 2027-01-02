"""Statistical IsoFLOPs analysis, pilot comparison, covariate diagnostics, and 1e22 projections."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from marin_dna.models.bimamba_moe.flops import compute_flops
from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic
from marin_dna.models.bimamba_moe.spec import (
    BiMamba2MoeSpec,
    default_initializer_range,
    default_moe_intermediate_size,
    default_num_layers,
)
from marin_dna.training.validation_config import BIOLOGICAL_DOMAINS
from scipy import stats

from reference_isoflops.spec import (
    BUDGET_BY_LABEL,
    MIN_ALLOWED_WIDTH_3E19,
    PRODUCTION_BUDGETS,
    SINGLE_EPOCH_MAX_TOKENS,
    WIDTH_STRIDE,
)

# Historical #643 WSM + bf16 seed-noise baselines (nats), explicitly carried forward as historical.
HISTORICAL_SEED_SD_VAL_LOSS = 0.00061
HISTORICAL_SEED_SD_NOVEL_POOLED = 0.00080
HISTORICAL_GPU_NONDET_SD = 0.00045
HERO_TARGET_FLOPS = 1.0e22

# #660 LR calibration box boundaries.
LR_BOX_MIN_WIDTH = 384
LR_BOX_MAX_WIDTH = 1024
LR_BOX_MIN_TOKENS = 8.0e9
LR_BOX_MAX_TOKENS = 256.0e9

LOW_STEP_WATCH: dict[str, frozenset[int]] = {
    "1e18": frozenset({576, 640}),
    "3e18": frozenset(),
    "1e19": frozenset({704}),
    "3e19": frozenset(),
}

HEADLINE_METRICS: tuple[str, ...] = (
    "val/loss",
    "val/novel_loss",
    "val/domain_loss",
    "val/homologous_loss",
    "val/10to1/tier/novel/pooled_loss",
)


@dataclass(frozen=True)
class ParabolaFit:
    """Quadratic IsoFLOP fit L(x) = a x^2 + b x + c in x = log10(realized_tokens)."""

    budget_label: str
    target_flops: float
    metric: str
    n_points: int
    dof: int
    widths: tuple[int, ...]
    realized_tokens: tuple[float, ...]
    losses: tuple[float, ...]
    coeff_a: float
    coeff_b: float
    coeff_c: float
    is_convex: bool
    log10_d_opt: float
    d_opt_tokens: float
    l_opt: float
    rss: float
    rmse_mnat: float
    dof_adj_residual_sd_mnat: float
    residuals_mnat: tuple[float, ...]
    discrete_min_width: int
    discrete_min_loss: float
    vertex_interior: bool
    discrete_min_interior: bool
    endpoint_trigger_side: str | None


def fit_isoflop_parabola(
    *,
    budget_label: str,
    target_flops: float,
    metric: str,
    widths: list[int],
    realized_tokens: list[float],
    losses: list[float],
) -> ParabolaFit:
    """Fit L(x) = a x^2 + b x + c in x = log10(realized_tokens) and compute dof-adjusted scatter."""
    if len(widths) < 4:
        raise ValueError(f"Need >= 4 points for dof-adjusted parabola fit, got {len(widths)}")
    order = sorted(range(len(widths)), key=lambda i: widths[i])
    w_arr = [int(widths[i]) for i in order]
    t_arr = [float(realized_tokens[i]) for i in order]
    y_arr = [float(losses[i]) for i in order]

    x = np.log10(np.asarray(t_arr, dtype=np.float64))
    y = np.asarray(y_arr, dtype=np.float64)
    a, b, c = (float(v) for v in np.polyfit(x, y, 2))
    y_hat = a * x**2 + b * x + c
    resid = y - y_hat
    rss = float(np.sum(resid**2))
    n = len(w_arr)
    dof = n - 3
    rmse_mnat = float(math.sqrt(rss / n) * 1e3)
    dof_sd_mnat = float(math.sqrt(rss / dof) * 1e3)

    is_convex = a > 0.0
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    if is_convex:
        x_opt = -b / (2.0 * a)
        l_opt = c - (b**2) / (4.0 * a)
    else:
        min_idx = int(np.argmin(y))
        x_opt = float(x[min_idx])
        l_opt = float(y[min_idx])

    d_opt = float(10.0**x_opt)
    best_i = int(np.argmin(y))
    disc_min_w = w_arr[best_i]
    disc_min_l = y_arr[best_i]

    vertex_interior = is_convex and (x_min < x_opt < x_max)
    disc_interior = w_arr[0] < disc_min_w < w_arr[-1]

    # Narrowest width corresponds to highest token count (x_max); widest corresponds to x_min.
    trigger: str | None = None
    if disc_min_w == w_arr[0] or (is_convex and x_opt >= x_max):
        trigger = "low"
    elif disc_min_w == w_arr[-1] or (is_convex and x_opt <= x_min):
        trigger = "high"

    return ParabolaFit(
        budget_label=budget_label,
        target_flops=float(target_flops),
        metric=metric,
        n_points=n,
        dof=dof,
        widths=tuple(w_arr),
        realized_tokens=tuple(t_arr),
        losses=tuple(y_arr),
        coeff_a=a,
        coeff_b=b,
        coeff_c=c,
        is_convex=is_convex,
        log10_d_opt=float(x_opt),
        d_opt_tokens=d_opt,
        l_opt=float(l_opt),
        rss=rss,
        rmse_mnat=rmse_mnat,
        dof_adj_residual_sd_mnat=dof_sd_mnat,
        residuals_mnat=tuple(float(r * 1e3) for r in resid),
        discrete_min_width=disc_min_w,
        discrete_min_loss=disc_min_l,
        vertex_interior=vertex_interior,
        discrete_min_interior=disc_interior,
        endpoint_trigger_side=trigger,
    )


def recommend_endpoint_extensions(
    fits_by_budget: dict[str, dict[str, ParabolaFit]],
    *,
    trigger_metrics: tuple[str, ...] = ("val/loss", "val/novel_loss"),
) -> list[dict[str, Any]]:
    """Check whether any budget triggers an eligible adjacent stride-64 endpoint extension."""
    heuristic = ScalingHeuristic()
    recommendations: list[dict[str, Any]] = []
    for budget in PRODUCTION_BUDGETS:
        b_fits = fits_by_budget.get(budget.label, {})
        sides_triggered: dict[str, list[str]] = {}
        for metric in trigger_metrics:
            fit = b_fits.get(metric)
            if fit is None or fit.endpoint_trigger_side is None:
                continue
            sides_triggered.setdefault(fit.endpoint_trigger_side, []).append(metric)

        for side, metrics in sorted(sides_triggered.items()):
            cand_w = (
                budget.widths[0] - WIDTH_STRIDE
                if side == "low"
                else budget.widths[-1] + WIDTH_STRIDE
            )
            eligible = True
            reason = "eligible"
            realized_b = None
            if cand_w < WIDTH_STRIDE:
                eligible = False
                reason = "invalid_width"
            elif budget.label == "3e19" and cand_w < MIN_ALLOWED_WIDTH_3E19:
                eligible = False
                reason = "forbidden_3e19_below_448"
            else:
                rec = heuristic.recommend(hidden_size=cand_w, target_flops=budget.target_flops)
                realized = (
                    rec.train_config.num_steps
                    * rec.train_config.batch_size
                    * rec.train_config.seq_len
                )
                realized_b = realized / 1e9
                if realized > int(SINGLE_EPOCH_MAX_TOKENS):
                    eligible = False
                    reason = "exceeds_300b_single_epoch"
            recommendations.append(
                {
                    "budget_label": budget.label,
                    "side": side,
                    "candidate_width": cand_w,
                    "triggered_by": metrics,
                    "eligible": eligible,
                    "reason": reason,
                    "candidate_realized_tokens_b": realized_b,
                }
            )
    return recommendations


def fit_power_law_tokens(
    budgets: list[float],
    d_opts: list[float],
) -> dict[str, float]:
    """Fit log10(D*(C)) = intercept + exponent * log10(C)."""
    x = np.log10(np.asarray(budgets, dtype=np.float64))
    y = np.log10(np.asarray(d_opts, dtype=np.float64))
    slope, intercept = (float(v) for v in np.polyfit(x, y, 1))
    pred = intercept + slope * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "exponent": slope,
        "log10_intercept": intercept,
        "coeff": float(10.0**intercept),
        "r2": float(r2),
    }


def predict_power_law_tokens(fit: dict[str, float], target_flops: float) -> float:
    return float(10.0 ** (fit["log10_intercept"] + fit["exponent"] * math.log10(target_flops)))


def fit_log_linear_loss(
    budgets: list[float],
    l_opts: list[float],
) -> dict[str, float]:
    """Fit L*(C) = a - b * log10(C)."""
    x = np.log10(np.asarray(budgets, dtype=np.float64))
    y = np.asarray(l_opts, dtype=np.float64)
    slope, intercept = (float(v) for v in np.polyfit(x, y, 1))
    pred = intercept + slope * x
    rmse_mnat = float(math.sqrt(float(np.mean((y - pred) ** 2))) * 1e3)
    return {
        "intercept_a": intercept,
        "slope_b": -slope,
        "slope_mnat_per_decade": -slope * 1e3,
        "rmse_mnat": rmse_mnat,
    }


def predict_log_linear_loss(fit: dict[str, float], target_flops: float) -> float:
    return float(fit["intercept_a"] - fit["slope_b"] * math.log10(target_flops))


def fit_power_law_loss(
    budgets: list[float],
    l_opts: list[float],
) -> dict[str, float]:
    """Fit pure power-law sensitivity L*(C) = A * C^(-alpha) via log-log OLS."""
    x = np.log10(np.asarray(budgets, dtype=np.float64))
    y = np.log10(np.asarray(l_opts, dtype=np.float64))
    slope, intercept = (float(v) for v in np.polyfit(x, y, 1))
    return {
        "alpha": -slope,
        "log10_coeff_A": intercept,
        "coeff_A": float(10.0**intercept),
    }


def predict_power_law_loss(fit: dict[str, float], target_flops: float) -> float:
    return float(10.0 ** (fit["log10_coeff_A"] - fit["alpha"] * math.log10(target_flops)))


def compute_odd64_parity_contrast(fits: list[ParabolaFit]) -> dict[str, Any]:
    """Test odd-64 (d % 128 == 64) vs even-128 (d % 128 == 0) residual contrast."""
    odd_res: list[float] = []
    even_res: list[float] = []
    for fit in fits:
        for w, r in zip(fit.widths, fit.residuals_mnat, strict=True):
            if w % 128 == 0:
                even_res.append(float(r))
            else:
                odd_res.append(float(r))
    odd_arr = np.asarray(odd_res, dtype=np.float64)
    even_arr = np.asarray(even_res, dtype=np.float64)
    t_res = stats.ttest_ind(odd_arr, even_arr, equal_var=False)
    return {
        "n_odd64": len(odd_res),
        "n_even128": len(even_res),
        "odd64_mean_mnat": float(np.mean(odd_arr)) if len(odd_arr) else None,
        "odd64_sd_mnat": float(np.std(odd_arr, ddof=1)) if len(odd_arr) > 1 else None,
        "even128_mean_mnat": float(np.mean(even_arr)) if len(even_arr) else None,
        "even128_sd_mnat": float(np.std(even_arr, ddof=1)) if len(even_arr) > 1 else None,
        "odd_minus_even_mnat": (
            float(np.mean(odd_arr) - np.mean(even_arr))
            if (len(odd_arr) and len(even_arr))
            else None
        ),
        "welch_t_stat": float(t_res.statistic) if len(odd_arr) > 1 and len(even_arr) > 1 else None,
        "welch_p_value": float(t_res.pvalue) if len(odd_arr) > 1 and len(even_arr) > 1 else None,
    }


def analyze_structural_covariates(
    *,
    fits_by_budget: dict[str, dict[str, ParabolaFit]],
    receipts: list[dict[str, Any]],
    metric: str = "val/loss",
) -> dict[str, Any]:
    """Break out d/L sawtooth, odd-64 after controlling for d/L, low-step clamps, and 1e19 B_crit cap."""
    by_key = {(str(r["budget_label"]), int(r["spec"]["hidden_size"])): r for r in receipts}
    rows: list[dict[str, Any]] = []
    for bl in ("1e18", "3e18", "1e19", "3e19"):
        fit = fits_by_budget.get(bl, {}).get(metric)
        if fit is None:
            continue
        for w, r_mnat in zip(fit.widths, fit.residuals_mnat, strict=True):
            rec = by_key.get((bl, w))
            if rec is None:
                continue
            s = rec["spec"]
            layers = int(s["num_hidden_layers"])
            rows.append(
                {
                    "budget": bl,
                    "width": w,
                    "layers": layers,
                    "d_over_l": float(w) / float(layers),
                    "is_odd64": 1.0 if (w % 128 == 64) else 0.0,
                    "is_low_step_watch": w in LOW_STEP_WATCH.get(bl, frozenset()),
                    "bcrit_capped": bool(s.get("bcrit_capped", False)),
                    "steps": int(s["total_steps"]),
                    "residual_mnat": float(r_mnat),
                }
            )
    if len(rows) < 6:
        return {}

    y = np.asarray([r["residual_mnat"] for r in rows], dtype=np.float64)
    dl = np.asarray([r["d_over_l"] for r in rows], dtype=np.float64)
    odd = np.asarray([r["is_odd64"] for r in rows], dtype=np.float64)
    n = len(rows)

    # 1. Univariate linear regression on d/L aspect ratio using parabola-adjusted eff_dof.
    lr_dl = stats.linregress(dl, y)
    y_after_dl = y - (lr_dl.intercept + lr_dl.slope * dl)
    # Effective remaining dof: sum(n_b - 3) minus 1 slope parameter for global d/L.
    total_parabola_dof = sum(
        fits_by_budget[bl][metric].dof
        for bl in ("1e18", "3e18", "1e19", "3e19")
        if bl in fits_by_budget and metric in fits_by_budget[bl]
    )
    eff_dof_dl = max(1, total_parabola_dof - 1)
    raw_dof_sd = math.sqrt(float(np.sum(y**2)) / max(1, total_parabola_dof))
    rss_dl = float(np.sum(y_after_dl**2))
    after_dl_dof_sd = math.sqrt(rss_dl / eff_dof_dl)
    sxx_dl = float(np.sum((dl - float(np.mean(dl))) ** 2))
    se_dl_uni = math.sqrt((rss_dl / eff_dof_dl) / sxx_dl) if sxx_dl > 0 else 0.0
    t_dl_uni = float(lr_dl.slope / se_dl_uni) if se_dl_uni > 0 else 0.0
    p_dl_uni = float(2.0 * stats.t.sf(abs(t_dl_uni), df=eff_dof_dl))

    # 2. Joint OLS: residual ~ intercept + beta_dl * (d/L) + beta_odd * is_odd64.
    X = np.column_stack([np.ones(n), dl, odd])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid_joint = y - X @ beta
    eff_dof_joint = max(1, total_parabola_dof - 2)
    s2 = float(np.sum(resid_joint**2)) / eff_dof_joint
    cov = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    t_dl = float(beta[1] / se[1]) if se[1] > 0 else 0.0
    t_odd = float(beta[2] / se[2]) if se[2] > 0 else 0.0
    p_dl = float(2.0 * stats.t.sf(abs(t_dl), df=eff_dof_joint))
    p_odd = float(2.0 * stats.t.sf(abs(t_odd), df=eff_dof_joint))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    joint_r2 = 1.0 - float(np.sum(resid_joint**2)) / ss_tot if ss_tot > 0 else 0.0
    after_joint_dof_sd = math.sqrt(float(np.sum(resid_joint**2)) / eff_dof_joint)

    # 3. Low-step watch runs vs others.
    ls_vals = [r["residual_mnat"] for r in rows if r["is_low_step_watch"]]
    non_ls_vals = [r["residual_mnat"] for r in rows if not r["is_low_step_watch"]]

    # 4. 1e19 B_crit cap transition (d=384,448 capped vs d=512..768 uncapped).
    r_1e19_cap = [r["residual_mnat"] for r in rows if r["budget"] == "1e19" and r["bcrit_capped"]]
    r_1e19_uncap = [
        r["residual_mnat"] for r in rows if r["budget"] == "1e19" and not r["bcrit_capped"]
    ]

    return {
        "n_points": n,
        "pooled_parabola_dof": total_parabola_dof,
        "pooled_dof_adj_sd_before_dl_mnat": raw_dof_sd,
        "pooled_dof_adj_sd_after_dl_mnat": after_dl_dof_sd,
        "d_over_l_univariate": {
            "pearson_r": float(lr_dl.rvalue),
            "r2": float(lr_dl.rvalue**2),
            "slope_mnat_per_unit_d_over_l": float(lr_dl.slope),
            "se_slope_mnat": se_dl_uni,
            "t_stat": t_dl_uni,
            "eff_dof": eff_dof_dl,
            "p_value": p_dl_uni,
            "d_over_l_range": [float(np.min(dl)), float(np.max(dl))],
            "implied_16unit_tooth_swing_mnat": float(lr_dl.slope * 16.0),
        },
        "joint_dl_plus_odd64": {
            "eff_dof": eff_dof_joint,
            "beta_d_over_l_mnat": float(beta[1]),
            "se_d_over_l_mnat": float(se[1]),
            "t_d_over_l": t_dl,
            "p_d_over_l": p_dl,
            "beta_odd64_mnat": float(beta[2]),
            "se_odd64_mnat": float(se[2]),
            "t_odd64": t_odd,
            "p_odd64": p_odd,
            "r2": joint_r2,
            "pooled_dof_adj_sd_after_joint_mnat": after_joint_dof_sd,
        },
        "low_step_watch_runs": {
            "count": len(ls_vals),
            "mean_residual_mnat": float(np.mean(ls_vals)) if ls_vals else None,
            "values_mnat": ls_vals,
            "other_mean_residual_mnat": float(np.mean(non_ls_vals)) if non_ls_vals else None,
        },
        "budget_1e19_bcrit_transition": {
            "capped_mean_mnat": float(np.mean(r_1e19_cap)) if r_1e19_cap else None,
            "capped_values_mnat": r_1e19_cap,
            "uncapped_mean_mnat": float(np.mean(r_1e19_uncap)) if r_1e19_uncap else None,
            "uncapped_values_mnat": r_1e19_uncap,
        },
        "per_point": rows,
    }


def compare_against_pilot(
    *,
    fits_seed2026: dict[str, dict[str, ParabolaFit]],
    fits_seed42: dict[str, dict[str, ParabolaFit]],
    pilot_summary: dict[str, Any],
    pilot_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare Reference sweep vs Pilot #643 on matched seed-42 frontier and full/inner residual SD."""
    per_budget: dict[str, Any] = {}
    for budget in PRODUCTION_BUDGETS:
        bl = budget.label
        C = budget.target_flops
        if bl not in fits_seed2026 or bl not in fits_seed42:
            continue
        ref_w_set = set(fits_seed2026[bl]["val/loss"].widths)
        ref_w_min, ref_w_max = min(ref_w_set), max(ref_w_set)

        p_sub = sorted(
            [r for r in pilot_runs if abs(float(r["spec"]["budget_flops"]) - C) / C < 0.05],
            key=lambda r: int(r["spec"]["hidden_size"]),
        )
        p_inner = [r for r in p_sub if ref_w_min <= int(r["spec"]["hidden_size"]) <= ref_w_max]

        p_fit_full_loss = fit_isoflop_parabola(
            budget_label=bl,
            target_flops=C,
            metric="pilot_val/loss_full",
            widths=[int(r["spec"]["hidden_size"]) for r in p_sub],
            realized_tokens=[float(r["total_tokens"]) for r in p_sub],
            losses=[float(r["primary_loss"]) for r in p_sub],
        )
        p_fit_inner_loss = (
            fit_isoflop_parabola(
                budget_label=bl,
                target_flops=C,
                metric="pilot_val/loss_inner",
                widths=[int(r["spec"]["hidden_size"]) for r in p_inner],
                realized_tokens=[float(r["total_tokens"]) for r in p_inner],
                losses=[float(r["primary_loss"]) for r in p_inner],
            )
            if len(p_inner) >= 4
            else None
        )

        # Matched eval_seed=42 frontier deltas (Reference seed-42 minus Pilot #643 seed-42).
        p_loss_opt = float(pilot_summary["parabolas"]["primary_10_1_all"][bl]["loss_opt"])
        p_novel_opt = float(pilot_summary["parabolas"]["tier_novel_all"][bl]["loss_opt"])
        ref_s42_loss_opt = fits_seed42[bl]["val/loss"].l_opt
        ref_s42_novel_pooled_opt = fits_seed42[bl]["val/10to1/tier/novel/pooled_loss"].l_opt

        per_budget[bl] = {
            "ref_n": fits_seed2026[bl]["val/loss"].n_points,
            "ref_dof_sd_val_loss_mnat": fits_seed2026[bl]["val/loss"].dof_adj_residual_sd_mnat,
            "pilot_full_n": p_fit_full_loss.n_points,
            "pilot_full_widths": list(p_fit_full_loss.widths),
            "pilot_full_dof_sd_val_loss_mnat": p_fit_full_loss.dof_adj_residual_sd_mnat,
            "pilot_inner_n": p_fit_inner_loss.n_points if p_fit_inner_loss else len(p_inner),
            "pilot_inner_widths": (
                list(p_fit_inner_loss.widths)
                if p_fit_inner_loss
                else [int(r["spec"]["hidden_size"]) for r in p_inner]
            ),
            "pilot_inner_dof_sd_val_loss_mnat": (
                p_fit_inner_loss.dof_adj_residual_sd_mnat if p_fit_inner_loss else None
            ),
            "pilot_seed42_val_loss_opt": p_loss_opt,
            "ref_seed42_val_loss_opt": ref_s42_loss_opt,
            "delta_val_loss_seed42_mnat": (ref_s42_loss_opt - p_loss_opt) * 1e3,
            "pilot_seed42_tier_novel_opt": p_novel_opt,
            "ref_seed42_tier_novel_pooled_opt": ref_s42_novel_pooled_opt,
            "delta_tier_novel_seed42_mnat": (ref_s42_novel_pooled_opt - p_novel_opt) * 1e3,
            "pilot_d_opt_all_b": float(
                pilot_summary["parabolas"]["primary_10_1_all"][bl]["d_opt_tokens"]
            )
            / 1e9,
            "pilot_d_opt_d128_b": float(
                pilot_summary["parabolas"]["primary_10_1_d128"][bl]["d_opt_tokens"]
            )
            / 1e9,
            "ref_d_opt_val_loss_b": fits_seed2026[bl]["val/loss"].d_opt_tokens / 1e9,
        }

    # Pilot #643 1e22 projections from its 1e18-3e19 and 6-point laws for shift comparison.
    ext = pilot_summary.get("extrapolations", {})
    pilot_1e22: dict[str, Any] = {}
    for key in (
        "primary_all_6pt",
        "primary_all_1e18_3e19_to_1e20",
        "primary_d128_1e18_3e19_to_1e20",
    ):
        law = ext.get(key, {}).get("D_law")
        if isinstance(law, dict) and "A" in law and "alpha" in law:
            d_1e22 = float(law["A"]) * (HERO_TARGET_FLOPS ** float(law["alpha"]))
            pilot_1e22[key] = {
                "alpha": float(law["alpha"]),
                "d_opt_1e22_tokens": d_1e22,
                "hero_inversion": invert_flops_per_token_to_width(
                    target_flops=HERO_TARGET_FLOPS,
                    d_opt_tokens=d_1e22,
                ),
            }

    return {
        "per_budget": per_budget,
        "pilot_1e22_reference": pilot_1e22,
        "pilot_matched_1e18_3e19_gpu_hours": 1245.0,
    }


def _spec_for_width(width: int) -> BiMamba2MoeSpec:
    return BiMamba2MoeSpec(
        hidden_size=width,
        num_hidden_layers=default_num_layers(width),
        num_heads=(2 * width) // 64,
        moe_intermediate_size=default_moe_intermediate_size(width),
        shared_expert_intermediate_size=width,
        initializer_range=default_initializer_range(width),
    )


def invert_flops_per_token_to_width(
    *,
    target_flops: float,
    d_opt_tokens: float,
    max_width: int = 8192,
) -> dict[str, Any]:
    """Invert F_train(d) = C / D*(C) via FlopBreakdown for continuous d* and stride-64/128 targets."""
    target_f_tok = float(target_flops) / float(d_opt_tokens)
    log_target = math.log10(target_f_tok)

    widths = list(range(128, max_width + WIDTH_STRIDE, WIDTH_STRIDE))
    f_toks = [compute_flops(_spec_for_width(w)).train_flops_per_token for w in widths]
    log_f = np.log10(np.asarray(f_toks, dtype=np.float64))
    w_arr = np.asarray(widths, dtype=np.float64)

    continuous_d = float(np.interp(log_target, log_f, w_arr))

    def _snap_details(candidates: list[int]) -> dict[str, Any]:
        best_w = min(
            candidates,
            key=lambda w: abs(
                math.log10(compute_flops(_spec_for_width(w)).train_flops_per_token) - log_target
            ),
        )
        rec = ScalingHeuristic().recommend(hidden_size=best_w, target_flops=target_flops)
        fb = rec.flop_breakdown
        n_tot = int(fb.census.total_params)
        n_act = int(fb.census.active_params)
        n_eff = float(math.sqrt(float(n_tot) * float(n_act)))
        exact_tokens = float(target_flops / fb.train_flops_per_token)
        return {
            "width": best_w,
            "num_layers": rec.model_spec.num_hidden_layers,
            "moe_intermediate_size": rec.model_spec.moe_intermediate_size,
            "train_flops_per_token": float(fb.train_flops_per_token),
            "n_total_params": n_tot,
            "n_active_params": n_act,
            "n_eff_params": n_eff,
            "tokens_at_exact_flops": exact_tokens,
            "tokens_per_total_param": float(exact_tokens / float(n_tot)),
            "recommended_batch_size": rec.train_config.batch_size,
            "recommended_steps": rec.train_config.num_steps,
            "recommended_muonh_lr": rec.train_config.muonh_lr,
        }

    nearest_64 = _snap_details(widths)
    nearest_128 = _snap_details([w for w in widths if w % 128 == 0])
    return {
        "target_flops": float(target_flops),
        "d_opt_tokens": float(d_opt_tokens),
        "target_train_flops_per_token": target_f_tok,
        "continuous_d_star": continuous_d,
        "nearest_stride64": nearest_64,
        "nearest_stride128": nearest_128,
    }


def _extract_receipt_metric(
    val_block: dict[str, Any] | None,
    metric: str,
) -> float | None:
    if not isinstance(val_block, dict):
        return None
    v = val_block.get(metric)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
        return float(v)
    return None


def summarize_cooldown_and_boundary_diagnostics(
    *,
    receipts: list[dict[str, Any]],
    fits_seed2026: dict[str, dict[str, ParabolaFit]],
    fits_pre_cooldown: dict[str, dict[str, ParabolaFit]],
    hero_projections: dict[str, Any],
) -> dict[str, Any]:
    """Summarize 0.8T->1.0T WSD cooldown gains, 0.8C scaling alignment, and boundary LR/stability."""
    per_run_rows: list[dict[str, Any]] = []
    for r in sorted(
        receipts, key=lambda x: (float(x["spec"]["target_flops"]), int(x["spec"]["hidden_size"]))
    ):
        s = r["spec"]
        w = int(s["hidden_size"])
        tok = float(r["total_tokens"])
        outside_box = (
            w < LR_BOX_MIN_WIDTH
            or w > LR_BOX_MAX_WIDTH
            or tok < LR_BOX_MIN_TOKENS
            or tok > LR_BOX_MAX_TOKENS
        )
        fv = r.get("final_val") or {}
        pv = r.get("pre_cooldown_val") or {}
        tel = r.get("telemetry") or {}
        lrd = tel.get("lr_diagnostic") or {}
        cd_val = (
            (float(fv["val/loss"]) - float(pv["val/loss"])) * 1e3
            if (fv.get("val/loss") is not None and pv.get("val/loss") is not None)
            else None
        )
        cd_nov = (
            (float(fv["val/novel_loss"]) - float(pv["val/novel_loss"])) * 1e3
            if (fv.get("val/novel_loss") is not None and pv.get("val/novel_loss") is not None)
            else None
        )
        per_run_rows.append(
            {
                "run_id": r["run_id"],
                "budget_label": r["budget_label"],
                "width": w,
                "realized_tokens_b": tok / 1e9,
                "outside_lr_box": outside_box,
                "cooldown_gain_val_loss_mnat": cd_val,
                "cooldown_gain_novel_loss_mnat": cd_nov,
                "reproj_loss_penalty": lrd.get("reproj_loss_penalty"),
                "norm_shrinkage": lrd.get("norm_shrinkage"),
                "moe_bias_std_final": (tel.get("moe_bias_std") or {}).get("final"),
                "activations_residual_rms_final": (tel.get("activations_residual_rms") or {}).get(
                    "final"
                ),
                "logits_logsumexp_sq_final": (tel.get("logits_logsumexp_sq") or {}).get("final"),
                "peak_mem_gb": tel.get("peak_mem_gb"),
                "median_mfu_percent": tel.get("median_mfu_percent"),
            }
        )

    # Check whether 0.8C optima sit on the 1.0C scaling curves.
    alignment_0p8c: dict[str, Any] = {}
    d_law_4 = hero_projections.get("tokens_val/loss", {}).get("fit_all4")
    l_law_nov_4 = hero_projections.get("loss_val/novel_loss", {}).get("log_linear_all4")
    for budget in PRODUCTION_BUDGETS:
        bl = budget.label
        if bl not in fits_pre_cooldown or bl not in fits_seed2026:
            continue
        c08 = 0.8 * budget.target_flops
        entry: dict[str, Any] = {"c_0p8": c08}
        if "val/loss" in fits_pre_cooldown[bl]:
            pre_fit = fits_pre_cooldown[bl]["val/loss"]
            fin_fit = fits_seed2026[bl]["val/loss"]
            entry["pre_d_opt_b"] = pre_fit.d_opt_tokens / 1e9
            entry["pre_l_opt_val_loss"] = pre_fit.l_opt
            entry["cooldown_frontier_delta_val_loss_mnat"] = (fin_fit.l_opt - pre_fit.l_opt) * 1e3
            if d_law_4 is not None:
                pred_d08 = predict_power_law_tokens(d_law_4, c08)
                entry["pred_1p0c_curve_d_at_0p8c_b"] = pred_d08 / 1e9
                entry["d_0p8c_vs_1p0c_curve_pct"] = (pre_fit.d_opt_tokens / pred_d08 - 1.0) * 100.0
        if "val/novel_loss" in fits_pre_cooldown[bl]:
            pre_nov = fits_pre_cooldown[bl]["val/novel_loss"]
            fin_nov = fits_seed2026[bl]["val/novel_loss"]
            entry["pre_l_opt_novel_loss"] = pre_nov.l_opt
            entry["cooldown_frontier_delta_novel_mnat"] = (fin_nov.l_opt - pre_nov.l_opt) * 1e3
            if l_law_nov_4 is not None:
                pred_l08 = predict_log_linear_loss(l_law_nov_4, c08)
                entry["pred_1p0c_curve_novel_at_0p8c"] = pred_l08
                entry["l_0p8c_minus_1p0c_curve_novel_mnat"] = (pre_nov.l_opt - pred_l08) * 1e3
        alignment_0p8c[bl] = entry

    pre_holdout: dict[str, Any] = {}
    if all(bl in fits_pre_cooldown for bl in ("1e18", "3e18", "1e19", "3e19")):
        pre_c3 = [0.8 * 1e18, 0.8 * 3e18, 0.8 * 1e19]
        pre_c3e19 = 0.8 * 3e19
        for metric in ("val/loss", "val/novel_loss"):
            if all(metric in fits_pre_cooldown[bl] for bl in ("1e18", "3e18", "1e19", "3e19")):
                d3 = [
                    float(fits_pre_cooldown[bl][metric].d_opt_tokens)
                    for bl in ("1e18", "3e18", "1e19")
                ]
                pl = fit_power_law_tokens(pre_c3, d3)
                pred_d = float(predict_power_law_tokens(pl, pre_c3e19))
                obs_d = float(fits_pre_cooldown["3e19"][metric].d_opt_tokens)
                pre_holdout[f"tokens_{metric}"] = {
                    "fit_0p8c_1e18_1e19": pl,
                    "pred_0p8c_3e19_tokens": pred_d,
                    "obs_0p8c_3e19_tokens": obs_d,
                    "rel_error_pct": float((pred_d - obs_d) / obs_d * 100.0),
                }

    box_summary: dict[str, Any] = {}
    for flag, label in ((False, "inside_660_box"), (True, "outside_660_box")):
        sub = [x for x in per_run_rows if bool(x["outside_lr_box"]) == flag]
        if not sub:
            continue
        rmss = [
            float(x["activations_residual_rms_final"])
            for x in sub
            if x["activations_residual_rms_final"] is not None
        ]
        biases = [
            float(x["moe_bias_std_final"]) for x in sub if x["moe_bias_std_final"] is not None
        ]
        lses = [
            float(x["logits_logsumexp_sq_final"])
            for x in sub
            if x["logits_logsumexp_sq_final"] is not None
        ]
        reps = [
            float(x["reproj_loss_penalty"]) * 1e3
            for x in sub
            if x["reproj_loss_penalty"] is not None
        ]
        shrs = [float(x["norm_shrinkage"]) for x in sub if x["norm_shrinkage"] is not None]
        box_summary[label] = {
            "count": len(sub),
            "residual_rms_min_med_max": [min(rmss), float(np.median(rmss)), max(rmss)]
            if rmss
            else None,
            "moe_bias_std_min_med_max": [min(biases), float(np.median(biases)), max(biases)]
            if biases
            else None,
            "logits_logsumexp_sq_min_med_max": [min(lses), float(np.median(lses)), max(lses)]
            if lses
            else None,
            "reproj_loss_penalty_mnat_min_med_max": [min(reps), float(np.median(reps)), max(reps)]
            if reps
            else None,
            "reproj_count": len(reps),
            "norm_shrinkage_min_med_max": [min(shrs), float(np.median(shrs)), max(shrs)]
            if shrs
            else None,
        }

    return {
        "per_run_diagnostics": per_run_rows,
        "alignment_0p8c_vs_1p0c_curve": alignment_0p8c,
        "pre_cooldown_holdout_3e19": pre_holdout,
        "calibration_box_summary": box_summary,
    }


def analyze_receipts(
    receipts: list[dict[str, Any]],
    *,
    pilot_summary: dict[str, Any] | None = None,
    pilot_runs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run full Reference IsoFLOPs analysis over completed receipts."""
    completed = [
        r
        for r in receipts
        if r.get("status") == "completed"
        and not r.get("is_smoke")
        and str(r.get("budget_label")) in BUDGET_BY_LABEL
    ]
    by_budget: dict[str, list[dict[str, Any]]] = {b.label: [] for b in PRODUCTION_BUDGETS}
    for r in completed:
        bl = str(r["budget_label"])
        if bl in by_budget:
            by_budget[bl].append(r)

    fits_seed2026: dict[str, dict[str, ParabolaFit]] = {}
    fits_seed42: dict[str, dict[str, ParabolaFit]] = {}
    fits_pre_cooldown: dict[str, dict[str, ParabolaFit]] = {}
    per_domain_optima: dict[str, dict[str, dict[str, Any]]] = {}

    for budget in PRODUCTION_BUDGETS:
        rows = sorted(by_budget[budget.label], key=lambda r: int(r["spec"]["hidden_size"]))
        if len(rows) < 4:
            continue
        widths = [int(r["spec"]["hidden_size"]) for r in rows]
        tokens = [float(r["total_tokens"]) for r in rows]

        fits_seed2026[budget.label] = {}
        for metric in HEADLINE_METRICS:
            vals = [_extract_receipt_metric(r.get("final_val"), metric) for r in rows]
            if all(v is not None for v in vals):
                fits_seed2026[budget.label][metric] = fit_isoflop_parabola(
                    budget_label=budget.label,
                    target_flops=budget.target_flops,
                    metric=metric,
                    widths=widths,
                    realized_tokens=tokens,
                    losses=[float(v) for v in vals if v is not None],
                )

        fits_seed42[budget.label] = {}
        for metric in ("val/loss", "val/10to1/tier/novel/pooled_loss", "val/novel_loss"):
            vals42 = [_extract_receipt_metric(r.get("final_val_seed42"), metric) for r in rows]
            if all(v is not None for v in vals42):
                fits_seed42[budget.label][metric] = fit_isoflop_parabola(
                    budget_label=budget.label,
                    target_flops=budget.target_flops,
                    metric=metric,
                    widths=widths,
                    realized_tokens=tokens,
                    losses=[float(v) for v in vals42 if v is not None],
                )

        fits_pre_cooldown[budget.label] = {}
        pre_tokens = [
            float(
                r["spec"]["decay_start_step"]
                * r["spec"]["global_batch_size"]
                * r["spec"]["seq_len"]
            )
            for r in rows
        ]
        for metric in ("val/loss", "val/novel_loss"):
            vals_pre = [_extract_receipt_metric(r.get("pre_cooldown_val"), metric) for r in rows]
            if all(v is not None for v in vals_pre):
                fits_pre_cooldown[budget.label][metric] = fit_isoflop_parabola(
                    budget_label=budget.label,
                    target_flops=0.8 * budget.target_flops,
                    metric=metric,
                    widths=widths,
                    realized_tokens=pre_tokens,
                    losses=[float(v) for v in vals_pre if v is not None],
                )

        per_domain_optima[budget.label] = {}
        for domain in BIOLOGICAL_DOMAINS:
            d_vals = [
                (r.get("final_val") or {})
                .get("per_domain_10to1", {})
                .get(domain, {})
                .get("combined")
                for r in rows
            ]
            if all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in d_vals):
                dfit = fit_isoflop_parabola(
                    budget_label=budget.label,
                    target_flops=budget.target_flops,
                    metric=f"domain/{domain}/combined",
                    widths=widths,
                    realized_tokens=tokens,
                    losses=[float(v) for v in d_vals],
                )
                per_domain_optima[budget.label][domain] = asdict(dfit)

    extension_checks = recommend_endpoint_extensions(fits_seed2026)

    fit_labels = [
        b.label for b in PRODUCTION_BUDGETS if not b.is_held_out and b.label in fits_seed2026
    ]
    all_labels = [b.label for b in PRODUCTION_BUDGETS if b.label in fits_seed2026]

    holdout_summary: dict[str, Any] = {}
    hero_projections: dict[str, Any] = {}

    if len(fit_labels) == 3 and "3e19" in fits_seed2026:
        fit_c = [BUDGET_BY_LABEL[lbl].target_flops for lbl in fit_labels]
        all_c = [BUDGET_BY_LABEL[lbl].target_flops for lbl in all_labels]

        for metric in ("val/loss", "val/novel_loss"):
            if all(metric in fits_seed2026[lbl] for lbl in all_labels):
                d_fit = [fits_seed2026[lbl][metric].d_opt_tokens for lbl in fit_labels]
                pl_3 = fit_power_law_tokens(fit_c, d_fit)
                pred_3e19 = predict_power_law_tokens(pl_3, 3.0e19)
                obs_3e19 = fits_seed2026["3e19"][metric].d_opt_tokens
                holdout_summary[f"tokens_{metric}"] = {
                    "fit_1e18_1e19": pl_3,
                    "pred_3e19_tokens": pred_3e19,
                    "obs_3e19_tokens": obs_3e19,
                    "rel_error_pct": (pred_3e19 / obs_3e19 - 1.0) * 100.0,
                }
                d_all = [fits_seed2026[lbl][metric].d_opt_tokens for lbl in all_labels]
                pl_4 = fit_power_law_tokens(all_c, d_all)
                d_hero = predict_power_law_tokens(pl_4, HERO_TARGET_FLOPS)
                hero_projections[f"tokens_{metric}"] = {
                    "fit_all4": pl_4,
                    "hero_1e22": invert_flops_per_token_to_width(
                        target_flops=HERO_TARGET_FLOPS,
                        d_opt_tokens=d_hero,
                    ),
                }

        for metric in ("val/novel_loss", "val/10to1/tier/novel/pooled_loss", "val/loss"):
            if all(metric in fits_seed2026[lbl] for lbl in all_labels):
                l_fit = [fits_seed2026[lbl][metric].l_opt for lbl in fit_labels]
                ll_3 = fit_log_linear_loss(fit_c, l_fit)
                pred_l_3e19 = predict_log_linear_loss(ll_3, 3.0e19)
                obs_l_3e19 = fits_seed2026["3e19"][metric].l_opt
                holdout_summary[f"loss_{metric}"] = {
                    "fit_1e18_1e19": ll_3,
                    "pred_3e19_loss": pred_l_3e19,
                    "obs_3e19_loss": obs_l_3e19,
                    "error_mnat": (pred_l_3e19 - obs_l_3e19) * 1e3,
                }
                l_all = [fits_seed2026[lbl][metric].l_opt for lbl in all_labels]
                ll_4 = fit_log_linear_loss(all_c, l_all)
                pl_loss_4 = fit_power_law_loss(all_c, l_all)
                hero_projections[f"loss_{metric}"] = {
                    "log_linear_all4": ll_4,
                    "pred_1e22_log_linear": predict_log_linear_loss(ll_4, HERO_TARGET_FLOPS),
                    "power_law_all4": pl_loss_4,
                    "pred_1e22_power_law": predict_power_law_loss(pl_loss_4, HERO_TARGET_FLOPS),
                }

    odd64_val_loss = compute_odd64_parity_contrast(
        [fits_seed2026[lbl]["val/loss"] for lbl in all_labels if "val/loss" in fits_seed2026[lbl]]
    )
    odd64_novel = compute_odd64_parity_contrast(
        [
            fits_seed2026[lbl]["val/novel_loss"]
            for lbl in all_labels
            if "val/novel_loss" in fits_seed2026[lbl]
        ]
    )

    structural_cov = analyze_structural_covariates(
        fits_by_budget=fits_seed2026,
        receipts=completed,
        metric="val/loss",
    )
    structural_cov_novel = analyze_structural_covariates(
        fits_by_budget=fits_seed2026,
        receipts=completed,
        metric="val/novel_loss",
    )

    # Empirical seed-42 minus seed-2026 offsets across all completed runs.
    s42_offsets_loss: list[float] = []
    s42_offsets_novel_pooled: list[float] = []
    for r in completed:
        bm = r.get("bridge_meta") or {}
        dl = bm.get("seed42_minus_seed2026_val_loss_mnat")
        dn = bm.get("seed42_minus_seed2026_novel_pooled_mnat")
        if isinstance(dl, (int, float)) and math.isfinite(float(dl)):
            s42_offsets_loss.append(float(dl))
        if isinstance(dn, (int, float)) and math.isfinite(float(dn)):
            s42_offsets_novel_pooled.append(float(dn))

    seed_offset_summary = {
        "n_runs": len(s42_offsets_loss),
        "val_loss_mean_mnat": float(np.mean(s42_offsets_loss)) if s42_offsets_loss else None,
        "val_loss_sd_mnat": (
            float(np.std(s42_offsets_loss, ddof=1)) if len(s42_offsets_loss) > 1 else None
        ),
        "novel_pooled_mean_mnat": (
            float(np.mean(s42_offsets_novel_pooled)) if s42_offsets_novel_pooled else None
        ),
        "novel_pooled_sd_mnat": (
            float(np.std(s42_offsets_novel_pooled, ddof=1))
            if len(s42_offsets_novel_pooled) > 1
            else None
        ),
    }

    cooldown_and_boundary = summarize_cooldown_and_boundary_diagnostics(
        receipts=completed,
        fits_seed2026=fits_seed2026,
        fits_pre_cooldown=fits_pre_cooldown,
        hero_projections=hero_projections,
    )

    pilot_comparison = (
        compare_against_pilot(
            fits_seed2026=fits_seed2026,
            fits_seed42=fits_seed42,
            pilot_summary=pilot_summary,
            pilot_runs=pilot_runs,
        )
        if (pilot_summary is not None and pilot_runs is not None)
        else None
    )

    def _run_gpu_hours(r: dict[str, Any]) -> float:
        return float(
            r.get(
                "cumulative_gpu_hours",
                float(r.get("wall_seconds", 0.0)) * float(r.get("world_size", 0)) / 3600.0,
            )
        )

    per_budget_gpu_hours: dict[str, dict[str, Any]] = {}
    for bl in ("1e18", "3e18", "1e19", "3e19"):
        sub = [r for r in completed if r["spec"]["budget_label"] == bl]
        if sub:
            core_sub = [r for r in sub if not str(r.get("run_id", "")).startswith("ext-")]
            ext_sub = [r for r in sub if str(r.get("run_id", "")).startswith("ext-")]
            per_budget_gpu_hours[bl] = {
                "n_runs": len(sub),
                "total_gpu_hours": float(sum(_run_gpu_hours(r) for r in sub)),
                "core_gpu_hours": float(sum(_run_gpu_hours(r) for r in core_sub)),
                "extension_gpu_hours": float(sum(_run_gpu_hours(r) for r in ext_sub)),
            }

    total_gpu_hours = float(sum(_run_gpu_hours(r) for r in completed))

    ext_runs = [r for r in completed if str(r.get("run_id", "")).startswith("ext-")]
    core_only_sensitivity: dict[str, Any] | None = None
    if ext_runs:
        core_only_recs = [r for r in completed if not str(r.get("run_id", "")).startswith("ext-")]
        core_res = analyze_receipts(core_only_recs)
        core_only_sensitivity = {
            "completed_runs": core_res["completed_runs"],
            "total_realized_gpu_hours": core_res["total_realized_gpu_hours"],
            "parabolas_3e18": core_res["parabolas_seed2026"].get("3e18"),
            "parabolas_seed2026": core_res["parabolas_seed2026"],
            "holdout_3e19": core_res["holdout_3e19"],
            "hero_1e22_projections": core_res["hero_1e22_projections"],
            "odd64_parity_contrast": core_res["odd64_parity_contrast"],
        }

    multi_epoch_runs = [
        r for r in completed if float(r.get("total_tokens", 0.0)) > SINGLE_EPOCH_MAX_TOKENS
    ]
    multi_epoch_sensitivity: dict[str, Any] | None = None
    if multi_epoch_runs:
        single_epoch_recs = [
            r for r in completed if float(r.get("total_tokens", 0.0)) <= SINGLE_EPOCH_MAX_TOKENS
        ]
        se_res = analyze_receipts(
            single_epoch_recs,
            pilot_summary=pilot_summary,
            pilot_runs=pilot_runs,
        )
        parabola_3e19_cmp: dict[str, Any] = {}
        se_3e19 = se_res["parabolas_seed2026"].get("3e19", {})
        cur_3e19 = fits_seed2026.get("3e19", {})
        for metric in HEADLINE_METRICS:
            if metric in cur_3e19 and metric in se_3e19:
                w_fit = asdict(cur_3e19[metric])
                wo_fit = se_3e19[metric]
                d_with = float(w_fit["d_opt_tokens"])
                d_without = float(wo_fit["d_opt_tokens"])
                l_with = float(w_fit["l_opt"])
                l_without = float(wo_fit["l_opt"])
                sd_with = float(w_fit["dof_adj_residual_sd_mnat"])
                sd_without = float(wo_fit["dof_adj_residual_sd_mnat"])
                parabola_3e19_cmp[metric] = {
                    "with_multi_epoch": {
                        "n_points": int(w_fit["n_points"]),
                        "d_opt_tokens": d_with,
                        "l_opt": l_with,
                        "dof_adj_residual_sd_mnat": sd_with,
                    },
                    "without_multi_epoch": {
                        "n_points": int(wo_fit["n_points"]),
                        "d_opt_tokens": d_without,
                        "l_opt": l_without,
                        "dof_adj_residual_sd_mnat": sd_without,
                    },
                    "delta_d_opt_pct": float(100.0 * (d_with - d_without) / d_without),
                    "delta_l_opt_mnat": float((l_with - l_without) * 1e3),
                    "delta_dof_sd_mnat": float(sd_with - sd_without),
                }
        multi_epoch_sensitivity = {
            "multi_epoch_runs": [
                {
                    "run_id": str(r.get("run_id", "")),
                    "budget_label": str(r["spec"]["budget_label"]),
                    "hidden_size": int(r["spec"]["hidden_size"]),
                    "total_tokens": float(r["total_tokens"]),
                    "epochs_300b": float(r["total_tokens"]) / SINGLE_EPOCH_MAX_TOKENS,
                    "val_loss": _extract_receipt_metric(r.get("final_val"), "val/loss"),
                    "val_novel_loss": _extract_receipt_metric(r.get("final_val"), "val/novel_loss"),
                }
                for r in sorted(
                    multi_epoch_runs,
                    key=lambda x: (str(x["spec"]["budget_label"]), int(x["spec"]["hidden_size"])),
                )
            ],
            "single_epoch_completed_runs": se_res["completed_runs"],
            "single_epoch_total_gpu_hours": se_res["total_realized_gpu_hours"],
            "parabolas_3e19_comparison": parabola_3e19_cmp,
            "holdout_3e19_without_multi_epoch": se_res["holdout_3e19"],
            "hero_1e22_without_multi_epoch": se_res["hero_1e22_projections"],
            "pre_cooldown_0p8T_3e19_without_multi_epoch": se_res["parabolas_pre_cooldown_0p8T"].get(
                "3e19"
            ),
            "odd64_parity_without_multi_epoch": se_res["odd64_parity_contrast"],
            "structural_covariates_without_multi_epoch": se_res["structural_covariates"],
        }

    return {
        "completed_runs": len(completed),
        "total_realized_gpu_hours": total_gpu_hours,
        "per_budget_gpu_hours": per_budget_gpu_hours,
        "historical_noise_baselines": {
            "val_loss_single_run_sd_mnat": HISTORICAL_SEED_SD_VAL_LOSS * 1e3,
            "novel_pooled_single_run_sd_mnat": HISTORICAL_SEED_SD_NOVEL_POOLED * 1e3,
            "gpu_nondet_sd_mnat": HISTORICAL_GPU_NONDET_SD * 1e3,
            "source": "historical #643 WSM + bf16 (not re-estimated)",
        },
        "parabolas_seed2026": {
            bl: {m: asdict(fit) for m, fit in mfits.items()} for bl, mfits in fits_seed2026.items()
        },
        "parabolas_seed42": {
            bl: {m: asdict(fit) for m, fit in mfits.items()} for bl, mfits in fits_seed42.items()
        },
        "parabolas_pre_cooldown_0p8T": {
            bl: {m: asdict(fit) for m, fit in mfits.items()}
            for bl, mfits in fits_pre_cooldown.items()
        },
        "per_domain_optima": per_domain_optima,
        "endpoint_extension_checks": extension_checks,
        "holdout_3e19": holdout_summary,
        "hero_1e22_projections": hero_projections,
        "odd64_parity_contrast": {
            "val/loss": odd64_val_loss,
            "val/novel_loss": odd64_novel,
        },
        "structural_covariates": {
            "val/loss": structural_cov,
            "val/novel_loss": structural_cov_novel,
        },
        "seed42_vs_seed2026_offset": seed_offset_summary,
        "cooldown_and_boundary_diagnostics": cooldown_and_boundary,
        "pilot_comparison": pilot_comparison,
        "core_only_sensitivity": core_only_sensitivity,
        "multi_epoch_sensitivity": multi_epoch_sensitivity,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Issue #661 Reference IsoFLOPs receipts")
    parser.add_argument("--receipts-dir", type=Path, required=True)
    parser.add_argument("--pilot-evidence-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    receipts = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.receipts_dir.glob("*.json"))
    ]
    pilot_summary = None
    pilot_runs = None
    if args.pilot_evidence_dir is not None and args.pilot_evidence_dir.is_dir():
        ps_path = args.pilot_evidence_dir / "summary_metrics.json"
        w1_dir = args.pilot_evidence_dir / "w1_unmodified"
        if ps_path.is_file() and w1_dir.is_dir():
            pilot_summary = json.loads(ps_path.read_text(encoding="utf-8"))
            pilot_runs = [
                json.loads(p.read_text(encoding="utf-8")) for p in sorted(w1_dir.glob("*.json"))
            ]
    analysis = analyze_receipts(
        receipts,
        pilot_summary=pilot_summary,
        pilot_runs=pilot_runs,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote analysis to {args.out} ({analysis['completed_runs']} completed runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
