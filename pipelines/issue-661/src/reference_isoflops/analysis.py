"""Statistical IsoFLOPs analysis, holdout checks, residual diagnostics, and 1e22 projections."""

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
    """Test 14-vs-14 odd-64 (d % 128 == 64) vs even-128 (d % 128 == 0) residual contrast."""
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
        return {
            "width": best_w,
            "num_layers": rec.model_spec.num_hidden_layers,
            "moe_intermediate_size": rec.model_spec.moe_intermediate_size,
            "train_flops_per_token": float(fb.train_flops_per_token),
            "n_total_params": n_tot,
            "n_active_params": n_act,
            "n_eff_params": n_eff,
            "tokens_at_exact_flops": float(target_flops / fb.train_flops_per_token),
            "tokens_per_total_param": float(
                (target_flops / fb.train_flops_per_token) / float(n_tot)
            ),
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


def analyze_receipts(
    receipts: list[dict[str, Any]],
    *,
    pilot_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full Reference IsoFLOPs analysis over completed receipts."""
    completed = [r for r in receipts if r.get("status") == "completed" and not r.get("is_smoke")]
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

    total_gpu_hours = float(
        sum(
            float(
                r.get(
                    "cumulative_gpu_hours",
                    float(r.get("wall_seconds", 0.0)) * float(r.get("world_size", 0)) / 3600.0,
                )
            )
            for r in completed
        )
    )

    return {
        "completed_runs": len(completed),
        "total_realized_gpu_hours": total_gpu_hours,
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
        "seed42_vs_seed2026_offset": seed_offset_summary,
        "pilot_summary_loaded": pilot_summary is not None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Issue #661 Reference IsoFLOPs receipts")
    parser.add_argument("--receipts-dir", type=Path, required=True)
    parser.add_argument("--pilot-summary", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    receipts = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.receipts_dir.glob("*.json"))
    ]
    pilot_summary = (
        json.loads(args.pilot_summary.read_text(encoding="utf-8"))
        if args.pilot_summary is not None and args.pilot_summary.is_file()
        else None
    )
    analysis = analyze_receipts(receipts, pilot_summary=pilot_summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote analysis to {args.out} ({analysis['completed_runs']} completed runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
