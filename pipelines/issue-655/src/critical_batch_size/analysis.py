"""Joint McCandlish effective-token fit, plateau read, and 0.7x LR guard analysis for #655."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, stats

from critical_batch_size.spec import (
    GUARD_TRIGGER_NOVEL_MNAT,
    GUARD_TRIGGER_VAL_LOSS_MNAT,
    PILOT_PAIRED_NOVEL_NOISE_MNAT,
    SLICE_DEFINITIONS,
    VISUAL_THRESHOLD_REF_MNAT,
)

PRIMARY_METRIC = "val/novel_loss"
CROSS_CHECK_METRICS: tuple[str, ...] = (
    "val/novel_loss",
    "val/loss",
    "val/domain_loss",
    "val/homologous_loss",
)
REF_TOKENS_T0 = 41.2e9
HERO_TOKENS_4T = 4.0e12
DEFAULT_CAP_FRACTION = 0.20
DEFAULT_GUARD_RECOVERY_THRESHOLD_MNAT = 0.50

_LOG_B0_BOUNDS = (math.log(32.0), math.log(500_000.0))
_GAMMA_BOUNDS = (0.0, 1.5)


@dataclass(frozen=True)
class RunPoint:
    """Flattened completed run record used in critical batch size analysis."""

    run_id: str
    slice_id: str
    slice_index: int
    slice_label: str
    tokens: float
    batch_size: int
    lr_guard_multiplier: float
    is_lr_guard: bool
    is_batch_extension: bool
    muonh_lr: float
    adam_lr: float
    total_steps: int
    val_novel_loss: float
    val_loss: float
    val_domain_loss: float
    val_homologous_loss: float
    tail_moe_bias_std: float
    tail_activations_residual_rms: float
    tail_logits_logsumexp_sq: float
    reproj_loss_penalty: float | None
    norm_shrinkage: float | None
    wall_seconds: float
    wandb_run_id: str

    def metric_value(self, metric: str) -> float:
        mapping = {
            "val/novel_loss": self.val_novel_loss,
            "val/loss": self.val_loss,
            "val/domain_loss": self.val_domain_loss,
            "val/homologous_loss": self.val_homologous_loss,
        }
        if metric not in mapping:
            raise ValueError(f"Unknown metric {metric!r}; expected one of {tuple(mapping)}")
        return mapping[metric]


def extract_run_point(receipt: dict[str, Any]) -> RunPoint:
    """Extract a validated RunPoint from a completed receipt dictionary."""
    spec = receipt["spec"]
    fv = receipt["final_val"]
    tel = receipt["telemetry"]
    lr_diag = tel.get("lr_diagnostic") or {}

    def _opt_float(value: Any) -> float | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
            return float(value)
        return None

    return RunPoint(
        run_id=str(receipt["run_id"]),
        slice_id=str(receipt["slice_id"]),
        slice_index=int(receipt["slice_index"]),
        slice_label=str(receipt.get("slice_label") or spec.get("slice_label") or receipt["slice_id"]),
        tokens=float(spec["tokens"]),
        batch_size=int(spec["global_batch_size"]),
        lr_guard_multiplier=float(spec.get("lr_guard_multiplier", 1.0)),
        is_lr_guard=bool(spec.get("is_lr_guard", False)),
        is_batch_extension=bool(spec.get("is_batch_extension", False)),
        muonh_lr=float(spec["muonh_lr"]),
        adam_lr=float(spec["adam_lr"]),
        total_steps=int(spec["total_steps"]),
        val_novel_loss=float(fv["val/novel_loss"]),
        val_loss=float(fv["val/loss"]),
        val_domain_loss=float(fv["val/domain_loss"]),
        val_homologous_loss=float(fv["val/homologous_loss"]),
        tail_moe_bias_std=float(tel["tail_moe_bias_std"]),
        tail_activations_residual_rms=float(tel["tail_activations_residual_rms"]),
        tail_logits_logsumexp_sq=float(tel["tail_logits_logsumexp_sq"]),
        reproj_loss_penalty=_opt_float(lr_diag.get("reproj_loss_penalty")),
        norm_shrinkage=_opt_float(lr_diag.get("norm_shrinkage")),
        wall_seconds=float(receipt.get("wall_seconds", 0.0)),
        wandb_run_id=str(receipt.get("wandb", {}).get("run_id") or spec["wandb_run_id"]),
    )


def load_completed_run_points(receipts: list[dict[str, Any]]) -> list[RunPoint]:
    """Filter completed non-smoke receipts and return sorted RunPoints."""
    points = [
        extract_run_point(r)
        for r in receipts
        if r.get("status") == "completed" and not r.get("is_smoke", False)
    ]
    return sorted(
        points,
        key=lambda p: (p.slice_index, p.batch_size, -p.lr_guard_multiplier, p.run_id),
    )


def evaluate_lr_guard_and_select_points(
    points: list[RunPoint],
    *,
    recovery_threshold_mnat: float = DEFAULT_GUARD_RECOVERY_THRESHOLD_MNAT,
) -> tuple[list[RunPoint], dict[str, dict[str, Any]]]:
    """Evaluate 0.7x LR guard triggers/outcomes per slice and select points for B_crit fitting."""
    by_slice: dict[str, list[RunPoint]] = {}
    for pt in points:
        by_slice.setdefault(pt.slice_id, []).append(pt)

    selected: list[RunPoint] = []
    guard_summary: dict[str, dict[str, Any]] = {}

    for sdef in SLICE_DEFINITIONS:
        sid = sdef.slice_id
        slice_pts = by_slice.get(sid, [])
        if not slice_pts:
            continue
        core_1x = sorted(
            [p for p in slice_pts if not p.is_lr_guard],
            key=lambda p: p.batch_size,
        )
        seen_core_batches: set[int] = set()
        for pt in core_1x:
            if pt.batch_size in seen_core_batches:
                raise ValueError(
                    f"Duplicate 1.0x receipt for slice={sid!r}, batch_size={pt.batch_size}"
                )
            seen_core_batches.add(pt.batch_size)

        guards_by_batch: dict[int, RunPoint] = {}
        for pt in slice_pts:
            if not pt.is_lr_guard:
                continue
            if pt.batch_size in guards_by_batch:
                raise ValueError(
                    f"Duplicate LR-guard receipt for slice={sid!r}, batch_size={pt.batch_size}"
                )
            guards_by_batch[pt.batch_size] = pt
        if not core_1x:
            continue

        min_pt = core_1x[0]
        top_pt = core_1x[-1]
        delta_novel_mnat = 1000.0 * (top_pt.val_novel_loss - min_pt.val_novel_loss)
        delta_val_mnat = 1000.0 * (top_pt.val_loss - min_pt.val_loss)
        guard_triggered = bool(
            delta_novel_mnat >= GUARD_TRIGGER_NOVEL_MNAT
            or delta_val_mnat >= GUARD_TRIGGER_VAL_LOSS_MNAT
        )

        transitions: list[dict[str, Any]] = []
        for pt in core_1x:
            guard_pt = guards_by_batch.get(pt.batch_size)
            if guard_pt is None:
                selected.append(pt)
                continue

            recovery_novel_mnat = 1000.0 * (pt.val_novel_loss - guard_pt.val_novel_loss)
            recovery_val_mnat = 1000.0 * (pt.val_loss - guard_pt.val_loss)
            if recovery_novel_mnat >= recovery_threshold_mnat:
                outcome = "outcome_1_lr_excess"
                chosen = guard_pt
            else:
                outcome = "outcome_2_true_bcrit_saturation"
                chosen = pt
            selected.append(chosen)
            transitions.append(
                {
                    "slice_id": sid,
                    "slice_label": sdef.label,
                    "batch_size": pt.batch_size,
                    "run_id_1p0": pt.run_id,
                    "run_id_guard": guard_pt.run_id,
                    "guard_lr_multiplier": guard_pt.lr_guard_multiplier,
                    "delta_novel_1p0_mnat": 1000.0 * (pt.val_novel_loss - min_pt.val_novel_loss),
                    "delta_novel_guard_mnat": 1000.0 * (guard_pt.val_novel_loss - min_pt.val_novel_loss),
                    "delta_val_1p0_mnat": 1000.0 * (pt.val_loss - min_pt.val_loss),
                    "delta_val_guard_mnat": 1000.0 * (guard_pt.val_loss - min_pt.val_loss),
                    "recovery_novel_mnat": recovery_novel_mnat,
                    "recovery_val_mnat": recovery_val_mnat,
                    "strictly_lower_novel": guard_pt.val_novel_loss < pt.val_novel_loss,
                    "outcome": outcome,
                    "selected_run_id": chosen.run_id,
                    "selected_lr_multiplier": chosen.lr_guard_multiplier,
                    "reproj_loss_penalty_1p0": pt.reproj_loss_penalty,
                    "reproj_loss_penalty_guard": guard_pt.reproj_loss_penalty,
                    "norm_shrinkage_1p0": pt.norm_shrinkage,
                    "norm_shrinkage_guard": guard_pt.norm_shrinkage,
                }
            )

        guard_summary[sid] = {
            "slice_id": sid,
            "slice_label": sdef.label,
            "tokens": sdef.tokens,
            "min_batch_size": min_pt.batch_size,
            "top_batch_size": top_pt.batch_size,
            "top_delta_novel_mnat": delta_novel_mnat,
            "top_delta_val_mnat": delta_val_mnat,
            "guard_triggered": guard_triggered,
            "guard_completed": any(t["batch_size"] == top_pt.batch_size for t in transitions),
            "transitions": transitions,
        }

    selected_sorted = sorted(selected, key=lambda p: (p.slice_index, p.batch_size))
    return selected_sorted, guard_summary


def interpolate_direct_threshold_batch(
    batches: list[int],
    deltas_mnat: list[float],
    threshold_mnat: float = VISUAL_THRESHOLD_REF_MNAT,
) -> float | None:
    """Return log2-linearly interpolated batch size where delta crosses threshold_mnat."""
    if len(batches) < 2:
        return None
    for idx in range(len(batches) - 1):
        b0, b1 = float(batches[idx]), float(batches[idx + 1])
        d0, d1 = float(deltas_mnat[idx]), float(deltas_mnat[idx + 1])
        if d0 < threshold_mnat <= d1 and d1 > d0:
            frac = (threshold_mnat - d0) / (d1 - d0)
            log2_b = math.log2(b0) + frac * (math.log2(b1) - math.log2(b0))
            return float(2.0**log2_b)
    return None


def compute_visual_plateau_reads(
    selected_points: list[RunPoint],
    *,
    metric: str = PRIMARY_METRIC,
    noise_band_mnat: float = PILOT_PAIRED_NOVEL_NOISE_MNAT,
    threshold_mnat: float = VISUAL_THRESHOLD_REF_MNAT,
) -> dict[str, dict[str, Any]]:
    """Compute per-horizon visual plateau metrics relative to each slice smallest batch."""
    by_slice: dict[str, list[RunPoint]] = {}
    for pt in selected_points:
        by_slice.setdefault(pt.slice_id, []).append(pt)

    reads: dict[str, dict[str, Any]] = {}
    for sdef in SLICE_DEFINITIONS:
        sid = sdef.slice_id
        pts = sorted(by_slice.get(sid, []), key=lambda p: p.batch_size)
        if not pts:
            continue
        base_val = pts[0].metric_value(metric)
        batches = [p.batch_size for p in pts]
        losses = [p.metric_value(metric) for p in pts]
        deltas = [1000.0 * (v - base_val) for v in losses]

        within_noise = [b for b, d in zip(batches, deltas, strict=True) if d <= noise_band_mnat]
        below_ref = [b for b, d in zip(batches, deltas, strict=True) if d < threshold_mnat]
        crossing = interpolate_direct_threshold_batch(
            batches, deltas, threshold_mnat=threshold_mnat
        )

        reads[sid] = {
            "slice_id": sid,
            "slice_label": sdef.label,
            "tokens": sdef.tokens,
            "metric": metric,
            "min_batch_size": batches[0],
            "max_batch_size": batches[-1],
            "min_batch_loss": base_val,
            "batches": batches,
            "losses": losses,
            "deltas_mnat": deltas,
            "max_delta_mnat": max(deltas),
            "max_batch_within_noise": max(within_noise) if within_noise else batches[0],
            "max_batch_below_ref_threshold": max(below_ref) if below_ref else batches[0],
            "direct_threshold_batch": crossing,
            "flat_through_max_batch": crossing is None and max(deltas) < threshold_mnat,
        }
    return reads


def bcrit_power_law(tokens: float | np.ndarray, b0: float, gamma: float, t0: float = REF_TOKENS_T0) -> Any:
    """Evaluate B_crit(T) = B_0 * (T / T_0)^gamma."""
    return b0 * np.power(np.asarray(tokens, dtype=float) / float(t0), gamma)


def _predict_mccandlish(
    params: np.ndarray,
    tokens: np.ndarray,
    batches: np.ndarray,
    *,
    variant: str,
    t0: float = REF_TOKENS_T0,
) -> np.ndarray:
    u = np.log(tokens / t0)
    if variant == "5p_quad":
        a, b, c, log_b0, gamma = params
        l0 = a - b * u + c * (u**2)
        slope = np.maximum(1e-6, b - 2.0 * c * u)
    elif variant == "4p_tied":
        a, b, log_b0, gamma = params
        l0 = a - b * u
        slope = np.full_like(u, b)
    elif variant == "5p_free_s":
        a, b, s, log_b0, gamma = params
        l0 = a - b * u
        slope = np.full_like(u, s)
    else:
        raise ValueError(f"Unknown McCandlish fit variant {variant!r}")

    bc = np.exp(log_b0) * np.power(tokens / t0, gamma)
    return l0 + slope * np.log1p(batches / bc)


def _fit_mccandlish_single(
    tokens: np.ndarray,
    batches: np.ndarray,
    losses: np.ndarray,
    *,
    variant: str,
    t0: float = REF_TOKENS_T0,
) -> tuple[np.ndarray, float]:
    """Multi-start trust-region nonlinear least squares fit for one McCandlish variant."""
    u = np.log(tokens / t0)
    # Linear initial estimate for L_0(T) = a - b * u using smallest batches per unique T.
    min_mask = np.zeros_like(tokens, dtype=bool)
    for t_val in np.unique(tokens):
        idx_t = np.where(tokens == t_val)[0]
        min_mask[idx_t[np.argmin(batches[idx_t])]] = True
    if np.sum(min_mask) >= 2 and np.std(u[min_mask]) > 0:
        slope_lin, intercept_lin = np.polyfit(u[min_mask], losses[min_mask], 1)
        a_init = float(intercept_lin)
        b_init = float(max(1e-3, -slope_lin))
    else:
        a_init = float(np.mean(losses))
        b_init = 0.016

    if variant == "5p_quad":
        lb = np.array([-np.inf, 1e-4, -0.05, _LOG_B0_BOUNDS[0], _GAMMA_BOUNDS[0]])
        ub = np.array([np.inf, 0.50, 0.05, _LOG_B0_BOUNDS[1], _GAMMA_BOUNDS[1]])
    elif variant == "4p_tied":
        lb = np.array([-np.inf, 1e-4, _LOG_B0_BOUNDS[0], _GAMMA_BOUNDS[0]])
        ub = np.array([np.inf, 0.50, _LOG_B0_BOUNDS[1], _GAMMA_BOUNDS[1]])
    elif variant == "5p_free_s":
        lb = np.array([-np.inf, 1e-4, 1e-4, _LOG_B0_BOUNDS[0], _GAMMA_BOUNDS[0]])
        ub = np.array([np.inf, 0.50, 0.50, _LOG_B0_BOUNDS[1], _GAMMA_BOUNDS[1]])
    else:
        raise ValueError(f"Unknown variant {variant!r}")

    def _res(p: np.ndarray) -> np.ndarray:
        return _predict_mccandlish(p, tokens, batches, variant=variant, t0=t0) - losses

    best_params: np.ndarray | None = None
    best_cost = float("inf")
    b0_grid = (250.0, 1000.0, 2500.0, 8000.0, 30000.0)
    gamma_grid = (0.15, 0.46, 0.85)
    for b0_g in b0_grid:
        log_b0_g = math.log(b0_g)
        for g_g in gamma_grid:
            if variant == "5p_quad":
                p0 = np.array([a_init, b_init, 0.0, log_b0_g, g_g], dtype=float)
            elif variant == "4p_tied":
                p0 = np.array([a_init, b_init, log_b0_g, g_g], dtype=float)
            else:
                p0 = np.array([a_init, b_init, b_init, log_b0_g, g_g], dtype=float)
            p0 = np.clip(p0, lb + 1e-6, ub - 1e-6)
            res = optimize.least_squares(_res, p0, bounds=(lb, ub), method="trf", max_nfev=4000)
            if math.isfinite(res.cost) and res.cost < best_cost:
                best_cost = float(res.cost)
                best_params = res.x.copy()

    assert best_params is not None
    return best_params, best_cost


def fit_joint_mccandlish(
    points: list[RunPoint],
    *,
    metric: str = PRIMARY_METRIC,
    variant: str = "5p_quad",
    t0: float = REF_TOKENS_T0,
    cap_fraction: float = DEFAULT_CAP_FRACTION,
    n_bootstrap: int = 200,
    bootstrap_seed: int = 2026,
) -> dict[str, Any]:
    """Fit joint McCandlish effective-token model and compute bootstrap confidence intervals."""
    if len(points) < 6:
        raise ValueError(f"Need at least 6 points for joint McCandlish fit, got {len(points)}")
    tokens = np.array([p.tokens for p in points], dtype=float)
    batches = np.array([p.batch_size for p in points], dtype=float)
    losses = np.array([p.metric_value(metric) for p in points], dtype=float)

    params, _cost = _fit_mccandlish_single(tokens, batches, losses, variant=variant, t0=t0)
    preds = _predict_mccandlish(params, tokens, batches, variant=variant, t0=t0)
    residuals = losses - preds
    rmse_mnat = float(np.sqrt(np.mean(residuals**2)) * 1000.0)
    max_abs_err_mnat = float(np.max(np.abs(residuals)) * 1000.0)

    if variant == "5p_quad":
        a, b, c, log_b0, gamma = [float(x) for x in params]
        param_dict = {"a": a, "b": b, "c": c, "B0": math.exp(log_b0), "gamma": gamma}
        s_at_t0_mnat = b * 1000.0
    elif variant == "4p_tied":
        a, b, log_b0, gamma = [float(x) for x in params]
        param_dict = {"a": a, "b": b, "B0": math.exp(log_b0), "gamma": gamma}
        s_at_t0_mnat = b * 1000.0
    else:
        a, b, s, log_b0, gamma = [float(x) for x in params]
        param_dict = {"a": a, "b": b, "s": s, "B0": math.exp(log_b0), "gamma": gamma}
        s_at_t0_mnat = s * 1000.0

    b0 = float(param_dict["B0"])
    gamma_val = float(param_dict["gamma"])
    at_upper_bound = bool(log_b0 >= _LOG_B0_BOUNDS[1] - 0.05)

    horizons = {
        "10.3B": 10.3e9,
        "41.2B": 41.2e9,
        "123.5B": 123.5e9,
        "4T": HERO_TOKENS_4T,
    }
    bcrit_by_horizon = {
        label: float(bcrit_power_law(t_val, b0, gamma_val, t0=t0))
        for label, t_val in horizons.items()
    }
    cap_by_horizon = {
        label: float(cap_fraction * val) for label, val in bcrit_by_horizon.items()
    }

    boot_b0: list[float] = []
    boot_gamma: list[float] = []
    boot_cap_4t: list[float] = []
    if n_bootstrap > 0:
        rng = np.random.default_rng(bootstrap_seed)
        # Wild residual bootstrap preserves exact (T, B) design matrix.
        for _ in range(n_bootstrap):
            signs = rng.choice([-1.0, 1.0], size=len(residuals))
            y_boot = preds + residuals * signs
            p_boot, _ = _fit_mccandlish_single(tokens, batches, y_boot, variant=variant, t0=t0)
            b0_b = math.exp(float(p_boot[-2]))
            g_b = float(p_boot[-1])
            boot_b0.append(b0_b)
            boot_gamma.append(g_b)
            boot_cap_4t.append(float(cap_fraction * bcrit_power_law(HERO_TOKENS_4T, b0_b, g_b, t0=t0)))

    def _ci90(vals: list[float]) -> list[float] | None:
        if not vals:
            return None
        lo, hi = np.percentile(vals, [5.0, 95.0])
        return [float(lo), float(hi)]

    return {
        "variant": variant,
        "metric": metric,
        "num_points": len(points),
        "num_params": len(params),
        "t0_tokens": t0,
        "params": param_dict,
        "effective_token_slope_at_t0_mnat": s_at_t0_mnat,
        "rmse_mnat": rmse_mnat,
        "max_abs_residual_mnat": max_abs_err_mnat,
        "hit_upper_b0_bound": at_upper_bound,
        "bcrit_by_horizon": bcrit_by_horizon,
        "operating_cap_fraction": cap_fraction,
        "operating_cap_by_horizon": cap_by_horizon,
        "ci90": {
            "B0": _ci90(boot_b0),
            "gamma": _ci90(boot_gamma),
            "operating_cap_4T": _ci90(boot_cap_4t),
        },
        "residuals_mnat": [
            {
                "run_id": pt.run_id,
                "slice_id": pt.slice_id,
                "batch_size": pt.batch_size,
                "observed": float(y_obs),
                "predicted": float(y_hat),
                "residual_mnat": float((y_obs - y_hat) * 1000.0),
            }
            for pt, y_obs, y_hat in zip(points, losses, preds, strict=True)
        ],
    }


def correlate_passive_lr_diagnostics(
    all_points: list[RunPoint],
    guard_summary: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Passively correlate #652 optim/reproj_loss_penalty and norm_shrinkage against loss jumps."""
    by_slice_min: dict[str, RunPoint] = {}
    for pt in all_points:
        if not pt.is_lr_guard:
            cur = by_slice_min.get(pt.slice_id)
            if cur is None or pt.batch_size < cur.batch_size:
                by_slice_min[pt.slice_id] = pt

    rows: list[dict[str, Any]] = []
    for pt in all_points:
        base = by_slice_min.get(pt.slice_id)
        delta_novel_mnat = (
            1000.0 * (pt.val_novel_loss - base.val_novel_loss) if base is not None else 0.0
        )
        rows.append(
            {
                "run_id": pt.run_id,
                "slice_id": pt.slice_id,
                "batch_size": pt.batch_size,
                "lr_guard_multiplier": pt.lr_guard_multiplier,
                "muonh_lr": pt.muonh_lr,
                "delta_novel_mnat": delta_novel_mnat,
                "reproj_loss_penalty_mnat": (
                    pt.reproj_loss_penalty * 1000.0 if pt.reproj_loss_penalty is not None else None
                ),
                "norm_shrinkage": pt.norm_shrinkage,
            }
        )

    def _safe_corr(xs: list[float], ys: list[float]) -> dict[str, float | None]:
        if len(xs) < 3 or float(np.ptp(xs)) < 1e-12 or float(np.ptp(ys)) < 1e-12:
            return {"pearson_r": None, "spearman_rho": None, "n": len(xs)}
        pr, _ = stats.pearsonr(xs, ys)
        sr, _ = stats.spearmanr(xs, ys)
        return {
            "pearson_r": float(pr) if math.isfinite(float(pr)) else None,
            "spearman_rho": float(sr) if math.isfinite(float(sr)) else None,
            "n": len(xs),
        }

    reproj_pairs = [
        (r["reproj_loss_penalty_mnat"], r["delta_novel_mnat"])
        for r in rows
        if r["reproj_loss_penalty_mnat"] is not None
    ]
    shrink_pairs = [
        (r["norm_shrinkage"], r["delta_novel_mnat"])
        for r in rows
        if r["norm_shrinkage"] is not None
    ]
    guard_pairs = [
        t
        for entry in guard_summary.values()
        for t in entry.get("transitions", [])
    ]

    return {
        "per_run": rows,
        "reproj_penalty_vs_delta_novel": _safe_corr(
            [p[0] for p in reproj_pairs], [p[1] for p in reproj_pairs]
        ),
        "norm_shrinkage_vs_delta_novel": _safe_corr(
            [p[0] for p in shrink_pairs], [p[1] for p in shrink_pairs]
        ),
        "guard_comparisons": guard_pairs,
    }


def analyze_receipts(
    receipts: list[dict[str, Any]],
    *,
    cap_fraction: float = DEFAULT_CAP_FRACTION,
    n_bootstrap: int = 200,
    recovery_threshold_mnat: float = DEFAULT_GUARD_RECOVERY_THRESHOLD_MNAT,
) -> dict[str, Any]:
    """Run complete Issue #655 analysis across all completed receipts."""
    all_points = load_completed_run_points(receipts)
    selected_points, guard_summary = evaluate_lr_guard_and_select_points(
        all_points,
        recovery_threshold_mnat=recovery_threshold_mnat,
    )
    core_1x_points = [p for p in all_points if not p.is_lr_guard]

    visual_reads = {
        metric: compute_visual_plateau_reads(selected_points, metric=metric)
        for metric in CROSS_CHECK_METRICS
    }

    primary_fits = {
        variant: fit_joint_mccandlish(
            selected_points,
            metric=PRIMARY_METRIC,
            variant=variant,
            cap_fraction=cap_fraction,
            n_bootstrap=n_bootstrap,
        )
        for variant in ("5p_quad", "4p_tied", "5p_free_s")
    }

    cross_check_fits = {
        metric: fit_joint_mccandlish(
            selected_points,
            metric=metric,
            variant="5p_quad",
            cap_fraction=cap_fraction,
            n_bootstrap=min(100, n_bootstrap),
        )
        for metric in CROSS_CHECK_METRICS
        if metric != PRIMARY_METRIC
    }

    cross_check_fits_4p_tied = {
        metric: fit_joint_mccandlish(
            selected_points,
            metric=metric,
            variant="4p_tied",
            cap_fraction=cap_fraction,
            n_bootstrap=min(100, n_bootstrap),
        )
        for metric in CROSS_CHECK_METRICS
        if metric != PRIMARY_METRIC
    }

    core_1x_only_fit = fit_joint_mccandlish(
        core_1x_points,
        metric=PRIMARY_METRIC,
        variant="5p_quad",
        cap_fraction=cap_fraction,
        n_bootstrap=min(100, n_bootstrap),
    )

    passive_lr = correlate_passive_lr_diagnostics(all_points, guard_summary)
    s3_read = visual_reads[PRIMARY_METRIC].get("s3")
    flat_123b_through_2048 = bool(
        s3_read is not None and s3_read.get("flat_through_max_batch", False)
    )

    return {
        "primary_metric": PRIMARY_METRIC,
        "num_completed_runs": len(all_points),
        "num_selected_points": len(selected_points),
        "paired_novel_noise_floor_mnat": PILOT_PAIRED_NOVEL_NOISE_MNAT,
        "visual_threshold_ref_mnat": VISUAL_THRESHOLD_REF_MNAT,
        "flat_123b_through_2048": flat_123b_through_2048,
        "guard_summary": guard_summary,
        "visual_plateau_reads": visual_reads,
        "primary_mccandlish_fits": primary_fits,
        "cross_check_mccandlish_fits": cross_check_fits,
        "cross_check_mccandlish_fits_4p_tied": cross_check_fits_4p_tied,
        "core_1x_only_mccandlish_fit": core_1x_only_fit,
        "passive_lr_diagnostics": passive_lr,
        "all_runs": [asdict(p) for p in all_points],
        "selected_runs": [asdict(p) for p in selected_points],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Issue #655 completed run receipts")
    parser.add_argument("--receipts-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=200)
    args = parser.parse_args(argv)

    receipts = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(args.receipts_dir.glob("*.json"))
    ]
    summary = analyze_receipts(receipts, n_bootstrap=args.bootstrap)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    fit = summary["primary_mccandlish_fits"]["5p_quad"]
    print(
        f"Analyzed {summary['num_completed_runs']} runs; "
        f"B0={fit['params']['B0']:.1f}, gamma={fit['params']['gamma']:.3f}, "
        f"0.2*B_crit(4T)={fit['operating_cap_by_horizon']['4T']:.0f}, "
        f"RMSE={fit['rmse_mnat']:.3f} mnat"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
