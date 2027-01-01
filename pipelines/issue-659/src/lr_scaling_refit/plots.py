"""Deterministic 2x2 results figure overlaying measured Issue #659 data on pre-registered priors."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from marin_dna.models.bimamba_moe.scaling import DEFAULT_SEQ_LEN
from matplotlib import ticker
from matplotlib.lines import Line2D

from lr_scaling_refit.analysis import HERO_TOKENS, predict_with_ci
from lr_scaling_refit.spec import PRODUCTION_CELLS, baseline_658_heuristic

WIDTH_COLORS: dict[int, str] = {
    384: "#1f78b4",
    512: "#e66101",
    768: "#0f7a5c",
    1024: "#7b3294",
}
FIT_COLOR = "#2b2d42"

# Measured pilot d=512 sweeps from Issue #643 Figure 3B (preserved from pre-registration preview).
PILOT_643_TOKENS = np.array([4.12e9, 12.35e9, 41.15e9], dtype=np.float64)
PILOT_643_RATIO = np.array([0.96, 1.31, 1.46], dtype=np.float64)
PILOT_643_ERR_LO = np.array([0.96 - 0.76, 1.31 - 1.00, 1.46 - 1.20], dtype=np.float64)
PILOT_643_ERR_HI = np.array([1.21 - 0.96, 1.72 - 1.31, 1.77 - 1.46], dtype=np.float64)


def build_results_figure(
    analysis: dict[str, Any],
    *,
    out_svg: Path,
    out_png: Path | None = None,
    metric: str = "val/loss",
    selected_family: str | None = None,
) -> dict[str, Any]:
    """Render deterministic 2x2 results SVG overlaying measured outcomes onto pre-registered priors."""
    plt.rcParams.update(
        {
            "font.size": 10.0,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "svg.fonttype": "path",
            "svg.hashsalt": "mdna-issue-659-results-v1",
        }
    )

    scaling = analysis["scaling_fits"][metric]
    if not scaling.get("ok"):
        raise ValueError(f"Scaling analysis for {metric!r} is incomplete")

    width_dec = scaling["width_decision"]
    if selected_family is None:
        selected_family = "free_3p" if width_dec["keep_nonzero_q"] else "complete_d_q0"
    chosen_fit = scaling["benchmarks"][selected_family]
    fit_3p = scaling["benchmarks"]["free_3p"]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.65), dpi=180)
    axA, axB = axes[0, 0], axes[0, 1]
    axC, axD = axes[1, 0], axes[1, 1]

    # ==========================================================================
    # PANEL A: Completed 13-cell grid annotated with measured LR* / active rule
    # ==========================================================================
    axA.axhspan(960, 1175, color=WIDTH_COLORS[1024], alpha=0.075, zorder=0)
    axA.axvspan(14.5, 68.0, color="#888888", alpha=0.07, zorder=0)

    opt_by_cell = {row["cell_id"]: row for row in scaling["cell_optima"]}
    for d in (384, 512, 768, 1024):
        core_cells = [c for c in PRODUCTION_CELLS if c.hidden_size == d and not c.is_ortho_b]
        ts = [c.tokens / 1e9 for c in core_cells]
        axA.plot(ts, [d] * len(ts), "-", color=WIDTH_COLORS[d], lw=2.0, alpha=0.55, zorder=3)
        for c in core_cells:
            t_b = c.tokens / 1e9
            row = opt_by_cell.get(c.cell_id)
            axA.scatter(
                [t_b],
                [d],
                s=95,
                color=WIDTH_COLORS[d],
                edgecolors="black",
                lw=0.9,
                zorder=5,
            )
            if row is not None:
                ratio = row["lr_star"] / row["baseline_muonh_lr"]
                has_ortho_overlay = any(
                    oc.hidden_size == d and oc.tokens == c.tokens and oc.is_ortho_b
                    for oc in PRODUCTION_CELLS
                )
                if d == 384 and has_ortho_overlay:
                    y_pos, va_pos = d - 58, "top"
                else:
                    y_off = 64 if (c.has_wsm_branch or has_ortho_overlay) else 42
                    y_pos, va_pos = d + y_off, "bottom"
                axA.text(
                    t_b,
                    y_pos,
                    f"{ratio:.2f}x",
                    ha="center",
                    va=va_pos,
                    fontsize=7.1,
                    fontweight="bold",
                    color=WIDTH_COLORS[d],
                    zorder=8,
                )
            if c.has_wsm_branch:
                axA.scatter(
                    [t_b],
                    [d],
                    marker="D",
                    s=230,
                    facecolors="none",
                    edgecolors="#222222",
                    lw=1.5,
                    zorder=7,
                )
        for c in (c for c in PRODUCTION_CELLS if c.hidden_size == d and c.is_ortho_b):
            t_b = c.tokens / 1e9
            axA.scatter(
                [t_b],
                [d],
                marker="s",
                s=185,
                facecolors="none",
                edgecolors="#b85d00",
                lw=1.55,
                ls="--",
                zorder=6,
            )

    alpha_b = scaling["benchmarks"]["free_4p"]["params"]["alpha_B"]
    axA.text(
        6.7,
        1152,
        f"4p batch slope:\n"
        f"α_B = {alpha_b['value']:.3f} (√B = 0.50)\n"
        f"95% CI: {alpha_b['ci95_low']:.2f}–{alpha_b['ci95_high']:.2f}\n"
        f"Compute: {analysis.get('total_gpu_hours', 0.0):,.0f} GPU-h",
        ha="left",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        color="#155a8a",
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#f0f7fc",
            "edgecolor": "#1f78b4",
            "alpha": 0.95,
        },
    )
    axA.set_xscale("log")
    axA.set_xlim(6.2, 340.0)
    axA.set_ylim(185, 1185)
    axA.set_xticks([8, 16, 32, 64, 128, 256])
    axA.set_xticklabels(["8B", "16B", "32B", "64B", "128B", "256B"], fontsize=8.8)
    axA.xaxis.set_minor_locator(ticker.NullLocator())
    axA.set_yticks([384, 512, 768, 1024])
    axA.set_yticklabels(
        ["384\n(EP=1)", "512\n(EP=1)", "768\n(EP=1)", "1,024\n(EP=8)"],
        fontsize=8.6,
        fontweight="bold",
    )
    axA.set_xlabel("Training Tokens T per Cell (log scale)", fontsize=9.6)
    axA.set_ylabel("Model Width d", fontsize=9.6)
    axA.set_title("A. Measured Optima (LR* / Active Rule) Across Grid", pad=9)

    # ==========================================================================
    # PANEL B: Measured LR bowls (focal cells) & branched WSM tails
    # ==========================================================================
    axB.axvspan(0.80, 1.20, color="#0f7a5c", alpha=0.09, zorder=0)
    axB.axhline(0.6, color="#0f7a5c", ls=":", lw=1.05, alpha=0.7, zorder=1)

    focal_cells = [
        ("d512_t64b", 512, "d=512 @ 64B"),
        ("d768_t128b", 768, "d=768 @ 128B"),
        ("d1024_t64b", 1024, "d=1,024 @ 64B"),
    ]
    max_y_b = 4.0
    for cid, d, _label in focal_cells:
        bowl = analysis["cell_bowls"].get(cid, {}).get(metric, {})
        if not bowl.get("ok"):
            continue
        col = WIDTH_COLORS[d]
        lr_star = float(bowl["lr_star"])
        min_loss = float(bowl["min_loss"])
        pc = bowl["poly_centered"]
        pts = bowl["points"]
        xs_rel = np.array([p["muonh_lr"] / lr_star for p in pts], dtype=np.float64)
        ys_mnat = np.array([(p["loss"] - min_loss) * 1000.0 for p in pts], dtype=np.float64)
        max_y_b = max(max_y_b, float(np.max(ys_mnat)) + 1.5)

        lr_grid = np.geomspace(
            min(p["muonh_lr"] for p in pts) * 0.9, max(p["muonh_lr"] for p in pts) * 1.1, 100
        )
        dx = np.log(lr_grid) - float(pc["x_mean"])
        y_curve = (
            float(pc["a"]) * dx * dx + float(pc["b"]) * dx + float(pc["c"]) - min_loss
        ) * 1000.0
        axB.plot(lr_grid / lr_star, y_curve, "-", color=col, lw=1.8, alpha=0.85, zorder=3)
        axB.scatter(xs_rel, ys_mnat, s=54, color=col, edgecolors="black", lw=0.8, zorder=5)
        axB.scatter(
            [1.0], [0.0], marker="*", s=135, color=col, edgecolors="black", lw=0.75, zorder=7
        )

    # Overlay measured WSM branches relative to their paired WSD cell minimum, colored by width
    wsm_pairs = analysis.get("wsm_vs_wsd", {}).get("pairs", [])
    for cid, d_wsm, wsm_lbl in (
        ("d512_t64b", 512, "512 WSM"),
        ("d768_t128b", 768, "768 WSM"),
    ):
        wsd_bowl = analysis["cell_bowls"].get(cid, {}).get(metric, {})
        if not wsd_bowl.get("ok"):
            continue
        col = WIDTH_COLORS[d_wsm]
        lr_star = float(wsd_bowl["lr_star"])
        min_loss = float(wsd_bowl["min_loss"])
        c_pairs = [p for p in wsm_pairs if p["cell_id"] == cid and metric in p.get("metrics", {})]
        if not c_pairs:
            continue
        xs_w = np.array([p["muonh_lr"] / lr_star for p in c_pairs], dtype=np.float64)
        ys_w = np.array(
            [(p["metrics"][metric]["wsm_loss"] - min_loss) * 1000.0 for p in c_pairs],
            dtype=np.float64,
        )
        max_y_b = max(max_y_b, float(np.max(ys_w)) + 1.5)
        axB.plot(xs_w, ys_w, ":", color=col, lw=1.6, alpha=0.88, zorder=6)
        axB.scatter(
            xs_w, ys_w, marker="D", s=62, facecolors=col, edgecolors="#111111", lw=1.25, zorder=8
        )
        mid_idx = 1 if len(xs_w) > 1 else 0
        y_pad = 0.045 * max(max_y_b, 8.0)
        if d_wsm == 768:
            lbl_x = float(np.sqrt(xs_w[mid_idx] * xs_w[-1]))
            lbl_y = float(max(ys_w[mid_idx], ys_w[-1])) + y_pad * 0.7
            lbl_va = "bottom"
        else:
            lbl_x = float(xs_w[mid_idx]) * 1.10
            lbl_y = float(ys_w[mid_idx]) - y_pad
            lbl_va = "top"
        axB.text(
            lbl_x,
            lbl_y,
            wsm_lbl,
            ha="center" if d_wsm == 768 else "left",
            va=lbl_va,
            fontsize=7.1,
            fontweight="bold",
            color=col,
            zorder=9,
        )

    y_top_b = min(max(max_y_b, 6.0), 25.0)
    axB.text(
        1.0,
        y_top_b - 0.35,
        "±20% band",
        ha="center",
        va="top",
        fontsize=6.8,
        fontweight="bold",
        color="#0f7a5c",
        alpha=0.85,
        zorder=4,
    )
    axB.set_xscale("log")
    axB.set_xlim(0.32, 3.1)
    axB.set_ylim(-0.6, y_top_b)
    axB.set_xticks([0.4, 0.7, 1.0, 1.5, 2.5])
    axB.set_xticklabels(["0.4x", "0.7x", "1.0x", "1.5x", "2.5x"], fontsize=8.6, fontweight="bold")
    axB.xaxis.set_minor_locator(ticker.NullLocator())
    axB.set_xlabel("Applied LR Relative to Cell Optimum η*", fontsize=9.5)
    axB.set_ylabel("Excess Val Loss vs. WSD Cell Min\n(mnat, lower is better)", fontsize=9.4)
    axB.set_title("B. Measured Bowls & Branched WSM Tails", pad=9)

    # ==========================================================================
    # PANEL C: Width-slope check vs pre-registered priors
    # ==========================================================================
    d_grid = np.geomspace(340, 2300, 200)
    axC.axvspan(1280, 2048, color="#377eb8", alpha=0.09, zorder=0)
    axC.fill_between(
        d_grid,
        (d_grid / 512.0) ** -0.14,
        (d_grid / 512.0) ** +0.14,
        color="#0f7a5c",
        alpha=0.09,
        zorder=1,
    )
    # Faint pre-registered priors
    axC.axhline(1.0, color="#666666", ls="-", lw=1.4, alpha=0.45, zorder=2)
    axC.plot(
        d_grid, (d_grid / 512.0) ** -0.345, ls="--", color="#1f78b4", lw=1.5, alpha=0.45, zorder=2
    )

    q_3p = fit_3p["params"]["q"]
    p_3p = fit_3p["params"]["p"]["value"]
    c0_3p = fit_3p["params"]["c0"]["value"]
    y_fit_d = (d_grid / 512.0) ** q_3p["value"]
    y_lo_d = (d_grid / 512.0) ** q_3p["ci95_low"]
    y_hi_d = (d_grid / 512.0) ** q_3p["ci95_high"]
    axC.fill_between(
        d_grid,
        np.minimum(y_lo_d, y_hi_d),
        np.maximum(y_lo_d, y_hi_d),
        color=FIT_COLOR,
        alpha=0.16,
        zorder=3,
    )
    axC.plot(d_grid, y_fit_d, "-", color=FIT_COLOR, lw=2.2, zorder=4)

    # Partial residuals grouped by width (normalized to d=512 baseline)
    anchor_512 = math.exp(c0_3p + q_3p["value"] * math.log(512.0))
    for d in (384, 512, 768, 1024):
        d_rows = [r for r in scaling["cell_optima"] if r["hidden_size"] == d]
        if not d_rows:
            continue
        vals = [
            r["lr_star"] / (anchor_512 * (r["tokens_per_batch"] ** 0.50) * (r["tokens"] ** p_3p))
            for r in d_rows
        ]
        axC.scatter(
            [d] * len(vals),
            vals,
            s=46,
            color=WIDTH_COLORS[d],
            alpha=0.55,
            edgecolors="none",
            zorder=5,
        )
        gmean = math.exp(float(np.mean(np.log(vals))))
        axC.scatter(
            [d],
            [gmean],
            s=95,
            color=WIDTH_COLORS[d],
            edgecolors="black",
            lw=1.0,
            zorder=6,
        )

    axC.text(
        365,
        1.34,
        f"Free 3p: q = {q_3p['value']:+.3f} [{q_3p['ci95_low']:+.3f}, {q_3p['ci95_high']:+.3f}]\n"
        f"Decision: {'keep q ≠ 0' if width_dec['keep_nonzero_q'] else 'keep q = 0'}",
        ha="left",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        color=FIT_COLOR,
        bbox={
            "boxstyle": "round,pad=0.20",
            "facecolor": "white",
            "edgecolor": "#bbbbbb",
            "alpha": 0.95,
        },
    )
    axC.text(
        1620.0,
        1.36,
        "1e22 hero band",
        ha="center",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        color="#2b6cb0",
        alpha=0.9,
        zorder=4,
    )
    c_handles = [
        Line2D([0], [0], color=FIT_COLOR, lw=2.2, label="Free 3p (95% CI)"),
        Line2D([0], [0], color="#1f78b4", ls="--", lw=1.5, alpha=0.75, label="Mochi (q = -0.345)"),
        Line2D([0], [0], color="#666666", ls="-", lw=1.4, alpha=0.65, label="q = 0 (±20% band)"),
    ]
    axC.legend(
        handles=c_handles,
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=6.7,
        handlelength=1.9,
    )
    axC.set_xscale("log", base=2)
    axC.set_xlim(330, 2350)
    axC.set_ylim(0.50, 1.40)
    axC.set_xticks([384, 512, 768, 1024, 1536, 2048])
    axC.set_xticklabels(
        ["384", "512", "768", "1,024", "1,536", "2,048"], fontsize=8.6, fontweight="bold"
    )
    axC.xaxis.set_minor_locator(ticker.NullLocator())
    axC.set_yticks([0.6, 0.8, 1.0, 1.2])
    axC.set_yticklabels(["0.6x", "0.8x", "1.0x", "1.2x"], fontsize=8.6)
    axC.set_xlabel("Model Width d (log2 scale)", fontsize=9.6)
    lwo_q0 = scaling["benchmarks"]["complete_d_q0"]["leave_widest_out_1024_score"]["rmse_log"]
    lwo_3p = fit_3p["leave_widest_out_1024_score"]["rmse_log"]
    lwo_gain = lwo_q0 / lwo_3p if lwo_3p > 0 else float("nan")
    d1024_rows = [r for r in scaling["cell_optima"] if r["hidden_size"] == 1024]
    d1024_gmean = math.exp(
        float(
            np.mean(
                np.log(
                    [
                        r["lr_star"]
                        / (anchor_512 * (r["tokens_per_batch"] ** 0.50) * (r["tokens"] ** p_3p))
                        for r in d1024_rows
                    ]
                )
            )
        )
    )
    axC.annotate(
        f"Held-out d = 1,024\nLWO error {lwo_gain:.1f}x lower vs. q = 0",
        xy=(1024.0, d1024_gmean - 0.025),
        xytext=(960.0, 0.588),
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color=WIDTH_COLORS[1024],
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#faf5fc",
            "edgecolor": WIDTH_COLORS[1024],
            "alpha": 0.95,
            "lw": 0.9,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": WIDTH_COLORS[1024],
            "lw": 1.25,
            "shrinkA": 2,
            "shrinkB": 3,
        },
        zorder=9,
    )
    axC.set_ylabel("Width Factor on Optimal LR\n(relative to d = 512)", fontsize=9.4)
    axC.set_title("C. Width Decay Confirmed on Held-Out d = 1,024", pad=9)

    # ==========================================================================
    # PANEL D: Refit across widths (512, 1,024, 2,048) over pre-registered fan
    # ==========================================================================
    t_ext = np.geomspace(3.5e9, 5.2e12, 160)
    c_anc = 1.036
    y_delphi_prior = c_anc * (t_ext / 4.12e9) ** 0.20
    y_mochi_prior = c_anc * (t_ext / 4.12e9) ** 0.154 * (2048.0 / 512.0) ** -0.345

    axD.fill_between(t_ext, y_mochi_prior, y_delphi_prior, color="#377eb8", alpha=0.075, zorder=1)
    axD.plot(t_ext, y_delphi_prior, ls="--", color="#0f7a5c", lw=1.15, alpha=0.34, zorder=2)
    axD.plot(t_ext, y_mochi_prior, ls=":", color="#1f78b4", lw=1.25, alpha=0.38, zorder=2)
    axD.axhline(1.0, color="#d62728", lw=1.45, alpha=0.62, zorder=2)

    heuristic = baseline_658_heuristic()

    def _refit_ratio_curve(t_grid: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_m, y_lo, y_hi = [], [], []
        for t_val in t_grid:
            rec = heuristic.recommend(hidden_size=width, tokens=float(t_val), seq_len=DEFAULT_SEQ_LEN)
            tc = rec.train_config
            pred = predict_with_ci(
                chosen_fit,
                tokens_per_batch=tc.tokens_per_batch,
                tokens=float(t_val),
                hidden_size=width,
            )
            y_m.append(pred["lr"] / tc.muonh_lr)
            y_lo.append(pred["ci95_low"] / tc.muonh_lr)
            y_hi.append(pred["ci95_high"] / tc.muonh_lr)
        return (
            np.array(y_m, dtype=np.float64),
            np.array(y_lo, dtype=np.float64),
            np.array(y_hi, dtype=np.float64),
        )

    y_refit_arr, y_lo_arr, y_hi_arr = _refit_ratio_curve(t_ext, 2048)
    t_512 = np.geomspace(3.5e9, 4.2e11, 80)
    y_512_arr, _, _ = _refit_ratio_curve(t_512, 512)
    t_1024 = np.geomspace(1.2e10, 1.2e12, 80)
    y_1024_arr, _, _ = _refit_ratio_curve(t_1024, 1024)

    # Matching-width refit slices for d=512 and held-out d=1,024
    axD.plot(t_512, y_512_arr, "--", color=WIDTH_COLORS[512], lw=1.75, alpha=0.88, zorder=3)
    axD.plot(t_1024, y_1024_arr, "--", color=WIDTH_COLORS[1024], lw=1.85, alpha=0.90, zorder=3)

    # Hero d=2,048 refit + 95% CI
    axD.fill_between(t_ext, y_lo_arr, y_hi_arr, color=FIT_COLOR, alpha=0.18, zorder=3)
    axD.plot(t_ext, y_refit_arr, "-", color=FIT_COLOR, lw=2.35, zorder=4)

    # Pilot #643 d=512 points (faint) + new measured d=512 & held-out d=1,024 cells only
    axD.errorbar(
        PILOT_643_TOKENS,
        PILOT_643_RATIO,
        yerr=[PILOT_643_ERR_LO, PILOT_643_ERR_HI],
        fmt="o",
        markersize=5.0,
        color=WIDTH_COLORS[512],
        alpha=0.45,
        elinewidth=1.0,
        capsize=2.4,
        zorder=5,
    )
    for row in scaling["cell_optima"]:
        if row["hidden_size"] not in (512, 1024):
            continue
        axD.scatter(
            [row["tokens"]],
            [row["lr_star"] / row["baseline_muonh_lr"]],
            s=62,
            color=WIDTH_COLORS[row["hidden_size"]],
            edgecolors="black",
            lw=0.85,
            marker="s" if row["is_ortho_b"] else "o",
            zorder=6,
        )

    # Direct width-shift arrow showing why d=2,048 sits below d=512 and d=1,024
    t_arrow = 3.5e11
    y_arr_512 = float(np.interp(np.log(t_arrow), np.log(t_512), y_512_arr))
    y_arr_2048 = float(np.interp(np.log(t_arrow), np.log(t_ext), y_refit_arr))
    axD.annotate(
        "",
        xy=(t_arrow, y_arr_2048 + 0.05),
        xytext=(t_arrow, y_arr_512 - 0.05),
        arrowprops={"arrowstyle": "<->", "color": "#444444", "lw": 1.3},
        zorder=7,
    )
    axD.text(
        t_arrow * 1.13,
        0.5 * (y_arr_512 + y_arr_2048),
        "512 → 2,048\nwidth shift",
        ha="left",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        color="#333333",
        bbox={
            "boxstyle": "round,pad=0.14",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.88,
        },
        zorder=8,
    )

    # Direct right-edge labels on the faint Delphi/Mochi prior fan edges near 4T
    axD.text(
        3.2e12,
        float(np.interp(np.log(3.2e12), np.log(t_ext), y_delphi_prior)) + 0.16,
        "Delphi prior (q=0)",
        ha="right",
        va="bottom",
        fontsize=6.5,
        color="#0f7a5c",
        alpha=0.88,
        zorder=5,
    )
    axD.text(
        3.7e12,
        float(np.interp(np.log(3.7e12), np.log(t_ext), y_mochi_prior)) - 0.25,
        "Mochi prior (d=2,048)",
        ha="right",
        va="top",
        fontsize=6.5,
        color="#1f78b4",
        alpha=0.90,
        zorder=5,
    )

    axD.axvline(HERO_TOKENS, color="#333333", ls=":", lw=1.2, zorder=2)
    h2048 = chosen_fit["hero_1e22_predictions"]["2048"]
    alt_metric = "val/novel_loss" if metric == "val/loss" else "val/loss"
    alt_fit = (
        analysis.get("scaling_fits", {})
        .get(alt_metric, {})
        .get("benchmarks", {})
        .get(selected_family)
    )
    alt_note = ""
    if isinstance(alt_fit, dict) and "hero_1e22_predictions" in alt_fit:
        alt_h = alt_fit["hero_1e22_predictions"]["2048"]
        diff_pct = (alt_h["lr"] / h2048["lr"] - 1.0) * 100.0
        alt_note = f"\n{alt_metric}: {alt_h['ratio_vs_active']:.2f}x ({diff_pct:+.1f}%)"
    axD.text(
        4.2e9,
        4.52,
        f"Hero 4T, d=2,048 ({selected_family}):\n"
        f"{h2048['ratio_vs_active']:.2f}x active rule "
        f"[{h2048['ratio_ci95_low']:.2f}x, {h2048['ratio_ci95_high']:.2f}x]{alt_note}",
        ha="left",
        va="top",
        fontsize=7.2,
        fontweight="bold",
        color=FIT_COLOR,
        bbox={
            "boxstyle": "round,pad=0.20",
            "facecolor": "white",
            "edgecolor": "#bbbbbb",
            "alpha": 0.95,
        },
    )

    d_handles = [
        Line2D([0], [0], color=WIDTH_COLORS[512], ls="--", lw=1.75, label="Refit d=512 (+ #643 faint)"),
        Line2D([0], [0], color=WIDTH_COLORS[1024], ls="--", lw=1.85, label="Refit d=1,024"),
        Line2D([0], [0], color=FIT_COLOR, lw=2.3, label="Refit d=2,048 (hero, 95% CI)"),
        Line2D([0], [0], color="#d62728", ls="-", lw=1.5, alpha=0.72, label="Active #629 (T^-0.50)"),
    ]
    axD.legend(
        handles=d_handles,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.775),
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=6.6,
        handlelength=1.8,
    )
    axD.set_xscale("log")
    axD.set_xlim(3.4e9, 5.4e12)
    ymax_d = max(4.70, float(np.max(y_hi_arr)) * 1.12)
    axD.set_ylim(0.45, min(ymax_d, 7.0))
    axD.set_xticks([4e9, 1e10, 4e10, 2e11, 1e12, 4e12])
    axD.set_xticklabels(["4B", "10B", "40B", "200B", "1T", "4T"], fontsize=8.6)
    axD.xaxis.set_minor_locator(ticker.NullLocator())
    axD.set_xlabel("Training Tokens T (log scale)", fontsize=9.6)
    axD.set_ylabel("Optimal LR Relative to Active Rule\n(1x = $T^{-0.50}$ baseline)", fontsize=9.4)
    axD.set_title("D. Refit Across Widths & 1e22 Target", pad=9)

    shared_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=WIDTH_COLORS[384],
            ls="-",
            lw=1.6,
            markersize=6.4,
            markeredgecolor="black",
            label="d = 384",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color=WIDTH_COLORS[512],
            ls="-",
            lw=1.6,
            markersize=6.4,
            markeredgecolor="black",
            label="d = 512",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color=WIDTH_COLORS[768],
            ls="-",
            lw=1.6,
            markersize=6.4,
            markeredgecolor="black",
            label="d = 768",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color=WIDTH_COLORS[1024],
            ls="-",
            lw=1.6,
            markersize=6.4,
            markeredgecolor="black",
            label="d = 1,024 (held-out)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="#222222",
            ls="none",
            markersize=6.4,
            markerfacecolor="white",
            markeredgewidth=1.5,
            label="Branched WSM",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="#b85d00",
            ls="none",
            markersize=6.4,
            markerfacecolor="none",
            markeredgewidth=1.5,
            label="Ortho-B (B=128)",
        ),
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.935),
        ncol=6,
        frameon=True,
        facecolor="#fcfcfc",
        edgecolor="#dddddd",
        fontsize=7.6,
    )
    sp = chosen_fit["scaling_heuristic_params"]
    fig.suptitle(
        (
            f"Learning-Rate Scaling Refit ({metric}): "
            rf"$\eta^* \propto B^{{{sp['lr_tpb_exp']:.2f}}} \cdot T^{{{sp['lr_tokens_exp']:.3f}}} \cdot d^{{{sp['lr_dim_exp']:+.3f}}}$"
        ),
        fontsize=11.4,
        fontweight="bold",
        y=0.986,
    )
    fig.subplots_adjust(left=0.072, right=0.982, top=0.862, bottom=0.088, wspace=0.22, hspace=0.33)

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", metadata={"Date": None})
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, format="png", dpi=180)
    plt.close(fig)
    return {
        "out_svg": str(out_svg),
        "out_png": str(out_png) if out_png is not None else None,
        "selected_family": selected_family,
        "metric": metric,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Issue #659 results SVG figure")
    parser.add_argument("--analysis-json", type=Path, required=True)
    parser.add_argument("--out-svg", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, default=None)
    parser.add_argument("--metric", default="val/loss")
    parser.add_argument("--family", default=None)
    args = parser.parse_args(argv)
    analysis = json.loads(args.analysis_json.read_text(encoding="utf-8"))
    info = build_results_figure(
        analysis,
        out_svg=args.out_svg,
        out_png=args.out_png,
        metric=args.metric,
        selected_family=args.family,
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
