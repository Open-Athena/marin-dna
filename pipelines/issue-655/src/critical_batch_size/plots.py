"""Generate fig_critical_batch_results.svg overlaying measured results on the preview prior."""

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
from matplotlib import ticker
from matplotlib.lines import Line2D

from critical_batch_size.analysis import (
    DEFAULT_CAP_FRACTION,
    HERO_TOKENS_4T,
    PRIMARY_METRIC,
    REF_TOKENS_T0,
    bcrit_power_law,
)
from critical_batch_size.spec import (
    PILOT_PAIRED_NOVEL_NOISE_MNAT,
    SLICE_DEFINITIONS,
    VISUAL_THRESHOLD_REF_MNAT,
)

# Pre-registered mock prior constants from build_critical_batch_preview_fig.py.
PRIOR_S_MNAT = 16.0
PRIOR_T0 = REF_TOKENS_T0
PRIOR_B0 = 2000.0
PRIOR_GAMMA = 0.46

SLICE_COLORS: dict[str, str] = {
    "s1": "#1f78b4",
    "s2": "#e66101",
    "s3": "#7b3294",
}
SLICE_JITTERS: dict[str, float] = {
    "s1": 0.97,
    "s2": 1.00,
    "s3": 1.03,
}
COLOR_FIT = "#0f7a5c"
COLOR_GHOST = "#8f8f8f"


def _prior_bcrit(t: float | np.ndarray) -> Any:
    return bcrit_power_law(t, PRIOR_B0, PRIOR_GAMMA, t0=PRIOR_T0)


def _prior_mccandlish_delta(b_arr: np.ndarray, b_min: float, t_val: float) -> np.ndarray:
    bc = float(_prior_bcrit(t_val))
    return PRIOR_S_MNAT * np.log((1.0 + b_arr / bc) / (1.0 + b_min / bc))


def _fitted_mccandlish_delta(
    b_arr: np.ndarray,
    b_min: float,
    t_val: float,
    fit: dict[str, Any],
) -> np.ndarray:
    params = fit["params"]
    t0 = float(fit.get("t0_tokens", REF_TOKENS_T0))
    u = math.log(t_val / t0)
    variant = str(fit["variant"])
    if variant == "5p_quad":
        slope = max(1e-6, float(params["b"]) - 2.0 * float(params["c"]) * u)
    elif variant == "4p_tied":
        slope = float(params["b"])
    else:
        slope = float(params["s"])
    bc = float(bcrit_power_law(t_val, float(params["B0"]), float(params["gamma"]), t0=t0))
    return 1000.0 * slope * np.log((1.0 + b_arr / bc) / (1.0 + b_min / bc))


def render_results_figure(
    analysis: dict[str, Any],
    *,
    out_svg: Path,
    out_png: Path | None = None,
    fit_variant: str = "4p_tied",
    cap_fraction: float | None = None,
    cap_label: str | None = None,
) -> None:
    """Render Panel A/B/C results figure overlaid on faint pre-registered expectations."""
    plt.rcParams.update(
        {
            "font.size": 10.20,
            "axes.titlesize": 10.90,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "svg.fonttype": "path",
            "svg.hashsalt": "issue-655-critical-batch",
        }
    )

    fit = analysis["primary_mccandlish_fits"][fit_variant]
    fit_b0 = float(fit["params"]["B0"])
    fit_gamma = float(fit["params"]["gamma"])
    fit_t0 = float(fit.get("t0_tokens", REF_TOKENS_T0))
    resolved_cap_frac = (
        float(cap_fraction)
        if cap_fraction is not None
        else float(fit.get("operating_cap_fraction", DEFAULT_CAP_FRACTION))
    )

    visual_reads = analysis["visual_plateau_reads"][PRIMARY_METRIC]
    guard_summary = analysis["guard_summary"]
    all_runs = analysis["all_runs"]

    core_by_slice: dict[str, list[dict[str, Any]]] = {}
    guard_by_slice: dict[str, list[dict[str, Any]]] = {}
    for run in all_runs:
        if run.get("is_lr_guard"):
            guard_by_slice.setdefault(run["slice_id"], []).append(run)
        else:
            core_by_slice.setdefault(run["slice_id"], []).append(run)

    fig = plt.figure(figsize=(11.4, 7.65), dpi=180)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.24, 1.0], wspace=0.18)
    axA = fig.add_subplot(outer[0, 0])
    right_gs = outer[0, 1].subgridspec(2, 1, height_ratios=[1.08, 0.92], hspace=0.48)
    axB = fig.add_subplot(right_gs[0, 0])
    axC = fig.add_subplot(right_gs[1, 0])

    # ==========================================================================
    # PANEL A: Extrapolating B_crit(T) & Operating Cap to 4T Tokens
    # ==========================================================================
    t_grid = np.logspace(np.log10(4.5e9), np.log10(5.5e12), 700)
    b_exact = t_grid / (16384.0 * 8192.0)
    b_active = np.maximum(32.0, np.power(2.0, np.ceil(np.log2(np.maximum(b_exact, 1.0)))))

    axA.axhspan(1024, 4096, color="#377eb8", alpha=0.085, zorder=0)

    # Faint gray ghost of pre-registered prior (B0=2000, gamma=0.46, 0.2x cap).
    prior_bc = _prior_bcrit(t_grid)
    prior_cap = DEFAULT_CAP_FRACTION * prior_bc
    axA.plot(t_grid, prior_bc, "-", color=COLOR_GHOST, lw=1.4, alpha=0.35, zorder=1)
    axA.plot(t_grid, prior_cap, "--", color=COLOR_GHOST, lw=1.3, alpha=0.35, zorder=1)

    # Actual fitted B_crit(T) and operating cap in full color.
    fit_bc = bcrit_power_law(t_grid, fit_b0, fit_gamma, t0=fit_t0)
    fit_cap = resolved_cap_frac * fit_bc
    axA.fill_between(
        t_grid,
        np.minimum(fit_cap, 76000.0),
        np.minimum(fit_bc, 76000.0),
        color="#1b9e77",
        alpha=0.10,
        zorder=2,
    )
    axA.plot(t_grid, fit_bc, "-", color=COLOR_FIT, lw=2.3, alpha=0.92, zorder=4)
    axA.plot(t_grid, fit_cap, "--", color=COLOR_FIT, lw=2.2, alpha=0.96, zorder=4)

    # Active constant-step rule staircase.
    axA.step(t_grid, b_active, where="post", color="#d62728", lw=2.1, zorder=3)
    axA.scatter(
        [HERO_TOKENS_4T],
        [32768],
        marker="X",
        s=110,
        color="#d62728",
        edgecolor="black",
        lw=0.8,
        zorder=8,
    )
    axA.annotate(
        "1e22 active rule: B = 32k",
        xy=(HERO_TOKENS_4T * 0.89, 32768),
        xytext=(5.6e11, 43000),
        fontsize=8.1,
        fontweight="bold",
        color="#b01c1c",
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#fff5f5", "edgecolor": "#d62728", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.0},
    )

    for sdef in SLICE_DEFINITIONS:
        sid = sdef.slice_id
        col = SLICE_COLORS[sid]
        tx = sdef.tokens
        runs = sorted(core_by_slice.get(sid, []), key=lambda r: int(r["batch_size"]))
        bs = np.array([r["batch_size"] for r in runs], dtype=float)
        if len(bs) == 0:
            continue
        axA.plot([tx, tx], [bs.min(), bs.max()], color=col, lw=1.8, alpha=0.58, zorder=4)
        axA.scatter(
            np.full_like(bs, tx),
            bs,
            s=56,
            color=col,
            edgecolor="black",
            lw=0.75,
            zorder=6,
        )
        axA.text(
            tx,
            bs.min() * 0.72,
            f"{len(bs)} runs\n({sdef.label})",
            ha="center",
            va="top",
            fontsize=8.1,
            fontweight="bold",
            color=col,
        )
        vread = visual_reads.get(sid, {})
        bk = vread.get("direct_threshold_batch")
        if bk is not None and math.isfinite(float(bk)):
            axA.scatter(
                [tx],
                [float(bk)],
                marker="s",
                s=58,
                color=col,
                edgecolor="black",
                lw=0.9,
                zorder=8,
            )

    cap_4t = float(resolved_cap_frac * bcrit_power_law(HERO_TOKENS_4T, fit_b0, fit_gamma, t0=fit_t0))
    cap_4t_pow2 = max(32, 2 ** math.floor(math.log2(max(1.0, cap_4t))))
    cap_4t_plot = min(cap_4t, 65000.0)
    cap_4t_pow2_plot = min(float(cap_4t_pow2), 65000.0)
    axA.scatter(
        [HERO_TOKENS_4T],
        [cap_4t_plot],
        marker="o",
        s=66,
        color=COLOR_FIT,
        edgecolor="black",
        lw=0.95,
        zorder=8,
    )
    axA.scatter(
        [HERO_TOKENS_4T],
        [cap_4t_pow2_plot],
        marker="D",
        s=58,
        color="#1f5c96",
        edgecolor="black",
        lw=0.9,
        zorder=9,
    )
    cap_txt = (
        cap_label
        if cap_label is not None
        else f"{resolved_cap_frac:.2g}× B_crit(4T) ≈ {round(cap_4t):,}\nCalibrated pow2 cap: B = {cap_4t_pow2:,}"
    )
    axA.annotate(
        cap_txt,
        xy=(HERO_TOKENS_4T, cap_4t_pow2_plot),
        xytext=(2.15e12, max(360.0, min(580.0, cap_4t_pow2_plot * 0.24))),
        fontsize=7.7,
        fontweight="bold",
        color=COLOR_FIT,
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#eef8f4", "edgecolor": COLOR_FIT, "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": COLOR_FIT, "lw": 1.05, "connectionstyle": "arc3,rad=0.14"},
        zorder=8,
    )

    axA.text(
        4.2e11,
        2150,
        "1e22 hero batch\nrange (1k–4k)",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#1f5c96",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#377eb8", "alpha": 0.92},
        zorder=7,
    )
    axA.annotate(
        "Fitted B_crit(T)",
        xy=(1.5e11, float(bcrit_power_law(1.5e11, fit_b0, fit_gamma, t0=fit_t0)) * 1.05),
        xytext=(5.5e10, 8600),
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=COLOR_FIT,
        arrowprops={"arrowstyle": "->", "color": COLOR_FIT, "lw": 0.95},
        zorder=7,
    )
    axA.annotate(
        f"Operating cap ({resolved_cap_frac:.2g} × B_crit)",
        xy=(4.8e11, float(resolved_cap_frac * bcrit_power_law(4.8e11, fit_b0, fit_gamma, t0=fit_t0)) * 0.90),
        xytext=(6.4e11, 118),
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=COLOR_FIT,
        arrowprops={"arrowstyle": "->", "color": COLOR_FIT, "lw": 0.95},
        zorder=7,
    )
    axA.text(
        1.15e12,
        18000,
        "Active rule\n(B ∝ T)",
        ha="center",
        va="bottom",
        fontsize=8.1,
        fontweight="bold",
        color="#b01c1c",
    )
    fit_box_txt = (
        f"Fitted ({fit_variant}): B0={fit_b0:,.0f}, γ={fit_gamma:.2f}\n"
        f"RMSE={fit["rmse_mnat"]:.2f} mnat\n"
        f"Prior ghost: B0=2,000, γ=0.46"
    )
    axA.text(
        6.2e9,
        54000,
        fit_box_txt,
        ha="left",
        va="top",
        fontsize=7.7,
        fontweight="bold",
        color="#1e4d3e",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f4fbf8", "edgecolor": COLOR_FIT, "alpha": 0.94},
    )

    axA.set_xscale("log")
    axA.set_yscale("log", base=2)
    axA.set_xlim(5.0e9, 6.2e12)
    axA.set_ylim(11.0, 76000)
    axA.set_xticks([1e10, 4e10, 1e11, 5e11, 1e12, 4e12])
    axA.set_xticklabels(["10B", "40B", "100B", "500B", "1T", "4T"], fontsize=9.3)
    axA.xaxis.set_minor_locator(ticker.NullLocator())
    yticks_b = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    axA.set_yticks(yticks_b)
    axA.set_yticklabels(
        ["32", "64", "128", "256", "512", "1k", "2k", "4k", "8k", "16k", "32k"],
        fontsize=9.1,
    )
    axA.yaxis.set_minor_locator(ticker.NullLocator())
    axA.set_xlabel("Training Tokens T (log scale)", fontsize=10.1)
    axA.set_ylabel("Global Batch Size B (8,192-tok sequences, log2 scale)", fontsize=10.1)
    axA.set_title("A. Fitted B_crit(T) & Operating Cap vs. Pre-Registered Prior", pad=10)

    # ==========================================================================
    # PANEL B: Measured Δ val/novel_loss vs. Batch Size (Full Color Over Ghost)
    # ==========================================================================
    axB.axhspan(
        -PILOT_PAIRED_NOVEL_NOISE_MNAT,
        PILOT_PAIRED_NOVEL_NOISE_MNAT,
        color="#1b9e77",
        alpha=0.10,
        zorder=0,
    )
    axB.axhline(0.0, color="#666666", ls="--", lw=0.85, zorder=1)
    axB.axhline(
        VISUAL_THRESHOLD_REF_MNAT,
        color="#1f78b4",
        ls=":",
        lw=1.2,
        alpha=0.75,
        zorder=1,
    )

    all_y_vals: list[float] = [0.0, VISUAL_THRESHOLD_REF_MNAT]
    for sdef in SLICE_DEFINITIONS:
        sid = sdef.slice_id
        col = SLICE_COLORS[sid]
        jitter = SLICE_JITTERS[sid]
        tx = sdef.tokens
        runs_1x = sorted(core_by_slice.get(sid, []), key=lambda r: int(r["batch_size"]))
        if not runs_1x:
            continue
        b_pts = np.array([r["batch_size"] for r in runs_1x], dtype=float)
        base_loss = float(runs_1x[0]["val_novel_loss"])
        y_pts = np.array([1000.0 * (float(r["val_novel_loss"]) - base_loss) for r in runs_1x])
        all_y_vals.extend(y_pts.tolist())

        b_fine = np.geomspace(b_pts[0], b_pts[-1], 80)
        y_prior = _prior_mccandlish_delta(b_fine, float(b_pts[0]), tx)
        y_fit = _fitted_mccandlish_delta(b_fine, float(b_pts[0]), tx, fit)
        all_y_vals.extend([float(np.max(y_prior)), float(np.max(y_fit))])

        # Faint gray ghost of pre-registered mock McCandlish curve.
        axB.plot(b_fine * jitter, y_prior, "--", color=COLOR_GHOST, lw=1.25, alpha=0.36, zorder=2)
        # Actual fitted McCandlish curve in full color.
        axB.plot(b_fine * jitter, y_fit, "-", color=col, lw=2.0, alpha=0.90, zorder=4)
        # Measured 1.0x runs as filled circles.
        axB.scatter(
            b_pts * jitter,
            y_pts,
            s=56,
            color=col,
            edgecolor="black",
            lw=0.8,
            zorder=6,
        )

        # Direct +1.5 mnat threshold square if crossed.
        bk = visual_reads.get(sid, {}).get("direct_threshold_batch")
        if bk is not None and math.isfinite(float(bk)):
            axB.scatter(
                [float(bk) * jitter],
                [VISUAL_THRESHOLD_REF_MNAT],
                marker="s",
                s=46,
                color=col,
                edgecolor="black",
                lw=0.8,
                zorder=8,
            )

        # Any triggered 0.7x LR guard runs as filled triangles with dotted arrow from 1.0x.
        for tr in guard_summary.get(sid, {}).get("transitions", []):
            bx = float(tr["batch_size"]) * jitter
            y_10 = float(tr["delta_novel_1p0_mnat"])
            y_07 = float(tr["delta_novel_guard_mnat"])
            all_y_vals.extend([y_10, y_07])
            axB.annotate(
                "",
                xy=(bx, y_07),
                xytext=(bx, y_10),
                arrowprops={"arrowstyle": "->", "color": col, "ls": ":", "lw": 1.5},
                zorder=7,
            )
            axB.scatter(
                [bx],
                [y_07],
                marker="^",
                s=72,
                color=col,
                edgecolor="black",
                lw=0.85,
                zorder=8,
            )

    y_min = min(-2.15, min(all_y_vals) - 0.95)
    y_max = max(5.8, max(all_y_vals) + 1.4)
    axB.text(
        27.5,
        y_min + 0.34,
        "Shaded band: ±1.13 mnat paired noise plateau",
        ha="left",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color="#0f6b50",
    )
    axB.text(
        27.5,
        VISUAL_THRESHOLD_REF_MNAT + 0.25,
        "Direct threshold (+1.5 mnat)",
        ha="left",
        va="bottom",
        fontsize=7.3,
        color="#155a8a",
    )

    max_plotted_b = max((int(r["batch_size"]) for r in all_runs), default=2048)
    xticks_b = [32, 64, 128, 256, 512, 1024, 2048]
    while xticks_b[-1] < max_plotted_b:
        xticks_b.append(xticks_b[-1] * 2)
    xticklabels_b = [f"{b // 1024}k" if b >= 1024 else str(b) for b in xticks_b]

    axB.set_xscale("log", base=2)
    axB.set_xlim(24, max(2900.0, float(max_plotted_b) * 1.42))
    axB.set_ylim(y_min, y_max)
    axB.set_xticks(xticks_b)
    axB.set_xticklabels(xticklabels_b, fontsize=9.1, fontweight="bold")
    axB.xaxis.set_minor_locator(ticker.NullLocator())
    axB.set_xlabel("Global Batch Size B (8,192-tok sequences, log2 scale)", fontsize=9.6, labelpad=3)
    axB.set_ylabel("Δ val/novel_loss vs. min B\n(mnat, lower is better)", fontsize=9.7)
    axB.set_title("B. Measured Loss vs. Batch Size (Fit Over Prior)", pad=9)

    # ==========================================================================
    # PANEL C: 0.7x LR Guard Transitions Over Schematic Outcome Bowls
    # ==========================================================================
    lr_mult = np.linspace(0.42, 1.15, 120)
    bowl_excess = 3.1 + 18.0 * (np.log(lr_mult / 0.70)) ** 2
    y_10_ref = 3.1 + 18.0 * (np.log(1.0 / 0.70)) ** 2
    bowl_sat = y_10_ref + 9.5 * (np.log(lr_mult / 1.00)) ** 2

    axC.plot(lr_mult, bowl_excess, "--", color="#7b3294", lw=1.4, alpha=0.22, zorder=1)
    axC.plot(lr_mult, bowl_sat, ":", color="#b01c1c", lw=1.5, alpha=0.22, zorder=1)
    axC.axvline(1.0, color="#888888", ls="-", lw=0.7, alpha=0.35, zorder=1)
    axC.axvline(0.7, color="#888888", ls="-", lw=0.7, alpha=0.35, zorder=1)

    transitions = [
        tr
        for sdef in SLICE_DEFINITIONS
        for tr in guard_summary.get(sdef.slice_id, {}).get("transitions", [])
    ]
    c_y_vals = [0.5, 8.5]
    if transitions:
        # Sort by guard y-value and enforce minimum vertical spacing between label boxes.
        ordered_tr = sorted(transitions, key=lambda t: float(t["delta_novel_guard_mnat"]))
        min_gap = 2.45
        label_ys: list[float] = []
        for tr in ordered_tr:
            y_target = max(1.9, float(tr["delta_novel_guard_mnat"]))
            if label_ys and y_target < label_ys[-1] + min_gap:
                y_target = label_ys[-1] + min_gap
            label_ys.append(y_target)
        # If top label exceeds 9.3, shift the stack slightly upward within expanded ylim.
        c_y_vals.extend(label_ys)
        for tr, y_lbl in zip(ordered_tr, label_ys, strict=True):
            col = SLICE_COLORS.get(tr["slice_id"], "#333333")
            x_guard = float(tr["guard_lr_multiplier"])
            y_10 = float(tr["delta_novel_1p0_mnat"])
            y_07 = float(tr["delta_novel_guard_mnat"])
            c_y_vals.extend([y_10, y_07])
            axC.scatter([1.0], [y_10], s=64, color=col, edgecolor="black", lw=0.85, zorder=7)
            axC.scatter(
                [x_guard], [y_07], marker="^", s=74, color=col, edgecolor="black", lw=0.85, zorder=7
            )
            axC.annotate(
                "",
                xy=(x_guard + 0.015, y_07),
                xytext=(0.985, y_10),
                arrowprops={"arrowstyle": "->", "color": col, "lw": 1.8},
                zorder=6,
            )
            tag = "Outcome 1 (LR high)" if tr["outcome"] == "outcome_1_lr_excess" else "Outcome 2 (B_crit)"
            axC.annotate(
                f"{tr["slice_label"]} B={tr["batch_size"]}: {y_10:+.1f}→{y_07:+.1f}\n({tag})",
                xy=(x_guard - 0.012, y_07),
                xytext=(0.335, y_lbl),
                ha="left",
                va="center",
                fontsize=7.1,
                fontweight="bold",
                color=col,
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": col, "alpha": 0.94},
                arrowprops={"arrowstyle": "-", "color": col, "lw": 0.85, "alpha": 0.75},
                zorder=8,
            )
    else:
        triggered_labels = [
            sdef.label
            for sdef in SLICE_DEFINITIONS
            if guard_summary.get(sdef.slice_id, {}).get("guard_triggered")
        ]
        if triggered_labels:
            empty_msg = (
                f"0.7x LR guard triggered on {', '.join(triggered_labels)};\n"
                "guard check run(s) pending completion."
            )
            box_fc, box_ec = "#fff8eb", "#d99b26"
        else:
            empty_msg = (
                "No top batch size rose above the paired\n"
                "noise threshold (~2.26 mnat novel / 1.70 mnat val).\n"
                "No 0.7x LR guard check was triggered."
            )
            box_fc, box_ec = "#f8f9fa", "#bbbbbb"
        axC.text(
            0.80,
            5.0,
            empty_msg,
            ha="center",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color="#333333",
            bbox={"boxstyle": "round,pad=0.30", "facecolor": box_fc, "edgecolor": box_ec, "alpha": 0.95},
        )

    axC.text(
        1.13,
        max(9.6, max(c_y_vals) + 0.8),
        "Schematic:\nOutcome 2 (flat/worse)",
        ha="right",
        va="top",
        fontsize=6.9,
        color="#b01c1c",
        alpha=0.65,
    )
    axC.text(
        1.14,
        2.55,
        "Schematic: Outcome 1\n(0.7x recovers loss)",
        ha="right",
        va="center",
        fontsize=6.8,
        color="#7b3294",
        alpha=0.65,
    )

    axC.set_xlim(0.32, 1.16)
    axC.set_ylim(min(0.0, min(c_y_vals) - 1.0), max(10.5, max(c_y_vals) + 1.6))
    axC.set_xticks([0.5, 0.7, 1.0])
    axC.set_xticklabels(
        ["0.5x", "0.7x\n(guard run)", "1.0x\n(rigid √B sweep)"],
        fontsize=9.0,
        fontweight="bold",
    )
    axC.set_ylabel("Δ val/novel_loss\nat top B (mnat)", fontsize=9.6)
    axC.set_title("C. Measured 0.7x LR Guard Check vs. Schematic Bowls", pad=8)

    # ==========================================================================
    # SHARED TOP LEGEND
    # ==========================================================================
    shared_handles = [
        Line2D(
            [0], [0], marker="o", color=SLICE_COLORS["s1"], ls="-", lw=1.8, markersize=6.6,
            markeredgecolor="black", markeredgewidth=0.7, label="10.3B measured",
        ),
        Line2D(
            [0], [0], marker="o", color=SLICE_COLORS["s2"], ls="-", lw=1.8, markersize=6.6,
            markeredgecolor="black", markeredgewidth=0.7, label="41.2B measured",
        ),
        Line2D(
            [0], [0], marker="o", color=SLICE_COLORS["s3"], ls="-", lw=1.8, markersize=6.6,
            markeredgecolor="black", markeredgewidth=0.7, label="123.5B measured",
        ),
        Line2D(
            [0], [0], marker="s", color="none", markersize=6.2,
            markerfacecolor="#555555", markeredgecolor="black", markeredgewidth=0.8,
            label="Direct threshold (+1.5 mnat)",
        ),
        Line2D(
            [0], [0], marker="^", color="#444444", ls=":", lw=1.3, markersize=7.0,
            markerfacecolor="#555555", markeredgecolor="black", markeredgewidth=0.8,
            label="0.7x LR guard check",
        ),
        Line2D(
            [0], [0], color=COLOR_GHOST, ls="--", lw=1.4, alpha=0.55,
            label="Pre-registered prior (ghost)",
        ),
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.942),
        ncol=3,
        frameon=True,
        facecolor="#fcfcfc",
        edgecolor="#dddddd",
        fontsize=8.25,
        handlelength=2.0,
        columnspacing=1.0,
        handletextpad=0.45,
    )

    fig.suptitle(
        "Critical Batch Size Measurement (Width d = 512, WSD): Measured B_crit(T) vs. Pre-Registered Prior",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.013,
        "Measured on opengenome2-phase1-decontam-v1 (val/novel_loss, seed 2026)  |  "
        "Pre-registered prior shown in faint gray (B0=2,000, γ=0.46)",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#555555",
        style="italic",
    )
    fig.subplots_adjust(left=0.064, right=0.982, top=0.800, bottom=0.112, wspace=0.18)

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, metadata={"Date": None})
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render Issue #655 results overlay figure")
    parser.add_argument("--analysis-json", type=Path, required=True)
    parser.add_argument("--out-svg", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, default=None)
    parser.add_argument("--fit-variant", default="4p_tied", choices=["4p_tied", "5p_quad", "5p_free_s"])
    parser.add_argument("--cap-fraction", type=float, default=None)
    args = parser.parse_args(argv)

    analysis = json.loads(args.analysis_json.read_text(encoding="utf-8"))
    render_results_figure(
        analysis,
        out_svg=args.out_svg,
        out_png=args.out_png,
        fit_variant=args.fit_variant,
        cap_fraction=args.cap_fraction,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
