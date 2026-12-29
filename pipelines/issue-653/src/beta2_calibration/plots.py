"""Generate Figure 1 (measured large-batch Adam beta2 calibration) for Issue #653."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.lines import Line2D

from beta2_calibration.spec import PILOT_PAIRED_NOISE_FLOOR_MNATS

# Exact pilot anchor coordinates from refs/archive/issue-653:build_beta2_preview_fig.py (#643).
PILOT_B2 = np.array([0.80, 0.95, 0.9984])
PILOT_DELTA_VAL_MNATS = np.array([+1.61, 0.00, +4.22])
PILOT_BIAS_STD = np.array([1.11, 0.77, 1.01])

SLICE_COLORS: dict[str, str] = {
    "s1": "#1f78b4",
    "s2": "#e66101",
    "s3": "#7b3294",
}
SLICE_JITTERS: dict[str, float] = {
    "s1": 0.975,
    "s2": 1.000,
    "s3": 1.025,
}
SLICE_LABELS: dict[str, str] = {
    "s1": "B = 512 (41B)",
    "s2": "B = 1k (82B)",
    "s3": "B = 2k (123B)",
}


def half_life(b2: Any) -> Any:
    """Adam second-moment half-life in optimizer steps: -ln(2) / ln(beta2)."""
    return -np.log(2.0) / np.log(b2)


def render_calibration_figure(
    analysis: dict[str, Any],
    *,
    calibrated_min_beta2: float,
    calibrated_beta2_base: float = 0.9738,
    output_svg: Path,
    output_png: Path | None = None,
) -> None:
    """Render updated 3-panel Figure 1 reusing preview anchor coordinates and styling."""
    plt.rcParams.update(
        {
            "font.size": 9.4,
            "axes.titlesize": 10.1,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.23,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "svg.fonttype": "path",
        }
    )

    fig = plt.figure(figsize=(12.6, 6.25), dpi=180)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.35)
    axA = fig.add_subplot(outer[0, 0])
    right_gs = outer[0, 1].subgridspec(2, 1, height_ratios=[1.05, 0.95], hspace=0.34)
    axB = fig.add_subplot(right_gs[0, 0])
    axC = fig.add_subplot(right_gs[1, 0], sharex=axB)

    # ==========================================================================
    # PANEL A: Global Map with Old Rule, Marin Mochi, and Calibrated Rule
    # ==========================================================================
    b_grid = np.logspace(np.log10(16), np.log10(8192), 400)
    b2_old = np.clip(0.9738 ** (b_grid / 32.0), 0.80, 0.9999)
    b2_mochi = np.clip(0.999 ** (b_grid / 16.0), 0.95, 0.9999)
    b2_cal = np.clip(calibrated_beta2_base ** (b_grid / 32.0), calibrated_min_beta2, 0.9999)

    axA.axvspan(16, 64, color="#1b9e77", alpha=0.10, zorder=0)
    axA.axvspan(256, 8192, color="#d62728", alpha=0.055, zorder=0)
    axA.axvspan(1024, 4096, color="#377eb8", alpha=0.075, zorder=0)

    axA.plot(b_grid, half_life(b2_mochi), ls=(0, (5, 2.5)), color="#1b9e77", lw=2.0, zorder=3)
    axA.plot(b_grid, half_life(b2_old), "--", color="#d62728", lw=1.9, alpha=0.80, zorder=3)
    axA.plot(b_grid, half_life(b2_cal), "-", color="#111111", lw=2.5, zorder=4)

    # Small-batch calibration points (B = 16, 32, 64)
    b_ref = np.array([16, 32, 64])
    b2_ref = 0.9738 ** (b_ref / 32.0)
    axA.scatter(b_ref, half_life(b2_ref), s=48, color="#1b9e77", edgecolor="black", lw=0.85, zorder=5)

    # Pilot anchor at B = 512 (slight x-offset for legibility)
    px = 385.0
    axA.plot([px, px], [half_life(0.80), half_life(0.9984)], ":", color="#555555", lw=1.45, alpha=0.82, zorder=4)
    axA.scatter(
        [px, px],
        [half_life(0.80), half_life(0.9984)],
        marker="D",
        s=42,
        color="#555555",
        edgecolor="white",
        lw=0.75,
        zorder=5,
    )
    axA.scatter(
        [px],
        [half_life(0.95)],
        marker="*",
        s=165,
        color="#1b9e77",
        edgecolor="black",
        lw=0.85,
        zorder=6,
    )

    slices = analysis["slices"]
    for sid in ("s1", "s2", "s3"):
        if sid not in slices:
            continue
        sdata = slices[sid]
        col = SLICE_COLORS[sid]
        bx = float(sdata["batch_size"])
        runs = sdata["runs"]
        b2s = np.array([r["beta2"] for r in runs], dtype=float)
        best_b2 = float(sdata["best_beta2_by_metric"]["val/loss"])
        axA.plot([bx, bx], [half_life(b2s.min()), half_life(b2s.max())], color=col, lw=1.7, alpha=0.65, zorder=4)
        axA.scatter(
            np.full_like(b2s, bx),
            half_life(b2s),
            s=58,
            facecolors=col,
            edgecolors="white",
            lw=0.9,
            zorder=6,
        )
        axA.scatter(
            [bx],
            [half_life(best_b2)],
            s=120,
            facecolors="none",
            edgecolors="black",
            lw=1.7,
            zorder=7,
        )

    mochi_y = half_life(0.95) * (0.72 if abs(calibrated_min_beta2 - 0.95) < 0.015 else 1.28)
    mochi_va = "top" if abs(calibrated_min_beta2 - 0.95) < 0.015 else "bottom"
    axA.text(
        4600,
        mochi_y,
        "Marin Mochi\n(0.95 floor)",
        ha="center",
        va=mochi_va,
        fontsize=7.5,
        fontweight="bold",
        color="#0f6b50",
    )
    axA.text(
        4600,
        half_life(calibrated_min_beta2) * 1.32,
        f"Calibrated rule\n({calibrated_min_beta2:.2f} floor)",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color="#111111",
    )
    axA.text(
        4600,
        half_life(0.80) * 1.24,
        "Prior rule\n(0.80 floor)",
        ha="center",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color="#b01c1c",
    )
    axA.text(
        32,
        2.15,
        "Small-batch\ncalibration\n(B = 16-64)",
        ha="center",
        va="bottom",
        fontsize=7.4,
        fontweight="bold",
        color="#0f6b50",
    )
    axA.text(
        2048,
        720,
        "1e22 hero batch range (1k-4k)",
        ha="center",
        va="top",
        fontsize=7.5,
        fontweight="bold",
        color="#1f5c96",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#377eb8", "alpha": 0.92},
    )

    axA.set_xscale("log", base=2)
    axA.set_yscale("log")
    xticks_b = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    axA.set_xticks(xticks_b)
    axA.set_xticklabels(["16", "32", "64", "128", "256", "512", "1k", "2k", "4k", "8k"], fontsize=8.3)
    axA.set_xlim(14, 9800)
    axA.set_ylim(1.58, 920)

    b2_ticks = [0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 0.998]
    axA.set_yticks([half_life(v) for v in b2_ticks])
    axA.set_yticklabels(["0.80", "0.85", "0.90", "0.95", "0.98", "0.99", "0.998"], fontsize=8.2, fontweight="bold")
    axA.yaxis.set_minor_locator(ticker.NullLocator())
    axA.set_xlabel("Global Batch Size B (8,192-tok sequences, log2 scale)", fontsize=9.1)
    axA.set_ylabel("Adam β₂ (spaced by log memory half-life)", fontsize=9.1)
    axA.set_title(f"A. Global Map: Calibrated Large-Batch Floor ({calibrated_min_beta2:.2f})", pad=10)

    axA_r = axA.twinx()
    axA_r.set_yscale("log")
    axA_r.set_ylim(axA.get_ylim())
    hl_ticks = [2, 3, 5, 10, 25, 50, 100, 250, 500]
    axA_r.set_yticks(hl_ticks)
    axA_r.set_yticklabels([str(t) for t in hl_ticks], fontsize=7.9, color="#444444")
    axA_r.yaxis.set_minor_locator(ticker.NullLocator())
    axA_r.set_ylabel("Half-Life H = -ln(2)/ln(β₂)  (steps)", fontsize=8.3, color="#444444", labelpad=5)
    axA_r.spines["top"].set_visible(False)
    axA_r.spines["right"].set_visible(True)
    axA_r.spines["right"].set_color("#888888")
    axA_r.grid(False)

    # ==========================================================================
    # PANEL B: Validation Loss Across beta2 (Delta vs Each Slice's beta2=0.95)
    # ==========================================================================
    axB.axvspan(half_life(0.85), half_life(0.99), color="#1f78b4", alpha=0.06, zorder=0)
    axC.axvspan(half_life(0.85), half_life(0.99), color="#1f78b4", alpha=0.06, zorder=0)
    for v in (0.85, 0.90, 0.95, 0.98, 0.99):
        axB.axvline(half_life(v), color="#1f78b4", ls=":", lw=0.85, alpha=0.4, zorder=1)
        axC.axvline(half_life(v), color="#1f78b4", ls=":", lw=0.85, alpha=0.4, zorder=1)

    nf = float(analysis.get("noise_floor_mnats", PILOT_PAIRED_NOISE_FLOOR_MNATS))
    axB.axhspan(-nf, nf, color="#888888", alpha=0.14, zorder=0)
    axB.axhline(0.0, color="#666666", ls="--", lw=0.85, zorder=1)

    axB.plot(half_life(PILOT_B2), PILOT_DELTA_VAL_MNATS, ":", color="#555555", lw=1.6, alpha=0.85, zorder=3)
    axB.scatter(
        [half_life(0.80), half_life(0.9984)],
        [PILOT_DELTA_VAL_MNATS[0], PILOT_DELTA_VAL_MNATS[2]],
        marker="D",
        s=42,
        color="#555555",
        edgecolor="white",
        lw=0.75,
        zorder=4,
    )
    axB.scatter(
        [half_life(0.95)],
        [0.0],
        marker="*",
        s=165,
        color="#1b9e77",
        edgecolor="black",
        lw=0.85,
        zorder=6,
    )

    all_dvals: list[float] = list(PILOT_DELTA_VAL_MNATS)
    all_biases: list[float] = list(PILOT_BIAS_STD)
    for sid in ("s1", "s2", "s3"):
        if sid not in slices:
            continue
        sdata = slices[sid]
        col = SLICE_COLORS[sid]
        jit = SLICE_JITTERS[sid]
        runs = sdata["runs"]
        b2s = np.array([r["beta2"] for r in runs], dtype=float)
        dvals = np.array([r["delta_val/loss_mnats"] for r in runs], dtype=float)
        biases = np.array([r["tail_moe_bias_std"] for r in runs], dtype=float)
        all_dvals.extend(dvals.tolist())
        all_biases.extend(biases.tolist())

        axB.plot(half_life(b2s) * jit, dvals, "-", color=col, lw=1.9, alpha=0.92, zorder=5)
        axB.scatter(half_life(b2s) * jit, dvals, s=54, color=col, edgecolor="white", lw=0.9, zorder=6)
        axC.plot(half_life(b2s) * jit, biases, "-", color=col, lw=1.9, alpha=0.92, zorder=5)
        axC.scatter(half_life(b2s) * jit, biases, s=54, color=col, edgecolor="white", lw=0.9, zorder=6)

    axB.set_xscale("log")
    axB.set_xlim(2.2, 680)
    y_lo = min(-1.4, min(all_dvals) - 0.8)
    y_hi = max(5.2, max(all_dvals) + 1.0)
    axB.set_ylim(y_lo, y_hi)
    axB.set_ylabel("Δ val/loss vs β₂=0.95\n(mnat, lower is better)", fontsize=8.8)
    axB.set_title("B. Validation Loss Across β₂ (Relative to Each Slice's β₂ = 0.95)", pad=20)
    axB.text(
        620,
        nf + 0.12,
        f"±{nf:.2f} mnat noise floor",
        ha="right",
        va="bottom",
        fontsize=7.1,
        color="#555555",
    )

    axB_t = axB.twiny()
    axB_t.set_xscale("log")
    axB_t.set_xlim(axB.get_xlim())
    top_hl = [3, 5, 10, 20, 50, 100, 250, 500]
    axB_t.set_xticks(top_hl)
    axB_t.set_xticklabels(
        [f"{t} steps" if t == 3 else str(t) for t in top_hl], fontsize=7.4, color="#444444"
    )
    axB_t.xaxis.set_minor_locator(ticker.NullLocator())
    axB_t.spines["right"].set_visible(False)
    axB_t.spines["top"].set_visible(True)
    axB_t.spines["top"].set_color("#888888")
    axB_t.grid(False)

    # ==========================================================================
    # PANEL C: MoE Router Stability (Tail 10% moe/bias_std)
    # ==========================================================================
    axC.plot(half_life(PILOT_B2), PILOT_BIAS_STD, ":", color="#555555", lw=1.6, alpha=0.85, zorder=3)
    axC.scatter(
        [half_life(0.80), half_life(0.9984)],
        [PILOT_BIAS_STD[0], PILOT_BIAS_STD[2]],
        marker="D",
        s=42,
        color="#555555",
        edgecolor="white",
        lw=0.75,
        zorder=4,
    )
    axC.scatter(
        [half_life(0.95)],
        [PILOT_BIAS_STD[1]],
        marker="*",
        s=165,
        color="#1b9e77",
        edgecolor="black",
        lw=0.85,
        zorder=6,
    )

    bot_b2 = [0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 0.9984]
    axC.set_xticks([half_life(v) for v in bot_b2])
    axC.set_xticklabels([".80", ".85", ".90", ".95", ".98", ".99", ".998"], fontsize=7.9, fontweight="bold")
    axC.xaxis.set_minor_locator(ticker.NullLocator())
    axB.tick_params(axis="x", which="both", labelbottom=False)
    b_lo = max(0.0, min(all_biases) - 0.12)
    b_hi = max(all_biases) + 0.18
    axC.set_ylim(b_lo, b_hi)
    axC.set_xlabel("Adam β₂ (spaced by log half-life; top axis = half-life in steps)", fontsize=8.8)
    axC.set_ylabel("Tail moe/bias_std\n(lower = steadier)", fontsize=8.8)
    axC.set_title("C. MoE Router Stability (Final-10% Tail Mean)")

    shared_handles = [
        Line2D(
            [0], [0], marker="D", color="#555555", ls=":", lw=1.5, markersize=6.0,
            markeredgecolor="white", markeredgewidth=0.7, label="Pilot (#643): 0.80, 0.9984",
        ),
        Line2D(
            [0], [0], marker="*", color="none", markersize=11.0, markerfacecolor="#1b9e77",
            markeredgecolor="black", markeredgewidth=0.8, label="Pilot best (0.95)",
        ),
        Line2D(
            [0], [0], marker="o", color=SLICE_COLORS["s1"], ls="-", lw=1.9, markersize=6.4,
            markeredgecolor="white", label=SLICE_LABELS["s1"],
        ),
        Line2D(
            [0], [0], marker="o", color=SLICE_COLORS["s2"], ls="-", lw=1.9, markersize=6.4,
            markeredgecolor="white", label=SLICE_LABELS["s2"],
        ),
        Line2D(
            [0], [0], marker="o", color=SLICE_COLORS["s3"], ls="-", lw=1.9, markersize=6.4,
            markeredgecolor="white", label=SLICE_LABELS["s3"],
        ),
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.935),
        ncol=5,
        frameon=True,
        facecolor="#fcfcfc",
        edgecolor="#dddddd",
        fontsize=7.55,
        handlelength=2.1,
        columnspacing=1.1,
        handletextpad=0.5,
    )

    fig.suptitle(
        f"Large-Batch Adam β₂ Calibration Across B = 512 to 2,048 (Calibrated Floor: {calibrated_min_beta2:.2f})",
        fontsize=11.4,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.014,
        "Width 512 WSD (1% warmup, 20% linear cooldown)  |  EP=1 FSDP2  |  References: #629 small-batch, #643 pilot, Marin Mochi (0.95 floor)",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#555555",
        style="italic",
    )
    fig.subplots_adjust(left=0.062, right=0.982, top=0.805, bottom=0.122, wspace=0.35)

    output_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_svg, metadata={"Date": None})
    if output_png is not None:
        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_png, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render Figure 1 from calibration_analysis.json")
    parser.add_argument("--analysis-json", type=Path, required=True)
    parser.add_argument("--min-beta2", type=float, required=True)
    parser.add_argument("--beta2-base", type=float, default=0.9738)
    parser.add_argument("--output-svg", type=Path, required=True)
    parser.add_argument("--output-png", type=Path, default=None)
    args = parser.parse_args(argv)
    analysis = dict(json.loads(args.analysis_json.read_text(encoding="utf-8")))
    render_calibration_figure(
        analysis,
        calibrated_min_beta2=args.min_beta2,
        calibrated_beta2_base=args.beta2_base,
        output_svg=args.output_svg,
        output_png=args.output_png,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
