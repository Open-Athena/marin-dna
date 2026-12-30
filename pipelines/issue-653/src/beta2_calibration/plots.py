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

# Exact pilot anchor coordinates and pre-registered mock expectations from
# refs/archive/issue-653:pipelines/issue-653/build_beta2_preview_fig.py (#643 / #653).
PILOT_B2 = np.array([0.80, 0.95, 0.9984])
PILOT_DELTA_VAL_MNATS = np.array([+1.61, 0.00, +4.22])
PILOT_BIAS_STD = np.array([1.11, 0.77, 1.01])

MOCK_CURVES: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
    "s1": (
        np.array([0.85, 0.90, 0.95, 0.98, 0.99]),
        np.array([1.25, 0.35, 0.00, 0.25, 0.95]),
        np.array([1.22, 0.94, 0.80, 0.83, 0.96]),
    ),
    "s2": (
        np.array([0.85, 0.90, 0.95, 0.98, 0.99]),
        np.array([1.55, 0.50, 0.05, 0.15, 0.80]),
        np.array([1.16, 0.88, 0.74, 0.77, 0.90]),
    ),
    "s3": (
        np.array([0.90, 0.95, 0.98]),
        np.array([0.75, 0.10, 0.30]),
        np.array([0.84, 0.70, 0.74]),
    ),
}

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
SLICE_LABELS: dict[str, str] = {
    "s1": "B = 512 (41B, 5 runs)",
    "s2": "B = 1k (82B, 5 runs)",
    "s3": "B = 2k (123B, 3 runs)",
}


def half_life(b2: Any) -> Any:
    """Adam second-moment half-life in optimizer steps: -ln(2) / ln(beta2)."""
    return -np.log(2.0) / np.log(b2)


def render_calibration_figure(
    analysis: dict[str, Any],
    *,
    calibrated_min_beta2: float = 0.98,
    calibrated_beta2_base: float = 0.98,
    output_svg: Path,
    output_png: Path | None = None,
) -> None:
    """Render deterministic 3-panel Figure 1 overlaying measured runs over pre-registered mocks."""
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
            "svg.hashsalt": "mdna2-issue-653-beta2-results",
        }
    )

    fig = plt.figure(figsize=(12.6, 6.45), dpi=180)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.35)
    axA = fig.add_subplot(outer[0, 0])
    right_gs = outer[0, 1].subgridspec(2, 1, height_ratios=[1.05, 0.95], hspace=0.36)
    axB = fig.add_subplot(right_gs[0, 0])
    axC = fig.add_subplot(right_gs[1, 0], sharex=axB)

    # ==========================================================================
    # PANEL A: Global Map (Prior 0.80, Marin Mochi 0.95, Calibrated Rule, Measured Runs)
    # ==========================================================================
    b_grid = np.logspace(np.log10(16), np.log10(8192), 400)
    b2_prior = np.clip(0.9738 ** (b_grid / 32.0), 0.80, 0.9999)
    b2_mochi = np.clip(0.999 ** (b_grid / 16.0), 0.95, 0.9999)
    b2_cal = np.clip(calibrated_beta2_base ** (b_grid / 32.0), calibrated_min_beta2, 0.9999)

    axA.axvspan(16, 64, color="#1b9e77", alpha=0.10, zorder=0)
    axA.axvspan(256, 8192, color="#d62728", alpha=0.05, zorder=0)
    axA.axvspan(1024, 4096, color="#377eb8", alpha=0.075, zorder=0)

    axA.plot(b_grid, half_life(b2_mochi), ls=(0, (5, 2.5)), color="#1b9e77", lw=2.0, zorder=3)
    axA.plot(b_grid, half_life(b2_prior), "--", color="#d62728", lw=1.9, alpha=0.85, zorder=3)
    axA.plot(b_grid, half_life(b2_cal), "-", color="#111111", lw=2.6, zorder=4)

    # Small-batch calibration reference points (B = 16, 32, 64)
    b_ref = np.array([16, 32, 64])
    b2_ref = 0.9738 ** (b_ref / 32.0)
    axA.scatter(b_ref, half_life(b2_ref), s=44, color="#1b9e77", edgecolor="black", lw=0.8, zorder=5)

    # Pilot diagnostic slice at B = 512 (slight x-offset so sweep markers stay legible)
    px = 365.0
    axA.plot(
        [px, px],
        [half_life(0.80), half_life(0.9984)],
        ":",
        color="#555555",
        lw=1.45,
        alpha=0.82,
        zorder=4,
    )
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
        axA.plot(
            [bx, bx],
            [half_life(b2s.min()), half_life(b2s.max())],
            color=col,
            lw=1.7,
            alpha=0.62,
            zorder=4,
        )
        axA.scatter(
            np.full_like(b2s, bx),
            half_life(b2s),
            s=62,
            facecolors=col,
            edgecolors="white",
            lw=0.9,
            zorder=6,
        )
        # Highlight each slice's measured val/loss optimum with a crisp black ring.
        axA.scatter(
            [bx],
            [half_life(best_b2)],
            s=135,
            facecolors="none",
            edgecolors="#111111",
            lw=1.8,
            zorder=7,
        )

    # Direct curve & region labels positioned cleanly with zero overlap.
    axA.text(
        4800,
        half_life(calibrated_min_beta2) * 1.32,
        f"Calibrated rule\n({calibrated_min_beta2:.2f} floor)",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color="#111111",
    )
    axA.text(
        4800,
        half_life(0.95) * 0.78,
        "Marin Mochi\n(0.95 floor)",
        ha="center",
        va="top",
        fontsize=7.5,
        fontweight="bold",
        color="#0f6b50",
    )
    axA.text(
        4800,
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
    axA.annotate(
        "Pilot (#643)\nB=512 checks",
        xy=(px, half_life(0.9984)),
        xytext=(145, 290),
        fontsize=7.2,
        fontweight="bold",
        color="#444444",
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.95},
    )
    axA.text(
        512,
        half_life(0.99) * 1.24,
        "5 runs",
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=SLICE_COLORS["s1"],
    )
    axA.text(
        1024,
        half_life(0.99) * 1.24,
        "5 runs",
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=SLICE_COLORS["s2"],
    )
    axA.text(
        2048,
        half_life(0.98) * 1.32,
        "3 runs",
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=SLICE_COLORS["s3"],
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
    axA.set_xlabel("Global Batch Size B (8,192-tok sequences, log2 scale)", fontsize=9.0)
    axA.set_ylabel("Adam β₂ (spaced by log memory half-life)", fontsize=9.0)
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
    # PANEL B & PANEL C: Faint Pre-Registered Mock Ghosts + Measured Runs Overlay
    # ==========================================================================
    axB.axvspan(half_life(0.85), half_life(0.99), color="#1f78b4", alpha=0.055, zorder=0)
    axC.axvspan(half_life(0.85), half_life(0.99), color="#1f78b4", alpha=0.055, zorder=0)
    for v in (0.85, 0.90, 0.95, 0.98, 0.99):
        axB.axvline(half_life(v), color="#1f78b4", ls=":", lw=0.8, alpha=0.38, zorder=1)
        axC.axvline(half_life(v), color="#1f78b4", ls=":", lw=0.8, alpha=0.38, zorder=1)

    nf = float(analysis.get("noise_floor_mnats", PILOT_PAIRED_NOISE_FLOOR_MNATS))
    axB.axhspan(-nf, nf, color="#888888", alpha=0.14, zorder=0)
    axB.axhline(0.0, color="#666666", ls="--", lw=0.85, zorder=1)

    # Faint gray ghosts of pre-registered mock expectations from build_beta2_preview_fig.py.
    for sid in ("s1", "s2", "s3"):
        mb2, mdl, mbias = MOCK_CURVES[sid]
        jit = SLICE_JITTERS[sid]
        axB.plot(half_life(mb2) * jit, mdl, "--", color="#999999", lw=1.15, alpha=0.40, zorder=2)
        axB.scatter(
            half_life(mb2) * jit,
            mdl,
            s=30,
            facecolors="white",
            edgecolors="#999999",
            lw=1.0,
            alpha=0.45,
            zorder=2,
        )
        axC.plot(half_life(mb2) * jit, mbias, "--", color="#999999", lw=1.15, alpha=0.40, zorder=2)
        axC.scatter(
            half_life(mb2) * jit,
            mbias,
            s=30,
            facecolors="white",
            edgecolors="#999999",
            lw=1.0,
            alpha=0.45,
            zorder=2,
        )

    # Pilot #643 anchors in Panels B & C.
    axB.plot(half_life(PILOT_B2), PILOT_DELTA_VAL_MNATS, ":", color="#555555", lw=1.55, alpha=0.82, zorder=3)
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
        s=155,
        color="#1b9e77",
        edgecolor="black",
        lw=0.85,
        zorder=5,
    )

    axC.plot(half_life(PILOT_B2), PILOT_BIAS_STD, ":", color="#555555", lw=1.55, alpha=0.82, zorder=3)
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
        s=155,
        color="#1b9e77",
        edgecolor="black",
        lw=0.85,
        zorder=5,
    )

    # Measured runs overlaid as solid curves + filled circles in full color.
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

        axB.plot(half_life(b2s) * jit, dvals, "-", color=col, lw=2.0, alpha=0.95, zorder=6)
        axB.scatter(half_life(b2s) * jit, dvals, s=56, color=col, edgecolor="white", lw=0.9, zorder=7)
        axC.plot(half_life(b2s) * jit, biases, "-", color=col, lw=2.0, alpha=0.95, zorder=6)
        axC.scatter(half_life(b2s) * jit, biases, s=56, color=col, edgecolor="white", lw=0.9, zorder=7)

    axB.set_xscale("log")
    axB.set_xlim(2.2, 680)
    y_lo = min(-1.45, min(all_dvals) - 0.65)
    y_hi = max(4.95, max(all_dvals) + 0.75)
    axB.set_ylim(y_lo, y_hi)
    axB.set_ylabel("Δ val/loss vs β₂=0.95\n(mnat, lower is better)", fontsize=8.8)
    axB.set_title("B. Validation Loss Across β₂ (Measured vs Mock)", pad=20)
    axB.text(
        620,
        nf + 0.14,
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

    bot_b2 = [0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 0.9984]
    axC.set_xticks([half_life(v) for v in bot_b2])
    axC.set_xticklabels([".80", ".85", ".90", ".95", ".98", ".99", ".998"], fontsize=7.9, fontweight="bold")
    axC.xaxis.set_minor_locator(ticker.NullLocator())
    axB.tick_params(axis="x", which="both", labelbottom=False)
    b_lo = max(0.35, min(all_biases) - 0.10)
    b_hi = max(1.62, max(all_biases) + 0.15)
    axC.set_ylim(b_lo, b_hi)
    axC.set_xlabel("Adam β₂ (spaced by log half-life; top axis = half-life in steps)", fontsize=8.8)
    axC.set_ylabel("Tail moe/bias_std\n(lower = steadier)", fontsize=8.8)
    axC.set_title("C. MoE Router Stability (Final-10% Tail Mean)")

    shared_handles = [
        Line2D(
            [0], [0], marker="D", color="#555555", ls=":", lw=1.5, markersize=5.8,
            markeredgecolor="white", markeredgewidth=0.7, label="Pilot (#643): 0.80, 0.9984",
        ),
        Line2D(
            [0], [0], marker="*", color="none", markersize=10.5, markerfacecolor="#1b9e77",
            markeredgecolor="black", markeredgewidth=0.8, label="Pilot best (0.95)",
        ),
        Line2D(
            [0], [0], marker="o", color="#999999", ls="--", lw=1.15, markersize=5.0,
            markerfacecolor="white", markeredgecolor="#999999", alpha=0.65,
            label="Pre-registered mock",
        ),
        Line2D(
            [0], [0], marker="o", color=SLICE_COLORS["s1"], ls="-", lw=2.0, markersize=6.2,
            markeredgecolor="white", label=SLICE_LABELS["s1"],
        ),
        Line2D(
            [0], [0], marker="o", color=SLICE_COLORS["s2"], ls="-", lw=2.0, markersize=6.2,
            markeredgecolor="white", label=SLICE_LABELS["s2"],
        ),
        Line2D(
            [0], [0], marker="o", color=SLICE_COLORS["s3"], ls="-", lw=2.0, markersize=6.2,
            markeredgecolor="white", label=SLICE_LABELS["s3"],
        ),
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.938),
        ncol=3,
        frameon=True,
        facecolor="#fcfcfc",
        edgecolor="#dddddd",
        fontsize=7.65,
        handlelength=2.1,
        columnspacing=1.5,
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
        0.012,
        "Width 512 WSD (1% warmup, 20% linear cooldown)  |  EP=1 FSDP2  |  Black rings in Panel A mark each slice's val/loss optimum  |  References: #629, #643, Marin Mochi",
        ha="center",
        va="bottom",
        fontsize=7.35,
        color="#555555",
        style="italic",
    )
    fig.subplots_adjust(left=0.062, right=0.982, top=0.775, bottom=0.118, wspace=0.35)

    output_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_svg, metadata={"Date": None})
    if output_png is not None:
        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_png, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render Figure 1 from calibration_analysis.json")
    parser.add_argument("--analysis-json", type=Path, required=True)
    parser.add_argument("--min-beta2", type=float, default=0.98)
    parser.add_argument("--beta2-base", type=float, default=0.98)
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
