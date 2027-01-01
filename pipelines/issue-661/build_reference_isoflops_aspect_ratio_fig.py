"""Generate deterministic Figure 3: Integer-depth aspect-ratio sawtooth and hero-scale shallow drift."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "evidence" / "reference_isoflops_analysis.json"

BUD_KEYS = ["1e18", "3e18", "1e19", "3e19"]


def build_figure() -> Path:
    plt.rcParams.update(
        {
            "font.size": 9.4,
            "axes.titlesize": 10.3,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "svg.fonttype": "path",
            "svg.hashsalt": "mdna-issue-661-aspect-ratio-v1",
        }
    )

    analysis = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.2, 4.95), dpi=180)

    # ==========================================================================
    # PANEL A: What the Sawtooth Is & How Current L(d) Drifts Shallow at Scale
    # ==========================================================================
    ds_all = np.arange(256, 2049, 64)
    dl_cur = np.array([d / round(d / (55 + 4 * math.log2(d))) for d in ds_all], dtype=np.float64)
    dl_const80 = np.array([d / round(d / 80.0) for d in ds_all], dtype=np.float64)

    axA.axhspan(94.5, 106.5, color="#c0392b", alpha=0.095, zorder=0)
    axA.axvspan(256, 832, color="#1f78b4", alpha=0.055, zorder=0)
    axA.plot(
        ds_all,
        dl_cur,
        "-o",
        color="#2b2d42",
        lw=2.05,
        markersize=4.4,
        zorder=5,
        label="Current rule: L = round(d / (55 + 4 log2 d))",
    )
    axA.plot(
        ds_all,
        dl_const80,
        "--",
        color="#0f7a5c",
        lw=1.75,
        alpha=0.88,
        zorder=4,
        label="Constant target ratio: L = round(d / 80)",
    )

    # Visually highlight ONE tooth (d=320 -> 384 -> 448) to make "sawtooth" immediately intuitive
    axA.plot([320, 384], [80.0, 96.0], "-", color="#d95f02", lw=3.0, zorder=6)
    axA.plot([384, 448], [96.0, 89.6], "-", color="#1f78b4", lw=2.6, zorder=6)
    axA.annotate(
        "Widening at fixed L\nraises d/L (shallower)",
        xy=(352, 88.0),
        xytext=(575, 99.8),
        ha="center",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color="#b84a00",
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "#fff8f0", "edgecolor": "#d95f02", "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 1.0},
    )
    axA.annotate(
        "+1 layer resets\nd/L deeper",
        xy=(440, 90.4),
        xytext=(695, 73.7),
        ha="center",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color="#155a8a",
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "#f0f7fc", "edgecolor": "#1f78b4", "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": "#1f78b4", "lw": 0.95, "connectionstyle": "arc3,rad=-0.16"},
    )

    # Highlight hero-scale widths (d=896, 1152, 1280, 2048)
    for hd, lbl, dx, dy in [
        (896, "d=896\n(89.6)", 18, -5.6),
        (1152, "d=1,152\n(96.0)", -22, -6.8),
        (1280, "d=1,280\n(98.5)", 135, -7.2),
        (2048, "d=2,048\n(97.5)", -115, -7.0),
    ]:
        h_dl = hd / round(hd / (55 + 4 * math.log2(hd)))
        col = "#b01c1c" if h_dl >= 95.0 else "#0f7a5c"
        axA.scatter([hd], [h_dl], s=68, color=col, edgecolors="black", lw=0.9, zorder=7)
        axA.annotate(
            lbl,
            xy=(hd, h_dl),
            xytext=(hd + dx, h_dl + dy),
            ha="center",
            va="center",
            fontsize=6.6,
            fontweight="bold",
            color=col,
            arrowprops={"arrowstyle": "->", "color": col, "lw": 0.9},
        )

    axA.text(535, 105.7, "Measured sweep (d = 256..832)", ha="center", va="top", fontsize=6.7, color="#1f78b4", fontweight="bold")
    axA.text(2065, 105.7, "Shallow penalty zone (d/L ≥ 95)", ha="right", va="top", fontsize=6.8, color="#b01c1c", fontweight="bold")

    axA.set_xlim(200, 2120)
    axA.set_ylim(71.0, 106.8)
    axA.set_xlabel("Model Width d", fontsize=9.2)
    axA.set_ylabel("Aspect Ratio d / L (higher = shallower)", fontsize=9.2)
    axA.set_title("A. Integer Layers Create a Sawtooth That Drifts Shallow", pad=8)
    axA.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="#cccccc")

    # ==========================================================================
    # PANEL B: The Exact Same Sawtooth Shows Up in Both Loss Metrics
    # ==========================================================================
    by_w: dict[int, dict[str, list[float]]] = {}
    for bk in BUD_KEYS:
        for mk in ("val/loss", "val/novel_loss"):
            pb = analysis["parabolas_seed2026"][bk][mk]
            for w, r in zip(pb["widths"], pb["residuals_mnat"], strict=True):
                by_w.setdefault(int(w), {"val/loss": [], "val/novel_loss": []})[mk].append(float(r))

    ws = sorted(by_w.keys())
    mv = [float(np.mean(by_w[w]["val/loss"])) for w in ws]
    mn = [float(np.mean(by_w[w]["val/novel_loss"])) for w in ws]
    ls = [round(w / (55 + 4 * math.log2(w))) for w in ws]

    axB.axhspan(-0.61, 0.61, color="#888888", alpha=0.13, zorder=0)
    axB.axhline(0.0, color="#555555", ls=":", lw=1.0, zorder=1)

    for i in range(1, len(ws)):
        if ls[i] > ls[i - 1]:
            mid_w = 0.5 * (ws[i - 1] + ws[i])
            axB.axvline(mid_w, color="#1f78b4", ls="--", lw=0.85, alpha=0.45, zorder=1)
            axB.text(mid_w, 3.68, f"L→{ls[i]}", ha="center", va="top", fontsize=6.4, color="#1f78b4", fontweight="bold")

    for w in ws:
        axB.scatter([w] * len(by_w[w]["val/loss"]), by_w[w]["val/loss"], s=19, color="#2b2d42", alpha=0.28, zorder=3)

    axB.plot(ws, mv, "-o", color="#2b2d42", lw=2.25, markersize=6.2, markeredgecolor="white", zorder=5, label="Mean val/loss residual (dots = per-budget)")
    axB.plot(ws, mn, "--s", color="#0f7a5c", lw=1.95, markersize=5.4, markeredgecolor="white", zorder=5, label="Mean val/novel_loss residual")

    axB.annotate(
        "d=320 (L=4, d/L=80)\n-2.0m val / -1.1m novel",
        xy=(320, mv[1]),
        xytext=(362, -3.15),
        ha="left",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color="#0f7a5c",
        bbox={"boxstyle": "round,pad=0.17", "facecolor": "#eef8f4", "edgecolor": "#0f7a5c", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#0f7a5c", "lw": 1.0},
    )
    axB.annotate(
        "d=384 (L=4, d/L=96)\n+4.6m jump (~7.5x noise)",
        xy=(384, mv[2]),
        xytext=(480, 2.75),
        ha="left",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color="#b01c1c",
        bbox={"boxstyle": "round,pad=0.17", "facecolor": "#fff5f5", "edgecolor": "#b01c1c", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#b01c1c", "lw": 1.0},
    )
    axB.text(
        792,
        -0.74,
        "±0.61m hist. 1-SD",
        ha="right",
        va="top",
        fontsize=6.1,
        color="#666666",
        style="italic",
    )

    axB.set_xlim(225, 865)
    axB.set_ylim(-3.8, 3.92)
    axB.set_xticks(ws)
    axB.set_xticklabels([str(w) for w in ws], fontsize=8.0)
    axB.set_xlabel("Model Width d (vertical dashed lines = layer L increments)", fontsize=9.2)
    axB.set_ylabel("Mean Parabola Residual (mnat, lower = better)", fontsize=9.2)
    axB.set_title("B. The Same Sawtooth Appears in Both Loss Metrics", pad=8)
    axB.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="#cccccc")

    fig.suptitle(
        "Integer-Depth Aspect-Ratio Sawtooth and Shallow Drift at Large Widths",
        fontsize=11.4,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.855, bottom=0.125, wspace=0.22)
    svg_path = OUT_DIR / "fig_reference_isoflops_aspect_ratio.svg"
    fig.savefig(svg_path, metadata={"Date": None})
    plt.close(fig)
    return svg_path


if __name__ == "__main__":
    print("Saved", build_figure())
