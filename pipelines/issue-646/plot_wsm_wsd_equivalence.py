"""Render the focused 2-panel WSM/WSD limit-equivalence figure (SVG + PNG)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker


def render_figure(results_path: Path, out_svg: Path, out_png: Path | None) -> None:
    data = json.loads(results_path.read_text())
    lr_recs = data["lr_sweep"]["euclidean"]
    snap_recs = data["snapshot_sweep"]["euclidean"]

    lrs = np.array([r["lr"] for r in lr_recs], dtype=float)
    ns = np.array([r["n_snaps"] for r in snap_recs], dtype=float)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "svg.fonttype": "path",
        }
    )

    fig, (ax_lr, ax_n) = plt.subplots(1, 2, figsize=(10.8, 4.15), dpi=180, sharey=True)

    # Ordered top-to-bottom to match the curves in both panels
    series = [
        (
            "mean_vs_1sqrt_0",
            "mean WSM vs 1-sqrt WSD to 0",
            "#d62728",
            "-",
            "d",
            2.0,
            4.8,
            4,
        ),
        (
            "mean_vs_1sqrt_005",
            "mean WSM vs 1-sqrt WSD to 0.05 (previous)",
            "#e67e22",
            ":",
            "v",
            2.1,
            5.0,
            4,
        ),
        (
            "mean_vs_linear_005",
            "mean WSM vs linear WSD to 0.05",
            "#377eb8",
            "-.",
            "^",
            2.0,
            5.0,
            4,
        ),
        (
            "1sqrt_vs_1sqrt_0",
            "1-sqrt WSM vs 1-sqrt WSD to 0",
            "#41b6c4",
            "--",
            "s",
            2.0,
            4.8,
            5,
        ),
        (
            "mean_vs_linear_0",
            "mean WSM vs linear WSD to 0 (kept)",
            "#1b9e77",
            "-",
            "o",
            2.6,
            5.8,
            6,
        ),
    ]

    for key, label, color, ls, marker, lw, ms, zorder in series:
        ax_lr.plot(
            lrs,
            [r["rel_dist"][key] for r in lr_recs],
            linestyle=ls,
            marker=marker,
            color=color,
            lw=lw,
            ms=ms,
            zorder=zorder,
            label=label,
        )
        ax_n.plot(
            ns,
            [r["rel_dist"][key] for r in snap_recs],
            linestyle=ls,
            marker=marker,
            color=color,
            lw=lw,
            ms=ms,
            zorder=zorder,
            label=label,
        )

    # Panel A formatting
    ax_lr.set_xscale("log")
    ax_lr.set_yscale("log")
    ax_lr.set_xlim(7e-5, 4.5e-1)
    ax_lr.set_ylim(0.0005, 1.05)
    ax_lr.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax_lr.set_xticklabels([r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"])
    ax_lr.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax_lr.set_yticks([0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0])
    ax_lr.set_yticklabels(["0.1%", "0.5%", "1%", "5%", "10%", "50%", "100%"])
    ax_lr.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax_lr.set_xlabel(r"Peak learning rate $\eta_0$ (500-step window)")
    ax_lr.set_ylabel(
        "Relative weight distance\n"
        r"$\|\theta_{\mathrm{WSM}} - \theta_{\mathrm{WSD}}\|\,/\,\|\theta_{\mathrm{WSD}} - \theta_0\|$",
        fontsize=9.4,
    )
    ax_lr.set_title(r"A. Small-LR limit ($\eta_0 \to 0$)", pad=8)

    ax_lr.legend(
        loc="lower right",
        fontsize=7.9,
        frameon=True,
        framealpha=0.95,
        borderpad=0.45,
        labelspacing=0.32,
        handlelength=2.2,
    )

    # Panel B formatting
    ax_n.set_xscale("log")
    ax_n.set_xlim(8, 2800)
    ax_n.set_xticks([10, 50, 200, 1000, 2000])
    ax_n.set_xticklabels(["10", "50", "200", "1000", "2000"])
    ax_n.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax_n.set_xlabel(r"Checkpoints averaged $N$ (2,000-step window)")
    ax_n.set_title(r"B. Dense-checkpoint limit ($\eta_0 = 10^{-6}$)", pad=8)

    # Reference O(1/N) guide line in Panel B, with exact display-angle label
    n_guide = np.array([65.0, 1200.0])
    y_guide = 0.68 / n_guide
    ax_n.plot(
        n_guide,
        y_guide,
        color="#666666",
        ls=":",
        lw=1.35,
        alpha=0.85,
        zorder=2,
    )

    fig.tight_layout(w_pad=1.6)
    fig.canvas.draw()

    p0 = ax_n.transData.transform((n_guide[0], y_guide[0]))
    p1 = ax_n.transData.transform((n_guide[1], y_guide[1]))
    angle_deg = float(np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])))
    n_mid = float(np.sqrt(n_guide[0] * n_guide[1]))
    y_mid = 0.68 / n_mid
    ax_n.annotate(
        r"$O(1/N)$",
        xy=(n_mid, y_mid),
        xytext=(-2, -5),
        textcoords="offset points",
        fontsize=8.6,
        color="#555555",
        rotation=angle_deg,
        rotation_mode="anchor",
        ha="center",
        va="top",
    )

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, bbox_inches="tight")
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_svg} (O(1/N) angle={angle_deg:.1f} deg)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out-svg", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, default=None)
    args = parser.parse_args()
    render_figure(args.results, args.out_svg, args.out_png)


if __name__ == "__main__":
    main()
