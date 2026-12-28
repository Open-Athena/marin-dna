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

    fig, (ax_lr, ax_n) = plt.subplots(1, 2, figsize=(10.6, 4.7), dpi=180, sharey=True)

    series = [
        (
            "mean_vs_linear_0",
            "mean WSM vs linear WSD to 0 (matched, kept)",
            "#1b9e77",
            "-",
            "o",
            2.6,
            5.6,
            6,
        ),
        (
            "1sqrt_vs_1sqrt_0",
            "1-sqrt WSM vs 1-sqrt WSD to 0 (matched)",
            "#41b6c4",
            "--",
            "s",
            1.9,
            4.6,
            5,
        ),
        (
            "mean_vs_linear_005",
            "mean WSM vs linear WSD to 0.05 (nonzero floor)",
            "#377eb8",
            "-.",
            "^",
            1.9,
            4.8,
            4,
        ),
        (
            "mean_vs_1sqrt_005",
            "mean WSM vs 1-sqrt WSD to 0.05 (previous default)",
            "#e67e22",
            ":",
            "v",
            2.0,
            4.8,
            4,
        ),
        (
            "mean_vs_1sqrt_0",
            "mean WSM vs 1-sqrt WSD to 0 (mismatched curve)",
            "#d62728",
            "-",
            "d",
            1.9,
            4.6,
            4,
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

    # Reference O(1/N) guide line in Panel B
    n_guide = np.array([25.0, 1500.0])
    y_guide = 0.85 / n_guide
    ax_n.plot(
        n_guide,
        y_guide,
        color="#666666",
        ls=":",
        lw=1.3,
        alpha=0.85,
        zorder=2,
    )
    ax_n.text(
        95,
        0.0044,
        "O(1/N) slope",
        fontsize=8.0,
        color="#555555",
        rotation=-23,
        ha="center",
        va="top",
    )

    # Panel A formatting & clean non-overlapping callouts
    ax_lr.set_xscale("log")
    ax_lr.set_yscale("log")
    ax_lr.set_xlim(7e-5, 4.5e-1)
    ax_lr.set_ylim(0.0005, 1.15)
    ax_lr.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
    ax_lr.set_xticklabels(["1e-4", "1e-3", "1e-2", "1e-1"])
    ax_lr.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax_lr.set_yticks([0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0])
    ax_lr.set_yticklabels(["0.1%", "0.5%", "1%", "5%", "10%", "50%", "100%"])
    ax_lr.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax_lr.set_xlabel("Peak learning rate η₀ (N = 500 snapshots)")
    ax_lr.set_ylabel(
        "Relative weight distance\n‖θ_WSM − θ_WSD‖ / ‖Δθ_WSD‖", fontsize=9.2
    )
    ax_lr.set_title("A. Small-LR limit (η₀ → 0)", pad=8)

    y_lr_min = lr_recs[0]["rel_dist"]["mean_vs_linear_0"]
    ax_lr.annotate(
        f"Matched pairs converge\n({y_lr_min:.2%} at η₀ = 1e-4)",
        xy=(lr_recs[0]["lr"], y_lr_min),
        xytext=(2.2e-3, 0.0012),
        fontsize=8.0,
        fontweight="bold",
        color="#0f6b50",
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "white",
            "edgecolor": "#1b9e77",
            "alpha": 0.95,
        },
        arrowprops={"arrowstyle": "->", "color": "#0f6b50", "lw": 1.0},
    )
    ax_lr.annotate(
        "Mismatched pairs stall\n(4.6% floor; 36–49% curve)",
        xy=(1.2e-4, lr_recs[0]["rel_dist"]["mean_vs_linear_005"]),
        xytext=(1.1e-4, 0.125),
        fontsize=8.0,
        fontweight="bold",
        color="#9e1b1b",
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "white",
            "edgecolor": "#d62728",
            "alpha": 0.95,
        },
        arrowprops={"arrowstyle": "->", "color": "#9e1b1b", "lw": 1.0},
    )

    # Panel B formatting & clean non-overlapping callouts
    ax_n.set_xscale("log")
    ax_n.set_xlim(8, 2800)
    ax_n.set_xticks([10, 50, 200, 1000, 2000])
    ax_n.set_xticklabels(["10", "50", "200", "1000", "2000"])
    ax_n.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax_n.set_xlabel("Merge snapshots N across tail window (η₀ = 1e-6)")
    ax_n.set_title("B. Snapshot-density limit (N → ∞)", pad=8)

    y_n_end = snap_recs[-1]["rel_dist"]["mean_vs_linear_0"]
    ax_n.annotate(
        f"Vanishes as O(1/N)\n({y_n_end:.2%} at N = 2000)",
        xy=(snap_recs[-1]["n_snaps"], y_n_end),
        xytext=(14, 0.00085),
        fontsize=8.0,
        fontweight="bold",
        color="#0f6b50",
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "white",
            "edgecolor": "#1b9e77",
            "alpha": 0.95,
        },
        arrowprops={"arrowstyle": "->", "color": "#0f6b50", "lw": 1.0},
    )
    ax_n.annotate(
        "Irreducible floors remain flat\n(4.7% floor; 37–50% curve)",
        xy=(1000, snap_recs[-2]["rel_dist"]["mean_vs_linear_005"]),
        xytext=(70, 0.125),
        fontsize=8.0,
        fontweight="bold",
        color="#9e1b1b",
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "white",
            "edgecolor": "#d62728",
            "alpha": 0.95,
        },
        arrowprops={"arrowstyle": "->", "color": "#9e1b1b", "lw": 1.0},
    )

    handles, labels = ax_lr.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=8.4,
        frameon=True,
        framealpha=0.96,
        bbox_to_anchor=(0.5, 0.015),
    )

    fig.suptitle(
        "Only Matched Zero-Floor WSM and WSD Definitions Converge in the Small-LR, Dense-Snapshot Limit",
        fontsize=10.8,
        fontweight="bold",
        y=0.955,
    )
    fig.tight_layout(rect=[0.0, 0.145, 1.0, 0.925])

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg)
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Wrote {out_svg}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out-svg", type=Path, required=True)
    parser.add_argument("--out-png", type=Path, default=None)
    args = parser.parse_args()
    render_figure(args.results, args.out_svg, args.out_png)


if __name__ == "__main__":
    main()
