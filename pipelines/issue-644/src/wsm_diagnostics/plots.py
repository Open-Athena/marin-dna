"""Deterministic SVG and PNG preview plotting for Issue #644."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wsm_diagnostics.analysis import FAITHFUL_MAX_MNATS, UNTRUSTWORTHY_MIN_MNATS

_COLORS = {
    "wsm": "#1f5a99",
    "wsd": "#d95f02",
    "live_10": "#7570b3",
    "live_08": "#666666",
    "faithful": "#e6f5e6",
    "untrustworthy": "#fde8e8",
    "accent": "#2b8cbe",
    "c1e18_d384": "#1f5a99",
    "c3e18_d512": "#d95f02",
    "c1e19_d512": "#1b9e77",
    "c3e19_d640": "#e7298a",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "svg.hashsalt": "issue-644",
            "svg.fonttype": "path",
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
        }
    )


def _save_deterministic(fig: Any, svg_path: Path, *, png_path: Path | None = None) -> None:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg", metadata={"Date": None}, bbox_inches="tight")
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_stage1_bowls(
    analysis: dict[str, Any],
    *,
    svg_path: Path,
    png_path: Path | None = None,
) -> None:
    """Plot Stage 1 WSM vs WSD LR bowls and cooldown recovery across LR."""
    _configure_matplotlib()
    rows = sorted(analysis["rows_10_1"], key=lambda r: float(r["muonh_lr"]))
    lrs = np.asarray([float(r["muonh_lr"]) for r in rows])
    l_wsm = np.asarray([float(r["l_wsm_20"]) for r in rows])
    l_wsd = np.asarray([float(r["l_wsd"]) for r in rows])
    l_live_10 = np.asarray([float(r["l_live_1p0t"]) for r in rows])
    overshoot = np.asarray([float(r["overshoot_mnats"]) for r in rows])
    wsm_rec = np.asarray([float(r["wsm_recovery_mnats"]) for r in rows])
    wsd_rec = np.asarray([float(r["wsd_recovery_mnats"]) for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    ax1.plot(lrs, l_wsm, "o-", color=_COLORS["wsm"], lw=2.0, label="WSM 20% (no reproj)")
    ax1.plot(lrs, l_wsd, "s--", color=_COLORS["wsd"], lw=2.0, label="Paired WSD 1-sqrt")
    ax1.plot(lrs, l_live_10, "^:", color=_COLORS["live_10"], lw=1.4, alpha=0.85, label="Live 1.0T")
    wsm_opt_i = int(np.argmin(l_wsm))
    wsd_opt_i = int(np.argmin(l_wsd))
    ax1.scatter([lrs[wsm_opt_i]], [l_wsm[wsm_opt_i]], s=90, color=_COLORS["wsm"], zorder=5)
    ax1.scatter([lrs[wsd_opt_i]], [l_wsd[wsd_opt_i]], s=90, color=_COLORS["wsd"], zorder=5)
    ax1.set_xscale("log")
    ax1.set_xlabel("Peak MuonH learning rate")
    ax1.set_ylabel("Validation loss (10:1 softmask, nats)")
    ax1.set_title("Stage 1 (1e18 FLOPs, d=384): WSM vs. paired WSD bowls")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9)

    ax2.axhspan(-5.0, FAITHFUL_MAX_MNATS, color=_COLORS["faithful"], alpha=0.7, zorder=0)
    ax2.axhspan(
        UNTRUSTWORTHY_MIN_MNATS,
        max(float(overshoot.max()) * 1.15, 10.0),
        color=_COLORS["untrustworthy"],
        alpha=0.65,
        zorder=0,
    )
    ax2.axhline(
        FAITHFUL_MAX_MNATS, color="#2d7a2d", ls="--", lw=1.0, label="Faithful (<=1.5 mnats)"
    )
    ax2.axhline(
        UNTRUSTWORTHY_MIN_MNATS,
        color="#b22222",
        ls="--",
        lw=1.0,
        label="Untrustworthy (>3.0 mnats)",
    )
    ax2.plot(lrs, overshoot, "o-", color="#111111", lw=2.2, label="L_WSM - L_WSD (mnats)")
    ax2.set_xscale("log")
    ax2.set_xlabel("Peak MuonH learning rate")
    ax2.set_ylabel("WSM overshoot L_WSM - L_WSD (mnats)")
    ax2.set_title("Ground-truth overshoot and cooldown recovery")
    ax2_r = ax2.twinx()
    ax2_r.plot(lrs, wsm_rec, "d:", color=_COLORS["wsm"], lw=1.3, alpha=0.8, label="WSM merge gain")
    ax2_r.plot(
        lrs, wsd_rec, "v:", color=_COLORS["wsd"], lw=1.3, alpha=0.8, label="WSD cooldown gain"
    )
    ax2_r.set_ylabel("Tail gain from 1.0T live (mnats)")
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)

    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        h1 + h2, lb1 + lb2, loc="upper left", frameon=True, facecolor="white", framealpha=0.9
    )

    fig.tight_layout()
    _save_deterministic(fig, svg_path, png_path=png_path)


def plot_fig2_stage1_diagnostics(
    analysis: dict[str, Any],
    *,
    svg_path: Path,
    png_path: Path | None = None,
    frozen_thresholds: dict[str, float] | None = None,
) -> None:
    """Plot all 5 candidate diagnostics vs L_WSM - L_WSD plus subset-vs-full parity."""
    _configure_matplotlib()
    rows = sorted(analysis["rows_10_1"], key=lambda r: float(r["muonh_lr"]))
    scores_by_key = {s["key"]: s for s in analysis["diagnostic_scores_10_1"]}
    ys = np.asarray([float(r["overshoot_mnats"]) for r in rows])

    panels: tuple[tuple[str, str, str], ...] = (
        ("r_shrink_global", "1. Hyperball norm shrinkage", "r_shrink (global)"),
        ("delta_l_reproj_full_mnats", "2. Reprojection penalty", "Delta L_reproj (mnats)"),
        ("delta_l_win_full_mnats", "3. Window gap (20% - 5%)", "Delta L_win (mnats)"),
        ("c_delta_global", "4. Trajectory coherence", "c_delta (global)"),
        ("j_merge_worst", "5. Router merge churn", "J_merge (worst layer)"),
    )

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    y_max = max(float(ys.max()) * 1.15, 6.0)
    y_min = min(float(ys.min()) - 1.0, -1.5)

    for ax, (key, title, xlabel) in zip(axes.flat[:5], panels, strict=True):
        ax.axhspan(y_min, FAITHFUL_MAX_MNATS, color=_COLORS["faithful"], alpha=0.65, zorder=0)
        ax.axhspan(
            UNTRUSTWORTHY_MIN_MNATS, y_max, color=_COLORS["untrustworthy"], alpha=0.6, zorder=0
        )
        ax.axhline(FAITHFUL_MAX_MNATS, color="#2d7a2d", ls="--", lw=0.9)
        ax.axhline(UNTRUSTWORTHY_MIN_MNATS, color="#b22222", ls="--", lw=0.9)
        vals = [r.get(key) for r in rows]
        xs_valid = [float(v) for v in vals if v is not None]
        ys_valid = [float(y) for v, y in zip(vals, ys, strict=True) if v is not None]
        lrs_valid = [float(r["muonh_lr"]) for r, v in zip(rows, vals, strict=True) if v is not None]
        ax.plot(xs_valid, ys_valid, "o-", color=_COLORS["wsm"], lw=1.6, ms=5.5)
        if key == "delta_l_reproj_full_mnats" and xs_valid and max(xs_valid) > 20.0:
            ax.set_xscale("symlog", linthresh=1.0)
        is_decreasing = len(xs_valid) >= 2 and xs_valid[-1] < xs_valid[0]
        inc_offsets = [(6, -10), (-32, 4), (7, -11), (-33, 6), (6, -9), (6, -9), (-36, 3)]
        dec_offsets = [(-16, 7), (-36, -9), (6, 5), (-34, -9), (6, 4), (6, -9), (6, 3)]
        reproj_offsets = [(6, -9), (6, 4), (-14, 7), (6, -9), (6, -9), (6, -9), (-36, 3)]
        for idx_pt, (xv, yv, lrv) in enumerate(zip(xs_valid, ys_valid, lrs_valid, strict=True)):
            if key == "delta_l_reproj_full_mnats" and idx_pt < len(reproj_offsets):
                dx, dy = reproj_offsets[idx_pt]
            elif is_decreasing and idx_pt < len(dec_offsets):
                dx, dy = dec_offsets[idx_pt]
            elif key == "delta_l_win_full_mnats":
                dx = 6
                dy = 5 if idx_pt >= 3 else -10
            elif idx_pt < len(inc_offsets):
                dx, dy = inc_offsets[idx_pt]
            else:
                dx = 5 if idx_pt < len(xs_valid) - 1 else -34
                dy = 5 if idx_pt % 2 == 0 else -9
            ax.annotate(
                f"{lrv:.4f}",
                (xv, yv),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=7.0,
                color="#333333",
            )
        sc = scores_by_key.get(key, {})
        rho = sc.get("spearman_rho")
        thr_override = frozen_thresholds.get(key) if frozen_thresholds else None
        thr = thr_override if thr_override is not None else sc.get("threshold")
        if thr is not None:
            thr_lbl = (
                f"frozen thr={float(thr):.4g}"
                if thr_override is not None
                else f"thr={float(thr):.4g}"
            )
            ax.axvline(float(thr), color="#111111", ls=":", lw=1.4, label=thr_lbl)
            ax.legend(loc="best", frameon=True, facecolor="white", framealpha=0.9)
        rho_txt = f"rho={rho:+.2f}" if rho is not None else "rho=n/a"
        ax.set_title(f"{title} ({rho_txt})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("L_WSM - L_WSD (mnats)")
        ax.set_ylim(y_min, y_max)
        ax.margins(x=0.14)

    # Panel 6: 2,048-window subset vs 35,399-window full parity.
    ax6 = axes.flat[5]
    rp_f = np.asarray([float(r["delta_l_reproj_full_mnats"]) for r in rows])
    rp_s = np.asarray([float(r["delta_l_reproj_subset_mnats"]) for r in rows])
    wn_f = np.asarray([float(r["delta_l_win_full_mnats"]) for r in rows])
    wn_s = np.asarray([float(r["delta_l_win_subset_mnats"]) for r in rows])

    lo = float(min(rp_f.min(), rp_s.min(), wn_f.min(), wn_s.min())) - 0.5
    hi = float(max(rp_f.max(), rp_s.max(), wn_f.max(), wn_s.max())) + 0.5
    ax6.plot([lo, hi], [lo, hi], "--", color="#555555", lw=1.1, label="y = x")
    ax6.scatter(rp_f, rp_s, s=46, color=_COLORS["wsm"], marker="o", label="Delta L_reproj")
    ax6.scatter(wn_f, wn_s, s=46, color=_COLORS["wsd"], marker="s", label="Delta L_win")
    ax6.set_title("6. 2,048-window subset vs. 35,399-window full")
    ax6.set_xlabel("Full 35,399-window metric (mnats)")
    ax6.set_ylabel("2,048-window subset metric (mnats)")
    ax6.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    _save_deterministic(fig, svg_path, png_path=png_path)


def plot_fig3_stage2_cross_scale(
    stage1_rows: list[dict[str, Any]],
    stage2_rows: list[dict[str, Any]],
    *,
    frozen_rules: list[dict[str, Any]],
    svg_path: Path,
    png_path: Path | None = None,
) -> None:
    """Plot Stage 2 cross-scale overlay (1e18 to 3e19) with frozen Stage 1 threshold(s)."""
    _configure_matplotlib()
    n_rules = max(1, len(frozen_rules))
    fig, axes = plt.subplots(1, n_rules, figsize=(5.8 * n_rules, 4.4), squeeze=False)
    all_rows = stage1_rows + stage2_rows
    scales = ("c1e18_d384", "c3e18_d512", "c1e19_d512", "c3e19_d640")
    labels = {
        "c1e18_d384": "1e18 d=384 (Stage 1)",
        "c3e18_d512": "3e18 d=512",
        "c1e19_d512": "1e19 d=512",
        "c3e19_d640": "3e19 d=640",
    }

    markers = {
        "c1e18_d384": "o",
        "c3e18_d512": "s",
        "c1e19_d512": "^",
        "c3e19_d640": "D",
    }
    for ax, rule in zip(axes.flat, frozen_rules, strict=True):
        key = str(rule["key"])
        thr = float(rule["threshold"])
        direction = str(rule.get("direction", "higher_is_worse"))
        xs_all = [float(r[key]) for r in all_rows if r.get(key) is not None]
        ys_all = [float(r["overshoot_mnats"]) for r in all_rows if r.get(key) is not None]
        y_min = min(min(ys_all) - 1.0, -1.5) if ys_all else -1.5
        y_max = max(max(ys_all) * 1.12, 6.0) if ys_all else 10.0

        ax.axhspan(y_min, FAITHFUL_MAX_MNATS, color=_COLORS["faithful"], alpha=0.65, zorder=0)
        ax.axhspan(
            UNTRUSTWORTHY_MIN_MNATS, y_max, color=_COLORS["untrustworthy"], alpha=0.6, zorder=0
        )
        ax.axhline(FAITHFUL_MAX_MNATS, color="#2d7a2d", ls="--", lw=0.9)
        ax.axhline(UNTRUSTWORTHY_MIN_MNATS, color="#b22222", ls="--", lw=0.9)
        ax.axvline(thr, color="#111111", ls=":", lw=1.6, label=f"Frozen Stage 1 thr={thr:.4g}")

        if key == "delta_l_reproj_full_mnats" and xs_all and max(xs_all) > 20.0:
            ax.set_xscale("symlog", linthresh=1.0)

        for sc in scales:
            sub = sorted(
                [r for r in all_rows if r["scale_label"] == sc and r.get(key) is not None],
                key=lambda r: float(r["muonh_lr"]),
            )
            if not sub:
                continue
            xs = [float(r[key]) for r in sub]
            ys = [float(r["overshoot_mnats"]) for r in sub]
            ls = "--" if sc == "c1e18_d384" else "-"
            lw = 1.5 if sc == "c1e18_d384" else 1.9
            ax.plot(
                xs,
                ys,
                marker=markers.get(sc, "o"),
                linestyle=ls,
                color=_COLORS.get(sc, "#333333"),
                lw=lw,
                ms=6.0,
                label=labels[sc],
            )

        decisive_ok = 0
        decisive_tot = 0
        for row in stage2_rows:
            val = row.get(key)
            if val is None:
                continue
            gap = float(row["overshoot_mnats"])
            if gap <= FAITHFUL_MAX_MNATS or gap > UNTRUSTWORTHY_MIN_MNATS:
                decisive_tot += 1
                flagged = (
                    (float(val) > thr) if direction == "higher_is_worse" else (float(val) < thr)
                )
                if (gap > UNTRUSTWORTHY_MIN_MNATS and flagged) or (
                    gap <= FAITHFUL_MAX_MNATS and not flagged
                ):
                    decisive_ok += 1
        if decisive_tot > 0:
            pct = 100.0 * decisive_ok / decisive_tot
            ax.text(
                0.97,
                0.05,
                f"Stage 2 decisive: {decisive_ok}/{decisive_tot} ({pct:.1f}%)",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.5,
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "facecolor": "white",
                    "alpha": 0.9,
                    "edgecolor": "#bbbbbb",
                },
            )

        ax.set_xlabel(str(rule.get("label", key)))
        ax.set_ylabel("L_WSM - L_WSD (mnats)")
        title_label = rule.get("label", key)
        ax.set_title(f"Cross-scale transfer: {title_label}")
        ax.set_ylim(y_min, y_max)
        ax.margins(x=0.10)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    _save_deterministic(fig, svg_path, png_path=png_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic Issue #644 SVG plots")
    parser.add_argument("--stage1-analysis", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--previews-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    analysis = json.loads(args.stage1_analysis.read_text(encoding="utf-8"))
    plot_fig1_stage1_bowls(
        analysis,
        svg_path=args.assets_dir / "fig1_stage1_wsm_vs_wsd.svg",
        png_path=(
            args.previews_dir / "fig1_stage1_wsm_vs_wsd.png"
            if args.previews_dir is not None
            else None
        ),
    )
    plot_fig2_stage1_diagnostics(
        analysis,
        svg_path=args.assets_dir / "fig2_stage1_diagnostics.svg",
        png_path=(
            args.previews_dir / "fig2_stage1_diagnostics.png"
            if args.previews_dir is not None
            else None
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
