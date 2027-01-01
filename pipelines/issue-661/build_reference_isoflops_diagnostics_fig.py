"""Generate deterministic 1x3 secondary diagnostic figure for Reference IsoFLOPs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BUD_KEYS = ["1e18", "3e18", "1e19", "3e19"]
BUD_COLS = {
    "1e18": "#1f78b4",
    "3e18": "#0f7a5c",
    "1e19": "#e68a00",
    "3e19": "#d95f02",
}


def build_figure() -> Path:
    analysis = json.loads((HERE / "evidence" / "reference_isoflops_analysis.json").read_text())

    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "svg.fonttype": "path",
            "svg.hashsalt": "issue-661-reference-isoflops-diagnostics",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.55), dpi=180)
    axA, axB, axC = axes

    # ==========================================================================
    # PANEL A: Integer-Depth Aspect-Ratio Sawtooth (val/loss Residual vs. d / L)
    # ==========================================================================
    sc = analysis["structural_covariates"]["val/loss"]
    pts = sc["per_point"]
    axA.axhspan(-0.61, 0.61, color="#888888", alpha=0.13, zorder=0)
    axA.axhline(0.0, color="#555555", ls=":", lw=1.0, zorder=1)

    dls = np.array([p["d_over_l"] for p in pts], dtype=np.float64)
    res = np.array([p["residual_mnat"] for p in pts], dtype=np.float64)
    slope = sc["d_over_l_univariate"]["slope_mnat_per_unit_d_over_l"]
    intercept = float(np.mean(res) - slope * np.mean(dls))
    x_grid = np.linspace(79.0, 97.0, 80)
    axA.plot(x_grid, intercept + slope * x_grid, "-", color="#2b2d42", lw=1.9, zorder=3)

    # Slight horizontal jitter by budget so identical d/L values stay readable
    bud_jitter = {"1e18": -0.36, "3e18": -0.12, "1e19": 0.12, "3e19": 0.36}
    for p in pts:
        bk = p["budget"]
        col = BUD_COLS[bk]
        xv = p["d_over_l"] + bud_jitter[bk]
        yv = p["residual_mnat"]
        if p["is_odd64"] > 0.5:
            axA.scatter([xv], [yv], s=44, facecolors="white", edgecolors=col, lw=1.75, zorder=5)
        else:
            axA.scatter([xv], [yv], s=44, color=col, edgecolors="black", lw=0.55, zorder=5)

    r_1e19_384 = next(
        p["residual_mnat"] for p in pts if p["budget"] == "1e19" and p["width"] == 384
    )
    r_3e19_384 = next(
        p["residual_mnat"] for p in pts if p["budget"] == "3e19" and p["width"] == 384
    )
    r_1e19_320 = next(
        p["residual_mnat"] for p in pts if p["budget"] == "1e19" and p["width"] == 320
    )
    axA.annotate(
        "d=320 (L=4)\nd/L=80.0",
        xy=(80.12, r_1e19_320 + 0.12),
        xytext=(83.4, -2.65),
        fontsize=6.6,
        color="#333333",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.8},
    )
    axA.annotate(
        f"d=384 (L=4, d/L=96)\n{r_1e19_384:+.1f}m (1e19), {r_3e19_384:+.1f}m (3e19)",
        xy=(96.0, r_3e19_384 - 0.10),
        xytext=(91.3, 4.22),
        fontsize=5.9,
        color="#b84a00",
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 0.85},
    )

    dl_u = sc["d_over_l_univariate"]
    jt = sc["joint_dl_plus_odd64"]
    raw_sd = sc["pooled_dof_adj_sd_before_dl_mnat"]
    axA.text(
        0.024,
        0.965,
        f"d/L slope: +{dl_u['slope_mnat_per_unit_d_over_l']:.3f} m/unit\n"
        f"r = +{dl_u['pearson_r']:.2f} (p = {dl_u['p_value']:.3f}, df={dl_u['eff_dof']})\n"
        f"16-unit tooth: +{dl_u['implied_16unit_tooth_swing_mnat']:.2f}m\n"
        f"d/L+odd64 R²={jt['r2']:.2f} ({raw_sd:.2f}→{jt['pooled_dof_adj_sd_after_joint_mnat']:.2f}m)",
        transform=axA.transAxes,
        ha="left",
        va="top",
        fontsize=6.0,
        color="#222222",
        bbox={
            "boxstyle": "round,pad=0.16",
            "facecolor": "#fafafa",
            "edgecolor": "#cccccc",
            "alpha": 0.95,
        },
    )

    axA.set_xlim(78.5, 97.5)
    axA.set_ylim(-3.25, 4.95)
    axA.set_xlabel("Aspect Ratio d / L (hidden_size / layers)", fontsize=9.0)
    axA.set_ylabel("val/loss Parabola Residual (mnat)", fontsize=9.0)
    axA.set_title("A. Integer-Depth Aspect-Ratio Sawtooth", pad=7)

    # ==========================================================================
    # PANEL B: WSD 0.8T -> 1.0T Cooldown Gain Across Tokens & Budgets
    # ==========================================================================
    diags = analysis["cooldown_and_boundary_diagnostics"]["per_run_diagnostics"]
    for bk in BUD_KEYS:
        col = BUD_COLS[bk]
        sub = sorted(
            [x for x in diags if x["budget_label"] == bk], key=lambda x: x["realized_tokens_b"]
        )
        xs = np.array([x["realized_tokens_b"] for x in sub], dtype=np.float64)
        y_vl = np.array([-x["cooldown_gain_val_loss_mnat"] for x in sub], dtype=np.float64)
        y_vn = np.array([-x["cooldown_gain_novel_loss_mnat"] for x in sub], dtype=np.float64)
        axB.plot(
            xs,
            y_vl,
            "-o",
            color=col,
            lw=1.9,
            markersize=4.8,
            markeredgecolor="white",
            markeredgewidth=0.5,
            zorder=5,
        )
        axB.plot(xs, y_vn, "--s", color=col, lw=1.45, markersize=4.2, alpha=0.80, zorder=4)

    pre_h = analysis["cooldown_and_boundary_diagnostics"]["pre_cooldown_holdout_3e19"]
    axB.text(
        0.03,
        0.96,
        "Solid circles = val/loss gain (−ΔL)\n"
        "Dashed squares = val/novel_loss gain\n"
        f"0.8T novel 3e19 holdout: {pre_h['tokens_val/novel_loss']['rel_error_pct']:+.1f}%\n"
        f"1.0T novel 3e19 holdout: {analysis['holdout_3e19']['tokens_val/novel_loss']['rel_error_pct']:+.1f}%",
        transform=axB.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        color="#222222",
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "#fafafa",
            "edgecolor": "#cccccc",
            "alpha": 0.95,
        },
    )

    sub3e19 = [x for x in diags if x["budget_label"] == "3e19"]
    max_cool_vn = max(-x["cooldown_gain_novel_loss_mnat"] for x in sub3e19)
    min_cool_vn = min(-x["cooldown_gain_novel_loss_mnat"] for x in sub3e19)
    axB.axvline(300.0, color="#7b1fa2", ls=":", lw=1.0, alpha=0.65, zorder=1)
    axB.text(
        285.0,
        26.6,
        "300B\n(1 ep)",
        ha="right",
        va="top",
        fontsize=6.1,
        color="#7b1fa2",
        style="italic",
    )
    axB.annotate(
        f"3e19 novel: {min_cool_vn:.1f}m→{max_cool_vn:.1f}m\n(plateaus past 188B)",
        xy=(188.4, max_cool_vn - 0.25),
        xytext=(155.0, 9.65),
        fontsize=6.2,
        fontweight="bold",
        color="#b84a00",
        ha="center",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.16",
            "facecolor": "#fff8f0",
            "edgecolor": "#d95f02",
            "alpha": 0.94,
        },
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 0.9},
    )

    axB.set_xscale("log")
    axB.set_xlim(1.8, 560)
    axB.set_ylim(8.5, 27.2)
    axB.set_xticks([2, 5, 10, 30, 100, 300])
    axB.set_xticklabels(["2B", "5B", "10B", "30B", "100B", "300B"], fontsize=8.2)
    axB.xaxis.set_minor_locator(ticker.NullLocator())
    axB.set_xlabel("Realized Training Tokens (log scale)", fontsize=9.0)
    axB.set_ylabel("WSD 0.8T → 1.0T Loss Drop (mnat)", fontsize=9.0)
    axB.set_title("B. Cooldown Gain Scales With Tokens", pad=7)

    # ==========================================================================
    # PANEL C: Passive #652 LR Penalty & Activation Stability Across #660 Box
    # ==========================================================================
    axC.axvspan(1.8, 8.0, color="#b01c1c", alpha=0.07, zorder=0)
    axC.axvline(8.0, color="#b01c1c", ls=":", lw=1.0, alpha=0.7, zorder=1)
    axC.axvspan(300.0, 580.0, color="#7b1fa2", alpha=0.075, zorder=0)
    axC.axvline(300.0, color="#7b1fa2", ls=":", lw=1.15, alpha=0.80, zorder=1)
    axC.axhline(0.0, color="#555555", ls=":", lw=0.9, zorder=1)

    for x in diags:
        rep = x["reproj_loss_penalty"]
        if rep is None:
            continue
        bk = x["budget_label"]
        col = BUD_COLS[bk]
        tok_b = x["realized_tokens_b"]
        rep_m = rep * 1e3
        outside = bool(x["outside_lr_box"])
        high_rms = float(x["activations_residual_rms_final"]) > 150.0
        if outside:
            axC.scatter(
                [tok_b], [rep_m], s=46, marker="^", color=col, edgecolors="black", lw=0.6, zorder=5
            )
        else:
            axC.scatter(
                [tok_b], [rep_m], s=42, marker="o", color=col, edgecolors="white", lw=0.55, zorder=5
            )
        if high_rms:
            axC.scatter(
                [tok_b], [rep_m], s=98, facecolors="none", edgecolors="#b01c1c", lw=1.35, zorder=6
            )

    n_total = len(diags)
    n_probe = sum(1 for x in diags if x["reproj_loss_penalty"] is not None)
    high_rmss = [
        float(x["activations_residual_rms_final"])
        for x in diags
        if float(x["activations_residual_rms_final"]) > 150.0
    ]
    vl_opt_widths = {
        bk: int(analysis["parabolas_seed2026"][bk]["val/loss"]["discrete_min_width"])
        for bk in BUD_KEYS
    }
    opt_and_3e19_rms = [
        float(x["activations_residual_rms_final"])
        for x in diags
        if x["budget_label"] == "3e19" or x["width"] == vl_opt_widths[x["budget_label"]]
    ]
    top_rep = max(
        (x for x in diags if x["reproj_loss_penalty"] is not None),
        key=lambda x: x["reproj_loss_penalty"],
    )
    top_rep_steps = int(
        next(
            p["steps"]
            for p in analysis["structural_covariates"]["val/loss"]["per_point"]
            if p["budget"] == top_rep["budget_label"] and p["width"] == top_rep["width"]
        )
    )
    axC.text(
        0.025,
        0.965,
        f"{n_probe}/{n_total} runs w/ LR probe\n"
        f"({n_total - n_probe} resumed skipped probe)\n"
        "Circles: inside #660 box\n"
        "Triangles: outside #660 box\n"
        f"Red rings: RMS {min(high_rmss):.0f}–{max(high_rmss):.0f}\n"
        f"(optima/3e19: {min(opt_and_3e19_rms):.1f}–{max(opt_and_3e19_rms):.1f})",
        transform=axC.transAxes,
        ha="left",
        va="top",
        fontsize=5.9,
        color="#222222",
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "#fafafa",
            "edgecolor": "#cccccc",
            "alpha": 0.95,
        },
    )

    axC.scatter(
        [top_rep["realized_tokens_b"]],
        [top_rep["reproj_loss_penalty"] * 1e3],
        s=112,
        facecolors="none",
        edgecolors="#7b1fa2",
        lw=1.45,
        zorder=7,
    )
    axC.annotate(
        f"{top_rep['budget_label']} d={top_rep['width']} ({top_rep['reproj_loss_penalty'] * 1e3:+.1f} mnat)\n"
        f"Only probe in Epoch 2 (1.13 ep)",
        xy=(top_rep["realized_tokens_b"] * 0.90, top_rep["reproj_loss_penalty"] * 1e3),
        xytext=(255.0, 118.0),
        fontsize=6.1,
        fontweight="bold",
        color="#7b1fa2",
        ha="right",
        va="center",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#faf5fc", "edgecolor": "#7b1fa2", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#7b1fa2", "lw": 1.05},
    )
    d384_3e19 = next(
        (x for x in diags if x["budget_label"] == "3e19" and x["width"] == 384 and x["reproj_loss_penalty"] is not None),
        None,
    )
    if d384_3e19 is not None:
        axC.annotate(
            f"3e19 d=384 ({d384_3e19['reproj_loss_penalty'] * 1e3:+.1f} mnat)\nProbe still Epoch 1 (0.83 ep)",
            xy=(d384_3e19["realized_tokens_b"] * 0.93, d384_3e19["reproj_loss_penalty"] * 1e3 + 2.0),
            xytext=(175.0, 54.0),
            fontsize=6.0,
            fontweight="bold",
            color="#b84a00",
            ha="right",
            va="center",
            arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 0.9},
        )

    axC.text(
        2.05,
        11.2,
        "<8B\noutside\n#660 box",
        ha="left",
        va="center",
        fontsize=6.2,
        color="#8a1818",
        style="italic",
    )
    axC.text(
        320.0,
        6.5,
        ">300B\n(Epoch 2)",
        ha="left",
        va="center",
        fontsize=6.1,
        color="#7b1fa2",
        style="italic",
    )

    axC.set_xscale("log")
    axC.set_yscale("symlog", linthresh=25.0, linscale=1.6)
    axC.set_xlim(1.8, 580)
    axC.set_ylim(-2.5, 165.0)
    axC.set_xticks([2, 5, 10, 30, 100, 300])
    axC.set_xticklabels(["2B", "5B", "10B", "30B", "100B", "300B"], fontsize=8.2)
    axC.set_yticks([0, 5, 10, 20, 30, 60, 120])
    axC.set_yticklabels(["0", "5", "10", "20", "30", "60", "120"], fontsize=8.2)
    axC.xaxis.set_minor_locator(ticker.NullLocator())
    axC.yaxis.set_minor_locator(ticker.NullLocator())
    axC.set_xlabel("Realized Training Tokens (log scale)", fontsize=9.0)
    axC.set_ylabel("Passive LR reproj_loss_penalty (mnat, symlog)", fontsize=8.8)
    axC.set_title("C. LR Probe & Boundary Stability", pad=7)

    # Shared legend at top
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=BUD_COLS["1e18"],
            ls="-",
            lw=1.8,
            markersize=5.5,
            label="1e18",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color=BUD_COLS["3e18"],
            ls="-",
            lw=1.8,
            markersize=5.5,
            label="3e18",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color=BUD_COLS["1e19"],
            ls="-",
            lw=1.8,
            markersize=5.5,
            label="1e19",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color=BUD_COLS["3e19"],
            ls="-",
            lw=1.8,
            markersize=5.5,
            label="3e19",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="#333333",
            ls="none",
            markersize=5.5,
            markerfacecolor="#333333",
            label="d % 128 == 0",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="#333333",
            ls="none",
            markersize=5.8,
            markerfacecolor="white",
            markeredgewidth=1.6,
            label="odd-64",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.935),
        ncol=6,
        frameon=True,
        facecolor="#fcfcfc",
        edgecolor="#dddddd",
        fontsize=7.6,
        handlelength=1.6,
        columnspacing=1.0,
    )

    fig.suptitle(
        "Reference IsoFLOPs Diagnostics: Aspect-Ratio Sawtooth, WSD Cooldown, and LR Boundary Telemetry",
        fontsize=11.0,
        fontweight="bold",
        y=0.988,
    )
    fig.subplots_adjust(left=0.056, right=0.988, top=0.805, bottom=0.145, wspace=0.25)

    svg_path = OUT_DIR / "fig_reference_isoflops_diagnostics.svg"
    fig.savefig(svg_path, metadata={"Date": None})
    plt.close(fig)
    return svg_path


if __name__ == "__main__":
    out_svg = build_figure()
    print(f"Saved {out_svg}")
