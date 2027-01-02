"""Generate deterministic 2x2 Reference IsoFLOPs results figure vs. Pilot (#643)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PILOT_ARG = Path(sys.argv[2]) if len(sys.argv) > 2 else None

BUD_KEYS = ["1e18", "3e18", "1e19", "3e19"]
BUD_VALS = np.array([1e18, 3e18, 1e19, 3e19], dtype=np.float64)
BUD_COLS = {
    "1e18": "#1f78b4",
    "3e18": "#0f7a5c",
    "1e19": "#e68a00",
    "3e19": "#d95f02",
}
LOW_STEP_WATCH = {
    "1e18": {576, 640},
    "3e18": set(),
    "1e19": {704},
    "3e19": set(),
}
EXT_POINTS: set[tuple[str, int]] = {
    ("3e18", 256),
    ("1e19", 320),
    ("1e19", 256),
    ("3e19", 384),
    ("3e19", 320),
}
MULTI_EPOCH_POINTS: set[tuple[str, int]] = {
    ("3e19", 384),
    ("3e19", 320),
}


def _git_show_json(ref: str, rel_path: str) -> Any:
    out = subprocess.check_output(
        ["git", "show", f"{ref}:{rel_path}"],
        cwd=HERE.parent.parent,
        text=True,
    )
    return json.loads(out)


def _git_ls_tree(ref: str, rel_dir: str) -> list[str]:
    out = subprocess.check_output(
        ["git", "ls-tree", "--name-only", ref, f"{rel_dir}/"],
        cwd=HERE.parent.parent,
        text=True,
    )
    return sorted(line.strip() for line in out.splitlines() if line.strip().endswith(".json"))


def load_pilot_data(pilot_dir: Path | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if pilot_dir is not None and (pilot_dir / "summary_metrics.json").is_file():
        summary = json.loads((pilot_dir / "summary_metrics.json").read_text())
        runs = [
            json.loads(f.read_text()) for f in sorted((pilot_dir / "w1_unmodified").glob("*.json"))
        ]
        return summary, runs

    for ref in ("origin/archive-issue-642", "refs/archive/issue-642"):
        try:
            summary = _git_show_json(ref, "pipelines/issue-642/evidence/summary_metrics.json")
            run_paths = _git_ls_tree(ref, "pipelines/issue-642/evidence/w1_unmodified")
            runs = [_git_show_json(ref, rp) for rp in run_paths]
            return summary, runs
        except subprocess.CalledProcessError:
            continue

    for cand in (HERE / "pilot_642_evidence", Path("/tmp/pilot_642_evidence")):
        if (cand / "summary_metrics.json").is_file() and (cand / "w1_unmodified").is_dir():
            summary = json.loads((cand / "summary_metrics.json").read_text())
            runs = [
                json.loads(f.read_text()) for f in sorted((cand / "w1_unmodified").glob("*.json"))
            ]
            return summary, runs
    raise FileNotFoundError(
        "Pilot #643 evidence not found. Pass directory as argv[2] or fetch origin/archive-issue-642."
    )


def build_figure() -> Path:
    analysis = json.loads((HERE / "evidence" / "reference_isoflops_analysis.json").read_text())
    pilot_summary, pilot_runs = load_pilot_data(PILOT_ARG)

    plt.rcParams.update(
        {
            "font.size": 9.6,
            "axes.titlesize": 10.4,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "svg.fonttype": "path",
            "svg.hashsalt": "issue-661-reference-isoflops-results",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.95), dpi=180)
    axA, axB = axes[0, 0], axes[0, 1]
    axC, axD = axes[1, 0], axes[1, 1]

    # ==========================================================================
    # PANEL A: Centered IsoFLOP Curves — Reference (33 Runs) vs. Pilot (#643)
    # ==========================================================================
    pilot_res_by_bud: dict[str, list[tuple[int, float, int]]] = {}
    for bk, C in zip(BUD_KEYS, BUD_VALS):
        sub = sorted(
            [r for r in pilot_runs if abs(r["spec"]["budget_flops"] - C) / C < 0.05],
            key=lambda r: r["spec"]["hidden_size"],
        )
        xs_p = np.array([math.log10(r["total_tokens"]) for r in sub], dtype=np.float64)
        ys_p = np.array([r["primary_loss"] for r in sub], dtype=np.float64)
        ds_p = [int(r["spec"]["hidden_size"]) for r in sub]
        steps_p = [int(r["final_step"]) for r in sub]
        coeffs_p = np.polyfit(xs_p, ys_p, 2)
        res_p = (ys_p - np.polyval(coeffs_p, xs_p)) * 1e3
        pilot_res_by_bud[bk] = list(zip(ds_p, res_p.tolist(), steps_p))

        col = BUD_COLS[bk]
        x_grid_p = np.linspace(xs_p.min(), xs_p.max(), 120)
        axA.plot(
            10**x_grid_p,
            np.polyval(coeffs_p, x_grid_p),
            "--",
            color=col,
            lw=1.3,
            alpha=0.42,
            zorder=2,
        )

        # Measured Reference parabola (seed-2026 val/loss)
        rfit = analysis["parabolas_seed2026"][bk]["val/loss"]
        ds_r = [int(w) for w in rfit["widths"]]
        ts_r = np.array(rfit["realized_tokens"], dtype=np.float64)
        ys_r = np.array(rfit["losses"], dtype=np.float64)
        xs_r = np.log10(ts_r)
        coeffs_r = np.array([rfit["coeff_a"], rfit["coeff_b"], rfit["coeff_c"]], dtype=np.float64)
        x_grid_r = np.linspace(xs_r.min(), xs_r.max(), 120)
        axA.plot(10**x_grid_r, np.polyval(coeffs_r, x_grid_r), "-", color=col, lw=2.15, zorder=4)

        for d, t, y in zip(ds_r, ts_r, ys_r):
            if d % 128 == 0:
                axA.scatter([t], [y], s=40, color=col, edgecolors="white", lw=0.6, zorder=6)
            else:
                axA.scatter(
                    [t],
                    [y],
                    s=44,
                    facecolors="white",
                    edgecolors=col,
                    lw=1.7,
                    zorder=6,
                )

        axA.scatter(
            [rfit["d_opt_tokens"]],
            [rfit["l_opt"]],
            marker="*",
            s=138,
            color=col,
            edgecolors="black",
            lw=0.7,
            zorder=8,
        )

    # Clean endpoint labels positioned outside curves without overlap
    left_lbls = {
        "1e18": (2.35e9, 1.1825, "1e18\nd=640"),
        "3e18": (5.16e9, 1.1670, "3e18\nd=704"),
        "1e19": (14.62e9, 1.1480, "1e19\nd=768"),
        "3e19": (33.57e9, 1.1160, "3e19\nd=832"),
    }
    right_lbls = {
        "1e18": (27.58e9, 1.1765, "d=256"),
        "3e18": (82.73e9, 1.1638, "d=256"),
        "1e19": (275.77e9, 1.1500, "d=256"),
        "3e19": (425.29e9, 1.1125, "d=320"),
    }
    for bk in BUD_KEYS:
        col = BUD_COLS[bk]
        lx, ly, lt = left_lbls[bk]
        rx, ry, rt = right_lbls[bk]
        axA.text(
            lx * 0.85,
            ly,
            lt,
            ha="right",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color=col,
        )
        axA.text(
            rx * 1.12,
            ry,
            rt,
            ha="left",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color=col,
        )

    pc_pb = analysis["pilot_comparison"]["per_budget"]
    delta_lines = "\n".join(
        [
            "Matched seed-42 ΔL* vs. #643 (val/loss):",
            f"1e18: {pc_pb['1e18']['delta_val_loss_seed42_mnat']:+.1f} mnat   3e18: {pc_pb['3e18']['delta_val_loss_seed42_mnat']:+.1f} mnat",
            f"1e19: {pc_pb['1e19']['delta_val_loss_seed42_mnat']:+.1f} mnat   3e19: {pc_pb['3e19']['delta_val_loss_seed42_mnat']:+.1f} mnat",
        ]
    )
    axA.text(
        0.024,
        0.032,
        delta_lines,
        transform=axA.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        color="#222222",
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#fafafa",
            "edgecolor": "#cccccc",
            "alpha": 0.95,
        },
    )

    axA.axvline(3e11, color="#7b1fa2", ls=":", lw=1.0, alpha=0.65, zorder=1)
    axA.text(
        2.85e11,
        1.195,
        "300B\n(1 ep)",
        ha="right",
        va="top",
        fontsize=6.3,
        color="#7b1fa2",
        style="italic",
    )
    axA.set_xscale("log")
    axA.set_xlim(0.95e9, 1.08e12)
    axA.set_ylim(1.087, 1.199)
    axA.set_xticks([1e9, 3e9, 1e10, 3e10, 1e11, 3e11])
    axA.set_xticklabels(["1B", "3B", "10B", "30B", "100B", "300B"], fontsize=8.4)
    axA.xaxis.set_minor_locator(ticker.NullLocator())
    axA.set_xlabel("Realized Training Tokens (log scale)", fontsize=9.2)
    axA.set_ylabel("Validation Loss val/loss (10:1, nats)", fontsize=9.2)
    axA.set_title("A. Centered IsoFLOP Curves: Reference vs. Pilot (#643)", pad=8)

    # ==========================================================================
    # PANEL B: Parabola Residuals — Pilot (#643) vs. Reference + Historical Floor
    # ==========================================================================
    axB.axhspan(-1.23, 1.23, color="#888888", alpha=0.11, zorder=0)
    axB.axhspan(-0.45, 0.45, color="#888888", alpha=0.14, zorder=0)
    axB.axhline(0.0, color="#555555", ls=":", lw=1.0, zorder=1)

    for idx, bk in enumerate(BUD_KEYS):
        col = BUD_COLS[bk]
        p_pts = pilot_res_by_bud[bk]
        jx_p = np.linspace(-0.235, -0.145, len(p_pts))
        for xoff, (d, r_m, st) in zip(jx_p, p_pts):
            is_odd = d % 128 == 64
            is_low_step = st < 9500 and r_m > 2.0
            if is_odd:
                axB.scatter(
                    [idx + xoff],
                    [r_m],
                    s=34,
                    facecolors="white",
                    edgecolors=col,
                    lw=1.35,
                    alpha=0.52,
                    zorder=3,
                )
            else:
                axB.scatter(
                    [idx + xoff],
                    [r_m],
                    s=34,
                    color=col,
                    edgecolors="#555555",
                    lw=0.5,
                    alpha=0.45,
                    zorder=3,
                )
            if is_low_step:
                axB.scatter(
                    [idx + xoff],
                    [r_m],
                    s=74,
                    facecolors="none",
                    edgecolors="#b01c1c",
                    lw=1.15,
                    zorder=4,
                )

        rfit = analysis["parabolas_seed2026"][bk]["val/loss"]
        r_ds = [int(w) for w in rfit["widths"]]
        r_ms = [float(v) for v in rfit["residuals_mnat"]]
        jx_r = np.linspace(0.145, 0.235, len(r_ds))
        for xoff, d, r_m in zip(jx_r, r_ds, r_ms):
            is_odd = d % 128 == 64
            if is_odd:
                axB.scatter(
                    [idx + xoff],
                    [r_m],
                    s=42,
                    facecolors="white",
                    edgecolors=col,
                    lw=1.75,
                    zorder=6,
                )
            else:
                axB.scatter(
                    [idx + xoff],
                    [r_m],
                    s=42,
                    color=col,
                    edgecolors="black",
                    lw=0.6,
                    zorder=6,
                )
            if d in LOW_STEP_WATCH[bk]:
                axB.scatter(
                    [idx + xoff],
                    [r_m],
                    s=90,
                    facecolors="none",
                    edgecolors="#1f78b4",
                    lw=1.25,
                    zorder=7,
                )

        axB.axvline(idx, color="#ececec", ls="--", lw=0.75, zorder=0)
        if idx < 3:
            axB.axvline(idx + 0.5, color="#d8d8d8", ls="-", lw=0.85, zorder=0)

        p_sd = pc_pb[bk]["pilot_full_dof_sd_val_loss_mnat"]
        r_sd = pc_pb[bk]["ref_dof_sd_val_loss_mnat"]
        axB.text(
            idx - 0.19,
            -5.95,
            f"Pilot\n{p_sd:.1f}m",
            ha="center",
            va="bottom",
            fontsize=6.3,
            color="#666666",
        )
        axB.text(
            idx + 0.19,
            -5.95,
            f"Ref\n{r_sd:.2f}m",
            ha="center",
            va="bottom",
            fontsize=6.3,
            fontweight="bold",
            color="#222222",
        )

    axB.annotate(
        "Pilot pow2 spikes\n(+4 to +6m, red rings)",
        xy=(2.76, 6.22),
        xytext=(1.92, 5.55),
        fontsize=6.5,
        color="#b01c1c",
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#b01c1c", "lw": 0.9},
    )
    axB.annotate(
        "Shallow d/L=96\n(d=384, L=4)",
        xy=(3.155, 4.28),
        xytext=(3.17, 5.80),
        fontsize=6.3,
        color="#b84a00",
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 0.9},
    )
    axB.annotate(
        "Deep d/L=80 (d=320)",
        xy=(2.155, -2.92),
        xytext=(1.55, -4.25),
        fontsize=6.3,
        color="#0f7a5c",
        fontweight="bold",
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#0f7a5c", "lw": 0.9},
    )

    axB.text(
        -0.44,
        -1.42,
        "Shaded: ±1.23m (±2 SD hist. WSM+bf16)",
        ha="left",
        va="top",
        fontsize=6.2,
        color="#555555",
        style="italic",
    )
    sc_vl = analysis["structural_covariates"]["val/loss"]
    odd_vl = analysis["odd64_parity_contrast"]["val/loss"]
    ls_mean = sc_vl["low_step_watch_runs"]["mean_residual_mnat"]
    odd_diff = odd_vl["odd_minus_even_mnat"]
    dl_r = sc_vl["d_over_l_univariate"]["pearson_r"]
    axB.text(
        0.022,
        0.968,
        "Left: #643 pilot (faded) | Right: Reference\n"
        f"Blue rings: min-batch / step-dip runs (mean {ls_mean:+.2f}m)\n"
        f"Odd-64 − even-128: {odd_diff:+.2f}m (d/L r={dl_r:+.2f})",
        transform=axB.transAxes,
        ha="left",
        va="top",
        fontsize=6.3,
        color="#222222",
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "#fafafa",
            "edgecolor": "#cccccc",
            "alpha": 0.95,
        },
    )

    axB.set_xlim(-0.48, 3.50)
    axB.set_ylim(-6.15, 7.05)
    axB.set_xticks([0, 1, 2, 3])
    axB.set_xticklabels(BUD_KEYS, fontsize=8.5, fontweight="bold")
    axB.set_xlabel("Compute Budget C (FLOPs)", fontsize=9.2)
    axB.set_ylabel("Parabola Residual (obs − fit, mnat)", fontsize=9.2)
    axB.set_title("B. Parabola Residuals vs. Historical Seed-Noise Floor", pad=8)

    # ==========================================================================
    # PANEL C: Token Scaling D*(C) — 1e18–1e19 → Held-Out 3e19 & 1e22
    # ==========================================================================
    c_line = np.geomspace(8e17, 1.4e22, 240)
    p_D_all = (
        np.array(
            [pilot_summary["parabolas"]["primary_10_1_all"][k]["d_opt_tokens"] for k in BUD_KEYS],
            dtype=np.float64,
        )
        / 1e9
    )
    p_D_1e20 = pilot_summary["parabolas"]["primary_10_1_all"]["1e20"]["d_opt_tokens"] / 1e9
    b_pa, a_pa = np.polyfit(np.log10(BUD_VALS[:3]), np.log10(p_D_all[:3]), 1)
    axC.plot(
        c_line,
        10 ** (a_pa + b_pa * np.log10(c_line)),
        "--",
        color="#888888",
        lw=1.35,
        alpha=0.72,
        zorder=2,
    )
    axC.scatter(BUD_VALS, p_D_all, s=30, color="#999999", alpha=0.62, zorder=3)
    axC.scatter(
        [1e20],
        [p_D_1e20],
        s=46,
        facecolors="white",
        edgecolors="#777777",
        lw=1.4,
        zorder=4,
    )

    # Reference val/loss (primary) and val/novel_loss (sensitivity)
    r_D_vl = (
        np.array(
            [analysis["parabolas_seed2026"][k]["val/loss"]["d_opt_tokens"] for k in BUD_KEYS],
            dtype=np.float64,
        )
        / 1e9
    )
    r_D_vn = (
        np.array(
            [analysis["parabolas_seed2026"][k]["val/novel_loss"]["d_opt_tokens"] for k in BUD_KEYS],
            dtype=np.float64,
        )
        / 1e9
    )

    # 1e18-1e19 holdout lines (dotted) and all-4 1e22 projection lines (solid)
    h_vl = analysis["holdout_3e19"]["tokens_val/loss"]
    fit4_vl = analysis["hero_1e22_projections"]["tokens_val/loss"]["fit_all4"]
    fit4_vn = analysis["hero_1e22_projections"]["tokens_val/novel_loss"]["fit_all4"]
    h_vn = analysis["holdout_3e19"]["tokens_val/novel_loss"]

    y_vl_3pt = (
        10
        ** (
            h_vl["fit_1e18_1e19"]["log10_intercept"]
            + h_vl["fit_1e18_1e19"]["exponent"] * np.log10(c_line)
        )
        / 1e9
    )
    y_vl_4pt = 10 ** (fit4_vl["log10_intercept"] + fit4_vl["exponent"] * np.log10(c_line)) / 1e9
    y_vn_4pt = 10 ** (fit4_vn["log10_intercept"] + fit4_vn["exponent"] * np.log10(c_line)) / 1e9

    axC.plot(c_line, y_vl_3pt, ":", color="#2b2d42", lw=1.25, alpha=0.65, zorder=3)
    axC.plot(c_line, y_vl_4pt, "-", color="#2b2d42", lw=2.1, zorder=5)
    axC.plot(c_line, y_vn_4pt, "-", color="#0f7a5c", lw=2.0, zorder=5)

    # Points: filled 1e18-1e19, open held-out 3e19
    axC.scatter(
        BUD_VALS[:3], r_D_vl[:3], s=48, color="#2b2d42", edgecolors="white", lw=0.7, zorder=6
    )
    axC.scatter(
        [3e19],
        [r_D_vl[3]],
        s=76,
        facecolors="white",
        edgecolors="#d95f02",
        lw=2.2,
        zorder=7,
    )
    axC.scatter(
        BUD_VALS[:3],
        r_D_vn[:3],
        s=42,
        marker="s",
        color="#0f7a5c",
        edgecolors="white",
        lw=0.6,
        zorder=6,
    )
    axC.scatter(
        [3e19],
        [r_D_vn[3]],
        s=66,
        marker="s",
        facecolors="white",
        edgecolors="#0f7a5c",
        lw=2.0,
        zorder=7,
    )

    # 1e22 markers
    d1e22_vl = (
        analysis["hero_1e22_projections"]["tokens_val/loss"]["hero_1e22"]["d_opt_tokens"] / 1e9
    )
    d1e22_vn = (
        analysis["hero_1e22_projections"]["tokens_val/novel_loss"]["hero_1e22"]["d_opt_tokens"]
        / 1e9
    )
    axC.scatter([1e22], [d1e22_vl], s=58, marker="*", color="#2b2d42", zorder=8)
    axC.scatter([1e22], [d1e22_vn], s=58, marker="*", color="#0f7a5c", zorder=8)

    axC.axvline(3e19, color="#d95f02", ls=":", lw=1.1, alpha=0.72, zorder=1)
    axC.axvline(1e22, color="#333333", ls=":", lw=1.1, alpha=0.72, zorder=1)

    w1e22_vl = analysis["hero_1e22_projections"]["tokens_val/loss"]["hero_1e22"][
        "nearest_stride64"
    ]["width"]
    w1e22_vn = analysis["hero_1e22_projections"]["tokens_val/novel_loss"]["hero_1e22"][
        "nearest_stride64"
    ]["width"]
    axC.annotate(
        f"Held-out 3e19\nval/loss: {r_D_vl[3]:.1f}B ({h_vl['rel_error_pct']:+.1f}%)\n"
        f"novel: {r_D_vn[3]:.1f}B ({h_vn['rel_error_pct']:+.1f}%)",
        xy=(3e19, r_D_vl[3] * 1.15),
        xytext=(1.7e19, 1250),
        fontsize=6.7,
        fontweight="bold",
        color="#b84a00",
        ha="center",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "#fff8f0",
            "edgecolor": "#d95f02",
            "alpha": 0.95,
        },
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 0.95},
    )

    axC.annotate(
        f"Pilot 1e20\n({p_D_1e20:.0f}B, #643)",
        xy=(1e20, p_D_1e20),
        xytext=(6.2e20, 32),
        fontsize=6.6,
        color="#555555",
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#777777", "lw": 0.85},
    )

    # Overlay ext-c1p46e20-d640-l8 (single-epoch deeper d/L=80 check at 1.46e20, 299.5B)
    d640_l8_path = HERE / "evidence" / "run_receipts" / "ext-c1p46e20-d640-l8.json"
    d640_l8 = json.loads(d640_l8_path.read_text(encoding="utf-8")) if d640_l8_path.exists() else None
    if d640_l8 is not None:
        c_ext = float(d640_l8["total_flops"])
        d_ext_b = float(d640_l8["total_tokens"]) / 1e9
        axC.scatter(
            [c_ext],
            [d_ext_b],
            s=82,
            marker="*",
            color="#7b1fa2",
            edgecolors="black",
            lw=0.7,
            zorder=9,
        )
        axC.annotate(
            f"d=640 L=8 (d/L=80)\n{d_ext_b:.0f}B @ 1.46e20",
            xy=(c_ext, d_ext_b),
            xytext=(1.8e20, 3400),
            fontsize=6.4,
            fontweight="bold",
            color="#7b1fa2",
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": "#faf5fc",
                "edgecolor": "#7b1fa2",
                "alpha": 0.95,
            },
            arrowprops={"arrowstyle": "->", "color": "#7b1fa2", "lw": 0.9},
        )

    axC.annotate(
        f"{d1e22_vl / 1e3:.1f}T (d={w1e22_vl})",
        xy=(1e22, d1e22_vl),
        xytext=(2.2e21, 17500),
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color="#2b2d42",
        arrowprops={"arrowstyle": "->", "color": "#2b2d42", "lw": 0.85},
    )
    axC.annotate(
        f"{d1e22_vn / 1e3:.1f}T (d={w1e22_vn})",
        xy=(1e22, d1e22_vn),
        xytext=(3.2e21, 820),
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color="#0f7a5c",
        arrowprops={"arrowstyle": "->", "color": "#0f7a5c", "lw": 0.85},
    )

    c_handles = [
        Line2D(
            [0],
            [0],
            color="#2b2d42",
            lw=2.1,
            marker="o",
            markersize=5.2,
            label=f"val/loss all-4 (C^{fit4_vl['exponent']:.2f})",
        ),
        Line2D(
            [0],
            [0],
            color="#0f7a5c",
            lw=2.0,
            marker="s",
            markersize=5.0,
            label=f"val/novel all-4 (C^{fit4_vn['exponent']:.2f})",
        ),
        Line2D(
            [0],
            [0],
            color="#2b2d42",
            lw=1.25,
            ls=":",
            label=f"val/loss 3-pt fit (C^{h_vl['fit_1e18_1e19']['exponent']:.2f})",
        ),
        Line2D([0], [0], color="#888888", lw=1.35, ls="--", label="Pilot #643 all-widths"),
    ]
    axC.legend(
        handles=c_handles,
        loc="upper left",
        frameon=True,
        facecolor="#f7f8fb",
        edgecolor="#cccccc",
        fontsize=6.6,
        handlelength=1.8,
        borderpad=0.32,
        labelspacing=0.28,
    )

    axC.text(
        8.5e21,
        6.2,
        "1e22\nhero",
        ha="right",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color="#333333",
    )

    axC.set_xscale("log")
    axC.set_yscale("log")
    axC.set_xlim(7e17, 2.2e22)
    axC.set_ylim(5.0, 32000)
    axC.set_xticks([1e18, 1e19, 1e20, 1e21, 1e22])
    axC.set_xticklabels(["1e18", "1e19", "1e20", "1e21", "1e22"], fontsize=8.4)
    axC.set_yticks([10, 100, 1000, 10000])
    axC.set_yticklabels(["10B", "100B", "1T", "10T"], fontsize=8.4)
    axC.xaxis.set_minor_locator(ticker.NullLocator())
    axC.yaxis.set_minor_locator(ticker.NullLocator())
    axC.set_xlabel("Compute Budget C (FLOPs, log scale)", fontsize=9.2)
    axC.set_ylabel("Optimal Tokens D*(C) (log scale)", fontsize=9.2)
    axC.set_title("C. Token Scaling: 1e18–1e19 → Held-Out 3e19 & 1e22", pad=8)

    # ==========================================================================
    # PANEL D: Optimal Loss Scaling Across All Four Headline 10:1 Metrics
    # ==========================================================================
    c_loss = np.geomspace(8.2e17, 2.0e20, 160)
    r_L_nov = np.array(
        [analysis["parabolas_seed2026"][k]["val/novel_loss"]["l_opt"] for k in BUD_KEYS],
        dtype=np.float64,
    )
    r_L_prim = np.array(
        [analysis["parabolas_seed2026"][k]["val/loss"]["l_opt"] for k in BUD_KEYS],
        dtype=np.float64,
    )
    r_L_dom = np.array(
        [analysis["parabolas_seed2026"][k]["val/domain_loss"]["l_opt"] for k in BUD_KEYS],
        dtype=np.float64,
    )
    r_L_hom = np.array(
        [analysis["parabolas_seed2026"][k]["val/homologous_loss"]["l_opt"] for k in BUD_KEYS],
        dtype=np.float64,
    )

    h_ln = analysis["holdout_3e19"]["loss_val/novel_loss"]
    h_lp = analysis["holdout_3e19"]["loss_val/10to1/tier/novel/pooled_loss"]
    # All-4 val/novel_loss log-linear fit extrapolated cleanly through 1.46e20
    fit4_ln = analysis["hero_1e22_projections"]["loss_val/novel_loss"]["log_linear_all4"]
    y_rn_line = fit4_ln["intercept_a"] - fit4_ln["slope_b"] * np.log10(c_loss)

    # Historical #643 flat tier/novel ±2 SD ribbon (±1.60 mnat, not re-estimated)
    axD.fill_between(
        c_loss,
        y_rn_line - 0.0016,
        y_rn_line + 0.0016,
        color="#0f7a5c",
        alpha=0.16,
        zorder=1,
    )
    axD.plot(c_loss, y_rn_line, "-", color="#0f7a5c", lw=2.1, zorder=4)

    # Faint dashed #643 pilot baseline curves for val/loss & tier/novel
    p_L_prim = np.array(
        [pilot_summary["parabolas"]["primary_10_1_all"][k]["loss_opt"] for k in BUD_KEYS],
        dtype=np.float64,
    )
    p_L_nov = np.array(
        [pilot_summary["parabolas"]["tier_novel_all"][k]["loss_opt"] for k in BUD_KEYS],
        dtype=np.float64,
    )
    axD.plot(BUD_VALS, p_L_nov, "--", color="#0f7a5c", lw=1.25, alpha=0.45, zorder=2)
    axD.plot(BUD_VALS, p_L_prim, "--", color="#2b2d42", lw=1.25, alpha=0.45, zorder=2)

    metric_specs = [
        ("val/novel_loss", r_L_nov, "#0f7a5c", "s", False),
        ("val/loss (phase1)", r_L_prim, "#2b2d42", "o", True),
        ("val/domain_loss", r_L_dom, "#1f78b4", "D", True),
        ("val/homologous_loss", r_L_hom, "#b01c1c", "^", True),
    ]
    for _lbl, ys_m, col, mk, draw_line in metric_specs:
        if draw_line:
            axD.plot(BUD_VALS, ys_m, "-", color=col, lw=1.9, zorder=3)
        axD.scatter(
            BUD_VALS[:3], ys_m[:3], s=44, marker=mk, color=col, edgecolors="white", lw=0.6, zorder=6
        )
        axD.scatter(
            [3e19], [ys_m[3]], s=66, marker=mk, facecolors="white", edgecolors=col, lw=2.0, zorder=7
        )

    axD.axvline(3e19, color="#d95f02", ls=":", lw=1.0, alpha=0.65, zorder=1)

    if d640_l8 is not None:
        c_ext = float(d640_l8["total_flops"])
        fv = d640_l8["final_val"]
        axD.axvline(c_ext, color="#7b1fa2", ls=":", lw=1.05, alpha=0.65, zorder=1)
        ext_pairs = [
            (r_L_nov[3], float(fv["val/novel_loss"]), "#0f7a5c", False),
            (r_L_prim[3], float(fv["val/loss"]), "#2b2d42", True),
            (r_L_dom[3], float(fv["val/domain_loss"]), "#1f78b4", True),
            (r_L_hom[3], float(fv["val/homologous_loss"]), "#b01c1c", True),
        ]
        for y3, y_ext, col, draw_conn in ext_pairs:
            if draw_conn:
                axD.plot([3e19, c_ext], [y3, y_ext], ":", color=col, lw=1.35, alpha=0.75, zorder=3)
            axD.scatter(
                [c_ext],
                [y_ext],
                s=92,
                marker="*",
                color=col,
                edgecolors="black",
                lw=0.65,
                zorder=8,
            )
        pred_nov_ext = fit4_ln["intercept_a"] - fit4_ln["slope_b"] * math.log10(c_ext)
        delta_nov_m = (float(fv["val/novel_loss"]) - pred_nov_ext) * 1e3
        axD.annotate(
            f"d=640 L=8 (d/L=80)\nnovel: {float(fv['val/novel_loss']):.4f} ({delta_nov_m:+.1f}m vs. fit)\n"
            f"val/loss: {float(fv['val/loss']):.4f}",
            xy=(c_ext, float(fv["val/novel_loss"])),
            xytext=(2.15e20, 1.160),
            ha="right",
            va="center",
            fontsize=6.2,
            fontweight="bold",
            color="#7b1fa2",
            bbox={
                "boxstyle": "round,pad=0.17",
                "facecolor": "#faf5fc",
                "edgecolor": "#7b1fa2",
                "alpha": 0.96,
            },
            arrowprops={"arrowstyle": "->", "color": "#7b1fa2", "lw": 0.95},
        )

    d_handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            color="#0f7a5c",
            ls="-",
            lw=1.9,
            markersize=5.6,
            label="val/novel_loss (log-linear fit)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="#2b2d42",
            ls="-",
            lw=1.9,
            markersize=5.6,
            label="val/loss (phase1)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="#1f78b4",
            ls="-",
            lw=1.9,
            markersize=5.2,
            label="val/domain_loss",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="#b01c1c",
            ls="-",
            lw=1.9,
            markersize=5.8,
            label="val/homologous_loss",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="#333333",
            ls="none",
            markersize=7.8,
            markerfacecolor="#7b1fa2",
            markeredgecolor="black",
            label="d=640 L=8 (d/L=80, 1.46e20)",
        ),
        Line2D(
            [0],
            [0],
            color="#555555",
            ls="--",
            lw=1.25,
            alpha=0.55,
            label="#643 pilot (novel & val/loss)",
        ),
    ]
    axD.legend(
        handles=d_handles,
        loc="lower left",
        frameon=True,
        facecolor="#fafafa",
        edgecolor="#cccccc",
        fontsize=6.4,
        handlelength=1.7,
        borderpad=0.30,
        labelspacing=0.25,
    )

    l1e22_ll = analysis["hero_1e22_projections"]["loss_val/novel_loss"]["pred_1e22_log_linear"]
    nov_deltas = [pc_pb[k]["delta_tier_novel_seed42_mnat"] for k in BUD_KEYS]
    nov_d_small = max(nov_deltas)
    nov_d_large = min(nov_deltas)
    axD.text(
        6.5e18,
        1.196,
        f"3e19 novel holdout: {h_ln['error_mnat']:+.2f}m (flat: {h_lp['error_mnat']:+.2f}m)\n"
        f"Matched seed-42 novel ΔL*: {nov_d_small:.1f} to {nov_d_large:.1f}m | 1e22: {l1e22_ll:.4f}",
        ha="left",
        va="top",
        fontsize=6.3,
        fontweight="bold",
        color="#0f7a5c",
        bbox={
            "boxstyle": "round,pad=0.17",
            "facecolor": "#eef8f4",
            "edgecolor": "#0f7a5c",
            "alpha": 0.94,
        },
    )

    axD.text(
        2.45e19,
        1.012,
        "Held-out 3e19\n(open markers)",
        ha="right",
        va="bottom",
        fontsize=6.4,
        fontweight="bold",
        color="#b84a00",
    )

    axD.set_xscale("log")
    axD.set_xlim(7.8e17, 2.3e20)
    axD.set_ylim(1.006, 1.201)
    axD.set_xticks([1e18, 3e18, 1e19, 3e19, 1.46e20])
    axD.set_xticklabels(["1e18", "3e18", "1e19", "3e19", "1.46e20"], fontsize=8.1, fontweight="bold")
    axD.xaxis.set_minor_locator(ticker.NullLocator())
    axD.set_xlabel("Compute Budget C (FLOPs, log scale)", fontsize=9.2)
    axD.set_ylabel("Fitted Optimal Loss L*(C) (10:1, nats)", fontsize=9.2)
    axD.set_title("D. Optimal Loss Scaling & 1.46e20 Deeper-Ratio Check", pad=8)

    # ==========================================================================
    # SHARED TOP LEGEND & TITLES
    # ==========================================================================
    shared_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="#333333",
            ls="-",
            lw=1.8,
            markersize=6.0,
            markerfacecolor="#333333",
            label="Reference: d % 128 == 0",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="#333333",
            ls="-",
            lw=1.8,
            markersize=6.2,
            markerfacecolor="white",
            markeredgewidth=1.7,
            label="Reference: odd-64 (exact d_ff)",
        ),
        Line2D(
            [0], [0], color="#666666", ls="--", lw=1.4, alpha=0.65, label="Real #643 pilot baseline"
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="#333333",
            ls="none",
            markersize=8.6,
            markerfacecolor="#e68a00",
            markeredgecolor="black",
            label="Fitted interior minimum",
        ),
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.930),
        ncol=4,
        frameon=True,
        facecolor="#fcfcfc",
        edgecolor="#dddddd",
        fontsize=7.1,
        handlelength=1.5,
        columnspacing=0.72,
        handletextpad=0.34,
    )

    fig.suptitle(
        "Reference IsoFLOPs Sweep vs. Pilot (#643): Frontier Gains, Residuals, and Scaling",
        fontsize=11.8,
        fontweight="bold",
        y=0.986,
    )
    tot_gh = analysis["total_realized_gpu_hours"]
    n_runs = analysis["completed_runs"]
    ext_gh = float(d640_l8["cumulative_gpu_hours"]) if d640_l8 is not None else 0.0
    sub_txt = (
        f"{n_runs} WSD runs ({tot_gh:,.0f} GPU-h) + 1 deeper 1.46e20 check ({ext_gh:,.0f} GPU-h) vs. Pilot's 32 runs (1,245 GPU-h)"
        if d640_l8 is not None
        else f"{n_runs} WSD runs ({tot_gh:,.0f} GPU-h) vs. Pilot's 32 runs (1,245 GPU-h) on matched 1e18–3e19"
    )
    fig.text(
        0.5,
        0.956,
        sub_txt,
        ha="center",
        va="top",
        fontsize=8.5,
        color="#333333",
    )
    fig.text(
        0.5,
        0.010,
        f"Historical seed-noise bands (Panel B: ±1.23m, Panel D: ±1.60m) are #643 WSM+bf16 baselines (not re-estimated). All {n_runs + (1 if d640_l8 else 0)} runs verified on OpenBao W&B.",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color="#555555",
        style="italic",
    )
    fig.subplots_adjust(left=0.070, right=0.982, top=0.852, bottom=0.086, wspace=0.22, hspace=0.33)

    svg_path = OUT_DIR / "fig_reference_isoflops_results.svg"
    fig.savefig(svg_path, metadata={"Date": None})
    plt.close(fig)
    return svg_path


if __name__ == "__main__":
    out_svg = build_figure()
    print(f"Saved {out_svg}")
