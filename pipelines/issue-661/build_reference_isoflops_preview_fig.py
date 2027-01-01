"""Generate 2x2 pre-registered preview figure for the Reference IsoFLOPs sweep vs. Pilot (#643)."""
from pathlib import Path
import json
import math
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "assets"
OUT.mkdir(parents=True, exist_ok=True)

# Path to archived #643 pilot evidence (`pipelines/issue-642/evidence` from `refs/archive/issue-642`)
PILOT_EV = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "pilot_642_evidence"
pilot_summary = json.loads((PILOT_EV / "summary_metrics.json").read_text())
pilot_runs = [json.loads(f.read_text()) for f in sorted((PILOT_EV / "w1_unmodified").glob("*.json"))]

plt.rcParams.update({
    "font.size": 9.8,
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
})

fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.65), dpi=180)
axA, axB = axes[0, 0], axes[0, 1]
axC, axD = axes[1, 0], axes[1, 1]

bud_keys = ["1e18", "3e18", "1e19", "3e19"]
bud_vals = np.array([1e18, 3e18, 1e19, 3e19])
bud_cols = {"1e18": "#1f78b4", "3e18": "#0f7a5c", "1e19": "#e68a00", "3e19": "#d95f02"}

# Exact 28-run Reference grid tokens (in B) from mdna2 ScalingHeuristic + exact d_ff = d // 2
ref_grid = {
    "1e18": [(256, 27.58), (320, 14.18), (384, 10.32), (448, 6.28), (512, 4.12), (576, 3.32), (640, 2.35)],
    "3e18": [(320, 42.53), (384, 30.96), (448, 18.84), (512, 12.35), (576, 9.96), (640, 7.04), (704, 5.16)],
    "1e19": [(384, 103.20), (448, 62.81), (512, 41.16), (576, 33.21), (640, 23.45), (704, 17.20), (768, 14.62)],
    "3e19": [(448, 188.42), (512, 123.47), (576, 99.62), (640, 70.35), (704, 51.60), (768, 43.87), (832, 33.57)],
}

# Illustrative mock Reference frontier gains vs #643 (small at 1e18, larger at 1e19/3e19)
mock_delta_mnat = {"1e18": -0.8, "3e18": -1.8, "1e19": -3.5, "3e19": -5.2}
# Mock Reference D* (aligned with #643 d%128 clean token scaling: C^0.644)
mock_ref_D_opt_b = {"1e18": 9.1, "3e18": 18.8, "1e19": 40.5, "3e19": 83.2}
# Deterministic small mock residuals (inside ±1 SD = ±0.61 mnat historical seed floor)
rng = np.random.default_rng(7)
mock_res_mnat = {bk: rng.normal(0.0, 0.52, size=7) for bk in bud_keys}
for bk in bud_keys:
    mock_res_mnat[bk] -= mock_res_mnat[bk].mean()

# ==============================================================================
# PANEL A: Centered IsoFLOP Curves — Reference (Mock) vs. Pilot (#643 Ghosts)
# ==============================================================================
pilot_res_by_bud = {}
pilot_curv_by_bud = {}
for bk, C in zip(bud_keys, bud_vals):
    sub = sorted(
        [r for r in pilot_runs if abs(r["spec"]["budget_flops"] - C) / C < 0.05],
        key=lambda r: r["spec"]["hidden_size"],
    )
    xs_p = np.array([math.log10(r["total_tokens"]) for r in sub])
    ys_p = np.array([r["primary_loss"] for r in sub])
    ds_p = [r["spec"]["hidden_size"] for r in sub]
    steps_p = [r["final_step"] for r in sub]
    coeffs_p = np.polyfit(xs_p, ys_p, 2)
    pilot_curv_by_bud[bk] = coeffs_p[0]
    res_p = (ys_p - np.polyval(coeffs_p, xs_p)) * 1e3
    pilot_res_by_bud[bk] = list(zip(ds_p, res_p, steps_p))

    col = bud_cols[bk]
    # Plot real #643 pilot parabola as faint dashed ghost
    x_grid_p = np.linspace(xs_p.min(), xs_p.max(), 100)
    axA.plot(10 ** x_grid_p, np.polyval(coeffs_p, x_grid_p), "--", color=col, lw=1.35, alpha=0.42, zorder=2)

    # Construct illustrative mock Reference curve on our tighter 7-width grid
    p_info = pilot_summary["parabolas"]["primary_10_1_all"][bk]
    l_opt_ref = p_info["loss_opt"] + mock_delta_mnat[bk] * 1e-3
    x_opt_ref = math.log10(mock_ref_D_opt_b[bk] * 1e9)
    a_curv = coeffs_p[0]

    ds_r = [d for d, _ in ref_grid[bk]]
    ts_r = np.array([t * 1e9 for _, t in ref_grid[bk]])
    xs_r = np.log10(ts_r)
    ys_r = l_opt_ref + a_curv * (xs_r - x_opt_ref) ** 2 + mock_res_mnat[bk] * 1e-3

    x_grid_r = np.linspace(xs_r.min(), xs_r.max(), 100)
    axA.plot(10 ** x_grid_r, l_opt_ref + a_curv * (x_grid_r - x_opt_ref) ** 2, "-", color=col, lw=2.15, zorder=4)

    for d, t, y in zip(ds_r, ts_r, ys_r):
        if d % 128 == 0:
            axA.scatter([t], [y], s=42, color=col, edgecolors="white", lw=0.6, zorder=6)
        else:
            axA.scatter([t], [y], s=46, facecolors="white", edgecolors=col, lw=1.7, zorder=6)
    axA.scatter([10 ** x_opt_ref], [l_opt_ref], marker="*", s=135, color=col, edgecolors="black", lw=0.7, zorder=8)

# Clean left/right endpoint labels on Reference curves
left_lbls = {
    "1e18": (2.35e9, 1.181, "d=640"),
    "3e18": (5.16e9, 1.168, "d=704"),
    "1e19": (14.62e9, 1.147, "d=768"),
    "3e19": (33.57e9, 1.1235, "d=832"),
}
right_lbls = {
    "1e18": (27.58e9, 1.180, "d=256"),
    "3e18": (42.53e9, 1.164, "d=320"),
    "1e19": (103.20e9, 1.145, "d=384"),
    "3e19": (188.42e9, 1.119, "d=448"),
}
for bk in bud_keys:
    col = bud_cols[bk]
    lx, ly, lt = left_lbls[bk]
    rx, ry, rt = right_lbls[bk]
    axA.text(lx * 0.87, ly, f"{bk}\n{lt}", ha="right", va="center", fontsize=7.0, fontweight="bold", color=col)
    axA.text(rx * 1.12, ry, rt, ha="left", va="center", fontsize=7.0, fontweight="bold", color=col)

axA.text(0.025, 0.035,
         "Faint dashed = #643 pilot\nSolid = mock Reference\n(7 tighter widths/budget)",
         transform=axA.transAxes, ha="left", va="bottom", fontsize=7.0, color="#333333",
         bbox=dict(boxstyle="round,pad=0.20", facecolor="#fafafa", edgecolor="#cccccc", alpha=0.95))

axA.set_xscale("log")
axA.set_xlim(0.95e9, 5.2e11)
axA.set_ylim(1.106, 1.208)
axA.set_xticks([1e9, 3e9, 1e10, 3e10, 1e11, 3e11])
axA.set_xticklabels(["1B", "3B", "10B", "30B", "100B", "300B"], fontsize=8.5)
axA.xaxis.set_minor_locator(ticker.NullLocator())
axA.set_xlabel("Realized Training Tokens (log scale)", fontsize=9.4)
axA.set_ylabel("Validation Loss val/loss (10:1, nats)", fontsize=9.4)
axA.set_title("A. Centered IsoFLOP Curves: Reference (Mock) vs. Pilot (#643)", pad=8)

# ==============================================================================
# PANEL B: Parabola Residuals — Pilot (#643) vs. Reference (Mock) + Seed Noise
# ==============================================================================
# Historical #643 seed noise bands (explicitly marked NOT re-estimated)
axB.axhspan(-1.23, 1.23, color="#888888", alpha=0.12, zorder=0)
axB.axhspan(-0.45, 0.45, color="#888888", alpha=0.14, zorder=0)
axB.axhline(0.0, color="#555555", ls=":", lw=1.0, zorder=1)

rng_j = np.random.default_rng(19)
for idx, bk in enumerate(bud_keys):
    col = bud_cols[bk]
    # Left sub-column: REAL #643 pilot residuals (faded)
    p_pts = pilot_res_by_bud[bk]
    jx_p = np.linspace(-0.27, -0.07, len(p_pts))
    for xoff, (d, r_m, st) in zip(jx_p, p_pts):
        is_odd = (d % 128 == 64)
        is_low_step = (st < 9500 and r_m > 2.0)
        if is_odd:
            axB.scatter([idx + xoff], [r_m], s=36, facecolors="white", edgecolors=col, lw=1.4, alpha=0.55, zorder=3)
        else:
            axB.scatter([idx + xoff], [r_m], s=36, color=col, edgecolors="#555555", lw=0.5, alpha=0.45, zorder=3)
        if is_low_step:
            axB.scatter([idx + xoff], [r_m], s=76, facecolors="none", edgecolors="#b01c1c", lw=1.2, zorder=4)

    # Right sub-column: Mock Reference residuals (bold)
    r_ds = [d for d, _ in ref_grid[bk]]
    r_ms = mock_res_mnat[bk]
    jx_r = np.linspace(0.08, 0.28, len(r_ds))
    # Highlight actual low-step clamp/dip runs (1e18 B=32 clamp at d=576,640; 1e19 step dip at d=704)
    low_step_watch = {"1e18": {576, 640}, "3e18": set(), "1e19": {704}, "3e19": set()}
    for xoff, d, r_m in zip(jx_r, r_ds, r_ms):
        is_odd = (d % 128 == 64)
        if is_odd:
            axB.scatter([idx + xoff], [r_m], s=44, facecolors="white", edgecolors=col, lw=1.8, zorder=6)
        else:
            axB.scatter([idx + xoff], [r_m], s=44, color=col, edgecolors="black", lw=0.6, zorder=6)
        if d in low_step_watch[bk]:
            axB.scatter([idx + xoff], [r_m], s=92, facecolors="none", edgecolors="#1f78b4", lw=1.25, zorder=7)

    # Subtle divider between budgets
    if idx < 3:
        axB.axvline(idx + 0.5, color="#dddddd", ls="-", lw=0.8, zorder=0)

    # Dof-adjusted residual SD sqrt(RSS / (n - 3)) at bottom of each column
    p_res_vals = np.array([r_m for _, r_m, _ in p_pts], dtype=np.float64)
    p_sd = math.sqrt(float(np.sum(p_res_vals ** 2)) / max(len(p_res_vals) - 3, 1))
    r_sd = math.sqrt(float(np.sum(r_ms ** 2)) / max(len(r_ms) - 3, 1))
    axB.text(idx, -5.45, f"Pilot {p_sd:.1f}m\nRef ~{r_sd:.1f}m", ha="center", va="bottom",
             fontsize=6.8, color="#444444")

axB.annotate("Pilot pow2 batch spikes\n(+4 to +6 mnat, red rings)",
             xy=(2.75, 6.22), xytext=(1.32, 4.75),
             fontsize=7.15, fontweight="bold", color="#b01c1c", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#fff5f5", edgecolor="#d62728", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#b01c1c", lw=1.0))

axB.annotate("Pilot odd-64 d_ff dips\n(hollow; fixed by #652)",
             xy=(1.80, -4.37), xytext=(0.72, -3.15),
             fontsize=7.1, fontweight="bold", color="#555555", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#bbbbbb", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#555555", lw=0.95))

axB.annotate("Ref low-step clamp/dip\n(blue rings stay flat)",
             xy=(0.28, float(mock_res_mnat["1e18"][-1]) + 0.30), xytext=(0.18, 3.45),
             fontsize=6.95, fontweight="bold", color="#155a8a", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#f0f7fc", edgecolor="#1f78b4", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#1f78b4", lw=0.95))

axB.text(0.02, 0.98, "Left (faded) = real #643 pilot  |  Right (bold) = mock Reference\nGrey bands = historical #643 WSM seed noise (±2 SD = ±1.23m, not re-estimated)",
         transform=axB.transAxes, ha="left", va="top", fontsize=6.9, color="#333333",
         bbox=dict(boxstyle="round,pad=0.18", facecolor="#fafafa", edgecolor="#cccccc", alpha=0.95))

axB.set_xlim(-0.48, 3.48)
axB.set_ylim(-5.65, 8.25)
axB.set_xticks([0, 1, 2, 3])
axB.set_xticklabels(["1e18", "3e18", "1e19", "3e19"], fontsize=8.8, fontweight="bold")
axB.set_xlabel("Compute Budget C (FLOPs)", fontsize=9.4)
axB.set_ylabel("Parabola Residual (obs − fit, mnat)", fontsize=9.4)
axB.set_title("B. Systematic Error vs. Historical Seed Noise (Mock)", pad=8)

# ==============================================================================
# PANEL C: Token Scaling D*(C) — 1e18–1e19 → Held-Out 3e19 & 1e22
# ==============================================================================
c_line = np.geomspace(8e17, 1.4e22, 200)
# Real #643 pilot all-widths (1e18..1e19 -> 3e19 & 1e22) and 1e20 measured anchor
p_D_all = np.array([pilot_summary["parabolas"]["primary_10_1_all"][k]["d_opt_tokens"] for k in bud_keys]) / 1e9
p_D_1e20 = pilot_summary["parabolas"]["primary_10_1_all"]["1e20"]["d_opt_tokens"] / 1e9
b_pa, a_pa = np.polyfit(np.log10(bud_vals[:3]), np.log10(p_D_all[:3]), 1)
axC.plot(c_line, 10 ** (a_pa + b_pa * np.log10(c_line)), "--", color="#888888", lw=1.45, alpha=0.72, zorder=2)
axC.scatter(bud_vals, p_D_all, s=34, color="#999999", alpha=0.65, zorder=3)
axC.scatter([1e20], [p_D_1e20], s=48, facecolors="white", edgecolors="#777777", lw=1.5, zorder=4)

# Mock Reference all-widths (1e18..1e19 fit -> held-out 3e19 & 1e22) + historical seed-noise ribbon
r_D = np.array([mock_ref_D_opt_b[k] for k in bud_keys])
b_r, a_r = np.polyfit(np.log10(bud_vals[:3]), np.log10(r_D[:3]), 1)
y_ref_d = 10 ** (a_r + b_r * np.log10(c_line))
# Historical #643 seed-noise propagation widens gently with log(C/3e18)
rel_d_err = 0.045 + 0.032 * np.abs(np.log10(c_line / 3.0e18))
axC.fill_between(c_line, y_ref_d * (1.0 - rel_d_err), y_ref_d * (1.0 + rel_d_err),
                 color="#2b2d42", alpha=0.14, zorder=3)
axC.plot(c_line, y_ref_d, "-", color="#2b2d42", lw=2.1, zorder=5)
# Training points (1e18..1e19) filled; held-out 3e19 distinct ring
axC.scatter(bud_vals[:3], r_D[:3], s=50, color="#2b2d42", edgecolors="white", lw=0.7, zorder=6)
axC.scatter([3e19], [r_D[3]], s=78, facecolors="white", edgecolors="#d95f02", lw=2.2, zorder=7)
axC.axvline(3e19, color="#d95f02", ls=":", lw=1.1, alpha=0.75, zorder=1)
axC.axvline(1e22, color="#333333", ls=":", lw=1.1, alpha=0.75, zorder=1)

axC.annotate("Held-out 3e19\n(tests all-7\ntoken scaling)",
             xy=(3e19, r_D[3] * 1.18), xytext=(1.8e19, 430),
             fontsize=7.2, fontweight="bold", color="#b84a00", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#fff8f0", edgecolor="#d95f02", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#d95f02", lw=0.95))

axC.annotate("Pilot 1e20 anchor\n(176B, #643)",
             xy=(1e20, p_D_1e20), xytext=(8e20, 48),
             fontsize=7.0, color="#555555", ha="center", va="center",
             arrowprops=dict(arrowstyle="->", color="#777777", lw=0.9))

axC.text(0.03, 0.96,
         "Fit 1e18–1e19 → score held-out 3e19 & project 1e22\n#643 benchmark: all-widths −5.4% vs. d%128 +0.5%\nGoal: all-7 clears −5.4% with zero odd-64 bias",
         transform=axC.transAxes, ha="left", va="top", fontsize=7.0, color="#222222",
         bbox=dict(boxstyle="round,pad=0.20", facecolor="#f4f6fa", edgecolor="#2b2d42", alpha=0.94))

axC.text(8.5e21, 5.2, "1e22\nhero", ha="right", va="bottom", fontsize=7.3, fontweight="bold", color="#333333")

axC.set_xscale("log")
axC.set_yscale("log")
axC.set_xlim(7e17, 1.8e22)
axC.set_ylim(4.5, 6500)
axC.set_xticks([1e18, 1e19, 1e20, 1e21, 1e22])
axC.set_xticklabels(["1e18", "1e19", "1e20", "1e21", "1e22"], fontsize=8.5)
axC.set_yticks([10, 100, 1000])
axC.set_yticklabels(["10B", "100B", "1T"], fontsize=8.5)
axC.xaxis.set_minor_locator(ticker.NullLocator())
axC.yaxis.set_minor_locator(ticker.NullLocator())
axC.set_xlabel("Compute Budget C (FLOPs, log scale)", fontsize=9.4)
axC.set_ylabel("Optimal Tokens D*(C) (log scale)", fontsize=9.4)
axC.set_title("C. Token Scaling: 1e18–1e19 → Held-Out 3e19 & 1e22 (Mock)", pad=8)

# ==============================================================================
# PANEL D: Loss Scaling Across All Four Headline 10:1 Metrics (Mock)
# ==============================================================================
c_loss = np.geomspace(8.2e17, 4.2e19, 120)
p_L_prim = np.array([pilot_summary["parabolas"]["primary_10_1_all"][k]["loss_opt"] for k in bud_keys])
p_L_nov = np.array([pilot_summary["parabolas"]["tier_novel_all"][k]["loss_opt"] for k in bud_keys])

# Mock Reference trajectories for all four #649 headline 10:1 metrics:
# 1) val/novel_loss (domain-balanced, cleanly log-linear in log10 C)
b_pn, a_pn = np.polyfit(np.log10(bud_vals[:3]), p_L_nov[:3], 1)
r_L_nov = (a_pn + b_pn * np.log10(bud_vals)) + np.array([-0.8, -1.6, -2.5, -3.5]) * 1e-3
b_rn, a_rn = np.polyfit(np.log10(bud_vals[:3]), r_L_nov[:3], 1)
y_rn_line = a_rn + b_rn * np.log10(c_loss)

# 2) val/loss (phase1 training-share weighted; bends superlinearly downward)
r_L_prim = p_L_prim + np.array([mock_delta_mnat[k] for k in bud_keys]) * 1e-3

# 3) val/domain_loss (equal 1/3 domain-balanced combined; sits below phase1 due to 2/3 prok+virus share)
r_L_dom = r_L_prim - np.array([0.013, 0.014, 0.015, 0.016])

# 4) val/homologous_loss (equal 1/3 domain-balanced homologous; lowest & steepest bend)
r_L_hom = r_L_dom - np.array([0.006, 0.007, 0.009, 0.012])

# Historical #643 ±2 SD novel seed-noise ribbon (±1.60 mnat, not re-estimated)
axD.fill_between(c_loss, y_rn_line - 0.0016, y_rn_line + 0.0016, color="#0f7a5c", alpha=0.16, zorder=1)
axD.plot(c_loss, y_rn_line, "-", color="#0f7a5c", lw=2.1, zorder=4)

# Plot all 4 headline metrics cleanly (filled on 1e18–1e19, open marker on held-out 3e19)
metric_specs = [
    ("val/novel_loss",       r_L_nov,  "#0f7a5c", "s", False),
    ("val/loss (phase1)",    r_L_prim, "#2b2d42", "o", True),
    ("val/domain_loss",      r_L_dom,  "#1f78b4", "D", True),
    ("val/homologous_loss",  r_L_hom,  "#b01c1c", "^", True),
]
for lbl, ys_m, col, mk, draw_line in metric_specs:
    if draw_line:
        axD.plot(bud_vals, ys_m, "-", color=col, lw=1.9, zorder=3)
    axD.scatter(bud_vals[:3], ys_m[:3], s=48, marker=mk, color=col, edgecolors="white", lw=0.6, zorder=6)
    axD.scatter([3e19], [ys_m[3]], s=72, marker=mk, facecolors="white", edgecolors=col, lw=2.0, zorder=7)

axD.axvline(3e19, color="#d95f02", ls=":", lw=1.1, alpha=0.75, zorder=1)

# Clean legend + novel log-linear callout (zero overlaps)
d_handles = [
    Line2D([0], [0], marker="s", color="#0f7a5c", ls="-", lw=1.9, markersize=6.0, label="val/novel_loss (log-linear fit)"),
    Line2D([0], [0], marker="o", color="#2b2d42", ls="-", lw=1.9, markersize=6.0, label="val/loss (phase1)"),
    Line2D([0], [0], marker="D", color="#1f78b4", ls="-", lw=1.9, markersize=5.6, label="val/domain_loss"),
    Line2D([0], [0], marker="^", color="#b01c1c", ls="-", lw=1.9, markersize=6.2, label="val/homologous_loss"),
]
axD.legend(handles=d_handles, loc="lower left", frameon=True, facecolor="#fafafa",
           edgecolor="#cccccc", fontsize=7.0, handlelength=1.8, borderpad=0.35, labelspacing=0.3)

axD.text(5.0e18, 1.189, "Novel log-linear fit (1e18–1e19 → 3e19)\nShaded = #643 flat tier/novel ±2 SD (±1.6m)\n(#643 flat tier/novel holdout: −2.11 mnat)",
         ha="left", va="top", fontsize=6.9, fontweight="bold", color="#0f7a5c",
         bbox=dict(boxstyle="round,pad=0.18", facecolor="#eef8f4", edgecolor="#0f7a5c", alpha=0.94))

axD.text(2.80e19, 1.067, "Held-out 3e19\n(open markers)", ha="right", va="bottom",
         fontsize=6.9, fontweight="bold", color="#b84a00")

axD.set_xscale("log")
axD.set_xlim(7.8e17, 4.3e19)
axD.set_ylim(1.063, 1.202)
axD.set_xticks([1e18, 3e18, 1e19, 3e19])
axD.set_xticklabels(["1e18", "3e18", "1e19", "3e19"], fontsize=8.6, fontweight="bold")
axD.xaxis.set_minor_locator(ticker.NullLocator())
axD.set_xlabel("Compute Budget C (FLOPs, log scale)", fontsize=9.4)
axD.set_ylabel("Fitted Optimal Loss L*(C) (10:1, nats)", fontsize=9.4)
axD.set_title("D. Optimal Loss Scaling Across All Four Headline Metrics (Mock)", pad=8)

# ==============================================================================
# SHARED TOP LEGEND
# ==============================================================================
shared_handles = [
    Line2D([0], [0], marker="o", color="#333333", ls="-", lw=1.8, markersize=6.2,
           markerfacecolor="#333333", label="Reference: d % 128 == 0"),
    Line2D([0], [0], marker="o", color="#333333", ls="-", lw=1.8, markersize=6.4,
           markerfacecolor="white", markeredgewidth=1.7, label="Reference: odd-64 (fixed d_ff)"),
    Line2D([0], [0], color="#666666", ls="--", lw=1.5, alpha=0.65, label="Real #643 pilot baseline"),
    Line2D([0], [0], marker="*", color="#333333", ls="none", markersize=9.0,
           markerfacecolor="#e68a00", markeredgecolor="black", label="Fitted interior minimum"),
    Line2D([0], [0], marker="o", color="#d95f02", ls="none", markersize=7.2,
           markerfacecolor="white", markeredgewidth=2.0, label="Held-out 3e19 check"),
]
fig.legend(handles=shared_handles, loc="upper center", bbox_to_anchor=(0.51, 0.928),
           ncol=5, frameon=True, facecolor="#fcfcfc", edgecolor="#dddddd",
           fontsize=7.8, handlelength=1.8, columnspacing=0.9, handletextpad=0.4)

fig.suptitle("Pilot Preview (Mock Data): Reference IsoFLOPs Sweep vs. Pilot (#643)",
             fontsize=12.0, fontweight="bold", y=0.986)
fig.text(
    0.5, 0.955,
    "28 WSD runs (7 stride-64 widths × 4 budgets, ~803 GPU-h, ~7h on 128 H100s) vs. Pilot's 32 runs (1,245 GPU-h) on matched 1e18–3e19",
    ha="center", va="top", fontsize=8.8, color="#333333",
)
fig.text(
    0.5, 0.010,
    "References: pilot sweep & historical noise (#643)  |  validation metrics (#649)  |  fp32 & round-32 d_ff (#652)  |  beta2 & WSD (#654)  |  B_crit (#656)  |  q-oct (#658)  |  LR refit (#660)",
    ha="center", va="bottom", fontsize=7.6, color="#555555", style="italic",
)
fig.subplots_adjust(left=0.072, right=0.982, top=0.848, bottom=0.088, wspace=0.22, hspace=0.33)

fig.savefig(OUT / "fig_reference_isoflops_preview.png", dpi=180)
fig.savefig(OUT / "fig_reference_isoflops_preview.svg")
print(f"Saved {OUT / 'fig_reference_isoflops_preview.{png,svg}'}")
