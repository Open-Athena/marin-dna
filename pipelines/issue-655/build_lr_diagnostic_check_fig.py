"""Generate simplified 2-panel figure comparing #656 passive LR diagnostics against #645 excessive-LR background."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "assets"
ANALYSIS = ROOT / "evidence" / "critical_batch_analysis.json"
s4 = json.loads(ANALYSIS.read_text())

# Exact #645 WSD-opt and excessive-LR points across 1e18–3e19 (Tables 1 & 2)
# (reproj_2k_mnat, r_shrink, excess_wsd_val_loss_mnat)
pr645_opt_pts = [
    (10.45, 0.0897, 0.0),
    (3.74,  0.0520, 0.0),
    (8.41,  0.0581, 0.0),
    (10.91, 0.0664, 0.0),
]
pr645_high_pts = [
    (35.12,  0.1463,  5.90),
    (119.16, 0.2216, 12.22),
    (20.46,  0.1084,  2.68),
    (126.76, 0.1814, 10.93),
    (36.73,  0.1139,  1.34),
    (254.19, 0.1672, 22.48),
    (251.95, 0.1686, 29.30),
]

plt.rcParams.update({
    "font.size": 9.8,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.18,
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    "svg.fonttype": "path",
})

fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.4, 5.05), dpi=180, sharey=True)

# Subtle #645 WSM cutoff lines + soft illustrative excessive-LR background bands
axA.axvline(5.0, color="#888888", ls="--", lw=1.2, zorder=1)
axB.axvline(0.065, color="#888888", ls="--", lw=1.2, zorder=1)

# Smooth illustrative envelope around #645's excessive-LR climb (subtle rose fill + faint trend)
xA_env = np.geomspace(10.0, 290.0, 120)
yA_lo = 2.6 * np.maximum(0.0, np.log(xA_env / 28.0)) ** 1.25
yA_hi = 1.85 * np.maximum(0.0, np.log(xA_env / 9.5)) ** 2.15 + 1.0
axA.fill_between(xA_env, yA_lo, np.minimum(35.0, yA_hi), color="#d62728", alpha=0.09, zorder=1)
axA.plot(xA_env, 0.5 * (yA_lo + yA_hi), "--", color="#c93333", lw=1.4, alpha=0.42, zorder=2)

xB_env = np.linspace(0.062, 0.232, 120)
yB_lo = 78.0 * np.maximum(0.0, xB_env - 0.092)
yB_hi = 275.0 * np.maximum(0.0, xB_env - 0.062)
axB.fill_between(xB_env, yB_lo, np.minimum(35.0, yB_hi), color="#d62728", alpha=0.09, zorder=1)
axB.plot(xB_env, 0.5 * (yB_lo + yB_hi), "--", color="#c93333", lw=1.4, alpha=0.42, zorder=2)

# Faint #645 scatter points (subtle background texture, no crisscrossing lines)
axA.scatter([p[0] for p in pr645_opt_pts], [p[2] for p in pr645_opt_pts],
            marker="s", s=30, facecolors="white", edgecolors="#c93333", lw=1.1, alpha=0.50, zorder=3)
axB.scatter([p[1] for p in pr645_opt_pts], [p[2] for p in pr645_opt_pts],
            marker="s", s=30, facecolors="white", edgecolors="#c93333", lw=1.1, alpha=0.50, zorder=3)
axA.scatter([p[0] for p in pr645_high_pts], [p[2] for p in pr645_high_pts],
            marker="x", s=34, color="#c93333", lw=1.3, alpha=0.45, zorder=3)
axB.scatter([p[1] for p in pr645_high_pts], [p[2] for p in pr645_high_pts],
            marker="x", s=34, color="#c93333", lw=1.3, alpha=0.45, zorder=3)

# Foreground: #656 15 measured runs (clean bold trajectories)
slice_cols = {"s1": "#1f78b4", "s2": "#e66101", "s3": "#7b3294"}
by_slice = {"s1": [], "s2": [], "s3": []}
for r in s4["all_runs"]:
    by_slice[r["slice_id"]].append(r)

for sid in ("s1", "s2", "s3"):
    col = slice_cols[sid]
    runs = by_slice[sid]
    core = sorted([r for r in runs if abs(r["lr_guard_multiplier"] - 1.0) < 1e-6], key=lambda x: x["batch_size"])
    guards = [r for r in runs if abs(r["lr_guard_multiplier"] - 1.0) >= 1e-6]
    val_min = min(r["val_loss"] for r in core)

    c_rep = [r["reproj_loss_penalty"] * 1e3 for r in core]
    c_shr = [r["norm_shrinkage"] for r in core]
    c_y = [(r["val_loss"] - val_min) * 1e3 for r in core]

    axA.plot(c_rep, c_y, "-", color=col, lw=2.3, zorder=6)
    axB.plot(c_shr, c_y, "-", color=col, lw=2.3, zorder=6)
    axA.scatter(c_rep, c_y, s=60, color=col, edgecolors="black", lw=0.8, zorder=7)
    axB.scatter(c_shr, c_y, s=60, color=col, edgecolors="black", lw=0.8, zorder=7)

    # Single clean arrowhead toward top batch size
    axA.annotate("", xy=(c_rep[-1], c_y[-1]), xytext=(c_rep[-2], c_y[-2]),
                 arrowprops=dict(arrowstyle="->", color=col, lw=1.9, shrinkA=5, shrinkB=6), zorder=7)
    axB.annotate("", xy=(c_shr[-1], c_y[-1]), xytext=(c_shr[-2], c_y[-2]),
                 arrowprops=dict(arrowstyle="->", color=col, lw=1.9, shrinkA=5, shrinkB=6), zorder=7)

    # Dotted arrow to 0.7x LR guard triangle
    for g in guards:
        g_rep = g["reproj_loss_penalty"] * 1e3
        g_shr = g["norm_shrinkage"]
        g_y = (g["val_loss"] - val_min) * 1e3
        axA.annotate("", xy=(g_rep, g_y), xytext=(c_rep[-1], c_y[-1]),
                     arrowprops=dict(arrowstyle="->", color=col, ls=":", lw=1.5, shrinkA=5, shrinkB=6), zorder=6)
        axB.annotate("", xy=(g_shr, g_y), xytext=(c_shr[-1], c_y[-1]),
                     arrowprops=dict(arrowstyle="->", color=col, ls=":", lw=1.5, shrinkA=5, shrinkB=6), zorder=6)
        axA.scatter([g_rep], [g_y], marker="^", s=78, color=col, edgecolors="black", lw=0.9, zorder=8)
        axB.scatter([g_shr], [g_y], marker="^", s=78, color=col, edgecolors="black", lw=0.9, zorder=8)

# Minimal, crisp text labels (only 2–3 per panel, zero clutter!)
axA.text(5.5, 31.2, "#645 WSM cutoff\n(5 mnat)", ha="left", va="top", fontsize=7.6, color="#666666")
axA.text(68.0, 25.5, "#645 excessive LR\n(20–255 mnat)", ha="center", va="center",
         fontsize=8.0, fontweight="bold", color="#a31c1c")
axA.text(1.05, 24.0, "Larger B (step starvation):\nloss rises while penalty drops",
         ha="center", va="center", fontsize=8.0, fontweight="bold", color="#c25200",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#fffaf5", edgecolor="#e66101", alpha=0.94))
axA.annotate("0.7x LR\n(no recovery)", xy=(0.65, 16.0), xytext=(0.45, 9.8),
             ha="center", va="center", fontsize=7.5, color="#444444",
             arrowprops=dict(arrowstyle="->", color="#666666", lw=0.95))

axB.text(0.068, 31.2, "#645 WSM cutoff\n(0.065)", ha="left", va="top", fontsize=7.6, color="#666666")
axB.text(0.198, 25.5, "#645 excessive LR\n(0.11–0.22)", ha="center", va="center",
         fontsize=8.0, fontweight="bold", color="#a31c1c")
axB.text(0.032, 24.0, "All 15 runs stay\nbelow 0.065",
         ha="center", va="center", fontsize=8.0, fontweight="bold", color="#222222",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#f4f6fa", edgecolor="#666666", alpha=0.94))

# Axes formatting
axA.set_xscale("symlog", linthresh=1.0, linscale=0.55)
axA.set_xlim(-0.35, 340.0)
axA.set_xticks([0, 1, 5, 10, 20, 50, 100, 250])
axA.set_xticklabels(["0", "1", "5", "10", "20", "50", "100", "250"], fontsize=8.5)
axA.xaxis.set_minor_locator(ticker.NullLocator())
axA.set_xlabel("optim/reproj_loss_penalty (mnat, symlog)", fontsize=9.5)
axA.set_ylabel("Excess WSD val/loss vs. Horizon Min\n(10:1, mnat)", fontsize=9.5)
axA.set_title("A. Reprojection Penalty", pad=9)

axB.set_xlim(0.0, 0.24)
axB.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20])
axB.set_xticklabels(["0.00", "0.05", "0.10", "0.15", "0.20"], fontsize=8.5)
axB.set_xlabel("optim/norm_shrinkage (0.6T–0.8T window)", fontsize=9.5)
axB.set_title("B. Norm Shrinkage", pad=9)

axA.set_ylim(-1.4, 33.2)

# Clean 5-item legend
handles = [
    Line2D([0], [0], marker="o", color="#1f78b4", ls="-", lw=2.1, markersize=6.2, markeredgecolor="black", label="10.3B sweep"),
    Line2D([0], [0], marker="o", color="#e66101", ls="-", lw=2.1, markersize=6.2, markeredgecolor="black", label="41.2B sweep"),
    Line2D([0], [0], marker="o", color="#7b3294", ls="-", lw=2.1, markersize=6.2, markeredgecolor="black", label="123.5B sweep"),
    Line2D([0], [0], marker="^", color="#444444", ls=":", lw=1.6, markersize=6.8, markeredgecolor="black", label="0.7x LR guard"),
    Line2D([0], [0], marker="x", color="#c93333", ls="--", lw=1.4, alpha=0.65, markersize=6.0, label="#645 excessive-LR band (1e18–3e19)"),
]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.935),
           ncol=5, frameon=True, facecolor="#fcfcfc", edgecolor="#dddddd",
           fontsize=7.8, handlelength=1.7, columnspacing=1.0, handletextpad=0.4)

fig.suptitle("Passive LR Diagnostics: Batch Saturation (#656) vs. Excessive-LR Reference (#645)",
             fontsize=11.6, fontweight="bold", y=0.986)
fig.text(
    0.5, 0.012,
    "Rose band & faint marks show #645 excessive-LR calibration (1e18–3e19 WSD); squares mark #645 WSD optima (4–11 mnat).",
    ha="center", va="bottom", fontsize=7.6, color="#555555", style="italic",
)
fig.subplots_adjust(left=0.072, right=0.985, top=0.828, bottom=0.132, wspace=0.10)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_lr_diagnostic_check.svg")
print("Saved assets/fig_lr_diagnostic_check.svg")
