"""Generate 2-panel conceptual diagram illustrating Outcome 1 vs. Outcome 2 for the 0.7x LR guard."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "assets"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.0,
    "axes.titlesize": 10.8,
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

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.95), dpi=180, sharey=True)

lr = np.geomspace(0.32, 2.5, 200)
curv = 12.0  # mnat per (ln LR)^2 (matches #643 Fig 3B measured bowls)

for ax in (ax1, ax2):
    ax.axhline(0.0, color="#666666", ls="--", lw=1.3, zorder=1)
    ax.axhspan(-0.8, 0.8, color="#888888", alpha=0.08, zorder=0)
    ax.text(0.335, -0.58, "Small-batch floor (e.g. B = 128, Δ = 0)", fontsize=7.9, color="#555555", va="top")

# ------------------------------------------------------------------
# LEFT PANEL: Outcome 1 — Excessive LR Confound (bowl NOT lifted)
# ------------------------------------------------------------------
opt1 = 0.48
y1 = curv * (np.log(lr / opt1)) ** 2
y1_1x = curv * (np.log(1.0 / opt1)) ** 2   # +6.5 mnat
y1_07x = curv * (np.log(0.7 / opt1)) ** 2  # +1.7 mnat

ax1.plot(lr, y1, "-", color="#1f78b4", lw=2.3, zorder=3)
ax1.scatter([opt1], [0.0], marker="*", s=165, color="#1f78b4", edgecolors="black", lw=0.75, zorder=6)
ax1.scatter([1.0], [y1_1x], s=88, color="#e66101", edgecolors="black", lw=1.0, zorder=7)
ax1.scatter([0.7], [y1_07x], marker="^", s=105, color="#0f7a5c", edgecolors="black", lw=1.0, zorder=7)

ax1.annotate("", xy=(0.71, y1_07x + 0.25), xytext=(0.98, y1_1x - 0.15),
             arrowprops=dict(arrowstyle="->", color="#0f7a5c", lw=2.0, connectionstyle="arc3,rad=0.14"), zorder=6)
ax1.text(0.90, 3.35, "0.7x slides steeply\ndown the right wall\n(large loss recovery)",
         ha="left", va="center", fontsize=8.2, fontweight="bold", color="#0f7a5c",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#eef8f4", edgecolor="#0f7a5c", alpha=0.95))

ax1.annotate("1.0x pushed high\nup right wall (+6.5m)", xy=(1.0, y1_1x), xytext=(1.55, 7.85),
             ha="center", va="center", fontsize=8.1, fontweight="bold", color="#b84a00",
             arrowprops=dict(arrowstyle="->", color="#e66101", lw=1.2))
ax1.text(opt1, 0.72, "True opt η*", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1f78b4")

ax1.set_title("Outcome 1: Excessive LR Confound\n(Bowl stays low; 0.7x recovers loss sharply)", pad=9)
ax1.set_ylabel("Excess val/novel_loss vs. small B (mnat)", fontsize=9.6)

# ------------------------------------------------------------------
# RIGHT PANEL: Outcome 2 — True B_crit Saturation (Observed)
# ------------------------------------------------------------------
lift = 6.0
opt2 = 0.85
y2 = lift + curv * (np.log(lr / opt2)) ** 2
y2_1x = lift + curv * (np.log(1.0 / opt2)) ** 2
y2_07x = lift + curv * (np.log(0.7 / opt2)) ** 2

ax2.plot(lr, curv * (np.log(lr / opt2)) ** 2, ":", color="#bbbbbb", lw=1.4, zorder=1)
ax2.annotate("", xy=(opt2, lift - 0.15), xytext=(opt2, 0.15),
             arrowprops=dict(arrowstyle="<->", color="#b01c1c", lw=1.8), zorder=5)
ax2.text(opt2 * 1.07, lift / 2.0, "Entire bowl lifted\nby too few steps\n(~+6 mnat floor)",
         ha="left", va="center", fontsize=8.1, fontweight="bold", color="#b01c1c",
         bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff5f5", edgecolor="#d62728", alpha=0.95))

ax2.plot(lr, y2, "-", color="#7b3294", lw=2.3, zorder=3)
ax2.scatter([opt2], [lift], marker="*", s=165, color="#7b3294", edgecolors="black", lw=0.75, zorder=6)
ax2.scatter([1.0], [y2_1x], s=88, color="#e66101", edgecolors="black", lw=1.0, zorder=7)
ax2.scatter([0.7], [y2_07x], marker="^", s=105, color="#7b3294", edgecolors="black", lw=1.0, zorder=7)

ax2.annotate("", xy=(0.72, y2_07x + 0.18), xytext=(0.98, y2_1x + 0.18),
             arrowprops=dict(arrowstyle="->", color="#7b3294", lw=2.0, connectionstyle="arc3,rad=-0.25"), zorder=6)
ax2.text(0.84, 8.75, "1.0x & 0.7x straddle the flat bottom\n→ almost no change in loss (41.2B: −0.44m)\n(or 0.7x climbs left wall: 10.3B & 123.5B)",
         ha="center", va="center", fontsize=7.9, fontweight="bold", color="#5e2373",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#f7f2fa", edgecolor="#7b3294", alpha=0.95))

ax2.set_title("Outcome 2: True B_crit Saturation (Observed)\n(Bowl lifted vertically; 0.7x stays flat or rises)", pad=9)

for ax in (ax1, ax2):
    ax.set_xscale("log")
    ax.set_xlim(0.32, 2.3)
    ax.set_ylim(-1.6, 10.65)
    ax.set_xticks([0.4, 0.7, 1.0, 1.5, 2.0])
    ax.set_xticklabels(["0.4x", "0.7x\n(guard)", "1.0x\n(sweep)", "1.5x", "2.0x"], fontsize=8.7, fontweight="bold")
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Learning Rate Relative to Rigid √B Sweep Setting (log scale)", fontsize=9.3)

fig.text(
    0.5, 0.015,
    "Why 0.7x cannot leap across an unlifted valley: at #643's measured LR bowl curvature (k ≈ 9–13 mnat), 0.7x and 1.0x can tie across an unlifted minimum only at Δ ≤ 0.4 mnat.",
    ha="center", va="bottom", fontsize=7.8, color="#555555", style="italic",
)
fig.subplots_adjust(left=0.068, right=0.985, top=0.865, bottom=0.175, wspace=0.12)

fig.savefig(OUT / "fig_lr_guard_intuition.png", dpi=180)
fig.savefig(OUT / "fig_lr_guard_intuition.svg")
print(f"Saved {OUT / 'fig_lr_guard_intuition.{png,svg}'}")
