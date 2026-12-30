"""Generate redesigned pilot preview figure v11 for PR #654 (Large-Batch Adam beta2 Calibration)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import numpy as np

OUT = Path("/Users/eczech/.gemini/antigravity/brain/11fdf770-3aea-440c-91b5-17392752996f")

plt.rcParams.update({
    "font.size": 10.30,
    "axes.titlesize": 11.00,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.23,
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    "svg.fonttype": "path",
})


def hl(b2):
    """Adam second-moment half-life in optimizer steps: -ln(2) / ln(beta2)."""
    return -np.log(2.0) / np.log(b2)


fig = plt.figure(figsize=(11.4, 7.55), dpi=180)
outer = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.30)
axA = fig.add_subplot(outer[0, 0])
right_gs = outer[0, 1].subgridspec(2, 1, height_ratios=[1.05, 0.95], hspace=0.34)
axB = fig.add_subplot(right_gs[0, 0])
axC = fig.add_subplot(right_gs[1, 0], sharex=axB)

c_s1, c_s2, c_s3 = "#1f78b4", "#e66101", "#7b3294"
s1_b2 = np.array([0.85, 0.90, 0.95, 0.98, 0.99])
s2_b2 = np.array([0.85, 0.90, 0.95, 0.98, 0.99])
s3_b2 = np.array([0.90, 0.95, 0.98])

# ==============================================================================
# PANEL A: Global Map (Direct Curve Labels + 1:1 Point Markers)
# ==============================================================================
b_grid = np.logspace(np.log10(16), np.log10(8192), 400)
b2_629 = np.clip(0.9738 ** (b_grid / 32.0), 0.80, 0.9999)
b2_mochi = np.clip(0.999 ** (b_grid / 16.0), 0.95, 0.9999)

axA.axvspan(16, 64, color="#1b9e77", alpha=0.10, zorder=0)
axA.axvspan(256, 8192, color="#d62728", alpha=0.055, zorder=0)
axA.axvspan(1024, 4096, color="#377eb8", alpha=0.075, zorder=0)

axA.plot(b_grid, hl(b2_mochi), ls=(0, (5, 2.5)), color="#1b9e77", lw=2.1, zorder=3)
axA.plot(b_grid, hl(b2_629), "-", color="#d62728", lw=2.4, zorder=3)

# Small-batch calibration points (B = 16, 32, 64)
b_ref = np.array([16, 32, 64])
b2_ref = 0.9738 ** (b_ref / 32.0)
axA.scatter(b_ref, hl(b2_ref), s=48, color="#1b9e77", edgecolor="black", lw=0.85, zorder=5)

# Pilot diagnostic slice at B = 512 (slight x-offset so sweep circles stay legible)
px = 385.0
axA.plot([px, px], [hl(0.80), hl(0.9984)], ":", color="#555555", lw=1.45, alpha=0.82, zorder=4)
axA.scatter([px, px], [hl(0.80), hl(0.9984)], marker="D", s=46,
            color="#555555", edgecolor="white", lw=0.75, zorder=6)
axA.scatter([px], [hl(0.95)], marker="*", s=180,
            color="#1b9e77", edgecolor="black", lw=0.85, zorder=7)

# Direct curve & region labels (zero overlap with curves or markers)
axA.text(4600, hl(0.95) * 1.28, "Marin Mochi\n(0.95 floor)", ha="center", va="bottom",
         fontsize=8.70, fontweight="bold", color="#0f6b50")
axA.text(4600, hl(0.80) * 1.24, "Active rule\n(0.80 floor)", ha="center", va="bottom",
         fontsize=8.70, fontweight="bold", color="#b01c1c")
axA.text(32, 2.15, "Small-batch\ncalibration\n(B = 16-64)", ha="center", va="bottom",
         fontsize=8.50, fontweight="bold", color="#0f6b50")
axA.text(2048, 720, "1e22 hero batch range (1k-4k)", ha="center", va="top",
         fontsize=8.60, fontweight="bold", color="#1f5c96",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#377eb8", alpha=0.92))

# Pilot outcome callouts
axA.annotate("Pilot worst: 0.9984\n(+4.22 mnat vs 0.95)",
             xy=(px, hl(0.9984)), xytext=(760, 440),
             fontsize=8.50, fontweight="bold", color="#444444", ha="left", va="center",
             arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0))
axA.annotate("Pilot best: 0.95\n(center of this sweep)",
             xy=(px * 0.92, hl(0.95)), xytext=(132, 22.0),
             fontsize=8.60, fontweight="bold", color="#0f6b50", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#eef8f4", edgecolor="#1b9e77", alpha=0.96),
             arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.15))
axA.annotate("Active floor: 0.80\n(+1.61 mnat, too low)",
             xy=(px * 0.93, hl(0.80)), xytext=(195, 2.02),
             fontsize=8.50, fontweight="bold", color="#b01c1c", ha="center", va="center",
             arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.15))

# This sweep's 13 runs (fixed width 512; hollow circles match Panels B & C 1:1)
for bx, b2s, col in [
    (512, s1_b2, c_s1),
    (1024, s2_b2, c_s2),
    (2048, s3_b2, c_s3),
]:
    axA.plot([bx, bx], [hl(b2s.min()), hl(b2s.max())], color=col, lw=1.7, alpha=0.55, zorder=4)
    axA.scatter(np.full_like(b2s, float(bx)), hl(b2s), s=68, facecolors="white",
                edgecolors=col, lw=2.0, zorder=6)

axA.text(535, hl(0.99) * 1.24, "5 runs\n(41B)", ha="center", va="bottom",
         fontsize=8.60, fontweight="bold", color=c_s1)
axA.text(1024, hl(0.99) * 1.24, "5 runs\n(82B)", ha="center", va="bottom",
         fontsize=8.60, fontweight="bold", color=c_s2)
axA.text(2048, hl(0.98) * 1.26, "3 runs\n(123B)", ha="center", va="bottom",
         fontsize=8.60, fontweight="bold", color=c_s3)

axA.set_xscale("log", base=2)
axA.set_yscale("log")
xticks_b = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
axA.set_xticks(xticks_b)
axA.set_xticklabels(["16", "32", "64", "128", "256", "512", "1k", "2k", "4k", "8k"], fontsize=9.40)
axA.set_xlim(14, 9800)
axA.set_ylim(1.45, 920)

b2_ticks = [0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 0.998]
axA.set_yticks([hl(v) for v in b2_ticks])
axA.set_yticklabels(["0.80", "0.85", "0.90", "0.95", "0.98", "0.99", "0.998"], fontsize=9.30, fontweight="bold")
axA.yaxis.set_minor_locator(ticker.NullLocator())
axA.set_xlabel("Global Batch Size B (8,192-tok sequences, log2 scale)", fontsize=10.20)
axA.set_ylabel("Adam β₂ (spaced by log memory half-life)", fontsize=10.20)
axA.set_title("A. Global Map: Testing the Large-Batch Floor Around 0.95", pad=10)

axA_r = axA.twinx()
axA_r.set_yscale("log")
axA_r.set_ylim(axA.get_ylim())
hl_ticks = [2, 3, 5, 10, 25, 50, 100, 250, 500]
axA_r.set_yticks(hl_ticks)
axA_r.set_yticklabels([str(t) for t in hl_ticks], fontsize=9.00, color="#444444")
axA_r.yaxis.set_minor_locator(ticker.NullLocator())
axA_r.set_ylabel("Half-Life H = -ln(2)/ln(β₂) ≈ 0.69/(1-β₂)  (steps)", fontsize=9.40, color="#444444", labelpad=5)
axA_r.spines["top"].set_visible(False)
axA_r.spines["right"].set_visible(True)
axA_r.spines["right"].set_color("#888888")
axA_r.grid(False)

# ==============================================================================
# PANEL B: Validation Loss Across beta2 (Exact 1:1 Markers with Panel A)
# ==============================================================================
axB.axvspan(hl(0.85), hl(0.99), color="#1f78b4", alpha=0.075, zorder=0)
axC.axvspan(hl(0.85), hl(0.99), color="#1f78b4", alpha=0.075, zorder=0)
for v in [0.85, 0.90, 0.95, 0.98, 0.99]:
    axB.axvline(hl(v), color="#1f78b4", ls=":", lw=0.85, alpha=0.45, zorder=1)
    axC.axvline(hl(v), color="#1f78b4", ls=":", lw=0.85, alpha=0.45, zorder=1)

axB.axhspan(-0.87, 0.87, color="#888888", alpha=0.14, zorder=0)
axB.axhline(0.0, color="#666666", ls="--", lw=0.85, zorder=1)

p_b2_base = np.array([0.80, 0.95, 0.9984])
p_dl_base = np.array([+1.61, 0.00, +4.22])
axB.plot(hl(p_b2_base), p_dl_base, ":", color="#555555", lw=1.75, alpha=0.9, zorder=3)
axB.scatter([hl(0.80), hl(0.9984)], [1.61, 4.22], marker="D", s=46,
            color="#555555", edgecolor="white", lw=0.75, zorder=4)
axB.scatter([hl(0.95)], [0.00], marker="*", s=180,
            color="#1b9e77", edgecolor="black", lw=0.85, zorder=7)

mock_dl_s1 = np.array([1.25, 0.35, 0.00, 0.25, 0.95])
mock_dl_s2 = np.array([1.55, 0.50, 0.05, 0.15, 0.80])
mock_dl_s3 = np.array([0.75, 0.10, 0.30])

for b2s, ys, col, jit in [
    (s1_b2, mock_dl_s1, c_s1, 0.97),
    (s2_b2, mock_dl_s2, c_s2, 1.00),
    (s3_b2, mock_dl_s3, c_s3, 1.03),
]:
    axB.plot(hl(b2s) * jit, ys, "--", color=col, lw=1.45, alpha=0.68, zorder=4)
    axB.scatter(hl(b2s) * jit, ys, s=52, facecolors="white", edgecolors=col, lw=1.8, zorder=5)

axB.annotate("+1.61 mnat\n(0.80, too low)",
             xy=(hl(0.80), 1.72), xytext=(2.15, 3.25),
             fontsize=8.40, fontweight="bold", color="#b01c1c", ha="left", va="center",
             arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0))
axB.annotate("+4.22 mnat\n(0.9984, worst)",
             xy=(hl(0.9984), 4.05), xytext=(290, 2.35),
             fontsize=8.40, fontweight="bold", color="#444444", ha="center", va="center",
             arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0))

axB.text(28.5, 5.55, "MOCK SWEEP PREVIEW\n13 hollow circles match Panel A;\nreplaced with measured runs on completion",
         ha="center", va="top", fontsize=8.10, fontweight="bold", color="#155a8a",
         bbox=dict(boxstyle="round,pad=0.24", facecolor="#f0f7fc", edgecolor="#1f78b4", alpha=0.95))
axB.text(560, -0.52, "±0.87 mnat paired noise", ha="right", va="center", fontsize=8.20, color="#555555")

axB.set_xscale("log")
axB.set_xlim(1.75, 700)
axB.set_ylim(-1.10, 5.95)
axB.set_ylabel("Δ Val Loss vs β₂ = 0.95\n(mnat, lower is better)", fontsize=9.90)
axB.set_title("B. Validation Loss Across β₂ (Pilot + Mock)", pad=20)

axB_t = axB.twiny()
axB_t.set_xscale("log")
axB_t.set_xlim(axB.get_xlim())
top_hl = [3, 5, 10, 20, 50, 100, 250, 500]
axB_t.set_xticks(top_hl)
axB_t.set_xticklabels([f"{t} steps" if t == 3 else str(t) for t in top_hl], fontsize=8.50, color="#444444")
axB_t.xaxis.set_minor_locator(ticker.NullLocator())
axB_t.spines["right"].set_visible(False)
axB_t.spines["top"].set_visible(True)
axB_t.spines["top"].set_color("#888888")
axB_t.grid(False)

# ==============================================================================
# PANEL C: MoE Router Stability (Adam-Trained Subset Only)
# ==============================================================================
p_bias_base = np.array([1.11, 0.77, 1.01])
axC.plot(hl(p_b2_base), p_bias_base, ":", color="#555555", lw=1.75, alpha=0.9, zorder=3)
axC.scatter([hl(0.80), hl(0.9984)], [1.11, 1.01], marker="D", s=46,
            color="#555555", edgecolor="white", lw=0.75, zorder=4)
axC.scatter([hl(0.95)], [0.77], marker="*", s=180,
            color="#1b9e77", edgecolor="black", lw=0.85, zorder=7)

mock_bias_s1 = np.array([1.22, 0.94, 0.80, 0.83, 0.96])
mock_bias_s2 = np.array([1.16, 0.88, 0.74, 0.77, 0.90])
mock_bias_s3 = np.array([0.84, 0.70, 0.74])

for b2s, ys, col, jit in [
    (s1_b2, mock_bias_s1, c_s1, 0.97),
    (s2_b2, mock_bias_s2, c_s2, 1.00),
    (s3_b2, mock_bias_s3, c_s3, 1.03),
]:
    axC.plot(hl(b2s) * jit, ys, "--", color=col, lw=1.45, alpha=0.68, zorder=4)
    axC.scatter(hl(b2s) * jit, ys, s=50, facecolors="white", edgecolors=col, lw=1.8, zorder=5)

axC.text(600, 1.56, "MuonH ignores β₂;\nAdam trains router, embeds,\nconv1d, 1D norms & lm_head",
         ha="right", va="top", fontsize=8.30, color="#333333",
         bbox=dict(boxstyle="round,pad=0.26", facecolor="#fafafa", edgecolor="#cccccc", alpha=0.96))

axC.annotate("Pilot best: -30% vs 0.80",
             xy=(hl(0.95) * 1.15, 0.765), xytext=(155, 0.61),
             fontsize=8.40, fontweight="bold", color="#0f6b50", ha="center", va="center",
             arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.05, connectionstyle="arc3,rad=-0.10"))

bot_b2 = [0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 0.9984]
axC.set_xticks([hl(v) for v in bot_b2])
axC.set_xticklabels([".80", ".85", ".90", ".95", ".98", ".99", ".998"], fontsize=8.10, fontweight="bold")
axC.xaxis.set_minor_locator(ticker.NullLocator())
axB.tick_params(axis="x", which="both", labelbottom=False)
axC.set_ylim(0.54, 1.64)
axC.set_xlabel("Adam β₂ (spaced by log half-life; top axis = half-life in steps)", fontsize=9.90)
axC.set_ylabel("Tail moe/bias_std\n(lower = steadier)", fontsize=9.90)
axC.set_title("C. MoE Router Stability (Adam-Trained Subset)")

# ==============================================================================
# SHARED TOP LEGEND (Enforces 1:1 Marker Correspondence Across Panels A, B, C)
# ==============================================================================
shared_handles = [
    Line2D([0], [0], marker="D", color="#555555", ls=":", lw=1.5, markersize=6.2,
           markeredgecolor="white", markeredgewidth=0.7, label="Pilot checks, worse (0.80, 0.9984)"),
    Line2D([0], [0], marker="*", color="none", markersize=11.5, markerfacecolor="#1b9e77",
           markeredgecolor="black", markeredgewidth=0.8, label="Pilot best (0.95)"),
    Line2D([0], [0], marker="o", color=c_s1, ls="--", lw=1.4, markersize=6.8,
           markerfacecolor="white", markeredgewidth=1.8, label="This sweep: B = 512 (41B, 5 runs)"),
    Line2D([0], [0], marker="o", color=c_s2, ls="--", lw=1.4, markersize=6.8,
           markerfacecolor="white", markeredgewidth=1.8, label="B = 1k (82B, 5 runs)"),
    Line2D([0], [0], marker="o", color=c_s3, ls="--", lw=1.4, markersize=6.8,
           markerfacecolor="white", markeredgewidth=1.8, label="B = 2k (123B, 3 runs)"),
]
fig.legend(handles=shared_handles, loc="upper center", bbox_to_anchor=(0.51, 0.942),
           ncol=3, frameon=True, facecolor="#fcfcfc", edgecolor="#dddddd",
           fontsize=8.65, handlelength=2.1, columnspacing=1.1, handletextpad=0.5)

fig.suptitle("Pilot Preview (Mock Sweep): Calibrating Large-Batch Adam β₂ Around 0.95",
             fontsize=12.60, fontweight="bold", y=0.985)
fig.text(
    0.5, 0.014,
    "References: small-batch calibration (#629)  |  pilot IsoFLOPs & B=512 checks (#643)  |  Marin Mochi (clip(0.999^(B/16), 0.95) at 8k seq)  |  scaling roadmap (#650)",
    ha="center", va="bottom", fontsize=8.60, color="#555555", style="italic",
)
fig.subplots_adjust(left=0.062, right=0.982, top=0.805, bottom=0.112, wspace=0.30)

fig.savefig(OUT / "fig_beta2_calibration_preview_v16.png", dpi=180)
fig.savefig(OUT / "fig_beta2_calibration_preview_v16.svg")
print("Saved fig_beta2_calibration_preview_v16.{png,svg}")
