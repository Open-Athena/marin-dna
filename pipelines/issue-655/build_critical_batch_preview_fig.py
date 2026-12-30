"""Generate redesigned pilot preview figure v6 for PR #656 (Critical Batch Size Measurement)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import numpy as np

OUT = Path("/Users/eczech/.gemini/antigravity/brain/11fdf770-3aea-440c-91b5-17392752996f")

plt.rcParams.update({
    "font.size": 10.20,
    "axes.titlesize": 10.90,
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

fig = plt.figure(figsize=(11.4, 7.65), dpi=180)
outer = fig.add_gridspec(1, 2, width_ratios=[1.24, 1.0], wspace=0.18)
axA = fig.add_subplot(outer[0, 0])
right_gs = outer[0, 1].subgridspec(2, 1, height_ratios=[1.08, 0.92], hspace=0.48)
axB = fig.add_subplot(right_gs[0, 0])
axC = fig.add_subplot(right_gs[1, 0])

c_10b, c_41b, c_123b = "#1f78b4", "#e66101", "#7b3294"
c_fit = "#0f7a5c"
b_10b = np.array([32, 64, 128, 256], dtype=float)
b_41b = np.array([128, 256, 512, 1024], dtype=float)
b_123b = np.array([256, 512, 1024, 2048], dtype=float)

# Self-consistent mock McCandlish model grounded in #643 d=512 slope (s ~ 16 mnat):
# L(B, T) = L_0(T) + s * ln(1 + B / B_crit(T)), with B_crit(T) = B_0 * (T / T_0)^gamma
S_MNAT = 16.0
T0 = 41.2e9
B0 = 2000.0
GAMMA = 0.46
LR_COEFF = 0.532888


def bcrit_model(t):
    return B0 * (t / T0) ** GAMMA


def mccandlish_delta(b_arr, b_min, t_val):
    bc = bcrit_model(t_val)
    return S_MNAT * np.log((1.0 + b_arr / bc) / (1.0 + b_min / bc))


def visual_knee_b(b_min, t_val, thresh=1.5):
    """Exact batch size where delta_L crosses the +1.5 mnat visual threshold."""
    bc = bcrit_model(t_val)
    return bc * ((1.0 + b_min / bc) * np.exp(thresh / S_MNAT) - 1.0)


def sweep_muonh_lr(b_arr, t_val, mult):
    """Exact rigid sqrt(B) sweep LR used in the experiment grid."""
    return mult * LR_COEFF / np.sqrt(t_val / (b_arr * 8192.0))


def flat_opt_lr(b_arr, b_min, t_val, mult):
    """Expected optimal LR that follows sqrt(B) at small B and flattens past B_crit."""
    bc = bcrit_model(t_val)
    lr_rigid = sweep_muonh_lr(b_arr, t_val, mult)
    # Match rigid sqrt(B) at b_min, then damp by sqrt((1 + b_min/bc) / (1 + B/bc))
    return lr_rigid * np.sqrt((1.0 + b_min / bc) / (1.0 + b_arr / bc))


# ==============================================================================
# PANEL A: Global Payoff — Extrapolating B_crit(T) & Cap to 4T Tokens
# ==============================================================================
t_grid = np.logspace(np.log10(4.5e9), np.log10(5.5e12), 700)
b_exact = t_grid / (16384.0 * 8192.0)
b_active = np.maximum(32.0, np.power(2.0, np.ceil(np.log2(np.maximum(b_exact, 1.0)))))

# Practical 1e22 hero batch range (1k-4k)
axA.axhspan(1024, 4096, color="#377eb8", alpha=0.085, zorder=0)

# Illustrative fitted model B_crit(T) = B0 * (T/T0)^gamma and 0.2 * B_crit(T) operating cap
bc_curve = bcrit_model(t_grid)
cap_curve = 0.20 * bc_curve
axA.fill_between(t_grid, cap_curve, bc_curve, color="#1b9e77", alpha=0.09, zorder=1)
axA.plot(t_grid, bc_curve, "-", color=c_fit, lw=2.1, alpha=0.85, zorder=3)
axA.plot(t_grid, cap_curve, "--", color=c_fit, lw=2.0, alpha=0.92, zorder=3)

# Active constant-step rule staircase
axA.step(t_grid, b_active, where="post", color="#d62728", lw=2.1, zorder=2)

# 1e22 naive point (~4T tokens -> B = 32,768)
t_hero = 4.0e12
axA.scatter([t_hero], [32768], marker="X", s=110, color="#d62728",
            edgecolor="black", lw=0.8, zorder=7)
axA.annotate("1e22 active rule: B = 32k\n(exceeds B_crit & hero band)",
             xy=(t_hero * 0.89, 32768), xytext=(1.75e11, 34000),
             fontsize=8.25, fontweight="bold", color="#b01c1c", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff5f5", edgecolor="#d62728", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.05))

# 12 planned runs (fixed width d = 512) + model-free visual knees (squares) from Panel B
for tx, bs, col, lbl in [
    (10.3e9, b_10b, c_10b, "4 runs\n(10.3B)"),
    (41.2e9, b_41b, c_41b, "4 runs\n(41.2B)"),
    (123.5e9, b_123b, c_123b, "4 runs\n(123.5B)"),
]:
    axA.plot([tx, tx], [bs.min(), bs.max()], color=col, lw=1.75, alpha=0.52, zorder=4)
    axA.scatter(np.full_like(bs, tx), bs, s=60, facecolors="white",
                edgecolors=col, lw=1.9, zorder=5)
    bk = visual_knee_b(bs[0], tx, 1.5)
    axA.scatter([tx], [bk], marker="s", s=54, color=col, edgecolor="black", lw=0.85, zorder=7)
    axA.text(tx, bs.min() * 0.72, lbl, ha="center", va="top",
             fontsize=8.25, fontweight="bold", color=col)

# Highlight where the 0.2 * B_crit operating cap lands at 4T tokens
cap_4t = 0.20 * bcrit_model(t_hero)
axA.scatter([t_hero], [cap_4t], marker="o", s=64, color=c_fit, edgecolor="black", lw=0.9, zorder=7)
axA.annotate(f"Capped 1e22 batch (~{int(round(cap_4t, -2)):,})\nlands inside hero band",
             xy=(t_hero, cap_4t * 0.88), xytext=(2.25e12, 340),
             fontsize=8.05, fontweight="bold", color=c_fit, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#eef8f4", edgecolor=c_fit, alpha=0.95),
             arrowprops=dict(arrowstyle="->", color=c_fit, lw=1.05, connectionstyle="arc3,rad=0.14"))

# Direct labels on curves & bands (zero arrow-box crossings)
axA.annotate("Mock fitted model:\nB_crit(T) = B0·(T/T0)^γ\n(2x compute knee)",
             xy=(5.2e10, bcrit_model(5.2e10) * 1.05), xytext=(2.8e10, 7600),
             ha="center", va="center", fontsize=8.05, fontweight="bold", color=c_fit,
             arrowprops=dict(arrowstyle="->", color=c_fit, lw=0.95))
axA.annotate("Operating cap: 0.2 × B_crit(T)\n(<=20% extra token cost)",
             xy=(4.8e11, 0.20 * bcrit_model(4.8e11) * 0.90), xytext=(8.2e11, 88),
             fontsize=8.05, fontweight="bold", color=c_fit, ha="center", va="center",
             arrowprops=dict(arrowstyle="->", color=c_fit, lw=0.95))
axA.text(1.45e12, 1380, "1e22 hero batch\nrange (1k–4k)",
         ha="center", va="center", fontsize=8.05, fontweight="bold", color="#1f5c96",
         bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#377eb8", alpha=0.90))
axA.text(1.22e12, 18200, "Active rule\n(B ∝ T)", ha="center", va="bottom",
         fontsize=8.25, fontweight="bold", color="#b01c1c")

axA.set_xscale("log")
axA.set_yscale("log", base=2)
axA.set_xlim(5.0e9, 6.2e12)
axA.set_ylim(11.0, 76000)

axA.set_xticks([1e10, 4e10, 1e11, 5e11, 1e12, 4e12])
axA.set_xticklabels(["10B", "40B", "100B", "500B", "1T", "4T"], fontsize=9.35)
axA.xaxis.set_minor_locator(ticker.NullLocator())

yticks_b = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
axA.set_yticks(yticks_b)
axA.set_yticklabels(["32", "64", "128", "256", "512", "1k", "2k", "4k", "8k", "16k", "32k"], fontsize=9.15)
axA.yaxis.set_minor_locator(ticker.NullLocator())
axA.set_xlabel("Training Tokens T (log scale)", fontsize=10.15)
axA.set_ylabel("Global Batch Size B (8,192-tok sequences, log2 scale)", fontsize=10.15)
axA.set_title("A. How the Fit Sets Our Batch Cap Through 4T Tokens (Mock)", pad=10)

# ==============================================================================
# PANEL B: Flat Plateau -> Upward Bend (Visual Knee vs. Joint McCandlish Fit)
# ==============================================================================
axB.axhspan(-1.13, 1.13, color="#1b9e77", alpha=0.10, zorder=0)
axB.axhline(0.0, color="#666666", ls="--", lw=0.85, zorder=1)
axB.axhline(1.5, color="#1f78b4", ls=":", lw=1.2, alpha=0.75, zorder=1)

for tx, b_pts, col, jitter in [
    (10.3e9, b_10b, c_10b, 0.97),
    (41.2e9, b_41b, c_41b, 1.00),
    (123.5e9, b_123b, c_123b, 1.03),
]:
    b_fine = np.geomspace(b_pts[0], b_pts[-1], 80)
    y_fine = mccandlish_delta(b_fine, b_pts[0], tx)
    y_pts = mccandlish_delta(b_pts, b_pts[0], tx).copy()
    if tx == 123.5e9:
        y_pts[-1] += 1.35
    axB.plot(b_fine * jitter, y_fine, "--", color=col, lw=1.55, alpha=0.75, zorder=3)
    axB.scatter(b_pts * jitter, y_pts, s=54, facecolors="white", edgecolors=col, lw=1.85, zorder=5)
    bk = visual_knee_b(b_pts[0], tx, 1.5)
    axB.scatter([bk * jitter], [1.5], marker="s", s=46, color=col, edgecolor="black", lw=0.8, zorder=7)

y_top_123_pure = mccandlish_delta(b_123b[-1], b_123b[0], 123.5e9)
y_top_123_raw = y_top_123_pure + 1.35
axB.annotate("", xy=(2048 * 1.03, y_top_123_pure + 0.34), xytext=(2048 * 1.03, y_top_123_raw - 0.30),
             arrowprops=dict(arrowstyle="->", color=c_123b, ls=":", lw=1.35), zorder=6)
axB.scatter([2048 * 1.03], [y_top_123_pure], marker="^", s=66, facecolors="white",
            edgecolors=c_123b, lw=1.9, zorder=6)
axB.annotate("0.7x LR check recovers\nexcess-LR jump (if any)",
             xy=(2048 * 0.99, (y_top_123_raw + y_top_123_pure) / 2.0), xytext=(1240, 9.05),
             fontsize=7.90, fontweight="bold", color=c_123b, ha="center", va="center",
             arrowprops=dict(arrowstyle="->", color=c_123b, lw=0.95, connectionstyle="arc3,rad=-0.10"))

axB.text(26.5, 9.75, "MOCK DATA: Fit L0(T) + s·ln(1 + B/B_crit(T))\n"
         "jointly to all 12 circles; squares (■) mark\n"
         "direct +1.5 mnat thresholds -> Panel A",
         ha="left", va="top", fontsize=7.05, fontweight="bold", color="#155a8a",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#f0f7fc", edgecolor="#1f78b4", alpha=0.95))

axB.annotate("Takeoff shifts right\nas tokens grow →",
             xy=(610, 1.75), xytext=(220, 4.70),
             fontsize=8.00, fontweight="bold", color="#333333", ha="center", va="center",
             arrowprops=dict(arrowstyle="->", color="#555555", lw=0.95))

axB.text(27.5, -0.76, "Flat plateau (±1.13 mnat paired noise): larger B is free speed",
         ha="left", va="center", fontsize=7.75, fontweight="bold", color="#0f6b50")
axB.text(27.5, 1.85, "Direct threshold (+1.5 mnat)", ha="left", va="bottom",
         fontsize=7.40, color="#155a8a")

axB.set_xscale("log", base=2)
axB.set_xlim(24, 2900)
axB.set_ylim(-1.45, 10.15)
axB.set_xticks([32, 64, 128, 256, 512, 1024, 2048])
axB.set_xticklabels(["32", "64", "128", "256", "512", "1k", "2k"], fontsize=9.15, fontweight="bold")
axB.xaxis.set_minor_locator(ticker.NullLocator())
axB.set_xlabel("Global Batch Size B (8,192-tok sequences, log2 scale)", fontsize=9.65, labelpad=3)
axB.set_ylabel("Δ val/novel_loss vs. min B\n(mnat, lower is better)", fontsize=9.75)
axB.set_title("B. Loss vs. Batch Size: Plateau Bending Up (Mock)", pad=9)

# ==============================================================================
# PANEL C: Two Possible Loss Outcomes of the 0.7x LR Check at Top Batch
# ==============================================================================
# Show how a 0.7x LR run separates rigid-sqrt(B) LR excess from true B_crit saturation
lr_mult = np.linspace(0.48, 1.15, 120)

# Case 1 (LR excess): rigid sqrt(B) pushed 1.0x up the steep right wall of the LR bowl;
# dropping to 0.7x lands at the bowl bottom and recovers loss (+5.4 -> +3.1 mnat).
bowl_excess = 3.1 + 18.0 * (np.log(lr_mult / 0.70)) ** 2
y_10_ex = 3.1 + 18.0 * (np.log(1.0 / 0.70)) ** 2
y_07_ex = 3.1

# Case 2 (True B_crit saturation): LR was fine (1.0x is already at bowl bottom), the whole
# bowl is shifted up by too few steps; dropping to 0.7x does NOT recover loss (+5.4 -> +6.6).
bowl_sat = y_10_ex + 9.5 * (np.log(lr_mult / 1.00)) ** 2
y_10_sat = y_10_ex
y_07_sat = y_10_ex + 9.5 * (np.log(0.70 / 1.00)) ** 2

c_ex = "#7b3294"
c_sat = "#b01c1c"

axC.plot(lr_mult, bowl_excess, "--", color=c_ex, lw=1.6, alpha=0.75, zorder=2)
axC.plot(lr_mult, bowl_sat, ":", color=c_sat, lw=1.7, alpha=0.75, zorder=2)

# Outcome 1 markers & arrow (loss recovers!)
axC.scatter([1.0], [y_10_ex], s=58, facecolors="white", edgecolors="#444444", lw=1.9, zorder=7)
axC.scatter([0.7], [y_07_ex], marker="^", s=68, facecolors="white", edgecolors=c_ex, lw=1.9, zorder=6)
axC.annotate("", xy=(0.725, y_07_ex + 0.14), xytext=(0.975, y_10_ex - 0.16),
             arrowprops=dict(arrowstyle="->", color=c_ex, lw=1.5))

# Outcome 2 markers & arrow (loss stays high / rises!)
axC.scatter([0.7], [y_07_sat], marker="^", s=68, facecolors="white", edgecolors=c_sat, lw=1.9, zorder=6)
axC.annotate("", xy=(0.725, y_07_sat - 0.08), xytext=(0.975, y_10_sat + 0.10),
             arrowprops=dict(arrowstyle="->", color=c_sat, lw=1.5))

axC.axvline(1.0, color="#888888", ls="-", lw=0.7, alpha=0.35, zorder=1)
axC.axvline(0.7, color="#888888", ls="-", lw=0.7, alpha=0.35, zorder=1)

axC.text(0.75, 9.65, "Outcome 2: True B_crit saturation\n"
         "0.7x LR does NOT recover loss\n(high loss is real; fit uses 1.0x)",
         ha="left", va="top", fontsize=7.60, fontweight="bold", color=c_sat,
         bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff6f6", edgecolor="#e0b0b0", alpha=0.95))

axC.text(0.47, 0.55, "Outcome 1: Rigid √B LR was too high\n"
         "0.7x LR drops loss down into the bowl\n(fit uses 0.7x so B_crit isn't underestimated)",
         ha="left", va="bottom", fontsize=7.60, fontweight="bold", color=c_ex,
         bbox=dict(boxstyle="round,pad=0.20", facecolor="#f7f2fa", edgecolor="#c8b0d8", alpha=0.95))

axC.set_xlim(0.45, 1.16)
axC.set_ylim(0.25, 10.1)
axC.set_xticks([0.5, 0.7, 1.0])
axC.set_xticklabels(["0.5x", "0.7x\n(guard run)", "1.0x\n(rigid √B sweep)"], fontsize=9.05, fontweight="bold")
axC.set_ylabel("Δ val/novel_loss\nat top B (mnat)", fontsize=9.65)
axC.set_title("C. What the 0.7x LR Guard Rules Out (Schematic)", pad=8)

# ==============================================================================
# SHARED TOP LEGEND (1:1 Correspondence Across Panels A, B, C)
# ==============================================================================
shared_handles = [
    Line2D([0], [0], marker="o", color=c_10b, ls="--", lw=1.4, markersize=6.6,
           markerfacecolor="white", markeredgewidth=1.8, label="10.3B (4 runs)"),
    Line2D([0], [0], marker="o", color=c_41b, ls="--", lw=1.4, markersize=6.6,
           markerfacecolor="white", markeredgewidth=1.8, label="41.2B (4 runs)"),
    Line2D([0], [0], marker="o", color=c_123b, ls="--", lw=1.4, markersize=6.6,
           markerfacecolor="white", markeredgewidth=1.8, label="123.5B (4 runs)"),
    Line2D([0], [0], marker="s", color="none", markersize=6.2,
           markerfacecolor="#555555", markeredgecolor="black", markeredgewidth=0.8,
           label="Direct threshold (+1.5 mnat)"),
    Line2D([0], [0], marker="^", color=c_123b, ls="none", markersize=7.0,
           markerfacecolor="white", markeredgewidth=1.7, label="Optional 0.7x LR check (if top B rises above noise)"),
]
fig.legend(handles=shared_handles, loc="upper center", bbox_to_anchor=(0.51, 0.942),
           ncol=3, frameon=True, facecolor="#fcfcfc", edgecolor="#dddddd",
           fontsize=8.30, handlelength=2.0, columnspacing=1.0, handletextpad=0.45)

fig.suptitle("Pilot Preview (Mock Data, Fixed Width d = 512): Fitting B_crit(T) = B0·(T/T0)^γ vs. Direct Loss Threshold",
             fontsize=12.05, fontweight="bold", y=0.985)
fig.text(
    0.5, 0.013,
    "References: active rule (#629)  |  noise floor & slope (#643)  |  B_crit scaling (Bergsma 2025; Zhang 2025; McCandlish 2018)  |  roadmap (#650)",
    ha="center", va="bottom", fontsize=8.25, color="#555555", style="italic",
)
fig.subplots_adjust(left=0.064, right=0.982, top=0.800, bottom=0.112, wspace=0.18)

fig.savefig(OUT / "fig_critical_batch_preview_v17.png", dpi=180)
fig.savefig(OUT / "fig_critical_batch_preview_v17.svg")
print("Saved fig_critical_batch_preview_v17.{png,svg}")
