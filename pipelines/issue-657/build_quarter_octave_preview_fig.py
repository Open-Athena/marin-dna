"""Generate pilot preview figure v1 for Stage 5 (Quarter-Octave Batch-Size Rounding)."""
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

fig = plt.figure(figsize=(11.4, 7.55), dpi=180)
outer = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.18)
axA = fig.add_subplot(outer[0, 0])
right_gs = outer[0, 1].subgridspec(2, 1, height_ratios=[1.08, 0.92], hspace=0.40)
axB = fig.add_subplot(right_gs[0, 0])
axC = fig.add_subplot(right_gs[1, 0], sharex=axB)

c_p2 = "#d62728"
c_qo = "#0f7a5c"
c_gray = "#666666"


def pow2_ceil(x):
    return np.where(x <= 32.0, 32.0, np.power(2.0, np.ceil(np.log2(np.maximum(x, 1.0)))))


def qoct_ceil(x):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    for i, v in enumerate(x):
        if v <= 32.0:
            out[i] = 32.0
        else:
            k = int(np.floor(np.log2(v)))
            step = 2 ** (k - 2)
            out[i] = np.ceil(v / step) * step
    return out


# ==============================================================================
# PANEL A: 3e19 Step-Count Sawtooth — Why These Three Widths Are Tested
# ==============================================================================
# Continuous token curve across 3e19 width sweep (13B -> 220B tokens, log-spaced)
t_grid = np.geomspace(13.0e9, 220.0e9, 800)
b_ex_grid = t_grid / (16384.0 * 8192.0)
st_p2_grid = t_grid / (pow2_ceil(b_ex_grid) * 8192.0) / 1000.0
st_qo_grid = t_grid / (qoct_ceil(b_ex_grid) * 8192.0) / 1000.0

# Low-step dip zone (< 10k steps) and tight quarter-octave band (13.1k - 16.4k)
axA.axhspan(7.5, 10.0, color=c_p2, alpha=0.075, zorder=0)
axA.axhspan(13.107, 16.384, color=c_qo, alpha=0.075, zorder=0)

axA.plot(t_grid / 1e9, st_p2_grid, color=c_p2, lw=1.9, alpha=0.82, zorder=2)
axA.plot(t_grid / 1e9, st_qo_grid, color=c_qo, lw=1.9, alpha=0.85, zorder=3)

# The 3 paired 3e19 widths (exact tokens & steps from #643 receipts)
pairs = [
    ("d = 1,024", 18.55, 256, 8.845, 160, 14.153, +6.22, -1.6),
    ("d = 768",   43.87, 512, 10.459, 384, 13.946, +1.03, -0.8),
    ("d = 640",   70.36, 1024, 8.388, 640, 13.420, +2.96, -1.8),
]

for lbl, toks_b, bp2, stp2, bqo, stqo, _res, _mock in pairs:
    # Vertical lift arrow from pow2 dip up to quarter-octave
    axA.annotate("", xy=(toks_b, stqo - 0.35), xytext=(toks_b, stp2 + 0.35),
                 arrowprops=dict(arrowstyle="->", color="#333333", lw=1.25, ls=":"), zorder=4)
    axA.scatter([toks_b], [stp2], s=68, facecolors="white", edgecolors=c_p2, lw=2.0, zorder=6)
    axA.scatter([toks_b], [stqo], s=68, facecolors="white", edgecolors=c_qo, lw=2.0, zorder=6)

# Crisp callouts for each pair
axA.annotate("d = 1,024 (18.6B)\n256 → 160\n8.8k → 14.2k steps",
             xy=(18.55, 14.4), xytext=(22.5, 17.55),
             fontsize=8.00, fontweight="bold", color="#222222", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#bbbbbb", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9))
axA.annotate("d = 768 (43.9B)\n512 → 384\n10.5k → 13.9k",
             xy=(43.87, 14.2), xytext=(51.0, 17.55),
             fontsize=8.00, fontweight="bold", color="#222222", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#bbbbbb", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9))
axA.annotate("d = 640 (70.4B)\n1,024 → 640\n8.4k → 13.4k",
             xy=(70.36, 13.7), xytext=(126.0, 17.55),
             fontsize=8.00, fontweight="bold", color="#222222", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#bbbbbb", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9))

axA.text(145.0, 14.9, "Quarter-octave band\n13.1k–16.4k steps\n(max 1.25x jump)",
         ha="center", va="center", fontsize=8.00, fontweight="bold", color=c_qo,
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#eef8f4", edgecolor=c_qo, alpha=0.93), zorder=5)
axA.text(118.0, 9.35, "Pow2 low-step dip (<10k steps)\nwhere pilot widths spiked",
         ha="center", va="center", fontsize=7.35, fontweight="bold", color="#b01c1c",
         bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff5f5", edgecolor="#e0b0b0", alpha=0.93), zorder=5)

axA.set_xscale("log")
axA.set_xlim(13.0, 215.0)
axA.set_ylim(7.5, 19.3)
axA.set_xticks([15, 20, 30, 45, 70, 100, 150, 200])
axA.set_xticklabels(["15B", "20B", "30B", "45B", "70B", "100B", "150B", "200B"], fontsize=9.20)
axA.xaxis.set_minor_locator(ticker.NullLocator())
axA.set_yticks([8, 10, 12, 14, 16, 18])
axA.set_yticklabels(["8k", "10k", "12k", "14k", "16k", "18k"], fontsize=9.30)
axA.set_xlabel("Training Tokens T Across a 3e19 Width Sweep (log scale)", fontsize=10.10)
axA.set_ylabel("Realized Optimizer Steps (thousands)", fontsize=10.10)
axA.set_title("A. 3e19 Step-Count Sawtooth: Lifting Low-Step Dips", pad=10)

# ==============================================================================
# PANEL B: Paired Validation Loss Delta (Quarter-Octave vs. Pow2)
# ==============================================================================
xs = np.array([0, 1, 2], dtype=float)
# Paired noise band: +-0.87 mnat (EP=1)
axB.axhspan(-0.87, 0.87, color="#888888", alpha=0.14, zorder=0)
axB.axhspan(-4.2, 0.0, color=c_qo, alpha=0.05, zorder=0)
axB.axhline(0.0, color="#444444", ls="--", lw=1.0, zorder=1)

# Prior #643 parabola spike residuals (inverted sign: how much removing the spike could recover)
# Show as subtle gray reference diamonds labeled clearly as pilot old-recipe residual
pilot_gain_ref = np.array([-2.96, -1.03, -6.22])  # ordered d=640, 768, 1024
mock_delta = np.array([-1.75, -0.75, -1.65])      # realistic post-beta2/Bcrit WSD expectation

# Plot bars/stems from 0 to mock points
for i in range(3):
    axB.plot([xs[i], xs[i]], [0.0, mock_delta[i]], "-", color=c_qo, lw=2.2, alpha=0.55, zorder=3)
axB.scatter(xs, mock_delta, s=74, facecolors="white", edgecolors=c_qo, lw=2.1, zorder=6)

# Annotate mock values cleanly
for i, yv in enumerate(mock_delta):
    axB.text(xs[i] + 0.08, yv - 0.15, f"{yv:+.1f} mnat\n(mock)", fontsize=7.90,
             fontweight="bold", color=c_qo, ha="left", va="top")

axB.text(0.02, 0.94, "MOCK DATA (6 WSD runs): Negative = quarter-octave beats pow2\n"
         "Adopt if pairs improve or match within noise (<= 0, no regression)",
         transform=axB.transAxes, ha="left", va="top", fontsize=7.70, fontweight="bold",
         color="#155a8a",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#f0f7fc", edgecolor="#1f78b4", alpha=0.95))

axB.text(2.42, 0.45, "±0.87 mnat paired noise (EP=1)", ha="right", va="center",
         fontsize=7.85, color="#555555")
axB.text(-0.42, -3.75, "Pilot spikes (old pow2 + 0.80 β₂): +3.0, +1.0, +6.2 mnat",
         ha="left", va="bottom", fontsize=7.35, color="#555555", style="italic")

axB.set_xlim(-0.48, 2.52)
axB.set_ylim(-4.0, 2.35)
axB.set_ylabel("Δ val/loss: Q-Octave − Pow2\n(mnat, lower is better)", fontsize=9.80)
axB.set_title("B. Paired Loss Check Under Clean β₂ & WSD (Mock)", pad=9)

# ==============================================================================
# PANEL C: Systems Throughput Check on Odd Grad-Accum (x3, x5) and EP=8
# ==============================================================================
axC.axhspan(97.0, 103.0, color=c_qo, alpha=0.09, zorder=0)
axC.axhline(100.0, color="#444444", ls="--", lw=1.0, zorder=1)

mock_tput = np.array([99.4, 100.2, 98.8])
for i in range(3):
    axC.plot([xs[i], xs[i]], [100.0, mock_tput[i]], "-", color=c_qo, lw=2.0, alpha=0.55, zorder=3)
axC.scatter(xs, mock_tput, s=74, facecolors="white", edgecolors=c_qo, lw=2.1, zorder=6)

fact_notes = [
    "32 H100s, EP=1\nmb 8→4, accum 4→5",
    "16 H100s, EP=1\nmb 8→8, accum 4→3",
    "16 H100s, EP=8\nmb 8→2, accum 2→5",
]
for i, (yv, note) in enumerate(zip(mock_tput, fact_notes)):
    axC.text(xs[i], yv - 1.35, note, ha="center", va="top", fontsize=7.70,
             fontweight="bold", color="#333333")

axC.text(2.44, 102.3, "±3% parity target", ha="right", va="center",
         fontsize=7.90, fontweight="bold", color=c_qo)
axC.text(-0.42, 104.3, "Checks odd grad-accum (×3, ×5) keep H100 MFU intact",
         ha="left", va="top", fontsize=7.60, color="#444444", style="italic")

axC.set_xticks(xs)
axC.set_xticklabels([
    "d = 640 (70.4B)\n1,024 → 640",
    "d = 768 (43.9B)\n512 → 384",
    "d = 1,024 (18.6B)\n256 → 160",
], fontsize=9.10, fontweight="bold")
axB.tick_params(axis="x", which="both", labelbottom=False)
axC.set_ylim(91.5, 105.5)
axC.set_yticks([92, 95, 97, 100, 103, 105])
axC.set_yticklabels(["92%", "95%", "97%", "100%", "103%", "105%"], fontsize=9.00)
axC.set_ylabel("Throughput vs. Pow2\n(tokens/sec, 100% = parity)", fontsize=9.70)
axC.set_title("C. Odd Grad-Accum & EP=8 Throughput (Mock)", pad=8)

# ==============================================================================
# SHARED TOP LEGEND
# ==============================================================================
shared_handles = [
    Line2D([0], [0], marker="o", color=c_p2, ls="-", lw=1.8, markersize=6.8,
           markerfacecolor="white", markeredgewidth=2.0, label="Power-of-two ceiling (3 runs: 1,024 / 512 / 256)"),
    Line2D([0], [0], marker="o", color=c_qo, ls="-", lw=1.8, markersize=6.8,
           markerfacecolor="white", markeredgewidth=2.0, label="Quarter-octave {4,5,6,7}×2^(k-2) (3 runs: 640 / 384 / 160)"),
]
fig.legend(handles=shared_handles, loc="upper center", bbox_to_anchor=(0.51, 0.935),
           ncol=2, frameon=True, facecolor="#fcfcfc", edgecolor="#dddddd",
           fontsize=8.70, handlelength=2.4, columnspacing=1.6, handletextpad=0.55)

fig.suptitle("Pilot Preview (Mock Data): Quarter-Octave vs. Power-of-Two Batch Rounding at 3e19 FLOPs",
             fontsize=12.30, fontweight="bold", y=0.985)
fig.text(
    0.5, 0.013,
    "References: pow2 rule (#629)  |  3e19 low-step dips & noise (#643)  |  calibrated β₂ & WSD (#654)  |  B_crit cap (#656)  |  roadmap (#650)",
    ha="center", va="bottom", fontsize=8.30, color="#555555", style="italic",
)
fig.subplots_adjust(left=0.064, right=0.982, top=0.822, bottom=0.122, wspace=0.18)

fig.savefig(OUT / "fig_quarter_octave_preview_v7.png", dpi=180)
fig.savefig(OUT / "fig_quarter_octave_preview_v7.svg")
print("Saved fig_quarter_octave_preview_v7.{png,svg}")
