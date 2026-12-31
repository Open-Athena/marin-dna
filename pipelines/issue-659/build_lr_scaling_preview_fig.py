"""Generate 2x2 pre-registered preview figure for redesigned learning-rate scaling across horizon, width, and batch size."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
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

fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.55), dpi=180)
axA, axB = axes[0, 0], axes[0, 1]
axC, axD = axes[1, 0], axes[1, 1]

w_cols = {384: "#1f78b4", 512: "#e66101", 768: "#0f7a5c", 1024: "#7b3294"}
fit_col = "#2b2d42"

# (d, T_B, has_wsm, has_ortho_b)
cells = [
    (384,   8.0, False, False), (384,  24.0, False, False), (384,  64.0, False, True),
    (512,  16.0, False, False), (512,  64.0, True,  True),  (512, 256.0, False, False),
    (768,  16.0, False, False), (768,  48.0, False, False), (768, 128.0, True,  False),
    (1024, 32.0, False, False), (1024, 64.0, False, False),
]

# ==============================================================================
# PANEL A: Rebalanced 11-Cell + 2 Ortho-B (Width, Horizon) Grid
# ==============================================================================
axA.axhspan(960, 1175, color=w_cols[1024], alpha=0.075, zorder=0)
axA.axvspan(14.5, 68.0, color="#888888", alpha=0.07, zorder=0)

for d in (384, 512, 768, 1024):
    ts = [t for dd, t, _, _ in cells if dd == d]
    axA.plot(ts, [d] * len(ts), "-", color=w_cols[d], lw=2.0, alpha=0.55, zorder=3)
    for dd, t, has_wsm, has_ob in cells:
        if dd != d:
            continue
        axA.scatter([t], [d], s=92, facecolors="white", edgecolors=w_cols[d], lw=2.1, zorder=5)
        if has_ob:
            axA.scatter([t], [d], marker="s", s=195, facecolors="none",
                        edgecolors="#b85d00", lw=1.55, ls="--", zorder=6)
        if has_wsm:
            axA.scatter([t], [d], marker="D", s=255 if has_ob else 185, facecolors="none",
                        edgecolors="#222222", lw=1.6, zorder=7)

axA.text(32.0, 212, "Shared 16B–64B overlap separates width from horizon",
         ha="center", va="bottom", fontsize=7.55, color="#444444",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.94))

axA.text(310.0, 1152, "Held-out width check (32B & 64B)",
         ha="right", va="top", fontsize=7.7, fontweight="bold", color=w_cols[1024])

# Clean WSM callout pointing to 512@64B and 768@128B diamonds
axA.text(158.0, 635.0, "Diamonds: 6 branched\nWSM tails (0.8T→1.0T)",
         fontsize=7.25, fontweight="bold", color="#222222", ha="center", va="center", zorder=8,
         bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#aaaaaa", alpha=0.96))
axA.annotate("", xy=(72.0, 535.0), xytext=(110.0, 595.0),
             arrowprops=dict(arrowstyle="->", color="#222222", lw=1.05, shrinkA=0, shrinkB=2), zorder=7)
axA.annotate("", xy=(132.0, 745.0), xytext=(148.0, 675.0),
             arrowprops=dict(arrowstyle="->", color="#222222", lw=1.05, shrinkA=0, shrinkB=2), zorder=7)

# Ortho-B callout pointing to 384@64B and 512@64B dashed squares
axA.text(172.0, 340.0, "Dashed squares: +2 ortho-B\ncells (B=128 vs 384) test α_B",
         fontsize=7.15, fontweight="bold", color="#9c4d00", ha="center", va="center", zorder=8,
         bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff9f2", edgecolor="#d4882a", alpha=0.96))
axA.annotate("", xy=(72.0, 382.0), xytext=(102.0, 355.0),
             arrowprops=dict(arrowstyle="->", color="#b85d00", lw=1.0, shrinkA=0, shrinkB=2), zorder=7)
axA.annotate("", xy=(71.0, 494.0), xytext=(125.0, 388.0),
             arrowprops=dict(arrowstyle="->", color="#b85d00", lw=1.0, shrinkA=0, shrinkB=2), zorder=7)

axA.text(6.8, 1152, "52 WSD (13 cells × 4 LRs)\n+ 6 branched WSM tails\n+ 2 Adam-ratio checks\n~3,705 GPU-h total",
         ha="left", va="top", fontsize=7.3, fontweight="bold", color="#155a8a",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#f0f7fc", edgecolor="#1f78b4", alpha=0.95))

axA.set_xscale("log")
axA.set_xlim(6.2, 340.0)
axA.set_ylim(185, 1185)
axA.set_xticks([8, 16, 32, 64, 128, 256])
axA.set_xticklabels(["8B", "16B", "32B", "64B", "128B", "256B"], fontsize=8.8)
axA.xaxis.set_minor_locator(ticker.NullLocator())
axA.set_yticks([384, 512, 768, 1024])
axA.set_yticklabels(["384\n(EP=1)", "512\n(EP=1)", "768\n(EP=1)", "1,024\n(EP=8)"], fontsize=8.6, fontweight="bold")
axA.set_xlabel("Training Tokens T per Cell (log scale)", fontsize=9.6)
axA.set_ylabel("Model Width d", fontsize=9.6)
axA.set_title("A. Rebalanced (Width, Horizon, Batch) Grid (60 Jobs)", pad=9)

# ==============================================================================
# PANEL B: Per-Cell 4-Point LR Bowls & Downward Branched WSM (Mock)
# ==============================================================================
lr_rel = np.geomspace(0.40, 2.35, 120)
pts_rel = np.array([0.45, 0.75, 1.25, 2.10])

axB.axvspan(0.80, 1.20, color="#0f7a5c", alpha=0.09, zorder=0)
axB.axhline(0.6, color="#0f7a5c", ls=":", lw=1.05, alpha=0.7, zorder=1)

mock_bowls = [
    (512,  "d=512 @ 64B (WSD)",   1.05, 12.0, 0.0),
    (768,  "d=768 @ 128B (WSD)",  0.96, 11.0, 0.0),
    (1024, "d=1,024 @ 64B (WSD)", 0.89, 10.5, 0.0),
]
for d, lbl, opt_r, curv, off in mock_bowls:
    col = w_cols[d]
    y_fine = curv * (np.log(lr_rel / opt_r)) ** 2 + off
    y_pts = curv * (np.log(pts_rel / opt_r)) ** 2 + off
    axB.plot(lr_rel, y_fine, "--", color=col, lw=1.6, alpha=0.72, zorder=3)
    axB.scatter(pts_rel, y_pts, s=56, facecolors="white", edgecolors=col, lw=1.9, zorder=5)
    axB.scatter([opt_r], [0.0], marker="*", s=135, color=col, edgecolor="black", lw=0.75, zorder=7)

# 3 downward branched WSM tails on bottom 3 LRs (0.45x, 0.75x, 1.25x) showing #645-style slight downward optimum
wsm_x = np.array([0.45, 0.75, 1.25])
wsm_opt = 0.78
wsm_y = 11.5 * (np.log(wsm_x / wsm_opt)) ** 2 + 2.4
wsm_fine_x = np.geomspace(0.42, 1.40, 80)
wsm_fine_y = 11.5 * (np.log(wsm_fine_x / wsm_opt)) ** 2 + 2.4
axB.plot(wsm_fine_x, wsm_fine_y, ":", color="#222222", lw=1.3, alpha=0.72, zorder=6)
axB.scatter(wsm_x, wsm_y, marker="D", s=62, facecolors="white", edgecolors="#222222", lw=1.75, zorder=8)

axB.annotate("Branched WSM tails (0.8T→1.0T)\non bottom 3 LRs test downward\noptimum shift & loss gap",
             xy=(0.75, wsm_y[1] + 0.3), xytext=(1.38, 7.85),
             fontsize=7.0, fontweight="bold", color="#222222", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#fafafa", edgecolor="#bbbbbb", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0))

axB.text(0.56, 9.25, "MOCK BOWLS (3 of 13):\n4-pt log-spaced bracket\n→ extract ★ η*(T, d, B)",
         ha="left", va="top", fontsize=7.1, fontweight="bold", color="#155a8a",
         bbox=dict(boxstyle="round,pad=0.20", facecolor="#f0f7fc", edgecolor="#1f78b4", alpha=0.95))

axB.text(0.99, 0.92, "±20% floor\n(~0.6 mnat)", ha="center", va="bottom",
         fontsize=7.25, fontweight="bold", color="#0f7a5c")

axB.set_xscale("log")
axB.set_xlim(0.39, 2.42)
axB.set_ylim(-0.55, 9.55)
axB.set_xticks([0.45, 0.75, 1.25, 2.10])
axB.set_xticklabels(["0.45x", "0.75x", "1.25x", "2.10x"], fontsize=8.7, fontweight="bold")
axB.xaxis.set_minor_locator(ticker.NullLocator())
axB.set_xlabel("Applied LR Relative to Cell Center (4-point 4.67x bracket)", fontsize=9.5)
axB.set_ylabel("Excess Val Loss vs. Cell Min\n(mnat, lower is better)", fontsize=9.4)
axB.set_title("B. 4-Point LR Bowls & Downward WSM Branches (Mock)", pad=9)

# ==============================================================================
# PANEL C: Does Width Matter? Testing q = 0 vs. Mochi q = -0.345
# ==============================================================================
d_grid = np.geomspace(340, 2300, 200)
axC.axvspan(1280, 2048, color="#377eb8", alpha=0.09, zorder=0)
# Indifference wedge reaching ±20% across 1e22 hero band (|q| <= 0.14 at 2,048)
q_lo = (d_grid / 512.0) ** -0.14
q_hi = (d_grid / 512.0) ** +0.14
axC.fill_between(d_grid, q_lo, q_hi, color="#0f7a5c", alpha=0.09, zorder=1)

axC.axhline(1.0, color="#666666", ls="-", lw=1.8, zorder=3)
axC.plot(d_grid, (d_grid / 512.0) ** -0.345, ls="--", color="#1f78b4", lw=1.9, zorder=3)

mock_q = -0.24
axC.plot(d_grid, (d_grid / 512.0) ** mock_q, ls="-.", color=fit_col, lw=2.1, alpha=0.92, zorder=4)
for d in (384, 512, 768, 1024):
    yv = (d / 512.0) ** mock_q
    axC.scatter([d], [yv], s=74, facecolors="white", edgecolors=w_cols[d], lw=2.1, zorder=6)

axC.text(1620, 1.34, "1e22 hero band\n(1,280–2,048)", ha="center", va="top",
         fontsize=7.6, fontweight="bold", color="#1f5c96",
         bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#377eb8", alpha=0.92))

axC.text(1160, 1.02, "$q = 0$: Width-invariant\n(Complete(d) / Delphi)", ha="center", va="bottom",
         fontsize=7.45, fontweight="bold", color="#555555")

axC.annotate("Mock fit ($q = -0.24$)",
             xy=(1380, (1380 / 512.0) ** mock_q), xytext=(1560, 0.90),
             fontsize=7.3, fontweight="bold", color=fit_col, ha="center", va="center",
             arrowprops=dict(arrowstyle="->", color=fit_col, lw=1.0))

axC.annotate("Mochi width slope ($d^{-0.345}$)",
             xy=(1380, (1380 / 512.0) ** -0.345), xytext=(690, 0.59),
             fontsize=7.6, fontweight="bold", color="#1f78b4", ha="center", va="center",
             arrowprops=dict(arrowstyle="->", color="#1f78b4", lw=1.0))

axC.annotate("Keep width slope $q$ only if shift\nexits ±20% hero band & improves\nheld-out d = 1,024 fit",
             xy=(1060, (1060 / 512.0) ** +0.14), xytext=(605, 1.24),
             fontsize=7.35, fontweight="bold", color="#0f7a5c", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#eef8f4", edgecolor="#0f7a5c", alpha=0.94),
             arrowprops=dict(arrowstyle="->", color="#0f7a5c", lw=0.95))

axC.set_xscale("log", base=2)
axC.set_xlim(330, 2350)
axC.set_ylim(0.52, 1.38)
axC.set_xticks([384, 512, 768, 1024, 1536, 2048])
axC.set_xticklabels(["384", "512", "768", "1,024", "1,536", "2,048"], fontsize=8.6, fontweight="bold")
axC.xaxis.set_minor_locator(ticker.NullLocator())
axC.set_yticks([0.6, 0.8, 1.0, 1.2])
axC.set_yticklabels(["0.6x", "0.8x", "1.0x", "1.2x"], fontsize=8.6)
axC.set_xlabel("Model Width d (log2 scale)", fontsize=9.6)
axC.set_ylabel("Width Factor on Optimal LR\n(relative to d = 512)", fontsize=9.4)
axC.set_title("C. Width-Slope Decision: Keep q Past ±20% Hero Band (Mock)", pad=9)

# ==============================================================================
# PANEL D: Collapsing the 1e22 (3.5T–4T Token) LR Uncertainty Span
# ==============================================================================
t_ext = np.geomspace(3.5e9, 5.2e12, 300)
t_643 = np.array([4.12e9, 12.35e9, 41.15e9])
y_643 = np.array([0.96, 1.31, 1.46])
err_lo = np.array([0.96 - 0.76, 1.31 - 1.00, 1.46 - 1.20])
err_hi = np.array([1.21 - 0.96, 1.72 - 1.31, 1.77 - 1.46])

c_anc = 1.036
y_delphi = c_anc * (t_ext / 4.12e9) ** 0.20
y_mochi_2048 = c_anc * (t_ext / 4.12e9) ** 0.154 * (2048.0 / 512.0) ** -0.345

axD.fill_between(t_ext, y_mochi_2048, y_delphi, color="#377eb8", alpha=0.10, zorder=1)
axD.plot(t_ext, y_delphi, ls="--", color="#0f7a5c", lw=1.65, alpha=0.88, zorder=2)
axD.plot(t_ext, y_mochi_2048, ls=":", color="#1f78b4", lw=1.9, alpha=0.90, zorder=2)
axD.axhline(1.0, color="#d62728", lw=2.0, zorder=3)

# d = 512 mock refit through 256B
y_mock_512 = c_anc * (t_ext / 4.12e9) ** 0.17
axD.plot(t_ext[t_ext <= 2.7e11], y_mock_512[t_ext <= 2.7e11], ls="-.", color=w_cols[512], lw=1.45, alpha=0.72, zorder=3)

y_mock_2048 = y_mock_512 * (2048.0 / 512.0) ** mock_q
rel_ci = 0.050 + 0.022 * np.maximum(0.0, np.log(t_ext / 1.2e11))
axD.fill_between(t_ext, y_mock_2048 * (1.0 - rel_ci), y_mock_2048 * (1.0 + rel_ci),
                 color=fit_col, alpha=0.17, zorder=3)
axD.plot(t_ext, y_mock_2048, "-.", color=fit_col, lw=2.15, zorder=4)

axD.errorbar(t_643, y_643, yerr=[err_lo, err_hi], fmt="o", markersize=6.8,
             color=w_cols[512], markeredgecolor="black", elinewidth=1.3, capsize=3, zorder=6)

t_br = 2.56e11
idx_br = np.argmin(np.abs(t_ext - t_br))
axD.annotate("", xy=(t_br, y_mock_2048[idx_br]), xytext=(t_br, y_mock_512[idx_br]),
             arrowprops=dict(arrowstyle="<->", color="#555555", lw=0.95), zorder=5)
axD.text(2.9e11, y_mock_512[idx_br] - 0.06, "512 → 2,048\nwidth shift",
         ha="left", va="center", fontsize=6.8, color="#444444", style="italic")

axD.axvline(4.0e12, color="#333333", ls=":", lw=1.2, zorder=2)

axD.text(4.2e9, 4.48, "Filled orange dots: pilot d = 512 sweeps", ha="left", va="top",
         fontsize=7.25, color="#555555", style="italic")

axD.text(2.2e11, 3.92, "Pre-sweep 1e22 span:\n1.8x to 4.1x above active rule",
         ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1f5c96",
         bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#377eb8", alpha=0.92))

axD.text(4.1e11, 3.24, "Delphi $T^{-0.30}$ ($q = 0$)", ha="center", va="center",
         fontsize=7.5, fontweight="bold", color="#0f7a5c")

axD.annotate("Mock refit (at d = 2,048)\ntight CI replaces 2x+ span",
             xy=(1.5e12, y_mock_2048[np.argmin(np.abs(t_ext - 1.5e12))]), xytext=(6.2e10, 2.74),
             fontsize=7.45, fontweight="bold", color=fit_col, ha="center", va="center",
             arrowprops=dict(arrowstyle="->", color=fit_col, lw=1.0))

axD.annotate("Mochi $T^{-0.346} d^{-0.345}$\n(at d = 2,048)",
             xy=(2.4e12, y_mochi_2048[np.argmin(np.abs(t_ext - 2.4e12))]), xytext=(1.42e12, 1.22),
             fontsize=7.0, fontweight="bold", color="#1f78b4", ha="center", va="center",
             arrowprops=dict(arrowstyle="->", color="#1f78b4", lw=0.95))

axD.text(8.5e11, 0.84, "Active rule ($T^{-0.50}$ baseline)", ha="center", va="top",
         fontsize=7.5, fontweight="bold", color="#b01c1c")

axD.text(3.75e12, 4.48, "1e22\n(3.5–4T)", ha="right", va="top", fontsize=7.5, fontweight="bold", color="#222222")

axD.set_xscale("log")
axD.set_xlim(3.4e9, 5.4e12)
axD.set_ylim(0.45, 4.65)
axD.set_xticks([4e9, 1e10, 4e10, 2e11, 1e12, 4e12])
axD.set_xticklabels(["4B", "10B", "40B", "200B", "1T", "4T"], fontsize=8.6)
axD.xaxis.set_minor_locator(ticker.NullLocator())
axD.set_yticks([1.0, 2.0, 3.0, 4.0])
axD.set_yticklabels(["1x", "2x", "3x", "4x"], fontsize=8.7)
axD.set_xlabel("Training Tokens T (log scale)", fontsize=9.6)
axD.set_ylabel("Optimal LR Relative to Active Rule\n(1x = $T^{-0.50}$ baseline)", fontsize=9.4)
axD.set_title("D. Collapsing the 1e22 Learning-Rate Uncertainty Fan (Mock)", pad=9)

# ==============================================================================
# SHARED TOP LEGEND
# ==============================================================================
shared_handles = [
    Line2D([0], [0], marker="o", color=w_cols[384], ls="-", lw=1.6, markersize=6.6,
           markerfacecolor="white", markeredgewidth=2.0, label="d = 384 (16 WSD)"),
    Line2D([0], [0], marker="o", color=w_cols[512], ls="-", lw=1.6, markersize=6.6,
           markerfacecolor="white", markeredgewidth=2.0, label="d = 512 (16 WSD)"),
    Line2D([0], [0], marker="o", color=w_cols[768], ls="-", lw=1.6, markersize=6.6,
           markerfacecolor="white", markeredgewidth=2.0, label="d = 768 (12 WSD + 2 Adam)"),
    Line2D([0], [0], marker="o", color=w_cols[1024], ls="-", lw=1.6, markersize=6.6,
           markerfacecolor="white", markeredgewidth=2.0, label="d = 1,024 held-out (8 WSD)"),
    Line2D([0], [0], marker="D", color="#222222", ls="none", markersize=6.8,
           markerfacecolor="white", markeredgewidth=1.6, label="Branched WSM (6 tails)"),
]
fig.legend(handles=shared_handles, loc="upper center", bbox_to_anchor=(0.51, 0.930),
           ncol=5, frameon=True, facecolor="#fcfcfc", edgecolor="#dddddd",
           fontsize=7.6, handlelength=1.7, columnspacing=0.85, handletextpad=0.4)

fig.suptitle("Pilot Preview (Mock Data): Refitting Learning-Rate Scaling Across Horizon (T), Width (d), and Batch (B)",
             fontsize=11.6, fontweight="bold", y=0.986)
fig.text(
    0.5, 0.954,
    r"Target scaling law: $\eta^{\ast} \propto B_{\mathrm{tok}}^{\alpha_B}\, T^{p}\, d^{q}$   (testing batch slope $\alpha_B \approx 0.5$, token slope $p$, and width slope $q$)",
    ha="center", va="top", fontsize=9.0, color="#333333",
)
fig.text(
    0.5, 0.011,
    "References: active rule (#629)  |  pilot sweeps (#643 Fig 3B)  |  WSM diagnostics (#645)  |  B_crit cap (#656)  |  quarter-octave (#658)  |  Mochi (marin#7856)  |  Delphi  |  roadmap (#650)",
    ha="center", va="bottom", fontsize=7.6, color="#555555", style="italic",
)
fig.subplots_adjust(left=0.072, right=0.982, top=0.848, bottom=0.092, wspace=0.22, hspace=0.33)

fig.savefig(OUT / "fig_lr_scaling_preview.png", dpi=180)
fig.savefig(OUT / "fig_lr_scaling_preview.svg")
print(f"Saved {OUT / 'fig_lr_scaling_preview.{png,svg}'}")
