"""Generate 1-top + 2-bottom pre-registered preview figure v1 for Stage 7 (IsoFLOP Validation Ladder)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import numpy as np

OUT = Path("/Users/eczech/.gemini/antigravity/brain/11fdf770-3aea-440c-91b5-17392752996f")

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

fig = plt.figure(figsize=(11.6, 8.15), dpi=180)
gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.22)
axA = fig.add_subplot(gs[0, :])
axB = fig.add_subplot(gs[1, 0])
axC = fig.add_subplot(gs[1, 1])

b_cols = {
    "1e18": "#1f78b4",
    "3e18": "#e66101",
    "1e19": "#0f7a5c",
    "3e19": "#7b3294",
}

# ==============================================================================
# PANEL A (Full Width Top): Four Centered Stride-64 IsoFLOP Parabolas
# ==============================================================================
# Realistic mock parabolas grounded in #643 losses (shifted ~3-6 mnat lower from improved recipe)
# Format: (label, widths, d_star, l_min, curv, old_l_min)
parabolas = [
    ("1e18", [256, 320, 384, 448, 512],           395.0, 1.174, 0.055, 1.177),
    ("3e18", [320, 384, 448, 512, 576, 640],      460.0, 1.156, 0.052, 1.160),
    ("1e19", [384, 448, 512, 576, 640, 704],      510.0, 1.136, 0.050, 1.142),
    ("3e19", [448, 512, 576, 640, 704, 768],      590.0, 1.108, 0.048, 1.114),
]

for lbl, ds, d_star, l_min, curv, old_min in parabolas:
    col = b_cols[lbl]
    ds_arr = np.array(ds, dtype=float)
    d_fine = np.geomspace(ds_arr.min() * 0.96, ds_arr.max() * 1.04, 120)
    y_fine = l_min + curv * (np.log(d_fine / d_star)) ** 2
    y_pts = l_min + curv * (np.log(ds_arr / d_star)) ** 2
    # Faint ghost of old #643 recipe (slightly higher + slight sawtooth bump)
    y_old = old_min + curv * (np.log(d_fine / d_star)) ** 2
    axA.plot(d_fine, y_old, ":", color="#999999", lw=1.2, alpha=0.55, zorder=1)
    ls = "--" if lbl == "3e19" else "-"
    axA.plot(d_fine, y_fine, ls, color=col, lw=1.95, alpha=0.82, zorder=3)
    axA.scatter(ds_arr, y_pts, s=58, facecolors="white", edgecolors=col, lw=2.0, zorder=5)
    axA.scatter([d_star], [l_min], marker="*", s=150, color=col, edgecolor="black", lw=0.8, zorder=7)

# Direct labels cleanly placed past the right end of each parabola
axA.text(528, 1.182, "1e18 (5 widths)", fontsize=8.0, fontweight="bold", color=b_cols["1e18"], ha="left", va="center")
axA.text(658, 1.164, "3e18 (6 widths)", fontsize=8.0, fontweight="bold", color=b_cols["3e18"], ha="left", va="center")
axA.text(728, 1.142, "1e19 (6 widths)", fontsize=8.0, fontweight="bold", color=b_cols["1e19"], ha="left", va="center")
axA.text(792, 1.113, "3e19 held-out\n(6 widths)", fontsize=8.0, fontweight="bold", color=b_cols["3e19"], ha="left", va="center")

axA.text(245, 1.104, "MOCK PARABOLAS (23 WSD runs, all EP = 1)\n"
         "Stride-64 with exact d_ff = d // 2;\n"
         "faint dotted = prior pilot recipe",
         ha="left", va="bottom", fontsize=7.55, fontweight="bold", color="#155a8a",
         bbox=dict(boxstyle="round,pad=0.22", facecolor="#f0f7fc", edgecolor="#1f78b4", alpha=0.95))

axA.set_xscale("log", base=2)
axA.set_xlim(236, 945)
axA.set_ylim(1.100, 1.196)
all_ds = [256, 320, 384, 448, 512, 576, 640, 704, 768]
axA.set_xticks(all_ds)
axA.set_xticklabels([str(d) for d in all_ds], fontsize=8.8, fontweight="bold")
axA.xaxis.set_minor_locator(ticker.NullLocator())
axA.set_xlabel("Model Width d (stride-64 grid; exact 0.5x expert width d_ff = d // 2)", fontsize=9.6)
axA.set_ylabel("Validation Loss\n(val/loss, nats)", fontsize=9.5)
axA.set_title("A. Centered Stride-64 IsoFLOP Parabolas Under the Improved Recipe (Mock)", pad=9)

# ==============================================================================
# PANEL B (Bottom Left): Out-of-Sample Optimal Token Extrapolation to 3e19 & 1e22
# ==============================================================================
c_grid = np.geomspace(8e17, 1.4e22, 200)
# Realistic compute-optimal token scaling D*(C) ~ C^0.68 (from #643: 1e18 -> 9B, 1e19 -> 41B, 3e19 -> 88B, 1e22 -> 4.0T)
def d_opt_tokens(c):
    return 41.0e9 * (c / 1e19) ** 0.665

c_fit = np.array([1e18, 3e18, 1e19])
t_fit = d_opt_tokens(c_fit)
c_ho = 3e19
t_ho = d_opt_tokens(c_ho)
c_hero = 1e22
t_hero = d_opt_tokens(c_hero)

# Prior #643 line (faint gray ghost)
axB.plot(c_grid, 41.2e9 * (c_grid / 1e19) ** 0.655 / 1e9, ":", color="#888888", lw=1.6, zorder=2)

# Improved recipe 1e18-1e19 fit + ±12% prediction band
y_line = d_opt_tokens(c_grid) / 1e9
axB.fill_between(c_grid, y_line * 0.88, y_line * 1.12, color="#0f7a5c", alpha=0.14, zorder=1)
axB.plot(c_grid, y_line, "-", color="#0f7a5c", lw=2.1, zorder=3)

# Fit points (1e18, 3e18, 1e19) + held-out 3e19 star + 1e22 hero target
for c_v, t_v, lbl in zip(c_fit, t_fit, ["1e18", "3e18", "1e19"]):
    axB.scatter([c_v], [t_v / 1e9], s=68, facecolors="white", edgecolors=b_cols[lbl], lw=2.1, zorder=5)
axB.scatter([c_ho], [t_ho / 1e9], marker="*", s=175, color=b_cols["3e19"], edgecolor="black", lw=0.85, zorder=7)
axB.scatter([c_hero], [t_hero / 1e9], marker="D", s=66, color="#0f7a5c", edgecolor="black", lw=0.85, zorder=7)

axB.annotate("Held-out 3e19 check:\nlands on 1e18–1e19 fit?",
             xy=(c_ho * 1.05, t_ho / 1e9 * 1.08), xytext=(1.3e19, 650),
             fontsize=7.7, fontweight="bold", color=b_cols["3e19"], ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#f7f2fa", edgecolor="#c8b0d8", alpha=0.94),
             arrowprops=dict(arrowstyle="->", color=b_cols["3e19"], lw=1.0))

axB.annotate("1e22 hero target\n(~4T tokens)",
             xy=(c_hero * 0.88, t_hero / 1e9 * 0.94), xytext=(1.2e21, 1450),
             fontsize=7.8, fontweight="bold", color="#0f7a5c", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#eef8f4", edgecolor="#0f7a5c", alpha=0.94),
             arrowprops=dict(arrowstyle="->", color="#0f7a5c", lw=1.0))

axB.text(1.5e20, 26, "Faint dotted = prior pilot D*(C) fit\nGreen band = 1e18–1e19 refit ±12%",
         ha="left", va="bottom", fontsize=7.5, color="#444444", style="italic")

axB.set_xscale("log")
axB.set_yscale("log")
axB.set_xlim(6e17, 1.8e22)
axB.set_ylim(5.0, 9000.0)
axB.set_xticks([1e18, 1e19, 1e20, 1e21, 1e22])
axB.set_xticklabels(["1e18", "1e19", "1e20", "1e21", "1e22"], fontsize=8.7)
axB.xaxis.set_minor_locator(ticker.NullLocator())
axB.set_yticks([10, 40, 100, 400, 1000, 4000])
axB.set_yticklabels(["10B", "40B", "100B", "400B", "1T", "4T"], fontsize=8.6)
axB.yaxis.set_minor_locator(ticker.NullLocator())
axB.set_xlabel("Training Compute C (FLOPs, log scale)", fontsize=9.5)
axB.set_ylabel("Compute-Optimal Tokens D*(C)", fontsize=9.5)
axB.set_title("B. Out-of-Sample Token Scaling to Held-Out 3e19 & 1e22", pad=9)

# ==============================================================================
# PANEL C (Bottom Right): All Four Headline Validation Metrics Across Compute
# ==============================================================================
c_loss = np.geomspace(8e17, 4.5e19, 120)
c_4 = np.array([1e18, 3e18, 1e19, 3e19])
x_l = np.log10(c_loss / 1e18)
x_4 = np.log10(c_4 / 1e18)

# Mock realistic loss scaling curves across the 4 #649 headline metrics:
# val/novel_loss: cleanly log-linear in C (our scaling anchor!)
# val/domain_loss, val/loss, val/homologous_loss: slightly curved downward from homology
l_novel_fine = 1.245 - 0.036 * x_l
l_domain_fine = 1.210 - 0.037 * x_l - 0.004 * x_l**2
l_phase1_fine = 1.174 - 0.039 * x_l - 0.005 * x_l**2
l_hom_fine = 1.158 - 0.041 * x_l - 0.007 * x_l**2

metrics_spec = [
    ("val/novel_loss (log-linear anchor)", l_novel_fine, 1.245 - 0.036 * x_4, "#0f7a5c", "-"),
    ("val/domain_loss (3-domain equal)",   l_domain_fine, 1.210 - 0.037 * x_4 - 0.004 * x_4**2, "#1f78b4", "--"),
    ("val/loss (Phase 1 primary)",         l_phase1_fine, 1.174 - 0.039 * x_4 - 0.005 * x_4**2, "#e66101", "-."),
    ("val/homologous_loss",                l_hom_fine, 1.158 - 0.041 * x_4 - 0.007 * x_4**2, "#7b3294", ":"),
]

for lbl, y_f, y_4, col, ls in metrics_spec:
    axC.plot(c_loss, y_f, ls, color=col, lw=1.9, alpha=0.85, zorder=3, label=lbl)
    axC.scatter(c_4[:3], y_4[:3], s=54, facecolors="white", edgecolors=col, lw=1.9, zorder=5)
    axC.scatter([c_4[3]], [y_4[3]], marker="*", s=145, color=col, edgecolor="black", lw=0.75, zorder=7)

axC.axvline(3e19, color="#7b3294", ls=":", lw=1.1, alpha=0.65, zorder=1)
axC.text(2.85e19, 1.258, "Held-out\n3e19", ha="right", va="top",
         fontsize=7.7, fontweight="bold", color="#7b3294")

axC.legend(loc="lower left", fontsize=7.55, framealpha=0.95, handlelength=2.3)
axC.set_xscale("log")
axC.set_xlim(7.5e17, 4.5e19)
axC.set_ylim(1.065, 1.268)
axC.set_xticks([1e18, 3e18, 1e19, 3e19])
axC.set_xticklabels(["1e18", "3e18", "1e19", "3e19"], fontsize=8.7, fontweight="bold")
axC.xaxis.set_minor_locator(ticker.NullLocator())
axC.set_xlabel("Training Compute C (FLOPs, log scale)", fontsize=9.5)
axC.set_ylabel("Optimal Validation Loss (nats)", fontsize=9.5)
axC.set_title("C. Loss Extrapolation Across All Four Validation Metrics", pad=9)

# ==============================================================================
# SHARED TOP LEGEND
# ==============================================================================
shared_handles = [
    Line2D([0], [0], marker="o", color=b_cols["1e18"], ls="-", lw=1.7, markersize=6.6,
           markerfacecolor="white", markeredgewidth=2.0, label="1e18 (5 runs)"),
    Line2D([0], [0], marker="o", color=b_cols["3e18"], ls="-", lw=1.7, markersize=6.6,
           markerfacecolor="white", markeredgewidth=2.0, label="3e18 (6 runs)"),
    Line2D([0], [0], marker="o", color=b_cols["1e19"], ls="-", lw=1.7, markersize=6.6,
           markerfacecolor="white", markeredgewidth=2.0, label="1e19 (6 runs)"),
    Line2D([0], [0], marker="o", color=b_cols["3e19"], ls="--", lw=1.7, markersize=6.6,
           markerfacecolor="white", markeredgewidth=2.0, label="Held-out 3e19 (6 runs)"),
    Line2D([0], [0], marker="*", color="none", markersize=11.0, markerfacecolor="#555555",
           markeredgecolor="black", markeredgewidth=0.8, label="Parabola optimum"),
]
fig.legend(handles=shared_handles, loc="upper center", bbox_to_anchor=(0.51, 0.946),
           ncol=5, frameon=True, facecolor="#fcfcfc", edgecolor="#dddddd",
           fontsize=8.0, handlelength=2.0, columnspacing=1.0, handletextpad=0.45)

fig.suptitle("Pilot Preview (Mock Data): End-to-End IsoFLOP Validation Ladder (1e18 to 3e19)",
             fontsize=12.0, fontweight="bold", y=0.988)
fig.text(
    0.5, 0.011,
    "References: pilot IsoFLOPs (#643)  |  validation metrics (#649)  |  runtime prep (#652)  |  β₂ (#654)  |  B_crit (#656)  |  rounding (#658)  |  LR refit (#660)  |  roadmap (#650)",
    ha="center", va="bottom", fontsize=7.8, color="#555555", style="italic",
)
fig.subplots_adjust(left=0.075, right=0.982, top=0.865, bottom=0.095)

fig.savefig(OUT / "fig_isoflop_validation_preview_v2.png", dpi=180)
fig.savefig(OUT / "fig_isoflop_validation_preview_v2.svg")
print("Saved fig_isoflop_validation_preview_v2.{png,svg}")
