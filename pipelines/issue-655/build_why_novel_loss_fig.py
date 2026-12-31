"""Build intuitive 3-panel figure teaching why #656 anchored its McCandlish B_crit fit on val/novel_loss."""
from pathlib import Path
import json, math
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "assets"
d656 = json.loads((ROOT / "evidence" / "critical_batch_analysis.json").read_text())
runs656 = [r for r in d656["all_runs"] if abs(r["lr_guard_multiplier"] - 1.0) < 1e-6]

plt.rcParams.update({
    "font.size": 9.4,
    "axes.titlesize": 10.4,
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

fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(14.4, 4.95), dpi=180)
c_val = "#1f78b4"   # blue: val/loss
c_nov = "#e66101"   # orange: val/novel_loss

# ==============================================================================
# PANEL A: Pure Conceptual Intuition (Non-overlapping curves, zero equations!)
# ==============================================================================
x_sch = np.linspace(0.04, 0.96, 200)
# Upper curve: steady rate (straight line on log-T)
y_steady = 0.93 - 0.34 * x_sch
# Lower curve: accelerating downward drop (curves steeply at large T)
y_accel = 0.62 - 0.10 * x_sch - 0.44 * (x_sch ** 2)

axA.plot(x_sch, y_steady, "-", color=c_nov, lw=2.6, label="Steady drop (diminishing returns)", zorder=4)
axA.plot(x_sch, y_accel, "-", color=c_val, lw=2.6, label="Accelerating drop (homologous bend)", zorder=4)

# Identical vertical batch penalty (+ΔL) on both curves at early and late horizons
dL = 0.085
dx_steady = dL / 0.34  # = 0.25

for x0 in (0.36, 0.86):
    y0 = 0.93 - 0.34 * x0
    axA.plot([x0, x0], [y0, y0 + dL], "-", color="#b84a00", lw=1.7, zorder=5)
    axA.plot([x0, x0 - dx_steady], [y0 + dL, y0 + dL], "--", color="#b84a00", lw=1.5, zorder=5)
    axA.scatter([x0], [y0], s=34, color=c_nov, edgecolors="black", lw=0.75, zorder=6)

axA.text(0.61, 0.985, "Same +ΔL penalty = same token cost everywhere",
         ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#b84a00",
         bbox=dict(boxstyle="round,pad=0.20", facecolor="#fffaf5", edgecolor=c_nov, alpha=0.95))

# Early step on accelerating curve (x = 0.40): shallow slope -> huge horizontal leg!
x_e = 0.40
y_e = 0.62 - 0.10 * x_e - 0.44 * x_e**2
# Solve 0.62 - 0.10*x - 0.44*x^2 = y_e + dL -> 0.44 x^2 + 0.10 x - (0.62 - (y_e+dL)) = 0
rhs_e = 0.62 - (y_e + dL)
x_e_back = max(0.05, (-0.10 + math.sqrt(0.10**2 + 4*0.44*rhs_e)) / (2*0.44)) if rhs_e > 0 else 0.05
axA.plot([x_e, x_e], [y_e, y_e + dL], "-", color=c_val, lw=1.7, zorder=5)
axA.plot([x_e, x_e_back], [y_e + dL, y_e + dL], "--", color=c_val, lw=1.5, zorder=5)
axA.scatter([x_e], [y_e], s=34, color=c_val, edgecolors="black", lw=0.75, zorder=6)

# Late step on accelerating curve (x = 0.90): steep slope -> tiny horizontal leg!
x_l = 0.90
y_l = 0.62 - 0.10 * x_l - 0.44 * x_l**2
rhs_l = 0.62 - (y_l + dL)
x_l_back = (-0.10 + math.sqrt(0.10**2 + 4*0.44*rhs_l)) / (2*0.44)
axA.plot([x_l, x_l], [y_l, y_l + dL], "-", color=c_val, lw=1.7, zorder=5)
axA.plot([x_l, x_l_back], [y_l + dL, y_l + dL], "--", color=c_val, lw=1.5, zorder=5)
axA.scatter([x_l], [y_l], s=34, color=c_val, edgecolors="black", lw=0.75, zorder=6)

axA.annotate("Flat early:\nsame +ΔL looks like\nmany extra tokens", xy=(0.24, y_e + dL), xytext=(0.24, 0.37),
             ha="center", va="center", fontsize=7.3, fontweight="bold", color=c_val,
             arrowprops=dict(arrowstyle="->", color=c_val, lw=1.0))

axA.annotate("Steep late:\nsame +ΔL looks like\nfew extra tokens", xy=(0.84, y_l + dL), xytext=(0.56, 0.25),
             ha="center", va="center", fontsize=7.3, fontweight="bold", color=c_val,
             arrowprops=dict(arrowstyle="->", color=c_val, lw=1.0))

axA.set_xlim(0.0, 1.02)
axA.set_ylim(0.02, 1.08)
axA.set_xticks([0.12, 0.50, 0.88])
axA.set_xticklabels(["Short run", "Medium", "Long run"], fontsize=8.3)
axA.set_yticks([])
axA.set_xlabel("Training Tokens (log scale)", fontsize=9.2)
axA.set_ylabel("Validation Loss (schematic)", fontsize=9.2)
axA.set_title("A. Intuition: Converting +ΔL Into Token Cost", pad=9)
axA.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#dddddd")

# ==============================================================================
# PANEL B: Measured #656 Small-Batch Curves vs. Straight Chords (Real Data!)
# ==============================================================================
ts = np.array([10.3, 41.2, 123.5])
mins_val = np.array([min(r["val_loss"] for r in runs656 if r["slice_id"] == s) for s in ("s1", "s2", "s3")])
mins_nov = np.array([min(r["val_novel_loss"] for r in runs656 if r["slice_id"] == s) for s in ("s1", "s2", "s3")])

dv = (mins_val - mins_val[0]) * 1e3
dn = (mins_nov - mins_nov[0]) * 1e3

t_fine = np.geomspace(10.3, 123.5, 100)
frac = np.log(t_fine / 10.3) / np.log(123.5 / 10.3)
chord_v = dv[0] + frac * (dv[2] - dv[0])
chord_n = dn[0] + frac * (dn[2] - dn[0])

frac_mid = math.log(41.2 / 10.3) / math.log(123.5 / 10.3)
dev_v = dv[1] - (dv[0] + frac_mid * (dv[2] - dv[0]))
dev_n = dn[1] - (dn[0] + frac_mid * (dn[2] - dn[0]))

axB.plot(t_fine, chord_v, ":", color=c_val, lw=1.5, alpha=0.75, zorder=2, label="Straight-line reference")
axB.plot(t_fine, chord_n, ":", color=c_nov, lw=1.5, alpha=0.75, zorder=2)

axB.plot(ts, dv, "-o", color=c_val, lw=2.3, markersize=7.5, markeredgecolor="black", zorder=5, label="val/loss (18.7M tok)")
axB.plot(ts, dn, "-s", color=c_nov, lw=2.3, markersize=7.2, markeredgecolor="black", zorder=5, label="val/novel_loss (893k tok)")

mid_chord_v = dv[0] + frac_mid * (dv[2] - dv[0])
axB.annotate("", xy=(41.2, dv[1]), xytext=(41.2, mid_chord_v),
             arrowprops=dict(arrowstyle="<->", color="#a31c1c", lw=1.5), zorder=7)
axB.annotate(f"val/loss bends downward\n(+{dev_v:.1f} mnat above chord;\nslope speeds up 23.5 → 30.0 mnat)",
             xy=(41.2, 0.5*(dv[1]+mid_chord_v)), xytext=(12.2, -52.5),
             ha="left", va="center", fontsize=7.2, fontweight="bold", color=c_val,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#f0f7fc", edgecolor=c_val, alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#a31c1c", lw=1.1))

axB.annotate(f"val/novel_loss stays straight\n({dev_n:+.1f} mnat from chord;\nsteady 11.9 → 11.5 mnat)",
             xy=(41.2, dn[1]), xytext=(36.0, 4.0),
             ha="left", va="top", fontsize=7.2, fontweight="bold", color="#b84a00",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#fffaf5", edgecolor=c_nov, alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#b84a00", lw=1.0))

axB.set_xscale("log")
axB.set_xlim(8.5, 155.0)
axB.set_ylim(-71.0, 7.5)
axB.set_xticks([10.3, 41.2, 123.5])
axB.set_xticklabels(["10.3B", "41.2B", "123.5B"], fontsize=8.6, fontweight="bold")
axB.xaxis.set_minor_locator(ticker.NullLocator())
axB.set_xlabel("Training Tokens in #656 (log scale)", fontsize=9.2)
axB.set_ylabel("Small-Batch Loss Change vs. 10.3B (mnat)", fontsize=9.2)
axB.set_title("B. Measured #656 Baselines vs. Straight Line", pad=9)
axB.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#dddddd")

# ==============================================================================
# PANEL C: Practical Consequence — 4T Cap Across 3 Standard Modeling Choices
# ==============================================================================
T0 = 41.2e9
T_arr = np.array([r["tokens"] for r in runs656])
B_arr = np.array([r["batch_size"] for r in runs656])
u_arr = np.log(T_arr / T0)
s_idx = np.array([0 if r["slice_id"]=="s1" else (1 if r["slice_id"]=="s2" else 2) for r in runs656])

def fit_variants(mkey):
    y = np.array([r[mkey] for r in runs656])
    def res_5fi(p):
        L1, L2, L3, lB0, g = p
        Ls = np.array([L1, L2, L3])[s_idx]
        s_g = max(1e-4, -(L3 - L1) / math.log(123.5 / 10.3))
        bc = np.exp(lB0) * (T_arr / T0) ** g
        return (Ls + s_g * np.log1p(B_arr / bc)) - y
    r5fi = least_squares(res_5fi, [y[0], y[4], y[8], math.log(1500), 0.5], bounds=([0.5,0.5,0.5, math.log(100), 0.0], [2.0,2.0,2.0, math.log(1e5), 1.5]))
    out_fi = (0.2 * math.exp(r5fi.x[3]) * ((4e12 / T0) ** r5fi.x[4]), r5fi.x[4])

    def res_4p(p):
        a, b, lB0, g = p
        bc = np.exp(lB0) * (T_arr / T0) ** g
        return (a - b * u_arr + b * np.log1p(B_arr / bc)) - y
    r4 = least_squares(res_4p, [1.14, 0.02, math.log(1500), 0.5], bounds=([0.5, 1e-4, math.log(100), 0.0], [2.0, 0.2, math.log(1e5), 1.5]))
    out_4p = (0.2 * math.exp(r4.x[2]) * ((4e12 / T0) ** r4.x[3]), r4.x[3])

    def res_5q(p):
        a, b, c, lB0, g = p
        bc = np.exp(lB0) * (T_arr / T0) ** g
        s_t = np.maximum(1e-4, b - 2 * c * u_arr)
        return (a - b * u_arr + c * u_arr**2 + s_t * np.log1p(B_arr / bc)) - y
    r5q = least_squares(res_5q, [1.14, 0.02, -0.002, math.log(1500), 0.5], bounds=([0.5, 1e-4, -0.05, math.log(100), 0.0], [2.0, 0.2, 0.05, math.log(1e5), 1.5]))
    out_5q = (0.2 * math.exp(r5q.x[3]) * ((4e12 / T0) ** r5q.x[4]), r5q.x[4])
    return [out_fi, out_4p, out_5q]

v_val = fit_variants("val_loss")
v_nov = fit_variants("val_novel_loss")

xv = np.array([0, 1, 2])
dx = 0.13
axC.axhspan(1000, 4096, color="#377eb8", alpha=0.07, zorder=0)
axC.plot(xv - dx, [p[0] for p in v_val], "-o", color=c_val, lw=2.1, markersize=7.5, markeredgecolor="black", label="val/loss (6.6× swing)", zorder=5)
axC.plot(xv + dx, [p[0] for p in v_nov], "-s", color=c_nov, lw=2.1, markersize=7.2, markeredgecolor="black", label="val/novel_loss (±5%)", zorder=5)

for i in range(3):
    cv, gv = v_val[i]
    cn, gn = v_nov[i]
    yoff_v = 0.78 if i == 0 else (1.28 if i == 1 else 1.18)
    va_v = "top" if i == 0 else "bottom"
    axC.text(i - dx, cv * yoff_v, f"{cv:,.0f}\n(γ={gv:.2f})", ha="center", va=va_v, fontsize=7.5, fontweight="bold", color=c_val)
    yoff_n = 1.24 if i == 0 else 0.76
    va_n = "bottom" if i == 0 else "top"
    axC.text(i + dx, cn * yoff_n, f"{cn:,.0f}\n(γ={gn:.2f})", ha="center", va=va_n, fontsize=7.5, fontweight="bold", color="#b84a00")

axC.text(2.48, 1060, "1e22 hero band\n(1k–4k seq)", ha="right", va="bottom", fontsize=7.3, color="#1f5c96", style="italic")

axC.set_yscale("log")
axC.set_ylim(750, 18500)
axC.set_yticks([1000, 2000, 4000, 8000, 16000])
axC.set_yticklabels(["1k", "2k", "4k", "8k", "16k"], fontsize=8.5)
axC.yaxis.set_minor_locator(ticker.NullLocator())
axC.set_xlim(-0.52, 2.55)
axC.set_xticks(xv)
axC.set_xticklabels(["Free baselines\n+ flat slope", "Straight-line\nbaseline", "Curved baseline\n+ changing slope"], fontsize=7.8)
axC.set_ylabel("Extrapolated 4T Operating Cap\n(0.2 × B_crit, sequences)", fontsize=9.2)
axC.set_title("C. Consequence for 4T Cap Extrapolation", pad=9)
axC.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#dddddd")

fig.suptitle("Why This Experiment Anchored Its Critical-Batch Fit on val/novel_loss",
             fontsize=11.8, fontweight="bold", y=0.985)
fig.text(
    0.5, 0.012,
    "val/loss averages 35,399 windows (18.7M masked tokens, ~95% homologous)  |  val/novel_loss averages 5,143 unseen-genome windows (893k masked tokens, equal 1/3 per domain).",
    ha="center", va="bottom", fontsize=7.9, color="#444444", style="italic",
)
fig.subplots_adjust(left=0.048, right=0.988, top=0.86, bottom=0.145, wspace=0.22)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_why_novel_loss.svg")
print("Saved assets/fig_why_novel_loss.svg")
