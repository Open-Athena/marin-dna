"""Generate all 7 cleaned figures (PNG + SVG) for scaling_recipe_roadmap.md."""
import glob
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import torch

OUT = Path("/tmp/mdna_roadmap_figs")
OUT.mkdir(parents=True, exist_ok=True)

# Load all 44 completed w1_unmodified receipts (3e17 through complete 7-width 1e20)
raws_by_c = {}
for p in sorted(glob.glob("evidence/w1_unmodified/*.json")):
    d = json.load(open(p))
    if d.get("status") != "completed":
        continue
    raws_by_c.setdefault(float(d["spec"]["budget_flops"]), []).append(d)

budgets = sorted(raws_by_c)
blabels = ["3e17", "1e18", "3e18", "1e19", "3e19", "1e20"]
bcolors = ["#7f7f7f", "#377eb8", "#2ca02c", "#ff7f0e", "#d62728", "#984ea3"]
best_runs = [min(raws_by_c[c], key=lambda x: x["primary_loss"]) for c in budgets]

# Discrete winning-run (T_B, B) for every budget
win_t_b = [
    br["spec"]["total_steps"] * br["spec"]["global_batch_size"] * br["spec"]["seq_len"] / 1e9
    for br in best_runs
]
win_b = [br["spec"]["global_batch_size"] for br in best_runs]

plt.rcParams.update({
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.24,
    "svg.fonttype": "path",
})


def save_both(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=180)
    fig.savefig(OUT / f"{stem}.svg")
    plt.close(fig)


# ==============================================================================
# FIGURE 1: IsoFLOP Sweeps vs a 1e22 Hero Run
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(13.0, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.22, 1.0]}
)

t_grid = np.logspace(np.log10(0.5e9), np.log10(1.2e13), 200)
for s_val, lbl, col, ls in [
    (8192, "8k steps", "#aaaaaa", ":"),
    (16384, "16k steps (#629 target)", "#d62728", "--"),
    (65536, "65k steps (Delphi)", "#555555", ":"),
    (300000, "300k steps (hero regime)", "#1b9e77", "--"),
]:
    b_line = t_grid / (s_val * 8192.0)
    ax1.plot(t_grid / 1e9, b_line, ls, color=col, lw=1.35, alpha=0.85)
    if s_val == 16384:
        ax1.text(13.5, 13.5e9 / (s_val * 8192) * 0.42, lbl, fontsize=7.5, color=col, fontweight="bold", rotation=31)
    elif s_val == 300000:
        ax1.text(1050, 1050e9 / (s_val * 8192) * 0.56, lbl, fontsize=7.6, color=col, fontweight="bold", rotation=31)
    elif s_val == 65536:
        ax1.text(430, 430e9 / (s_val * 8192) * 1.25, lbl, fontsize=7.4, color="#444444", fontweight="bold", rotation=31)

rect_629 = patches.Rectangle(
    (1.2, 16), 14.0 - 1.2, 64 - 16,
    facecolor="#1b9e77", alpha=0.18, edgecolor="#1b9e77", lw=1.4,
    label="#629 calibration box (1.2–14B, B = 16–64)",
)
ax1.add_patch(rect_629)

for c, bl, col, wt, wb in zip(budgets, blabels, bcolors, win_t_b, win_b):
    runs = raws_by_c[c]
    ts = [r["spec"]["total_steps"] * r["spec"]["global_batch_size"] * 8192 / 1e9 for r in runs]
    bs = [r["spec"]["global_batch_size"] for r in runs]
    ax1.scatter(ts, bs, s=26, color=col, alpha=0.55, zorder=3)
    ax1.scatter([wt], [wb], s=95, marker="*", color=col, edgecolor="black", lw=0.7, zorder=5)

ax1.scatter([], [], s=35, color="#555555", alpha=0.65, label="#643 IsoFLOP runs (★ = discrete budget min)")
key_x, key_y = 0.03, 0.94
ax1.text(key_x, key_y, "Budget colors:", transform=ax1.transAxes, fontsize=7.2, fontweight="bold", color="#333333", va="center")
for idx, (bl, col) in enumerate(zip(blabels, bcolors)):
    ax1.scatter([key_x + 0.19 + idx * 0.115], [key_y], s=26, color=col, transform=ax1.transAxes, zorder=8, clip_on=False)
    ax1.text(key_x + 0.21 + idx * 0.115, key_y, bl, transform=ax1.transAxes, fontsize=7.0, color="#333333", va="center")

ax1.scatter(
    [4017], [32768], s=130, marker="X", color="#d62728", edgecolor="black", lw=1.0, zorder=7,
    label="Naive #629 rule at 1e22 (B = 32k, 15.0k steps)",
)
hero_box = patches.Rectangle(
    (3000, 1024), 2500, 3072,
    facecolor="#1b9e77", alpha=0.22, edgecolor="#0f6b50", lw=1.6, hatch="//",
    label="Target 1e22 hero run (B = 1k–4k, 120k–480k steps)",
)
ax1.add_patch(hero_box)
ax1.annotate(
    "~10–40× more steps vs 12k\n(8–32× smaller batch size than\nconstant-step rule)",
    xy=(4017, 2200), xytext=(32, 4200),
    fontsize=7.6, fontweight="bold", color="#0f6b50",
    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#0f6b50", alpha=0.94),
    arrowprops=dict(arrowstyle="->", color="#0f6b50", lw=1.2),
)

ax1.set_xscale("log")
ax1.set_yscale("log", base=2)
ax1.set_xlim(0.55, 11500)
ax1.set_ylim(12, 130000)
ax1.set_xticks([1, 10, 100, 1000, 10000])
ax1.set_xticklabels(["1B", "10B", "100B", "1T", "10T"])
ax1.set_yticks([16, 64, 256, 1024, 4096, 16384, 65536])
ax1.set_yticklabels(["16", "64", "256", "1k", "4k", "16k", "65k"])
ax1.set_xlabel("Training Tokens T (log scale)")
ax1.set_ylabel("Global Batch Size B (8,192-tok seqs, log₂ scale)")
ax1.set_title("A. IsoFLOP Sweeps and Hero Runs Occupy Different Regimes")
ax1.legend(loc="lower right", fontsize=7.2, framealpha=0.94)

ax2.axis("off")
ax2.set_title("B. What IsoFLOPs Cover vs Blind Spots for a 1e22 Hero Run", pad=8)

rows_mm = [
    ("Optimal width d* & tokens D*", "COVERED", "#1b9e77", "Widths divisible by 128 predicted 1e20 within +2.0%"),
    ("Validation homology bias", "IN PROGRESS", "#377eb8", "3-domain balanced metrics (#648/#649); no dataset rebuild"),
    ("Long-horizon LR(T, B, d)", "BLIND SPOT", "#d62728", "Steps jump ~25× (12k → 300k); exponent errors compound"),
    ("Critical batch size B_crit(T)", "BLIND SPOT", "#d62728", "Constant-step rule hits B = 32k (268M tokens/step)"),
    ("Adam β₂ at large batch (B ≥ 512)", "BLIND SPOT", "#d62728", "IsoFLOPs clamped at untested 0.80 (3-step memory)"),
    ("Width invariance (d = 384–1280)", "PARTIAL", "#e69f00", "Tested at small B; Marin #7856 saw d^-0.345"),
    ("WSD cooldown vs WSM hero tail", "PAIRED (#647)", "#1b9e77", "Linear WSD ↔ mean WSM merged (#647); verify at B ≥ 512"),
    ("Wide-model spikes (d ≥ 1024)", "WATCH ITEM", "#e69f00", "d=1024 hit 204 RMS; d=1280 hit 553 RMS & 19 dead experts"),
    ("Logit rounding (logsumexp_sq)", "LOW RISK", "#1b9e77", "1e22 tail ~8.1 (safe); fp32 lm_head removes spike noise"),
]
y0 = 0.94
dy = 0.105
for i, (name, status, col, note) in enumerate(rows_mm):
    y = y0 - i * dy
    ax2.text(0.01, y, name, fontsize=8.2, fontweight="bold", va="center", ha="left", color="#222222", transform=ax2.transAxes)
    ax2.text(
        0.59, y, status, fontsize=7.1, fontweight="bold", va="center", ha="center", color="white",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=col, edgecolor="none"), transform=ax2.transAxes,
    )
    ax2.text(0.01, y - 0.041, note, fontsize=7.3, va="center", ha="left", color="#555555", transform=ax2.transAxes)
    if i < len(rows_mm) - 1:
        ax2.plot([0.01, 0.99], [y - 0.064, y - 0.064], color="#e5e5e5", lw=0.8, transform=ax2.transAxes)

fig.suptitle("Figure 1. IsoFLOP Sweeps vs a 1e22 Hero Run", fontsize=11.6, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.94])
save_both(fig, "fig1_hero_vs_isoflops_map")


# ==============================================================================
# NEW FIGURE 2: Validation Metrics — Homology Bend & Biological Domain Mapping
# ==============================================================================
fig = plt.figure(figsize=(13.8, 5.2), dpi=180)
outer = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.48], wspace=0.34)
axA = fig.add_subplot(outer[0, 0])
innerB = outer[0, 1].subgridspec(1, 2, width_ratios=[1.12, 0.48], wspace=0.26)
axB1 = fig.add_subplot(innerB[0, 0])
axB2 = fig.add_subplot(innerB[0, 1])

# Panel A: Exact #643 d % 128 == 0 budget-min trajectories (1e18 to 1e20)
c_128, prim_128, hom_128, nov_128 = [], [], [], []
for c in sorted(raws_by_c):
    if c < 9e17:
        continue
    runs_128 = [r for r in raws_by_c[c] if r["spec"]["hidden_size"] % 128 == 0]
    br = min(runs_128, key=lambda x: x["primary_loss"])
    vw = br["metrics_summary"]["val_wsm"]
    h = br["primary_horizon"]
    sub = vw.get(h) if isinstance(vw, dict) and isinstance(vw.get(h), dict) else next(iter(vw.values()))
    hom = sub.get("tier/homologous/loss") or sub.get(f"val_wsm/{h}/tier/homologous/loss")
    nov = sub.get("tier/novel/loss") or sub.get(f"val_wsm/{h}/tier/novel/loss")
    c_128.append(c)
    prim_128.append(br["primary_loss"])
    hom_128.append(hom)
    nov_128.append(nov)

c_arr = np.array(c_128)
logc = np.log10(c_arr)
d_prim = (np.array(prim_128) - prim_128[0]) * 1000.0
d_hom = (np.array(hom_128) - hom_128[0]) * 1000.0
d_nov = (np.array(nov_128) - nov_128[0]) * 1000.0

# Fit log-linear trends on 1e18 to 1e19 (first 3 points) and extrapolate to 1e20
c_ext = np.logspace(18, 20, 200)
logc_ext = np.log10(c_ext)
m_nov, b_nov = np.polyfit(logc[:3], d_nov[:3], 1)
m_prim, b_prim = np.polyfit(logc[:3], d_prim[:3], 1)
m_hom, b_hom = np.polyfit(logc[:3], d_hom[:3], 1)

axA.plot(c_ext, m_nov * logc_ext + b_nov, color="#1b9e77", ls="--", lw=1.4, alpha=0.85, zorder=2)
axA.plot(c_ext, m_prim * logc_ext + b_prim, color="#d95f02", ls="--", lw=1.3, alpha=0.75, zorder=2)
axA.plot(c_arr, d_nov, "-o", color="#1b9e77", lw=2.3, ms=6.8, zorder=4, label="tier/novel (<70% id; 5.3% of bases)")
axA.plot(c_arr, d_prim, "-s", color="#d95f02", lw=2.2, ms=6.3, zorder=4, label="primary val/loss (94.7% homologous)")
axA.plot(c_arr, d_hom, "-^", color="#d62728", lw=1.7, ms=5.8, alpha=0.82, zorder=3, label="tier/homologous (>=70% id)")

# Shade superlinear excess on primary vs 1e18-1e19 trend
pred_prim_1e20 = m_prim * 20.0 + b_prim
pred_nov_1e20 = m_nov * 20.0 + b_nov
axA.fill_between(
    c_arr[2:], m_prim * logc[2:] + b_prim, d_prim[2:],
    color="#d95f02", alpha=0.13, zorder=1,
)
axA.annotate(
    f"Novel stays linear\n({d_nov[-1] - pred_nov_1e20:+.1f} mnat vs 1e18-1e19 fit)",
    xy=(1e20, d_nov[-1]), xytext=(2.4e19, -9),
    fontsize=7.2, fontweight="bold", color="#0f6b50",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#1b9e77", alpha=0.94),
    arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.1),
    ha="center",
)
axA.annotate(
    f"Homology bends primary down\n({d_prim[-1] - pred_prim_1e20:+.1f} mnat below 1e18-1e19 fit)",
    xy=(1e20, d_prim[-1]), xytext=(6.2e18, -86),
    fontsize=7.2, fontweight="bold", color="#b34400",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#d95f02", alpha=0.94),
    arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.1),
    ha="center",
)

axA.set_xscale("log")
axA.set_xticks([1e18, 3e18, 1e19, 3e19, 1e20])
axA.set_xticklabels(["1e18", "3e18", "1e19", "3e19", "1e20"])
axA.set_xlim(7.5e17, 1.45e20)
axA.set_ylim(-118, 8)
axA.set_xlabel("Compute Budget C (FLOPs, #643 d % 128 == 0 minima)")
axA.set_ylabel("Validation Loss Change from 1e18 (mnat)")
axA.set_title("A. Homology Bends Primary Loss; Novel Scales Linearly")
axA.legend(loc="lower left", fontsize=7.0, framealpha=0.94)

# Panel B1: Raw 10:1 Novel Shares & Coverage Across All 9 OG2 Strata (grouped by biological domain)
audit = json.load(open("/tmp/og2_val_strata_audit.json"))
tot_nov_w10 = sum(v["nov_w10"] for v in audit.values())

c_prok, c_euk, c_vir = "#377eb8", "#ff7f0e", "#984ea3"
strata_order = [
    # (key, display, domain, color, highlight_rare)
    ("imgvr_untagged", "imgvr_untagged", "Viruses", c_vir, False),
    ("mrna", "mrna", "Eukaryotes", c_euk, False),
    ("ncrna", "ncrna", "Eukaryotes", c_euk, False),
    ("eukaryotic_genic_windows", "eukaryotic_genic", "Eukaryotes", c_euk, False),
    ("mrna_splice_promoter", "mrna_splice_prom", "Eukaryotes", c_euk, False),
    ("promoters", "promoters", "Eukaryotes", c_euk, True),
    ("organelle", "organelle", "Eukaryotes", c_euk, True),
    ("metagenomes", "metagenomes", "Prokaryotes", c_prok, False),
    ("gtdb_v220_imgpr", "gtdb_v220_imgpr", "Prokaryotes", c_prok, True),
]
# Add slight visual gaps between domain groups
y_pos = [9.4, 7.8, 6.9, 6.0, 5.1, 4.2, 3.3, 1.7, 0.8]
for y, (sk, lbl, dom, col, rare) in zip(y_pos, strata_order):
    r = audit[sk]
    pct = 100.0 * r["nov_w10"] / tot_nov_w10
    nwin = r["nov_win"]
    axB1.barh(y, max(pct, 0.25), height=0.68, color=col, alpha=0.86, edgecolor="black", lw=0.55, zorder=3)
    if rare:
        txt = f"{pct:.1f}% ({nwin} win, sparse)" if pct >= 0.1 else f"<0.1% ({nwin} win, 42 tok)"
        tcol = "#c01818"
        fw = "bold"
    else:
        txt = f"{pct:.1f}% ({nwin:,} win)"
        tcol = "#222222"
        fw = "normal"
    axB1.text(max(pct, 0.25) + 0.8, y, txt, va="center", ha="left", fontsize=7.0, fontweight=fw, color=tcol, zorder=5)

# Domain group headers / separators
axB1.axhline(8.6, color="#bbbbbb", ls=":", lw=0.9)
axB1.axhline(2.5, color="#bbbbbb", ls=":", lw=0.9)
axB1.text(56.5, 9.4, "Viruses\n(35.6%)", ha="right", va="center", fontsize=7.2, fontweight="bold", color=c_vir)
axB1.text(56.5, 5.55, "Eukaryotes\n(46.7%)", ha="right", va="center", fontsize=7.2, fontweight="bold", color="#c65c00")
axB1.text(56.5, 1.25, "Prokaryotes\n(17.8%)", ha="right", va="center", fontsize=7.2, fontweight="bold", color="#1f5c96")

axB1.set_yticks(y_pos)
axB1.set_yticklabels([x[1] for x in strata_order], fontsize=7.5)
axB1.set_xlim(0, 58)
axB1.set_ylim(0.1, 10.2)
axB1.set_xlabel("Raw 10:1 Novel Base Share (%)")
axB1.set_title("B. 9 OG2 Strata: Skew & Rare-Stratum Starvation")
axB1.grid(True, axis="x", alpha=0.25)
axB1.grid(False, axis="y")

# Panel B2: Raw Pooled Novel vs Stage 1 Domain-Balanced (1/3 each)
raw_doms = [17.78, 46.67, 35.55]  # Prok, Euk, Vir
raw_lbls = ["17.8%", "46.7%", "35.6%"]
bal_doms = [33.33, 33.33, 33.33]
dom_names = ["Prokaryotes", "Eukaryotes", "Viruses"]
dom_cols = [c_prok, c_euk, c_vir]
dom_toks = ["156k tok", "426k tok", "311k tok"]

x_b = [0.0, 1.0]
bw = 0.50
bot_r, bot_b = 0.0, 0.0
for name, col, rv, rlbl, bv, tstr in zip(dom_names, dom_cols, raw_doms, raw_lbls, bal_doms, dom_toks):
    axB2.bar(x_b[0], rv, bottom=bot_r, width=bw, color=col, alpha=0.86, edgecolor="white", lw=1.2, zorder=3)
    axB2.bar(x_b[1], bv, bottom=bot_b, width=bw, color=col, alpha=0.86, edgecolor="white", lw=1.2, zorder=3)
    axB2.text(x_b[0], bot_r + rv / 2, rlbl, ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=5)
    axB2.text(x_b[1], bot_b + bv / 2, f"33.3%\n({tstr})", ha="center", va="center", fontsize=6.9, fontweight="bold", color="white", zorder=5)
    # Connector dashed lines at segment boundaries
    if bot_r > 0:
        axB2.plot([x_b[0] + bw / 2, x_b[1] - bw / 2], [bot_r, bot_b], color="#666666", ls="--", lw=0.8, alpha=0.7)
    bot_r += rv
    bot_b += bv

axB2.set_xticks(x_b)
axB2.set_xticklabels(["Raw\nNovel", "Domain\nBalanced"], fontsize=8.0, fontweight="bold")
axB2.set_xlim(-0.42, 1.42)
axB2.set_ylim(0, 106)
axB2.set_ylabel("Novel Weight Share (%)")
axB2.set_title("C. Domain Balance")
axB2.grid(False)

fig.suptitle("Figure 2. Validation Metrics: Homology Bend and Biological Domain Balance", fontsize=11.5, fontweight="bold", y=0.985)
fig.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.13)
save_both(fig, "fig2_validation_metrics")


# ==============================================================================
# FIGURE 4: Adam β₂ Half-Life Extrapolation Cliff (De-duplicated from #643 Fig 2A)
# ==============================================================================
fig, (axA, axB) = plt.subplots(
    1, 2, figsize=(12.8, 4.9), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]}
)

b_grid = np.logspace(np.log10(16), np.log10(8192), 400)
b2_cur = np.clip(0.9738 ** (b_grid / 32.0), 0.80, 0.9999)
b2_delphi = np.clip(0.9999 ** (b_grid / 32.0), 0.90, 0.9999)
b2_ref_floor = np.clip(0.9738 ** (b_grid / 32.0), 0.9483, 0.9999)

hl_cur = -np.log(2.0) / np.log(b2_cur)
hl_delphi = -np.log(2.0) / np.log(b2_delphi)
hl_ref = -np.log(2.0) / np.log(b2_ref_floor)

axA.axvspan(16, 64, color="#1b9e77", alpha=0.14, label="#629 tested range (B = 16–64 → β₂ floor ≈ 0.95)")
axA.axvspan(256, 8192, color="#d62728", alpha=0.07, label="Untested extrapolation cliff (B ≥ 256 → β₂ ≤ 0.81)")
axA.plot(b_grid, hl_delphi, ":", color="#984ea3", lw=1.7, label="Marin AdamH 0.9999^(B/32) (too slow for router/1D Adam)")
axA.plot(b_grid, hl_ref, "--", color="#1b9e77", lw=1.9, label="Holding #629's tested floor (β₂ ≈ 0.95 → 13-step memory)")
axA.plot(b_grid, hl_cur, "-", color="#d62728", lw=2.5, label="Active #629 rule: clip(0.9738^(B/32), 0.80)")

for g, bval, txt, (dx, dy) in [
    (64, 0.9483, "3e17 min\n(edge of #629)", (-2, -28)),
    (128, 0.8992, "1e18/3e18\nmin", (-4, -27)),
    (512, 0.80, "1e19 min", (-8, 18)),
    (1024, 0.80, "3e19 min", (0, -21)),
    (2048, 0.80, "1e20 min (B = 2k;\n6/7 clamped, 7/7 ≤ 0.81)", (14, 20)),
]:
    hl = -math.log(2) / math.log(bval)
    axA.plot(g, hl, "o", color="#d62728", ms=7.0, markeredgecolor="black", markeredgewidth=0.9, zorder=6)
    axA.annotate(
        txt, (g, hl), xytext=(dx, dy), textcoords="offset points", ha="center",
        fontsize=7.3, fontweight="bold", color="#7a1212",
        arrowprops=dict(arrowstyle="->", color="#7a1212", lw=0.8, alpha=0.75),
    )

axA.set_xscale("log", base=2)
axA.set_yscale("log")
axA.set_xticks([16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192])
axA.set_xticklabels(["16", "32", "64", "128", "256", "512", "1k", "2k", "4k", "8k"], fontsize=8.4)
axA.set_yticks([3, 5, 10, 25, 50, 100, 500, 2000])
axA.yaxis.set_major_formatter(ticker.FormatStrFormatter("%d"))
axA.yaxis.set_minor_formatter(ticker.NullFormatter())
axA.set_xlim(14, 9500)
axA.set_ylim(1.4, 3500)
axA.set_xlabel("Global Batch Size B (8,192-tok seqs, log₂ scale)")
axA.set_ylabel("Adam Second-Moment Half-Life  −ln(2)/ln(β₂)  (steps)")
axA.set_title("A. Leaving #629's Tested Floor (0.95) Drops Memory to 3.1 Steps")
axA.legend(loc="upper right", fontsize=7.2, framealpha=0.94)

pct_clamp = [100.0 * sum(1 for r in raws_by_c[c] if r["spec"]["beta2"] <= 0.8001) / len(raws_by_c[c]) for c in budgets]
pct_cliff = [100.0 * sum(1 for r in raws_by_c[c] if r["spec"]["beta2"] <= 0.81) / len(raws_by_c[c]) for c in budgets]
xb = np.arange(len(budgets))
axB.bar(xb - 0.18, pct_clamp, width=0.34, color="#d62728", alpha=0.88, label="Clamped β₂ = 0.80 (B ≥ 512)")
axB.bar(xb + 0.18, pct_cliff, width=0.34, color="#ff7f0e", alpha=0.78, label="Cliff β₂ ≤ 0.81 (B ≥ 256)")
for i, (vc, vf) in enumerate(zip(pct_clamp, pct_cliff)):
    axB.text(i - 0.18, vc + 2.5, f"{vc:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#9e1b1b")
    axB.text(i + 0.18, vf + 2.5, f"{vf:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#8c3b00")
axB.set_xticks(xb)
axB.set_xticklabels(blabels, fontsize=8.6)
axB.set_ylim(0, 124)
axB.set_xlabel("Compute Budget (FLOPs)")
axB.set_ylabel("Share of #643 Widths (%)")
axB.set_title("B. #643 Grid Share Sitting in the Untested β₂ ≤ 0.81 Cliff")
axB.legend(loc="upper left", fontsize=7.5, framealpha=0.94)

fig.suptitle("Figure 4. Adam β₂ Half-Life Extrapolation Cliff Past #629's Tested Floor", fontsize=11.4, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.94])
save_both(fig, "fig2_beta2_cliff")


# ==============================================================================
# FIGURE 3: Critical Batch Size (Compute-Steps Tradeoff + 1e22 Overshoot)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(12.8, 5.0), dpi=180, gridspec_kw={"width_ratios": [1.0, 1.15]}
)

# Panel A: McCandlish et al. compute vs steps Pareto tradeoff around B_crit
ratio = np.logspace(np.log10(0.125), np.log10(8.0), 300)
rel_compute = 1.0 + ratio
rel_steps = 1.0 + 1.0 / ratio

ax1.axvspan(0.125, 1.0, color="#1b9e77", alpha=0.10, label="Sample-efficient regime (B ≤ B_crit)")
ax1.axvspan(1.0, 8.0, color="#d62728", alpha=0.08, label="Diminishing-returns regime (B > B_crit)")
ax1.plot(ratio, rel_compute, "-", color="#d62728", lw=2.4, label="Relative compute to target loss: 1 + B / B_crit")
ax1.plot(ratio, rel_steps, "--", color="#377eb8", lw=2.2, label="Relative optimizer steps: 1 + B_crit / B")
ax1.axvline(1.0, color="#333333", ls=":", lw=1.3)
ax1.scatter([1.0], [2.0], s=85, color="#333333", edgecolor="white", lw=1.0, zorder=6)
ax1.annotate(
    "Pareto knee at B = B_crit\n(2× min steps, 2× min compute)",
    xy=(1.0, 2.0), xytext=(1.35, 3.25),
    fontsize=7.6, fontweight="bold", color="#222222",
    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#555555", alpha=0.94),
    arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
)
ax1.annotate(
    "Past B_crit: steps barely drop\nwhile compute cost grows linearly",
    xy=(4.3, 5.3), xytext=(1.35, 6.25),
    fontsize=7.5, fontweight="bold", color="#9e1b1b",
    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#d62728", alpha=0.92),
    arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
)

ax1.set_xscale("log", base=2)
ax1.set_xlim(0.125, 8.0)
ax1.set_ylim(0.7, 9.6)
ax1.set_xticks([0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
ax1.set_xticklabels(["0.125×", "0.25×", "0.5×", "1×\n(B_crit)", "2×", "4×", "8×"])
ax1.set_yticks([1, 2, 3, 5, 7, 9])
ax1.set_yticklabels(["1×", "2×", "3×", "5×", "7×", "9×"])
ax1.set_xlabel("Global Batch Size Relative to Critical Batch Size  (B / B_crit)")
ax1.set_ylabel("Multiplier Relative to Minimum (Steps or Compute)")
ax1.set_title("A. Why Overshooting B_crit Wastes Compute")
ax1.legend(loc="upper center", fontsize=7.0, framealpha=0.94)

# Panel B: Constant-step B ∝ T overshooting sublinear B_crit(T)
t_b = np.logspace(np.log10(3.5), np.log10(6000), 300)
b_const14 = np.maximum(32.0, 2 ** np.ceil(np.log2(t_b * 1e9 / (16384.0 * 8192.0))))
b_crit_lo = 512.0 * (t_b / 41.2) ** 0.35
b_crit_hi = 1024.0 * (t_b / 41.2) ** 0.50

ax2.fill_between(t_b, b_crit_lo, b_crit_hi, color="#1b9e77", alpha=0.20, label="Expected sublinear B_crit(T) ∝ T^(0.35–0.50)")
ax2.plot(t_b, b_const14, "-", color="#d62728", lw=2.0, label="Active #629 rule: pow2_ceil(T / 2¹⁴·8192) [B ∝ T]")
ax2.axhspan(1024, 4096, color="#377eb8", alpha=0.10, label="Practical 256–1024 H100 saturation band (1k–4k)")
ax2.scatter(win_t_b, win_b, s=50, color="#333333", zorder=6, label="#643 discrete budget minima (3e17–1e20)")
ax2.scatter([4017], [32768], s=120, marker="X", color="#d62728", edgecolor="black", lw=0.9, zorder=7)
ax2.annotate(
    "1e22 naive: B = 32,768\n(268M tok/step, 15.0k steps)",
    xy=(4017, 32768), xytext=(75, 22000),
    fontsize=7.6, fontweight="bold", color="#7a1212",
    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#d62728", alpha=0.92),
    arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.1),
)
ax2.set_xscale("log")
ax2.set_yscale("log", base=2)
ax2.set_xlim(3, 7500)
ax2.set_ylim(16, 130000)
ax2.set_xticks([10, 100, 1000, 5000])
ax2.set_xticklabels(["10B", "100B", "1T", "5T"])
ax2.set_yticks([32, 128, 512, 2048, 8192, 32768, 65536])
ax2.set_yticklabels(["32", "128", "512", "2k", "8k", "32k", "65k"])
ax2.set_xlabel("Training Tokens T (log scale)")
ax2.set_ylabel("Global Batch Size B (log₂ scale)")
ax2.set_title("B. Constant-Step B ∝ T Overshoots Critical Batch Size at 1e22")
ax2.legend(loc="lower right", fontsize=7.1, framealpha=0.94)

fig.suptitle("Figure 5. Critical Batch Size Growth vs Constant-Step Batch Scaling", fontsize=11.4, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.94])
save_both(fig, "fig3_critical_batch_size")


# ==============================================================================
# FIGURE 4: Batch-Size Rounding (Step Sawtooth vs GPU-Gang Divisibility)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(12.8, 4.9), dpi=180, gridspec_kw={"width_ratios": [1.18, 1.0]}
)


def ceil_grid(x, grid):
    idx = np.searchsorted(grid, x, side="left")
    idx = np.clip(idx, 0, len(grid) - 1)
    return grid[idx]


pow2_grid = np.array([2**k for k in range(5, 16)], dtype=float)
half_oct_grid = np.array(sorted({int(m * (2**k)) for k in range(5, 15) for m in (1.0, 1.5) if int(m * (2**k)) >= 32}), dtype=float)
qtr_oct_grid = np.array(sorted({int(m * (2**k)) for k in range(5, 15) for m in (1.0, 1.25, 1.5, 1.75) if int(m * (2**k)) >= 32}), dtype=float)

t_sweep = np.logspace(np.log10(20e9), np.log10(360e9), 800)
b_exact = t_sweep / (16384.0 * 8192.0)

b_pow2 = ceil_grid(b_exact, pow2_grid)
b_qtr = ceil_grid(b_exact, qtr_oct_grid)
b_m32 = np.maximum(32.0, np.ceil(b_exact / 32.0) * 32.0)

s_pow2 = t_sweep / (b_pow2 * 8192.0) / 1000.0
s_qtr = t_sweep / (b_qtr * 8192.0) / 1000.0
s_m32 = t_sweep / (b_m32 * 8192.0) / 1000.0

ax1.axhspan(7.4, 9.6, color="#d62728", alpha=0.09, label="Low-step dip zone (<9.6k steps; #643 Fig 4 outliers)")
ax1.plot(t_sweep / 1e9, s_pow2, "-", color="#d62728", lw=2.0, label="pow2_ceil (current): 2.0× jumps, dips to 8.2k")
ax1.plot(t_sweep / 1e9, s_qtr, "-", color="#1b9e77", lw=2.1, label="Quarter-octave {1, 1.25, 1.5, 1.75}·2^k: 13.1k–16.4k")
ax1.plot(t_sweep / 1e9, s_m32, "--", color="#377eb8", lw=1.6, alpha=0.85, label="Raw mult32 (32·k): nearly flat, breaks ≥64 GPUs")

ax1.set_xscale("log")
ax1.set_xlim(20, 360)
ax1.set_ylim(7.4, 17.6)
ax1.set_xticks([20, 40, 80, 160, 320])
ax1.set_xticklabels(["20B", "40B", "80B", "160B", "320B"])
ax1.xaxis.set_minor_formatter(ticker.NullFormatter())
ax1.set_yticks([8, 10, 12, 14, 16])
ax1.set_yticklabels(["8k", "10k", "12k", "14k", "16k"])
ax1.set_xlabel("Training Tokens T Across a 3e19-Scale Width Sweep (log scale)")
ax1.set_ylabel("Realized Training Steps (thousands)")
ax1.set_title("A. Step-Count Sawtooth by Batch-Rounding Grid")
ax1.legend(loc="lower right", fontsize=7.0, framealpha=0.95)

# Panel B: Divisibility matrix across GPU gang sizes for large-scale batches B in [512, 4096]
gpu_counts = [8, 16, 32, 64, 128, 256, 512]
grids_eval = [
    ("pow2_ceil\n(2.0× jump)", [int(x) for x in pow2_grid if 512 <= x <= 4096]),
    ("Half-octave\n{1, 1.5}·2^k\n(1.5× jump)", [int(x) for x in half_oct_grid if 512 <= x <= 4096]),
    ("Quarter-octave\n{1..1.75}·2^k\n(1.25× jump)", [int(x) for x in qtr_oct_grid if 512 <= x <= 4096]),
    ("Raw mult32\n(32·k)", list(range(512, 4097, 32))),
]
mat = np.zeros((len(grids_eval), len(gpu_counts)))
for i, (_, vals) in enumerate(grids_eval):
    for j, g in enumerate(gpu_counts):
        mat[i, j] = 100.0 * sum(1 for v in vals if v % g == 0) / len(vals)

ax2.grid(False)
im = ax2.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
for i in range(len(grids_eval)):
    for j in range(len(gpu_counts)):
        val = mat[i, j]
        txt_col = "white" if val < 35 or val > 85 else "#222222"
        ax2.text(j, i, f"{val:.0f}%", ha="center", va="center", fontsize=8.2, fontweight="bold", color=txt_col)

ax2.set_xticks(np.arange(len(gpu_counts)))
ax2.set_xticklabels([str(g) for g in gpu_counts], fontsize=8.4)
ax2.set_yticks(np.arange(len(grids_eval)))
ax2.set_yticklabels([g[0] for g in grids_eval], fontsize=7.8)
ax2.set_xlabel("Data-Parallel GPU Count")
ax2.set_title("B. Share of Large Batches (B = 512–4,096) Divisible by GPU Count")
for spine in ax2.spines.values():
    spine.set_visible(True)
    spine.set_color("#cccccc")

fig.suptitle("Figure 6. Batch-Size Rounding: Smoothing the Sawtooth Without Breaking Large GPU Gangs", fontsize=11.3, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.94])
save_both(fig, "fig4_batch_rounding")


# ==============================================================================
# FIGURE 5: Implied LR Error from #643 Fig 2B Extrapolated to 1e22 + Loss Regret
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(12.8, 5.0), dpi=180, gridspec_kw={"width_ratios": [1.14, 1.0]}
)

# Panel A: Extrapolate #643 Fig 2B's 3 fixed-d=512 sweep minima (4.1B, 12.3B, 41.2B) to 1e22 (4T)
fig2b_t = np.array([4.12, 12.35, 41.15])
fig2b_m = np.array([0.96, 1.31, 1.46])
fig2b_lo = np.array([0.76, 1.00, 1.20])
fig2b_hi = np.array([1.21, 1.72, 1.77])

# Power-law fit through the 3 #643 Fig 2B points: mult(T) = c * T^delta_p
dp_fit, b_fit = np.polyfit(np.log(fig2b_t), np.log(fig2b_m), 1)
p_fit = -0.5 + dp_fit

t_ext = np.logspace(np.log10(3.5), np.log10(5200), 300)
mult_base = np.ones_like(t_ext)
mult_fit = np.exp(b_fit) * (t_ext ** dp_fit)
mult_mochi = (t_ext / 3.5) ** (0.50 - 0.346)
mult_delphi = (t_ext / 3.5) ** (0.50 - 0.30)
mult_mochi_d1536 = mult_mochi * (1536.0 / 512.0) ** (-0.345)
mult_mochi_d2048 = mult_mochi * (2048.0 / 512.0) ** (-0.345)

ax1.plot(t_ext, mult_base, "-", color="#d62728", lw=2.0, label="Active #629 T⁻⁰·⁵ (1.0× baseline)")
ax1.plot(t_ext, mult_fit, "-", color="#e69f00", lw=2.2, label=f"#643 Fig 3B fit (p ≈ {p_fit:.2f}, d = 512): {np.exp(b_fit) * (4000 ** dp_fit):.1f}× at 4T")
ax1.plot(t_ext, mult_delphi, "--", color="#1b9e77", lw=1.8, label="Delphi T⁻⁰·³ (d⁰): 4.1× at 4T")
ax1.plot(t_ext, mult_mochi, ":", color="#377eb8", lw=2.1, label="Marin #7856 T⁻⁰·³⁴⁶ (d = 512): 3.0× at 4T")
ax1.fill_between(
    t_ext, mult_mochi_d2048, mult_mochi_d1536, color="#377eb8", alpha=0.18,
    label="If Marin d⁻⁰·³⁴⁵ applies at d = 1536–2048 (1.8×–2.0×)",
)
ax1.errorbar(
    fig2b_t, fig2b_m,
    yerr=[fig2b_m - fig2b_lo, fig2b_hi - fig2b_m],
    fmt="o", color="#d95f02", ecolor="#d95f02", elinewidth=1.6, capsize=3.5,
    ms=6.5, markeredgecolor="black", markeredgewidth=0.7, zorder=8,
    label="#643 Fig 3B fixed d = 512 sweeps (±0.5 mnat band)",
)

ax1.axvline(4000, color="#333333", ls=":", lw=1.3)
ax1.text(3600, 4.60, "1e22 hero\n(~4T tokens)", ha="right", va="top", fontsize=7.5, fontweight="bold", color="#333333")
ax1.annotate(
    "", xy=(4000, 4.09), xytext=(4000, 1.83),
    arrowprops=dict(arrowstyle="<->", color="#7a1212", lw=1.5),
)
ax1.text(
    2650, 2.72, "1.8×–4.1× span\nat 1e22 across\ncandidate rules",
    ha="right", va="center", fontsize=7.3, fontweight="bold", color="#7a1212",
    bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#d62728", alpha=0.93),
)

ax1.set_xscale("log")
ax1.set_xlim(3.2, 5600)
ax1.set_ylim(0.55, 4.85)
ax1.set_xticks([3.5, 10, 40, 180, 1000, 4000])
ax1.set_xticklabels(["3.5B", "10B", "40B", "180B\n(1e20)", "1T", "4T\n(1e22)"])
ax1.xaxis.set_minor_formatter(ticker.NullFormatter())
ax1.set_yticks([1.0, 2.0, 3.0, 4.0])
ax1.set_yticklabels(["1×", "2×", "3×", "4×"])
ax1.set_xlabel("Training Tokens T (log scale)")
ax1.set_ylabel("Optimal LR Relative to Active #629 (T⁻⁰·⁵)")
ax1.set_title("A. Implied Exponent Error from #643 Fig 3B Extrapolated to 1e22")
ax1.legend(loc="upper left", fontsize=6.6, framealpha=0.95)

# Panel B: Measured #643 Fig 2B excess-loss curvature showing what a 2x-4x miss costs
# Raw #643 Fig 2B d=512 sweeps relative to each horizon's quadratic min
sweeps_2b = [
    ("4.1B (1e18)", 0.96, [(0.50, 3.58), (1.00, 0.00), (1.03, -0.42), (1.50, 1.58)], "#377eb8", "s"),
    ("12.3B (3e18)", 1.31, [(0.50, 6.16), (1.00, 0.41), (1.29, -0.56), (1.50, 0.02)], "#ff7f0e", "^"),
    ("41.2B (1e19)", 1.46, [(0.50, 11.14), (1.00, -1.61), (1.50, -3.98), (1.64, -3.04)], "#1b9e77", "o"),
]
r_grid = np.logspace(np.log10(0.24), np.log10(1.80), 250)
a_41 = 12.88  # exact fitted curvature at 41.2B (mnat / ln^2)
a_4 = 9.02    # exact fitted curvature at 4.1B

ax2.fill_between(
    r_grid, a_4 * (np.log(r_grid) ** 2), a_41 * (np.log(r_grid) ** 2),
    color="#1b9e77", alpha=0.14, label="Measured #643 d = 512 bowl band (4.1B–41.2B)",
)
ax2.plot(r_grid, a_41 * (np.log(r_grid) ** 2), "-", color="#1b9e77", lw=2.2, label="41.2B empirical bowl")

for lbl, opt_m, raw, col, mk in sweeps_2b:
    rx = np.log([p[0] for p in raw])
    ry = np.array([p[1] for p in raw])
    a_h, b_h, c_h = np.polyfit(rx, ry, 2)
    lmin = -b_h / (2 * a_h)
    ymin = a_h * lmin**2 + b_h * lmin + c_h
    ratios = [p[0] / np.exp(lmin) for p in raw]
    excess = [p[1] - ymin for p in raw]
    ax2.scatter(ratios, excess, s=42, marker=mk, color=col, alpha=0.72, edgecolor="black", lw=0.55, zorder=5, label=f"#643 Fig 3B sweep: {lbl}")

ax2.axvspan(0.80, 1.25, color="#1b9e77", alpha=0.10)
ax2.text(1.0, 4.6, "Flat bottom\n(±20% → <0.6 mnat)", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#0f6b50")

# Show the active #629 rule sliding up the left wall of the bowl from 1e19 -> 1e20 -> 1e22
m_19 = 1.46
m_20 = float(np.exp(b_fit) * (180.0 ** dp_fit))
m_22 = float(np.exp(b_fit) * (4000.0 ** dp_fit))
pts_active = [
    (1.0 / m_19, a_41 * (math.log(1.0 / m_19) ** 2), "Active #629 at 1e19\n(41B: ~2 mnat)", (0.64, 7.6)),
    (1.0 / m_20, a_41 * (math.log(1.0 / m_20) ** 2), "Active #629 at 1e20\n(180B: ~6 mnat)", (0.50, 11.8)),
    (1.0 / m_22, a_41 * (math.log(1.0 / m_22) ** 2), "Active #629 at 1e22\n(4T: ~15–20 mnat)", (0.43, 17.5)),
]
for rx_p, ry_p, txt_p, xy_t in pts_active:
    ax2.scatter([rx_p], [ry_p], s=92, marker="X", color="#d62728", edgecolor="black", lw=0.8, zorder=8)
    ax2.annotate(
        txt_p, xy=(rx_p, ry_p), xytext=xy_t,
        fontsize=6.9, fontweight="bold", color="#9e1b1b",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#d62728", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
    )

ax2.set_xscale("log")
ax2.set_xlim(0.23, 1.80)
ax2.set_ylim(-0.8, 23.5)
ax2.set_xticks([0.25, 0.33, 0.50, 0.70, 1.0, 1.5])
ax2.set_xticklabels(["0.25×\n(4× low)", "0.33×\n(3× low)", "0.5×", "0.7×", "1.0×\n(LR*)", "1.5×"])
ax2.xaxis.set_minor_formatter(ticker.NullFormatter())
ax2.set_xlabel("Applied LR Relative to True Optimum  (LR / LR*)")
ax2.set_ylabel("Excess Validation Loss (mnat; lower = better)")
ax2.set_title("B. Active #629 Rule Sliding Up the #643 Fig 3B Loss Bowl")
ax2.legend(loc="upper right", fontsize=6.4, framealpha=0.94)

fig.suptitle("Figure 7. Extrapolating #643 Figure 3B's Learning-Rate Error to 1e22", fontsize=11.3, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.94])
save_both(fig, "fig5_lr_extrapolation")


# ==============================================================================
# FIGURE 6: Output Logit Offset Scaling & Exact bf16 Quantization Analysis
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(12.8, 5.0), dpi=180, gridspec_kw={"width_ratios": [1.12, 1.0]}
)

cs = np.array(budgets)
lc = np.log10(cs)
lse_tail = np.array([r["metrics_summary"]["summary"]["logits/logsumexp_sq"]["last_10pct_mean"] for r in best_runs])
lse_max = np.array([r["metrics_summary"]["summary"]["logits/logsumexp_sq"]["max"] for r in best_runs])

m_t, b_t = np.polyfit(lc, np.log10(lse_tail), 1)
m_m, b_m = np.polyfit(lc, np.log10(lse_max), 1)
proj_tail_22 = 10 ** (m_t * 22 + b_t)
proj_max_22 = 10 ** (m_m * 22 + b_m)

c_ext = np.logspace(17.3, 24.5, 250)
ax1.plot(c_ext, 10 ** (m_t * np.log10(c_ext) + b_t), "--", color="#1b9e77", lw=1.8, label=f"Budget-min steady tail ∝ C^{m_t:+.3f} (1e22 ≈ {proj_tail_22:.1f})")
ax1.plot(cs, lse_tail, "o", color="#1b9e77", ms=6.8, markeredgecolor="black", lw=0.7, zorder=6)
ax1.plot(c_ext, 10 ** (m_m * np.log10(c_ext) + b_m), "--", color="#ff7f0e", lw=1.8, label=f"Budget-min transient max ∝ C^{m_m:+.3f} (1e22 ≈ {proj_max_22:.0f})")
ax1.plot(cs, lse_max, "^", color="#ff7f0e", ms=6.8, markeredgecolor="black", lw=0.7, zorder=6)

ax1.axvline(1e22, color="#333333", ls=":", lw=1.3)
ax1.text(1.4e22, 620, "1e22 hero\nscale", fontsize=7.8, fontweight="bold", color="#333333")

ax1.axhspan(1.5, 64, color="#1b9e77", alpha=0.07)
ax1.axhline(64, color="#e69f00", ls=":", lw=1.1)
ax1.text(3.2e17, 72, "M = 8 (lse²=64): bf16 ULP = 0.06 nat (~7 mnat CE err)", fontsize=7.2, color="#9a6700")
ax1.axhspan(256, 2000, color="#d62728", alpha=0.08)
ax1.axhline(256, color="#d62728", ls=":", lw=1.2)
ax1.text(3.2e17, 290, "M = 16 (lse²=256): bf16 ULP = 0.125 nat (~15 mnat CE err)", fontsize=7.2, color="#9e1b1b", fontweight="bold")

ax1.scatter([1e22], [proj_tail_22], s=90, marker="*", color="#1b9e77", edgecolor="black", lw=0.8, zorder=7)
ax1.annotate(
    f"1e22 tail ≈ {proj_tail_22:.1f}\n(M = 2.8, ULP = 0.016;\nbenign)",
    xy=(1e22, proj_tail_22), xytext=(1.2e20, 14),
    fontsize=7.5, fontweight="bold", color="#0f6b50",
    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#1b9e77", alpha=0.94),
    arrowprops=dict(arrowstyle="->", color="#0f6b50", lw=1.0),
)

ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xlim(2.2e17, 3e24)
ax1.set_ylim(2.0, 1200)
ax1.set_yticks([3, 8, 25, 64, 256, 1000])
ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter("%d"))
ax1.yaxis.set_minor_formatter(ticker.NullFormatter())
ax1.set_xlabel("Compute Budget C (FLOPs, log scale)")
ax1.set_ylabel("mean[logsumexp(logits)²]  (log scale)")
ax1.set_title("A. Tail logsumexp_sq Stays Safe Past 1e24; Startup Peaks Hit ~200–370")
ax1.legend(loc="lower right", fontsize=7.1, framealpha=0.94)

deltas = torch.tensor([0.0, -0.5, -1.2, -2.0], dtype=torch.float32)
ce_true = -torch.log_softmax(deltas, dim=-1)[0].item()
M_vals = np.logspace(np.log10(1.5), np.log10(160), 60)
rms_bf16, max_bf16 = [], []
for M in M_vals:
    rng = torch.linspace(float(M) - 0.5, float(M) + 0.5, 400).unsqueeze(1) + deltas.unsqueeze(0)
    z_q = rng.to(torch.bfloat16).float()
    l_q = -torch.log_softmax(z_q, dim=-1)[:, 0]
    err = (l_q - ce_true).abs()
    rms_bf16.append(float(torch.sqrt((err ** 2).mean()).item()) * 1000.0)
    max_bf16.append(float(err.max().item()) * 1000.0)

ax2.plot(M_vals, max_bf16, "--", color="#ff7f0e", lw=1.6, label="Worst-case token CE rounding (bf16 lm_head)")
ax2.plot(M_vals, rms_bf16, "-", color="#d62728", lw=2.3, label="RMS per-token CE rounding (bf16 lm_head)")
ax2.axhline(0.01, color="#1b9e77", lw=2.2, ls="-", label="fp32 lm_head (plotted at 0.01 floor; true <0.0001 mnat)")

for m_pt, txt, col, (dx, dy) in [
    (2.45, "1e20 tail\n(M=2.5)", "#1b9e77", (-4, 18)),
    (2.84, "1e22 proj.\ntail (M=2.8)", "#0f6b50", (20, -32)),
    (13.5, "1e20 min peak\n(M=13.5)", "#c47d00", (-34, -32)),
    (19.2, "d=1280 peak\n(M=19.2)", "#d62728", (34, -30)),
]:
    idx = int(np.argmin(np.abs(M_vals - m_pt)))
    ax2.scatter([m_pt], [rms_bf16[idx]], s=60, color=col, edgecolor="black", lw=0.7, zorder=6)
    ax2.annotate(
        txt, (m_pt, rms_bf16[idx]), xytext=(dx, dy), textcoords="offset points",
        ha="center", fontsize=7.2, fontweight="bold", color=col,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color=col, lw=0.8),
    )

ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlim(1.4, 170)
ax2.set_ylim(0.006, 450)
ax2.set_xticks([2, 4, 8, 16, 32, 64, 128])
ax2.set_xticklabels(["2", "4", "8", "16", "32", "64", "128"])
ax2.set_yticks([0.01, 0.1, 1, 10, 100])
ax2.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
ax2.set_xlabel("Logit Offset M ≈ √(logsumexp_sq)  (log scale)")
ax2.set_ylabel("Per-Token Softmax CE Rounding Error (mnat, log scale)")
ax2.set_title("B. Exact bf16 Softmax Rounding Error vs fp32 lm_head")
ax2.legend(loc="upper left", fontsize=7.1, framealpha=0.94)

fig.suptitle("Figure 3. Logit Offset Scaling and bf16 Rounding Error vs fp32 lm_head", fontsize=11.3, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.94])
save_both(fig, "fig6_logsumexp_precision")


# ==============================================================================
# FIGURE 7: Sequenced Calibration Roadmap & Compute Budget on 128 H100s
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(13.0, 5.4), dpi=180, gridspec_kw={"width_ratios": [1.45, 1.0]}
)

stages = [
    ("Stage 1: Validation Metrics\n(#648 / #649 domain eval)", 0.0, 1.0, "#7f7f7f", "0 GPU-h (~1h eng)"),
    ("Stage 2: Training Prep & Telemetry\n(fp32 lm_head, d_ff 32, #645 probe)", 1.0, 2.0, "#999999", "0 GPU-h (~2h eng; #647 done)"),
    ("Stage 3: β₂ Sweep\n(13 runs, B = 512–2k)", 3.0, 7.5, "#1b9e77", "~790 GPU-h (7.5h)"),
    ("Stage 4: Critical Batch Size\n(12 runs, d = 512, 10B–123B)", 10.5, 4.2, "#377eb8", "~450 GPU-h (4.2h)"),
    ("Stage 5: Quarter-Octave Rounding\n(6 runs, 3e19 A/B)", 14.7, 4.5, "#4daf4a", "~460 GPU-h (4.5h)"),
    ("Stage 6: LR Sweep (T & Width)\n(4 widths × 3 T × 5 LR + 4 WSM)", 19.2, 43.0, "#d95f02", "~4,650 GPU-h (43h)"),
    ("Stage 7: Attempt 3 IsoFLOPs\n(1e18–3e19 stride-64, 23 runs)", 62.2, 6.0, "#984ea3", "~620 GPU-h (6h)"),
]
y_idx = np.arange(len(stages))[::-1]
for yi, (lbl, start, dur, col, txt) in zip(y_idx, stages):
    ax1.barh(yi, dur, left=start, height=0.58, color=col, alpha=0.88, edgecolor="black", lw=0.6, zorder=4)
    ax1.text(
        start + dur + 1.4, yi, txt, va="center", ha="left", fontsize=7.4, fontweight="bold", color=col,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.90), zorder=5,
    )

ax1.axvline(68.2, color="#1b9e77", ls="--", lw=1.3, zorder=2)
ax1.text(
    70.5, 3.85, "Total:\n~68h (~2.8d)\n(~6,970 GPU-h)",
    fontsize=7.6, fontweight="bold", color="#0f6b50",
    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#1b9e77", alpha=0.92), zorder=6,
)
ax1.axvline(120.0, color="#d62728", ls=":", lw=1.5, zorder=2)
ax1.text(
    118.2, 5.55, "5-day cap\n(120h / 15.4k GPU-h)", ha="right", va="center", fontsize=7.6, fontweight="bold", color="#d62728",
    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88), zorder=6,
)

ax1.set_yticks(y_idx)
ax1.set_yticklabels([s[0] for s in stages], fontsize=7.6)
ax1.set_xlim(0, 126)
ax1.set_ylim(-0.6, 6.7)
ax1.set_xlabel("Cumulative Wall-Clock Time on 128 H100s (hours, ~85% packing)")
ax1.set_title("A. Sequenced Timeline on 128 H100s (Linear WSD)")

cats = ["Full Roadmap\n(Stages 1–7)", "5-Day Cap\n(128 H100s)"]
s3 = np.array([790, 0])
s4 = np.array([450, 0])
s5 = np.array([460, 0])
s6 = np.array([4650, 0])
s7 = np.array([620, 0])
cap_bar = np.array([0, 15360])
xb = np.arange(2)

ax2.bar(xb, s3, width=0.45, color="#1b9e77", label="Stage 3: β₂ (~790)")
ax2.bar(xb, s4, bottom=s3, width=0.45, color="#377eb8", label="Stage 4: B_crit (~450)")
ax2.bar(xb, s5, bottom=s3 + s4, width=0.45, color="#4daf4a", label="Stage 5: Rounding (~460)")
ax2.bar(xb, s6, bottom=s3 + s4 + s5, width=0.45, color="#d95f02", label="Stage 6: LR w/ Width (~4,650)")
ax2.bar(xb, s7, bottom=s3 + s4 + s5 + s6, width=0.45, color="#984ea3", label="Stage 7: Attempt 3 IsoFLOPs (~620)")
ax2.bar(xb, cap_bar, width=0.45, color="#dddddd", edgecolor="#d62728", lw=1.4, hatch="//", label="5-day budget ceiling")

for i, tot in enumerate([6970, 15360]):
    txt_b = f"{tot:,} GPU-h\n({100 * tot / 15360:.0f}% of cap)" if i == 0 else f"{tot:,} GPU-h"
    ax2.text(i, tot + 300, txt_b, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#222222")

ax2.set_xticks(xb)
ax2.set_xticklabels(cats, fontsize=8.4)
ax2.set_xlim(-0.55, 1.55)
ax2.set_ylim(0, 17800)
ax2.set_ylabel("Total Compute (H100 GPU-hours)")
ax2.set_title("B. Receipt-Anchored Compute vs 5-Day Envelope")
ax2.legend(loc="upper left", fontsize=6.9, framealpha=0.94)

fig.suptitle("Figure 8. Sequenced Calibration Roadmap: Budget and Timeline on 128 H100s", fontsize=11.4, fontweight="bold", y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.94])
save_both(fig, "fig7_scaling_roadmap")

print("Generated all 7 cleaned PNG+SVG pairs in", OUT)
