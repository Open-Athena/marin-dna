"""Generate deterministic Figure 4: Overtraining reliability, pure H100 forward throughput, and fixed-throughput tradeoffs."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "evidence" / "reference_isoflops_analysis.json"
BENCH_PATH = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "evidence" / "inference_throughput_h100.json"

BUD_KEYS = ["1e18", "3e18", "1e19", "3e19"]
BUD_VALS = {"1e18": 1e18, "3e18": 3e18, "1e19": 1e19, "3e19": 3e19}
BUD_COLS = {"1e18": "#1f78b4", "3e18": "#1b7837", "1e19": "#e68a00", "3e19": "#d95f02"}


def _linfit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    xm = sum(xs) / len(xs)
    ym = sum(ys) / len(ys)
    b = sum((x - xm) * (y - ym) for x, y in zip(xs, ys, strict=True)) / sum((x - xm) ** 2 for x in xs)
    return ym - b * xm, b


def _fit_chinchilla_novel(analysis: dict, by_d: dict[int, dict]) -> tuple[float, float, float, float, float]:
    fpts, ds, ls = [], [], []
    for bk in BUD_KEYS:
        pb = analysis["parabolas_seed2026"][bk]["val/novel_loss"]
        for w, tok, loss in zip(pb["widths"], pb["realized_tokens"], pb["losses"], strict=True):
            fpts.append(by_d[int(w)]["train_flops_per_token"] / 1e8)
            ds.append(float(tok) / 1e10)
            ls.append(float(loss))
    fpts_a = np.array(fpts)
    ds_a = np.array(ds)
    ls_a = np.array(ls)

    def obj(params: np.ndarray) -> float:
        E, logA, alpha, logB, beta = params
        pred = E + np.exp(logA) * (fpts_a ** (-alpha)) + np.exp(logB) * (ds_a ** (-beta))
        return float(np.sum((ls_a - pred) ** 2))

    best = None
    for E0 in (0.95, 1.05, 1.08):
        res = minimize(
            obj,
            [E0, math.log(0.1), 0.3, math.log(0.1), 0.2],
            bounds=[(0.5, 1.14), (-10.0, 2.0), (0.01, 1.0), (-10.0, 2.0), (0.01, 1.0)],
            method="L-BFGS-B",
        )
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    E, logA, alpha, logB, beta = [float(v) for v in best.x]
    return E, math.exp(logA), alpha, math.exp(logB), beta


def _fmt_tok(tok: float) -> str:
    if tok >= 1e12:
        v = tok / 1e12
        return f"{v:.1f}T" if v < 20.0 else f"{v:.0f}T"
    v = tok / 1e9
    return f"{v:.0f}B"


def build_figure() -> Path:
    plt.rcParams.update(
        {
            "font.size": 8.8,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "-",
            "grid.linewidth": 0.55,
            "svg.fonttype": "path",
            "svg.hashsalt": "mdna-issue-661-overtraining-v1",
        }
    )

    analysis = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    default_rows = sorted([r for r in bench["results"] if r["rule"] == "default"], key=lambda r: r["hidden_size"])
    dl80_rows = sorted([r for r in bench["results"] if r["rule"] == "dl80"], key=lambda r: r["hidden_size"])
    by_d = {int(r["hidden_size"]): r for r in default_rows}

    # All-4 val/novel_loss fits
    xs_c = [math.log10(BUD_VALS[bk]) for bk in BUD_KEYS]
    ys_d = [math.log10(analysis["parabolas_seed2026"][bk]["val/novel_loss"]["d_opt_tokens"]) for bk in BUD_KEYS]
    ys_l = [analysis["parabolas_seed2026"][bk]["val/novel_loss"]["l_opt"] for bk in BUD_KEYS]
    a_d, b_d = _linfit(xs_c, ys_d)
    a_l, b_l = _linfit(xs_c, ys_l)

    # Pooled symmetric quadratic curvature on val/novel_loss across all 33 runs
    all_log_m, all_ex = [], []
    for bk in BUD_KEYS:
        pb = analysis["parabolas_seed2026"][bk]["val/novel_loss"]
        d_opt = float(pb["d_opt_tokens"])
        l_opt = float(pb["l_opt"])
        for tok, loss in zip(pb["realized_tokens"], pb["losses"], strict=True):
            all_log_m.append(math.log10(float(tok) / d_opt))
            all_ex.append((float(loss) - l_opt) * 1e3)
    log_m_arr = np.array(all_log_m)
    ex_arr = np.array(all_ex)
    a_quad_mnat = float(np.sum(log_m_arr**2 * ex_arr) / np.sum(log_m_arr**4))  # ~20.92 mnat/dec^2
    a_quad_nats = a_quad_mnat / 1e3

    # Chinchilla parametric fit on val/novel_loss for structural uncertainty band at 1e22
    E_ch, A_ch, alpha_ch, B_ch, beta_ch = _fit_chinchilla_novel(analysis, by_d)

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(15.4, 4.95), dpi=180, gridspec_kw={"width_ratios": [1.12, 0.92, 1.24]})

    # ==========================================================================
    # PANEL A: Overtraining Cost & Empirical Reliability Horizon
    # ==========================================================================
    axA.axvspan(1.0, 2.0, color="#1b7837", alpha=0.075, zorder=0)
    axA.axvspan(2.0, 4.0, color="#e68a00", alpha=0.075, zorder=0)
    axA.axvspan(4.0, 9.5, color="#b01c1c", alpha=0.07, zorder=0)
    axA.axvline(1.0, color="#555555", ls=":", lw=0.95, zorder=1)
    axA.axvline(2.0, color="#1b7837", ls="--", lw=0.95, alpha=0.75, zorder=1)
    axA.axvline(4.0, color="#b01c1c", ls="--", lw=0.95, alpha=0.75, zorder=1)

    m_grid = np.logspace(math.log10(0.25), math.log10(8.5), 240)
    ex_quad = a_quad_mnat * (np.log10(m_grid) ** 2)

    # Chinchilla excess curve at C = 1e22 (lower bound of structural spread)
    c_u22 = 1e22 / 1e18
    du_opt22 = ((B_ch * beta_ch) / (A_ch * alpha_ch) * (c_u22**alpha_ch)) ** (1.0 / (alpha_ch + beta_ch))
    l_opt22 = E_ch + A_ch * (c_u22 ** (-alpha_ch)) * (du_opt22**alpha_ch) + B_ch * (du_opt22 ** (-beta_ch))
    du_grid = du_opt22 * m_grid
    ex_ch22 = (E_ch + A_ch * (c_u22 ** (-alpha_ch)) * (du_grid**alpha_ch) + B_ch * (du_grid ** (-beta_ch)) - l_opt22) * 1e3

    # Also 3e19 overall val/loss steepened parabola (56.9 mnat/dec^2)
    a_val_3e19 = float(analysis["parabolas_seed2026"]["3e19"]["val/loss"]["coeff_a"]) * 1e3
    ex_val_3e19 = a_val_3e19 * (np.log10(m_grid) ** 2)

    # Plot structural model spread band for M >= 1
    mask_r = m_grid >= 1.0
    axA.fill_between(
        m_grid[mask_r],
        ex_ch22[mask_r],
        ex_quad[mask_r],
        color="#0f7a5c",
        alpha=0.16,
        zorder=2,
        label="1e22 model spread (quad vs. Chinchilla)",
    )

    # Scatter all 33 measured val/novel_loss runs
    for bk in BUD_KEYS:
        pb = analysis["parabolas_seed2026"][bk]["val/novel_loss"]
        d_opt = float(pb["d_opt_tokens"])
        l_opt = float(pb["l_opt"])
        ms = [float(t) / d_opt for t in pb["realized_tokens"]]
        exs = [(float(l) - l_opt) * 1e3 for l in pb["losses"]]
        axA.scatter(ms, exs, s=26, color=BUD_COLS[bk], alpha=0.82, edgecolors="white", lw=0.45, zorder=4)

    axA.plot(m_grid, ex_quad, "-", color="#0f7a5c", lw=2.25, zorder=5, label=f"val/novel_loss pooled (~{a_quad_mnat:.1f}m/dec²)")
    axA.plot(m_grid, ex_val_3e19, "--", color="#2b2d42", lw=1.75, zorder=4, label=f"val/loss at 3e19 ({a_val_3e19:.0f}m/dec², 3× steeper)")

    # Highlight M=2x anchor
    ex_at_2 = a_quad_mnat * (math.log10(2.0) ** 2)
    axA.scatter([2.0], [ex_at_2], s=58, color="#0f7a5c", edgecolors="black", lw=1.0, zorder=6)
    axA.annotate(
        "2× tokens (~9× fixed-model)\n+1.9 mnat (~1.2× compute)\nspread ≤1.3m at 1e22",
        xy=(2.0, ex_at_2),
        xytext=(0.95, 8.5),
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        color="#0f5a44",
        bbox={"boxstyle": "round,pad=0.17", "facecolor": "#eef8f4", "edgecolor": "#0f7a5c", "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": "#0f7a5c", "lw": 1.0, "connectionstyle": "arc3,rad=0.12"},
    )

    # Zone headers at top of Panel A
    axA.text(1.41, 21.8, "Reliable\n(≤2×)", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#1b7837")
    axA.text(2.83, 21.8, "Cautionary\n(2–4×)", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#b86b00")
    axA.text(6.1, 21.8, "Unreliable\n(>4×)", ha="center", va="top", fontsize=6.4, fontweight="bold", color="#b01c1c")

    # Point out spread widening at M=6x
    axA.annotate(
        "Only 3 tiny runs\n(d=256–320);\nspread >5–11m",
        xy=(5.6, 10.5),
        xytext=(4.35, 3.0),
        ha="left",
        va="center",
        fontsize=6.1,
        color="#8a1818",
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "#fff5f5", "edgecolor": "#c0392b", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#b01c1c", "lw": 0.9},
    )

    axA.set_xscale("log")
    axA.set_xlim(0.25, 8.8)
    axA.set_ylim(-1.8, 22.8)
    axA.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    axA.set_xticklabels(["0.25×", "0.5×", "1×", "2×", "4×", "8×"], fontsize=8.0)
    axA.xaxis.set_minor_locator(ticker.NullLocator())
    axA.set_xlabel("Tokens Relative to IsoFLOP Min D*(C)  [log scale]", fontsize=8.8)
    axA.set_ylabel("Excess Loss Above IsoFLOP Min (mnat)", fontsize=8.8)
    axA.set_title("A. Overtraining Cost & Reliability Horizon", pad=30)

    # Secondary top x-axis showing fixed-model overtraining k = M^(1/(1-b_d)) for M >= 1
    axA_top = axA.twiny()
    axA_top.set_xscale("log")
    axA_top.set_xlim(axA.get_xlim())
    axA_top.spines["right"].set_visible(False)
    axA_top.spines["top"].set_color("#666666")
    axA_top.spines["top"].set_linewidth(0.75)
    top_ms = [1.0, 2.0, 4.0, 8.0]
    top_ks = [m ** (1.0 / (1.0 - b_d)) for m in top_ms]
    axA_top.set_xticks(top_ms)
    axA_top.set_xticklabels([f"{k:.0f}×" for k in top_ks], fontsize=7.2, color="#555555")
    axA_top.xaxis.set_minor_locator(ticker.NullLocator())
    axA_top.set_xlabel("Fixed-Model Overtraining k = D / D*_opt(N)", fontsize=7.2, color="#555555", labelpad=4)
    axA_top.grid(False)

    axA.legend(loc="upper left", bbox_to_anchor=(0.01, 0.83), fontsize=5.8, frameon=True, facecolor="white", edgecolor="#cccccc")

    # ==========================================================================
    # PANEL B: Pure 1x H100 Forward-Pass Inference Throughput (tok/s)
    # ==========================================================================
    ds_def = [r["hidden_size"] for r in default_rows]
    tps_def = [r["peak_full_tok_per_s"] / 1e3 for r in default_rows]
    ds_80 = [r["hidden_size"] for r in dl80_rows]
    tps_80 = [r["peak_full_tok_per_s"] / 1e3 for r in dl80_rows]

    # Subtle horizontal lines for the 3 throughput tiers carried into Panel C
    tier_specs = [
        (512, "#1f78b4", "1.54M"),
        (768, "#e68a00", "736k"),
        (1024, "#0f7a5c", "409k"),
    ]
    for td, col, _ in tier_specs:
        axB.axhline(by_d[td]["peak_full_tok_per_s"] / 1e3, color=col, ls=":", lw=0.95, alpha=0.65, zorder=1)

    axB.plot(ds_def, tps_def, "-o", color="#2b2d42", lw=1.9, markersize=4.6, markeredgecolor="white", zorder=4, label="Current L(d) rule (bf16 + Triton)")
    axB.plot(ds_80, tps_80, "D", color="#7b1fa2", markersize=5.2, markerfacecolor="white", markeredgewidth=1.4, zorder=5, label="Deeper d/L≈80 check (-11 to -20%)")

    # Highlight the 3 Pareto ridge widths (d = 512, 768, 1024) + d = 1152 cliff
    for td, col, lbl in tier_specs:
        y = by_d[td]["peak_full_tok_per_s"] / 1e3
        axB.scatter([td], [y], s=66, color=col, edgecolors="black", lw=0.95, zorder=6)

    axB.annotate(
        "d=512: 1.54M/s",
        xy=(512, by_d[512]["peak_full_tok_per_s"] / 1e3),
        xytext=(695, 2250),
        ha="left",
        va="center",
        fontsize=6.4,
        fontweight="bold",
        color="#1f78b4",
        arrowprops={"arrowstyle": "->", "color": "#1f78b4", "lw": 0.9},
    )
    axB.annotate(
        "d=768: 736k/s\n(beats d=704!)",
        xy=(768, by_d[768]["peak_full_tok_per_s"] / 1e3),
        xytext=(895, 1380),
        ha="left",
        va="center",
        fontsize=6.3,
        fontweight="bold",
        color="#b86b00",
        arrowprops={"arrowstyle": "->", "color": "#e68a00", "lw": 0.9},
    )
    axB.annotate(
        "d=1,024: 409k/s\n(1.59× faster than 1,152)",
        xy=(1024, by_d[1024]["peak_full_tok_per_s"] / 1e3),
        xytext=(1085, 760),
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        color="#0f7a5c",
        bbox={"boxstyle": "round,pad=0.14", "facecolor": "#eef8f4", "edgecolor": "#0f7a5c", "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": "#0f7a5c", "lw": 0.95},
    )
    axB.scatter([1152], [by_d[1152]["peak_full_tok_per_s"] / 1e3], s=52, color="#b01c1c", edgecolors="black", lw=0.85, zorder=6)
    axB.annotate(
        "d=1,152\n(258k/s)",
        xy=(1152, by_d[1152]["peak_full_tok_per_s"] / 1e3),
        xytext=(1005, 210),
        ha="right",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color="#b01c1c",
        arrowprops={"arrowstyle": "->", "color": "#b01c1c", "lw": 0.85},
    )

    axB.text(
        0.03,
        0.04,
        "CUDA-event pure forward pass\n(1× H100 80GB, seq=8192, no I/O;\nbackbone-only within <0.4%)",
        transform=axB.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.9,
        color="#444444",
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "#fafafa", "edgecolor": "#cccccc", "alpha": 0.94},
    )

    axB.set_yscale("log")
    axB.set_xlim(215, 1345)
    axB.set_ylim(175, 6200)
    axB.set_xticks([256, 512, 768, 1024, 1280])
    axB.set_xticklabels(["256", "512", "768", "1024", "1280"], fontsize=8.0)
    axB.set_yticks([200, 400, 700, 1000, 2000, 5000])
    axB.set_yticklabels(["200k", "400k", "700k", "1M", "2M", "5M"], fontsize=8.0)
    axB.yaxis.set_minor_locator(ticker.NullLocator())
    axB.set_xlabel("Model Width d  (d % 256 == 0 hits Tensor-Core ridges)", fontsize=8.5)
    axB.set_ylabel("Pure Forward Throughput (tok/s, 1× H100)", fontsize=8.8)
    axB.set_title("B. Measured 1× H100 Forward Throughput", pad=10)
    axB.legend(loc="upper right", fontsize=6.1, frameon=True, facecolor="white", edgecolor="#cccccc")

    # ==========================================================================
    # PANEL C: Fixed Inference-Throughput Tradeoff (Compute vs val/novel_loss + Tokens)
    # ==========================================================================
    def d_opt_fn(c: float) -> float:
        return 10.0 ** (a_d + b_d * math.log10(c))

    def l_opt_fn(c: float) -> float:
        return a_l + b_l * math.log10(c)

    c_front = np.logspace(18.7, 22.55, 200)
    l_front = [l_opt_fn(float(c)) for c in c_front]
    axC.plot(c_front, l_front, "--", color="#222222", lw=1.6, alpha=0.85, zorder=2, label="Unconstrained frontier L*(C)")
    axC.axvline(1e22, color="#666666", ls=":", lw=1.0, alpha=0.75, zorder=1)
    axC.text(9.0e21, 1.0675, "1e22 hero", ha="right", va="bottom", fontsize=6.4, fontweight="bold", color="#555555")

    # Plot 3 fixed-throughput model curves with solid (reliable <=2x), dashed (cautionary 2-4x), dotted (>4x)
    curve_defs = [
        (512, "#1f78b4", "≥1.5M tok/s (d=512, 0.63B)", [1.0, 2.0, 4.0], [(24, 3), (18, 7), (14, 8)]),
        (768, "#e68a00", "≥700k tok/s (d=768, 1.89B)", [1.0, 2.0, 3.23], [(-16, -11), (16, 8), (18, 9)]),
        (1024, "#0f7a5c", "≥400k tok/s (d=1,024, 4.61B)", [1.0, 1.367, 2.0], [(-16, -12), (-22, -11), (0, 9)]),
    ]

    for d_val, col, lbl, mark_ms, offsets in curve_defs:
        fpt = by_d[d_val]["train_flops_per_token"]
        c_opt = 10.0 ** ((a_d + math.log10(fpt)) / (1.0 - b_d))
        c_2x = 10.0 ** ((a_d + math.log10(fpt) + math.log10(2.0)) / (1.0 - b_d))
        c_4x = 10.0 ** ((a_d + math.log10(fpt) + math.log10(4.0)) / (1.0 - b_d))
        c_hi = min(c_4x * 4.0, 3.5e22)

        def eval_curve(cs: np.ndarray) -> np.ndarray:
            out = []
            for c in cs:
                D = float(c) / fpt
                M = D / d_opt_fn(float(c))
                out.append(l_opt_fn(float(c)) + a_quad_nats * (math.log10(M) ** 2))
            return np.array(out)

        # Segment 1: Reliable (M in [0.85, 2.0], clipped to <= 3.5e22)
        c1_lo = max(c_opt * 0.72, 6e18)
        c1_hi = min(c_2x, 3.5e22)
        if c1_hi > c1_lo:
            cs1 = np.logspace(math.log10(c1_lo), math.log10(c1_hi), 80)
            axC.plot(cs1, eval_curve(cs1), "-", color=col, lw=2.3, zorder=4, label=lbl)

        # Segment 2: Cautionary (M in [2.0, 4.0], clipped to <= 3.5e22)
        c2_lo = min(c_2x, 3.5e22)
        c2_hi = min(c_4x, 3.5e22)
        if c2_hi > c2_lo * 1.02:
            cs2 = np.logspace(math.log10(c2_lo), math.log10(c2_hi), 60)
            axC.plot(cs2, eval_curve(cs2), "--", color=col, lw=1.8, alpha=0.88, zorder=4)

        # Segment 3: Unreliable (M > 4.0, up to c_hi)
        if c_hi > c_4x * 1.02:
            cs3 = np.logspace(math.log10(c_4x), math.log10(c_hi), 40)
            axC.plot(cs3, eval_curve(cs3), ":", color=col, lw=1.4, alpha=0.6, zorder=3)

        # Token count milestone dots & labels
        for m_val, (ox, oy) in zip(mark_ms, offsets, strict=True):
            c_pt = 10.0 ** ((a_d + math.log10(fpt) + math.log10(m_val)) / (1.0 - b_d))
            if c_pt > 3.5e22:
                continue
            D_pt = c_pt / fpt
            L_pt = l_opt_fn(c_pt) + a_quad_nats * (math.log10(m_val) ** 2)
            mk = "*" if abs(m_val - 1.0) < 1e-3 else "o"
            msz = 72 if mk == "*" else 34
            axC.scatter([c_pt], [L_pt], s=msz, marker=mk, color=col, edgecolors="black", lw=0.7, zorder=6)
            tag = _fmt_tok(D_pt)
            if abs(m_val - 1.0) < 1e-3:
                tag = f"{tag} (1×)"
            elif abs(m_val - 2.0) < 1e-3:
                tag = f"{tag} (2×)"
            elif abs(m_val - 4.0) < 1e-3:
                tag = f"{tag} (4×)"
            else:
                tag = f"{tag}"
            axC.annotate(
                tag,
                xy=(c_pt, L_pt),
                xytext=(ox, oy),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=6.1,
                fontweight="bold",
                color=col,
            )

    # Overlay measured #662 runs for d=512 (1e19, 3e19) to anchor curves directly on real data
    for bk in ("1e19", "3e19"):
        pb = analysis["parabolas_seed2026"][bk]["val/novel_loss"]
        for w, loss in zip(pb["widths"], pb["losses"], strict=True):
            if int(w) == 512:
                axC.scatter([BUD_VALS[bk]], [float(loss)], s=38, facecolors="white", edgecolors="#1f78b4", lw=1.35, zorder=7)

    # Star for compute-optimal 1e22 d=1,152 (258k tok/s, 4.5T, 1.0830)
    axC.scatter([1e22], [l_opt_fn(1e22)], s=90, marker="*", color="#b01c1c", edgecolors="black", lw=0.8, zorder=7)
    axC.annotate(
        "1e22 hero tradeoff:\n• d=1,152: 258k/s, 4.5T (1.0830)\n• d=1,024: 409k/s, 6.2T (+0.4m!)\n• d=768: 736k/s, 14.6T (+5.4m)",
        xy=(1e22, l_opt_fn(1e22)),
        xytext=(3.2e19, 1.080),
        ha="left",
        va="center",
        fontsize=6.1,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#fdfbf7", "edgecolor": "#888888", "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9, "connectionstyle": "arc3,rad=-0.10"},
    )

    # Line style legend key at bottom-left/top-right
    style_handles = [
        Line2D([0], [0], color="#444444", lw=2.2, ls="-", label="Reliable (M ≤ 2×)"),
        Line2D([0], [0], color="#444444", lw=1.8, ls="--", label="Cautionary (2–4×)"),
        Line2D([0], [0], color="#444444", lw=1.4, ls=":", label="Unreliable (>4×)"),
        Line2D([0], [0], color="#1f78b4", marker="o", ls="none", markersize=4.8, markerfacecolor="white", markeredgewidth=1.3, label="Measured d=512 runs"),
    ]
    leg1 = axC.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white", edgecolor="#cccccc")
    axC.add_artist(leg1)
    axC.legend(handles=style_handles, loc="lower left", bbox_to_anchor=(0.01, 0.25), fontsize=5.8, frameon=True, facecolor="white", edgecolor="#dddddd")

    axC.set_xscale("log")
    axC.set_xlim(5.5e18, 4.2e22)
    axC.set_ylim(1.066, 1.167)
    axC.set_xticks([1e19, 1e20, 1e21, 1e22])
    axC.set_xticklabels(["1e19", "1e20", "1e21", "1e22"], fontsize=8.0)
    axC.xaxis.set_minor_locator(ticker.NullLocator())
    axC.set_xlabel("Training Compute C (FLOPs, log scale)", fontsize=8.8)
    axC.set_ylabel("Predicted Low-Homology Loss val/novel_loss (nats)", fontsize=8.6)
    axC.set_title("C. Fixed Inference-Throughput Tradeoff (+ Tokens)", pad=10)

    fig.suptitle(
        "Overtraining Reliability Horizon, Pure H100 Forward Throughput, and Serving-Constrained Scaling Tradeoffs",
        fontsize=11.0,
        fontweight="bold",
        y=0.978,
    )
    fig.subplots_adjust(left=0.048, right=0.988, top=0.775, bottom=0.125, wspace=0.25)

    svg_path = OUT_DIR / "fig_reference_isoflops_overtraining.svg"
    fig.savefig(svg_path, metadata={"Date": None})
    plt.close(fig)
    return svg_path


if __name__ == "__main__":
    print("Saved", build_figure())
