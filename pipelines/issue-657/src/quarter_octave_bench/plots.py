"""Deterministic 2-panel SVG results figure builder for Issue #657."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from marin_dna.models.bimamba_moe.scaling import (
    DEFAULT_BCRIT_CAP_FRACTION,
    DEFAULT_BCRIT_REF_TOKENS,
    DEFAULT_BCRIT_REF_TPB,
    DEFAULT_BCRIT_TOKENS_EXP,
    DEFAULT_MIN_BATCH_SIZE,
    DEFAULT_SEQ_LEN,
    DEFAULT_TARGET_STEPS,
)
from matplotlib import ticker

C_POW2 = "#c43c35"
C_ODD_MB = "#0f7a5c"
C_ODD_MB_ALT = "#58a692"
C_ODD_GA = "#2b6cb0"
C_CAP = "#555555"


def _pow2_ceil(x: float) -> int:
    if x <= 1.0:
        return 1
    return 2 ** math.ceil(math.log2(x))


def _pow2_floor(x: float) -> int:
    if x <= 1.0:
        return 1
    return 2 ** math.floor(math.log2(x))


def _qoct_ceil(x: float) -> int:
    if x <= 1.0:
        return 1
    _, exp = math.frexp(x)
    k = exp - 1
    if k < 2:
        return math.ceil(x)
    step = 1 << (k - 2)
    return math.ceil(x / step) * step


def _qoct_floor(x: float) -> int:
    if x <= 1.0:
        return 1
    _, exp = math.frexp(x)
    k = exp - 1
    if k < 2:
        return math.floor(x)
    step = 1 << (k - 2)
    return math.floor(x / step) * step


def compute_horizon_curves(tokens_grid: np.ndarray) -> dict[str, np.ndarray]:
    """Compute post-#656 batch sizes and step counts for pow2 vs quarter-octave across tokens."""
    b_exact = tokens_grid / (DEFAULT_TARGET_STEPS * DEFAULT_SEQ_LEN)
    cap_exact = (
        DEFAULT_BCRIT_CAP_FRACTION
        * DEFAULT_BCRIT_REF_TPB
        * np.power(tokens_grid / DEFAULT_BCRIT_REF_TOKENS, DEFAULT_BCRIT_TOKENS_EXP)
        / DEFAULT_SEQ_LEN
    )
    b_pow2 = np.array(
        [
            min(
                max(DEFAULT_MIN_BATCH_SIZE, _pow2_ceil(float(be))),
                max(DEFAULT_MIN_BATCH_SIZE, _pow2_floor(float(ce))),
            )
            for be, ce in zip(b_exact, cap_exact, strict=True)
        ],
        dtype=float,
    )
    b_qoct = np.array(
        [
            min(
                max(DEFAULT_MIN_BATCH_SIZE, _qoct_ceil(float(be))),
                max(DEFAULT_MIN_BATCH_SIZE, _qoct_floor(float(ce))),
            )
            for be, ce in zip(b_exact, cap_exact, strict=True)
        ],
        dtype=float,
    )
    steps_pow2 = tokens_grid / (b_pow2 * DEFAULT_SEQ_LEN)
    steps_qoct = tokens_grid / (b_qoct * DEFAULT_SEQ_LEN)
    return {
        "b_exact": b_exact,
        "cap_exact": cap_exact,
        "b_pow2": b_pow2,
        "b_qoct": b_qoct,
        "steps_pow2": steps_pow2,
        "steps_qoct": steps_qoct,
    }


def _format_qb_diff(val: Any) -> str:
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
        return "n/a"
    fval = float(val)
    if fval == 0.0:
        return "0"
    return f"{fval:.2e}"


def build_results_figure(
    summary: dict[str, Any],
    *,
    svg_path: Path,
    png_path: Path | None = None,
) -> None:
    """Render deterministic 2-panel Issue #657 results figure from analysis JSON."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "svg.fonttype": "path",
            "svg.hashsalt": "issue-657-quarter-octave-results",
        }
    )

    fig = plt.figure(figsize=(13.6, 7.2), dpi=180)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.24], wspace=0.20)
    left_gs = outer[0, 0].subgridspec(2, 1, height_ratios=[1.16, 0.94], hspace=0.14)
    right_gs = outer[0, 1].subgridspec(2, 1, height_ratios=[1.16, 0.94], hspace=0.20)

    ax_batch = fig.add_subplot(left_gs[0, 0])
    ax_steps = fig.add_subplot(left_gs[1, 0], sharex=ax_batch)
    ax_mfu = fig.add_subplot(right_gs[0, 0])
    ax_rel = fig.add_subplot(right_gs[1, 0], sharex=ax_mfu)

    # ------------------------------------------------------------------
    # Panel A: Post-#656 Batch Size and Step Count across 10B to 4T
    # ------------------------------------------------------------------
    t_grid = np.geomspace(10.0e9, 4.0e12, 900)
    curves = compute_horizon_curves(t_grid)
    t_b = t_grid / 1e9

    cross_idx = int(np.argmin(np.abs(curves["b_exact"] - curves["cap_exact"])))
    t_cross_b = float(t_b[cross_idx])

    for ax in (ax_batch, ax_steps):
        ax.axvspan(10.0, t_cross_b, color="#e8f4f8", alpha=0.45, zorder=0)
        ax.axvspan(t_cross_b, 4000.0, color="#fdf4e7", alpha=0.45, zorder=0)
        ax.axvline(t_cross_b, color="#888888", ls=":", lw=1.0, zorder=1)

    ax_batch.plot(
        t_b,
        curves["cap_exact"],
        color=C_CAP,
        ls="--",
        lw=1.4,
        label="0.2 × B_crit(T) cap",
        zorder=2,
    )
    ax_batch.plot(
        t_b, curves["b_pow2"], color=C_POW2, lw=1.9, alpha=0.88, label="Power-of-two", zorder=3
    )
    ax_batch.plot(
        t_b, curves["b_qoct"], color=C_ODD_MB, lw=2.0, alpha=0.96, label="Quarter-octave", zorder=4
    )

    horizons_b = np.array([10.3, 41.2, 70.4, 123.5, 500.0, 1000.0, 4000.0])
    h_curves = compute_horizon_curves(horizons_b * 1e9)
    ax_batch.scatter(
        horizons_b, h_curves["b_pow2"], s=28, facecolor="white", edgecolor=C_POW2, lw=1.5, zorder=5
    )
    ax_batch.scatter(
        horizons_b,
        h_curves["b_qoct"],
        s=32,
        facecolor=C_ODD_MB,
        edgecolor="white",
        lw=0.7,
        zorder=6,
    )

    ax_batch.text(
        21.0,
        3200,
        "Uncapped\n(ceiling)",
        ha="center",
        va="top",
        fontsize=8.0,
        color="#2c5c6e",
        fontweight="bold",
    )
    ax_batch.text(
        420.0,
        3950,
        "0.2 × B_crit(T) capped (floor)",
        ha="center",
        va="top",
        fontsize=8.0,
        color="#8a5a18",
        fontweight="bold",
    )
    ax_batch.annotate(
        "10.3B: 128 → 80",
        xy=(10.3, 80),
        xytext=(24.0, 62),
        fontsize=7.5,
        fontweight="bold",
        color="#222222",
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#cccccc", "alpha": 0.94},
    )
    ax_batch.annotate(
        "70.4B: 256 → 448",
        xy=(70.4, 448),
        xytext=(155.0, 185),
        fontsize=7.5,
        fontweight="bold",
        color="#222222",
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#cccccc", "alpha": 0.94},
    )
    ax_batch.annotate(
        "4T: 2,048 → 3,072",
        xy=(4000.0, 3072),
        xytext=(240.0, 2000),
        fontsize=7.5,
        fontweight="bold",
        color="#222222",
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#cccccc", "alpha": 0.94},
    )

    ax_batch.set_xscale("log")
    ax_batch.set_yscale("log", base=2)
    ax_batch.set_xlim(9.2, 4600.0)
    ax_batch.set_ylim(48, 4800)
    ax_batch.set_yticks([64, 128, 256, 512, 1024, 2048, 4096])
    ax_batch.set_yticklabels(["64", "128", "256", "512", "1,024", "2,048", "4,096"])
    ax_batch.set_ylabel("Batch size (sequences)")
    ax_batch.set_title("A. Post-#656 Batch Size & Step Count (10B to 4T Tokens)", pad=9)
    ax_batch.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=7.8
    )
    ax_batch.tick_params(axis="x", which="both", labelbottom=False)

    ax_steps.plot(t_b, curves["steps_pow2"] / 1e3, color=C_POW2, lw=1.8, alpha=0.88, zorder=3)
    ax_steps.plot(t_b, curves["steps_qoct"] / 1e3, color=C_ODD_MB, lw=2.0, alpha=0.96, zorder=4)
    ax_steps.axhline(16.384, color="#666666", ls=":", lw=1.0, zorder=2)
    ax_steps.text(
        3900.0, 17.8, "16.4k target", fontsize=7.5, color="#555555", ha="right", va="bottom"
    )
    ax_steps.set_xscale("log")
    ax_steps.set_yscale("log")
    ax_steps.set_ylim(7.0, 320.0)
    ax_steps.set_yticks([10, 20, 50, 100, 200])
    ax_steps.set_yticklabels(["10k", "20k", "50k", "100k", "200k"])
    ax_steps.set_xticks([10, 30, 100, 300, 1000, 4000])
    ax_steps.set_xticklabels(["10B", "30B", "100B", "300B", "1T", "4T"])
    ax_steps.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax_steps.set_xlabel("Training horizon (tokens, seq_len = 8,192)")
    ax_steps.set_ylabel("Optimizer steps")

    # ------------------------------------------------------------------
    # Panel B: Measured Steady-State H100 MFU and Relative Throughput
    # ------------------------------------------------------------------
    widths = summary["widths"]
    xs = np.arange(len(widths), dtype=float)
    bar_w = 0.21

    all_mfu_vals: list[float] = []
    for w in widths:
        all_mfu_vals.extend(
            [
                w["baseline"]["median_mfu_percent"],
                w["odd_microbatch"]["median_mfu_percent"],
                w["odd_grad_accum"]["median_mfu_percent"],
            ]
        )
        if w.get("odd_microbatch_large") is not None:
            all_mfu_vals.append(w["odd_microbatch_large"]["median_mfu_percent"])
    max_mfu = max([*all_mfu_vals, 10.0])
    ax_mfu.set_ylim(0.0, max_mfu * 1.42)

    all_odd_mb_won = all(
        w.get("winner_kind") in ("odd_microbatch", "odd_microbatch_large") for w in widths
    )
    odd_mb_legend = "Odd microbatch (winner)" if all_odd_mb_won else "Odd microbatch"
    used_bar_labels: set[str] = set()

    def _bar_with_label(
        x_pos: float,
        row: dict[str, Any],
        color: str,
        legend_label: str,
        *,
        is_winner: bool = False,
        hatch: str = "",
    ) -> None:
        lbl = legend_label if legend_label not in used_bar_labels else None
        if lbl is not None:
            used_bar_labels.add(legend_label)
        val = float(row["median_mfu_percent"])
        ax_mfu.bar(
            x_pos,
            val,
            width=bar_w,
            color=color,
            alpha=0.92 if is_winner else 0.88,
            edgecolor="#1a1a1a"
            if (is_winner and not all_odd_mb_won)
            else ("white" if not hatch else "#0b5c45"),
            linewidth=1.1 if (is_winner and not all_odd_mb_won) else (0.6 if not hatch else 0.8),
            hatch=hatch,
            label=lbl,
            zorder=3,
        )
        ax_mfu.text(
            x_pos,
            val + max_mfu * 0.018,
            f"{val:.1f}%\n{row['factorization']}\n{row['peak_mem_gb']:.0f}G",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold" if (is_winner and not all_odd_mb_won) else "normal",
            color="#222222",
            linespacing=1.08,
        )

    for i, w in enumerate(widths):
        winner_kind = str(w.get("winner_kind", "odd_microbatch"))
        oml = w.get("odd_microbatch_large")
        if oml is not None:
            offsets = (-1.5 * bar_w, -0.5 * bar_w, 0.5 * bar_w, 1.5 * bar_w)
            _bar_with_label(xs[i] + offsets[0], w["baseline"], C_POW2, "Pow2 baseline")
            _bar_with_label(
                xs[i] + offsets[1],
                oml,
                C_ODD_MB,
                odd_mb_legend,
                is_winner=(winner_kind == "odd_microbatch_large"),
            )
            _bar_with_label(
                xs[i] + offsets[2],
                w["odd_microbatch"],
                C_ODD_MB_ALT,
                "Odd microbatch (mb≤8)",
                is_winner=(winner_kind == "odd_microbatch"),
                hatch="//",
            )
            _bar_with_label(
                xs[i] + offsets[3],
                w["odd_grad_accum"],
                C_ODD_GA,
                "Odd grad_accum",
                is_winner=(winner_kind == "odd_grad_accum"),
            )
        else:
            offsets3 = (-bar_w, 0.0, bar_w)
            _bar_with_label(xs[i] + offsets3[0], w["baseline"], C_POW2, "Pow2 baseline")
            _bar_with_label(
                xs[i] + offsets3[1],
                w["odd_microbatch"],
                C_ODD_MB,
                odd_mb_legend,
                is_winner=(winner_kind == "odd_microbatch"),
            )
            _bar_with_label(
                xs[i] + offsets3[2],
                w["odd_grad_accum"],
                C_ODD_GA,
                "Odd grad_accum",
                is_winner=(winner_kind == "odd_grad_accum"),
            )

    ax_mfu.set_ylabel("Steady-state H100 MFU (%)")
    ax_mfu.set_title("B. Measured H100 MFU & Relative Throughput (Steps 15–50)", pad=9)
    ax_mfu.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        fontsize=7.3,
        columnspacing=1.0,
        handlelength=1.5,
    )
    ax_mfu.tick_params(axis="x", which="both", labelbottom=False)

    # Bottom subpanel: Relative Throughput vs Pow2 (%)
    ax_rel.axhspan(95.0, 108.0, color="#0f7a5c", alpha=0.075, zorder=0)
    ax_rel.axhline(100.0, color="#444444", ls="--", lw=1.0, zorder=1)
    ax_rel.axhline(95.0, color="#b83227", ls=":", lw=1.25, zorder=1)

    secondary_facts = [
        str(w["odd_microbatch"]["factorization"]).replace("x", "×")
        for w in widths
        if w.get("odd_microbatch_large") is not None
    ]
    secondary_rel_label = (
        f"Odd microbatch ({secondary_facts[0]}, mb≤8)"
        if len(secondary_facts) == 1
        else "Odd microbatch (mb≤8)"
    )

    used_rel_labels: set[str] = set()

    def _rel_label(label: str) -> str | None:
        if label in used_rel_labels:
            return None
        used_rel_labels.add(label)
        return label

    all_rel_vals: list[float] = []
    for i, w in enumerate(widths):
        winner_kind = str(w.get("winner_kind", "odd_microbatch"))
        oml = w.get("odd_microbatch_large")
        om = w["odd_microbatch"]
        og = w["odd_grad_accum"]

        # Primary odd-microbatch point (large mb if available, else standard odd_microbatch).
        primary_mb_row = oml if oml is not None else om
        primary_mb_kind = "odd_microbatch_large" if oml is not None else "odd_microbatch"
        mb_rel = float(primary_mb_row["rel_tps"]) * 100.0
        ga_rel = float(og["rel_tps"]) * 100.0
        all_rel_vals.extend([mb_rel, ga_rel])

        dx_mb = -0.18 if oml is not None else -0.15
        dx_ga = 0.18 if oml is not None else 0.15

        ax_rel.plot(
            [xs[i] + dx_mb, xs[i] + dx_mb],
            [100.0, mb_rel],
            color=C_ODD_MB,
            lw=2.0,
            alpha=0.65,
            zorder=2,
        )
        ax_rel.scatter(
            [xs[i] + dx_mb],
            [mb_rel],
            s=66 if winner_kind == primary_mb_kind else 54,
            color=C_ODD_MB,
            edgecolor="white",
            lw=0.8,
            zorder=5,
            label=_rel_label(odd_mb_legend),
        )
        va_mb = "bottom" if mb_rel >= 100.0 else "top"
        off_mb = 1.5 if mb_rel >= 100.0 else -1.8
        ax_rel.text(
            xs[i] + dx_mb,
            mb_rel + off_mb,
            f"{mb_rel:.1f}%",
            ha="center",
            va=va_mb,
            fontsize=7.6,
            fontweight="bold",
            color=C_ODD_MB,
        )

        if oml is not None:
            sec_rel = float(om["rel_tps"]) * 100.0
            all_rel_vals.append(sec_rel)
            ax_rel.plot(
                [xs[i], xs[i]],
                [100.0, sec_rel],
                color=C_ODD_MB_ALT,
                lw=1.6,
                ls="--",
                alpha=0.75,
                zorder=2,
            )
            ax_rel.scatter(
                [xs[i]],
                [sec_rel],
                s=56 if winner_kind == "odd_microbatch" else 52,
                marker="D",
                facecolor="white",
                edgecolor=C_ODD_MB,
                lw=1.5,
                zorder=4,
                label=_rel_label(secondary_rel_label),
            )
            va_sec = "bottom" if sec_rel >= 100.0 else "top"
            off_sec = 1.5 if sec_rel >= 100.0 else -1.9
            ax_rel.text(
                xs[i] - 0.02,
                sec_rel + off_sec,
                f"{sec_rel:.1f}%",
                ha="center",
                va=va_sec,
                fontsize=7.2,
                fontweight="bold",
                color="#2e6f5c",
            )

        ax_rel.plot(
            [xs[i] + dx_ga, xs[i] + dx_ga],
            [100.0, ga_rel],
            color=C_ODD_GA,
            lw=2.0,
            alpha=0.65,
            zorder=2,
        )
        ax_rel.scatter(
            [xs[i] + dx_ga],
            [ga_rel],
            s=66 if winner_kind == "odd_grad_accum" else 56,
            marker="s",
            color=C_ODD_GA,
            edgecolor="white",
            lw=0.8,
            zorder=5 if winner_kind == "odd_grad_accum" else 4,
            label=_rel_label("Odd grad_accum"),
        )
        va_ga = "bottom" if ga_rel >= 100.0 else "top"
        off_ga = 1.5 if ga_rel >= 100.0 else -1.8
        ax_rel.text(
            xs[i] + dx_ga + (0.04 if oml is not None else 0.0),
            ga_rel + off_ga,
            f"{ga_rel:.1f}%",
            ha="center",
            va=va_ga,
            fontsize=7.5,
            fontweight="bold",
            color=C_ODD_GA,
        )

    min_rel = min(all_rel_vals)
    y_lo = math.floor((min_rel - 7.0) / 5.0) * 5.0
    ax_rel.set_ylim(y_lo, 111.5)
    ax_rel.set_yticks([70, 80, 90, 95, 100, 105, 110])
    ax_rel.set_yticklabels(["70%", "80%", "90%", "95%", "100%", "105%", "110%"])

    ax_rel.text(
        2.0,
        93.7,
        "95% adoption floor (-5%)",
        ha="center",
        va="top",
        fontsize=7.2,
        fontweight="bold",
        color="#b83227",
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.85},
    )
    ax_rel.legend(
        loc="lower right",
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        fontsize=7.2,
    )

    xlabels = [
        f"d={w['hidden_size']:,} (EP={w['ep']})\n{w['world_size']} GPUs · {w['odd_factor']}\n"
        f"{w['baseline']['global_batch_size']}→{w['odd_microbatch']['global_batch_size']}"
        for w in widths
    ]
    ax_rel.set_xticks(xs)
    ax_rel.set_xticklabels(xlabels, fontsize=8.2, fontweight="bold")
    ax_rel.set_xlim(-0.58, len(widths) - 0.42)
    ax_rel.set_ylabel("Throughput vs. Pow2 (%)")

    ps = summary.get("parity_summary", {})
    ws_val = ps.get("world_size")
    ws_str = f"{ws_val}× H100" if ws_val is not None else "H100"
    bf16_n = ps.get("bf16_triton_num_passed", 0)
    bf16_tot = ps.get("bf16_triton_num_checks", 0)
    bf16_cos = ps.get("bf16_min_grad_cos_sim") or 0.0
    fp32_cos = ps.get("fp32_min_grad_cos_sim") or 0.0
    qb_diff_str = _format_qb_diff(ps.get("bf16_max_qb_bias_abs_diff"))
    parity_note = (
        f"{ws_str} EP={ps.get('ep', 8)} parity: BF16 Triton {bf16_n}/{bf16_tot} passed "
        f"(min grad cos={bf16_cos:.5f}, QB diff={qb_diff_str}); FP32 ref min grad cos={fp32_cos:.6f}"
    )
    fig.suptitle(
        "Quarter-Octave Batch Rounding: Horizon Behavior & H100 Odd-Factor Throughput",
        fontsize=12.0,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.012,
        f"Post-#656 mdna2 (bf16 + fp32 lm_head, 32-aligned d_ff, MuonH+AdamH, AC=False, seq_len=8,192)  |  {parity_note}",
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#555555",
        style="italic",
    )
    fig.subplots_adjust(left=0.065, right=0.985, top=0.885, bottom=0.125, wspace=0.20)

    svg_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg_path, format="svg", metadata={"Date": None})
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, format="png", dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Issue #657 2-panel SVG results figure")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("evidence/quarter_octave_analysis.json"),
    )
    parser.add_argument(
        "--svg-out",
        type=Path,
        default=Path("assets/fig_quarter_octave_results.svg"),
    )
    parser.add_argument("--png-out", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = dict(json.loads(args.summary.read_text(encoding="utf-8")))
    build_results_figure(summary, svg_path=args.svg_out, png_path=args.png_out)
    print(f"Wrote {args.svg_out}")
    if args.png_out is not None:
        print(f"Wrote {args.png_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
