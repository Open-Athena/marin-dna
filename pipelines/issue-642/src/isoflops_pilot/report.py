"""Generate summary metrics, markdown tables, and publication SVGs for Issue #642."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.gridspec import GridSpec

from isoflops_pilot.analysis import (
    IsoFlopRecord,
    ParabolaFit,
    PowerLawFit,
    evaluate_extrapolation_subset,
    fit_isoflop_parabola,
    fit_power_law,
)

# Okabe-Ito colorblind-safe palette
BUDGET_COLORS: dict[float, str] = {
    3e17: "#8C8C8C",
    1e18: "#0072B2",
    3e18: "#009E73",
    1e19: "#E69F00",
    3e19: "#D55E00",
}
BUDGET_LABELS: dict[float, str] = {
    3e17: "3e17",
    1e18: "1e18",
    3e18: "3e18",
    1e19: "1e19",
    3e19: "3e19",
}
WAVE_DIRS = ("w1_unmodified", "w2_diagnostics", "w3_t16", "w4_delphi_lr", "w5_t03_b95")


@dataclass(frozen=True)
class RunRow:
    """Normalized flat record parsed from one completed evidence JSON."""

    run_id: str
    wave: str
    label: str
    budget_flops: float
    realized_flops: float
    hidden_size: int
    num_layers: int
    active_params: int
    total_params: int
    dense_equiv_params: float
    train_flops_per_token: int
    tokens: float
    global_batch_size: int
    total_steps: int
    muonh_lr: float
    adam_lr: float
    beta2: float
    loss_10_1: float
    loss_1_1: float
    wall_seconds: float
    mfu_percent: float
    peak_mem_gb: float
    residual_rms_final: float
    dead_experts_max: float
    world_size: int
    ep: int
    target_steps_setting: int

    def to_isoflop_record(self, label_override: str | None = None) -> IsoFlopRecord:
        return IsoFlopRecord(
            run_id=self.run_id,
            budget_flops=self.budget_flops,
            realized_flops=self.realized_flops,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            active_params=self.active_params,
            total_params=self.total_params,
            dense_equiv_params=self.dense_equiv_params,
            train_flops_per_token=self.train_flops_per_token,
            tokens=self.tokens,
            loss_10_1=self.loss_10_1,
            loss_1_1=self.loss_1_1,
            global_batch_size=self.global_batch_size,
            wall_seconds=self.wall_seconds,
            mfu_percent=self.mfu_percent,
            peak_mem_gb=self.peak_mem_gb,
            label=label_override or self.label,
        )


def _setup_matplotlib() -> None:
    plt.rcParams.update(
        {
            "svg.fonttype": "path",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def load_all_runs(evidence_dir: Path) -> dict[str, list[RunRow]]:
    """Load all completed receipt JSONs grouped by wave."""
    out: dict[str, list[RunRow]] = {}
    for wave in WAVE_DIRS:
        rows: list[RunRow] = []
        wdir = evidence_dir / wave
        if not wdir.exists():
            out[wave] = rows
            continue
        for path in sorted(wdir.glob("*.json")):
            data = json.loads(path.read_text())
            if data.get("status") != "completed":
                continue
            sp = data["spec"]
            tg = sp["tags"]
            ms = data["metrics_summary"]["summary"]
            rows.append(
                RunRow(
                    run_id=str(data["run_id"]),
                    wave=wave,
                    label=str(data.get("label", sp.get("label", wave))),
                    budget_flops=float(sp["budget_flops"]),
                    realized_flops=float(data["total_flops"]),
                    hidden_size=int(sp["hidden_size"]),
                    num_layers=int(tg["num_layers"]),
                    active_params=int(tg["active_params"]),
                    total_params=int(tg["total_params"]),
                    dense_equiv_params=float(tg["dense_equiv_params"]),
                    train_flops_per_token=int(tg["train_flops_per_token"]),
                    tokens=float(data["total_tokens"]),
                    global_batch_size=int(sp["global_batch_size"]),
                    total_steps=int(sp["total_steps"]),
                    muonh_lr=float(sp["muonh_lr"]),
                    adam_lr=float(sp["adam_lr"]),
                    beta2=float(sp["beta2"]),
                    loss_10_1=float(data["primary_loss"]),
                    loss_1_1=float(data["primary_loss_unweighted"]),
                    wall_seconds=float(data["wall_seconds"]),
                    mfu_percent=float(ms.get("throughput/mfu", {}).get("steady_median", 0.0)),
                    peak_mem_gb=float(ms.get("system/peak_mem_gb", {}).get("max", 0.0)),
                    residual_rms_final=float(
                        ms.get("activations/residual_rms", {}).get("final", 0.0)
                    ),
                    dead_experts_max=float(ms.get("moe/dead_experts", {}).get("max", 0.0)),
                    world_size=int(data["world_size"]),
                    ep=int(data["ep"]),
                    target_steps_setting=int(tg.get("target_steps_setting", 16384)),
                )
            )
        rows.sort(key=lambda r: (r.budget_flops, r.hidden_size, r.run_id))
        out[wave] = rows
    return out


def _group_by_budget(rows: list[RunRow]) -> dict[float, list[RunRow]]:
    grouped: dict[float, list[RunRow]] = {}
    for r in rows:
        grouped.setdefault(r.budget_flops, []).append(r)
    for rows_b in grouped.values():
        rows_b.sort(key=lambda r: r.hidden_size)
    return grouped


def _parabola_residuals_mnats(rows: list[RunRow], fit: ParabolaFit) -> dict[int, float]:
    out: dict[int, float] = {}
    for r in rows:
        u = math.log10(r.tokens)
        pred = fit.a * u * u + fit.b * u + fit.c
        out[r.hidden_size] = (r.loss_10_1 - pred) * 1000.0
    return out


def _compose_h2_curves(
    w1_by_b: dict[float, list[RunRow]],
    w3_by_b: dict[float, list[RunRow]],
) -> dict[float, list[RunRow]]:
    """Compose complete H2 (target_steps=2^16) curves using identical GBS=32 points from W1."""
    out: dict[float, list[RunRow]] = {}
    for b in (1e18, 3e18):
        by_d: dict[int, RunRow] = {}
        for r in w1_by_b.get(b, []):
            if r.global_batch_size == 32 and r.hidden_size >= 256:
                by_d[r.hidden_size] = r
        for r in w3_by_b.get(b, []):
            by_d[r.hidden_size] = r
        out[b] = [by_d[d] for d in sorted(by_d)]
    return out


def compute_summary(waves: dict[str, list[RunRow]]) -> dict[str, Any]:
    """Compute all exact parabola fits, power laws, ablation deltas, and throughput stats."""
    w1_by_b = _group_by_budget(waves["w1_unmodified"])
    w2_by_id = {r.run_id: r for r in waves["w2_diagnostics"]}
    w3_by_b = _group_by_budget(waves["w3_t16"])
    w4_by_b = _group_by_budget(waves["w4_delphi_lr"])
    w5_by_b = _group_by_budget(waves["w5_t03_b95"])

    w1_fits_10_1: dict[float, ParabolaFit] = {}
    w1_fits_1_1: dict[float, ParabolaFit] = {}
    w1_residuals: dict[str, dict[int, float]] = {}
    for b, rows in sorted(w1_by_b.items()):
        recs = [r.to_isoflop_record("unmodified_629") for r in rows]
        fit10 = fit_isoflop_parabola(recs, y_field="loss_10_1", delta=0.01)
        fit1 = fit_isoflop_parabola(recs, y_field="loss_1_1", delta=0.01)
        w1_fits_10_1[b] = fit10
        w1_fits_1_1[b] = fit1
        w1_residuals[BUDGET_LABELS[b]] = _parabola_residuals_mnats(rows, fit10)

    extrap_3pt = evaluate_extrapolation_subset(
        w1_fits_10_1,
        train_budgets=[1e18, 3e18, 1e19],
        eval_budgets=[3e17, 1e18, 3e18, 1e19, 3e19],
    )
    extrap_4pt = evaluate_extrapolation_subset(
        w1_fits_10_1,
        train_budgets=[3e17, 1e18, 3e18, 1e19],
        eval_budgets=[3e17, 1e18, 3e18, 1e19, 3e19],
    )
    extrap_3pt_uw = evaluate_extrapolation_subset(
        w1_fits_1_1,
        train_budgets=[1e18, 3e18, 1e19],
        eval_budgets=[3e17, 1e18, 3e18, 1e19, 3e19],
    )

    l_law_3pt: PowerLawFit = fit_power_law(
        [1e18, 3e18, 1e19],
        [w1_fits_10_1[b].loss_opt for b in (1e18, 3e18, 1e19)],
        y_name="L*",
    )
    l_law_4pt: PowerLawFit = fit_power_law(
        [3e17, 1e18, 3e18, 1e19],
        [w1_fits_10_1[b].loss_opt for b in (3e17, 1e18, 3e18, 1e19)],
        y_name="L*",
    )

    boundary_sensitivity: dict[str, Any] = {}
    for b, drop_d in ((1e18, 128), (3e18, 192)):
        full_fit = w1_fits_10_1[b]
        trimmed = [r.to_isoflop_record() for r in w1_by_b[b] if r.hidden_size != drop_d]
        trim_fit = fit_isoflop_parabola(trimmed, y_field="loss_10_1", delta=0.01)
        boundary_sensitivity[BUDGET_LABELS[b]] = {
            "dropped_d": drop_d,
            "full_D_opt": full_fit.x_opt,
            "trimmed_D_opt": trim_fit.x_opt,
            "rel_shift_pct": (trim_fit.x_opt - full_fit.x_opt) / full_fit.x_opt * 100.0,
            "full_d_opt": full_fit.d_opt_interp,
            "trimmed_d_opt": trim_fit.d_opt_interp,
        }

    # Pure d % 128 == 0 subset fits (eliminating odd-64 +32 MoE d_ff rounding confound)
    w1_fits_128: dict[float, ParabolaFit] = {}
    for b, rows in sorted(w1_by_b.items()):
        rows128 = [r for r in rows if r.hidden_size % 128 == 0]
        if len(rows128) >= 3:
            w1_fits_128[b] = fit_isoflop_parabola(
                [r.to_isoflop_record("unmodified_629_128") for r in rows128],
                y_field="loss_10_1",
                delta=0.01,
            )
    extrap_3pt_128 = evaluate_extrapolation_subset(
        w1_fits_128,
        train_budgets=[1e18, 3e18, 1e19],
        eval_budgets=[3e17, 1e18, 3e18, 1e19, 3e19],
    )

    h2_curves = _compose_h2_curves(w1_by_b, w3_by_b)
    h2_fits: dict[str, dict[str, Any]] = {}
    for b, rows in sorted(h2_curves.items()):
        if len(rows) >= 3:
            fit = fit_isoflop_parabola([r.to_isoflop_record("h2_t16") for r in rows], delta=0.01)
            h2_fits[BUDGET_LABELS[b]] = asdict(fit)

    h3_fits: dict[str, dict[str, Any]] = {}
    h3_paired_deltas: list[dict[str, Any]] = []
    w1_lookup = {(r.budget_flops, r.hidden_size): r for r in waves["w1_unmodified"]}
    for b, rows in sorted(w5_by_b.items()):
        if len(rows) >= 4:
            fit = fit_isoflop_parabola(
                [r.to_isoflop_record("h3_t03_b95") for r in rows], delta=0.01
            )
            h3_fits[BUDGET_LABELS[b]] = asdict(fit)
        for r in rows:
            base = w1_lookup.get((r.budget_flops, r.hidden_size))
            if base is not None:
                h3_paired_deltas.append(
                    {
                        "budget": BUDGET_LABELS[b],
                        "d": r.hidden_size,
                        "gbs": r.global_batch_size,
                        "steps": r.total_steps,
                        "w1_lr": base.muonh_lr,
                        "h3_lr": r.muonh_lr,
                        "w1_b2": base.beta2,
                        "h3_b2": r.beta2,
                        "w1_loss": base.loss_10_1,
                        "h3_loss": r.loss_10_1,
                        "delta_mnats": (r.loss_10_1 - base.loss_10_1) * 1000.0,
                        "w1_rms": base.residual_rms_final,
                        "h3_rms": r.residual_rms_final,
                        "w1_dead": base.dead_experts_max,
                        "h3_dead": r.dead_experts_max,
                    }
                )

    w5_lookup = {(r.budget_flops, r.hidden_size): r for r in waves["w5_t03_b95"]}
    cause1_d512: list[dict[str, Any]] = []
    base_d512 = w1_lookup[(1e19, 512)]
    d512_candidates: list[tuple[str, RunRow | None]] = [
        ("Unmodified #629 (beta2=0.80, 1.0x LR)", base_d512),
        ("Fix beta2=0.95 only (1.0x LR)", w2_by_id.get("w2-b2-c1e19-d512-b295")),
        ("Delphi AdamH beta2=0.9984 (1.0x LR)", w2_by_id.get("w2-b2-c1e19-d512-b2998")),
        ("beta2=0.95 + 0.5x LR", w2_by_id.get("w2-lr-c1e19-d512-x05")),
        ("beta2=0.95 + 1.5x LR", w2_by_id.get("w2-lr-c1e19-d512-x15")),
        ("H3: beta2=0.95 + T^-0.3 LR (1.64x)", w5_lookup.get((1e19, 512))),
    ]
    for desc, row in d512_candidates:
        if row is not None:
            cause1_d512.append(
                {
                    "desc": desc,
                    "run_id": row.run_id,
                    "muonh_lr": row.muonh_lr,
                    "lr_ratio": row.muonh_lr / base_d512.muonh_lr,
                    "beta2": row.beta2,
                    "loss_10_1": row.loss_10_1,
                    "delta_mnats": (row.loss_10_1 - base_d512.loss_10_1) * 1000.0,
                    "rms": row.residual_rms_final,
                    "dead": row.dead_experts_max,
                }
            )

    cause1_d384: list[dict[str, Any]] = []
    base_d384 = w1_lookup[(1e19, 384)]
    for desc, row in (
        ("Unmodified #629 (beta2=0.80, 1.0x LR)", base_d384),
        ("Fix beta2=0.95 only (1.0x LR)", w2_by_id.get("w2-b2-c1e19-d384-b295")),
        ("H3: beta2=0.95 + T^-0.3 LR", w5_lookup.get((1e19, 384))),
    ):
        if row is not None:
            cause1_d384.append(
                {
                    "desc": desc,
                    "run_id": row.run_id,
                    "muonh_lr": row.muonh_lr,
                    "lr_ratio": row.muonh_lr / base_d384.muonh_lr,
                    "beta2": row.beta2,
                    "loss_10_1": row.loss_10_1,
                    "delta_mnats": (row.loss_10_1 - base_d384.loss_10_1) * 1000.0,
                    "rms": row.residual_rms_final,
                    "dead": row.dead_experts_max,
                }
            )

    w4_deltas: list[dict[str, Any]] = []
    for r in w4_by_b.get(1e18, []):
        base = w1_lookup[(1e18, r.hidden_size)]
        w4_deltas.append(
            {
                "run_id": r.run_id,
                "d": r.hidden_size,
                "w4_b2": r.beta2,
                "w1_loss": base.loss_10_1,
                "w4_loss": r.loss_10_1,
                "delta_mnats": (r.loss_10_1 - base.loss_10_1) * 1000.0,
                "w4_rms": r.residual_rms_final,
            }
        )

    wallclock_stats: dict[str, Any] = {}
    for b, rows in sorted(w1_by_b.items()):
        gpu_hours = sum(r.wall_seconds * r.world_size / 3600.0 for r in rows)
        wallclock_stats[BUDGET_LABELS[b]] = {
            "n_runs": len(rows),
            "widths": [r.hidden_size for r in rows],
            "mean_mfu_pct": float(np.mean([r.mfu_percent for r in rows])),
            "min_mfu_pct": float(min(r.mfu_percent for r in rows)),
            "max_mfu_pct": float(max(r.mfu_percent for r in rows)),
            "min_wall_min": float(min(r.wall_seconds for r in rows) / 60.0),
            "max_wall_min": float(max(r.wall_seconds for r in rows) / 60.0),
            "d_ge_256_max_wall_min": float(
                max(r.wall_seconds for r in rows if r.hidden_size >= 256) / 60.0
            ),
            "total_h100_hours": gpu_hours,
            "total_gpus_if_parallel": int(sum(r.world_size for r in rows)),
        }

    total_runs = sum(len(v) for v in waves.values())
    total_h100_hours = sum(
        r.wall_seconds * r.world_size / 3600.0 for rows in waves.values() for r in rows
    )

    return {
        "counts": {w: len(v) for w, v in waves.items()} | {"total": total_runs},
        "total_h100_hours": total_h100_hours,
        "w1_parabolas_10_1": {BUDGET_LABELS[b]: asdict(f) for b, f in w1_fits_10_1.items()},
        "w1_parabolas_1_1": {BUDGET_LABELS[b]: asdict(f) for b, f in w1_fits_1_1.items()},
        "w1_residuals_mnats": w1_residuals,
        "extrapolation_3pt_10_1": extrap_3pt,
        "extrapolation_4pt_10_1": extrap_4pt,
        "extrapolation_3pt_1_1": extrap_3pt_uw,
        "L_star_law_3pt": {
            "A": l_law_3pt.A,
            "alpha": l_law_3pt.alpha,
            "r2": l_law_3pt.r2,
            "pred_3e19": l_law_3pt.predict(3e19),
            "emp_L_opt_3e19": w1_fits_10_1[3e19].loss_opt,
            "emp_minus_pred_3e19_mnats": (
                w1_fits_10_1[3e19].loss_opt - l_law_3pt.predict(3e19)
            )
            * 1000.0,
            "obs_best_3e19": w1_fits_10_1[3e19].best_observed_loss,
            "obs_minus_pred_3e19_mnats": (
                w1_fits_10_1[3e19].best_observed_loss - l_law_3pt.predict(3e19)
            )
            * 1000.0,
        },
        "L_star_law_4pt": {
            "A": l_law_4pt.A,
            "alpha": l_law_4pt.alpha,
            "r2": l_law_4pt.r2,
            "pred_3e19": l_law_4pt.predict(3e19),
        },
        "boundary_sensitivity": boundary_sensitivity,
        "w1_parabolas_d128_only": {BUDGET_LABELS[b]: asdict(f) for b, f in w1_fits_128.items()},
        "extrapolation_3pt_d128_only": extrap_3pt_128,
        "h2_parabolas": h2_fits,
        "h3_parabolas": h3_fits,
        "h3_paired_deltas": h3_paired_deltas,
        "cause1_d512_ablation": cause1_d512,
        "cause1_d384_ablation": cause1_d384,
        "w4_delphi_beta2_deltas": w4_deltas,
        "wallclock_stats": wallclock_stats,
    }


def _save_fig(fig: plt.Figure, out_svg: Path, preview_dir: Path | None) -> None:
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            preview_dir / f"{out_svg.stem}.png", format="png", dpi=180, bbox_inches="tight"
        )
    plt.close(fig)


def plot_fig1_unmodified(
    waves: dict[str, list[RunRow]],
    summary: dict[str, Any],
    out_svg: Path,
    preview_dir: Path | None,
) -> None:
    """Fig 1: Unmodified #629 IsoFLOP curves and direct power-law fits vs held-out 3e19."""
    _setup_matplotlib()
    w1_by_b = _group_by_budget(waves["w1_unmodified"])
    fits = summary["w1_parabolas_10_1"]

    fig = plt.figure(figsize=(10.6, 5.4))
    gs = GridSpec(2, 2, width_ratios=[1.35, 1.0], hspace=0.52, wspace=0.30, figure=fig)
    ax_iso = fig.add_subplot(gs[:, 0])
    ax_d = fig.add_subplot(gs[0, 1])
    ax_l = fig.add_subplot(gs[1, 1])

    for b in (3e17, 1e18, 3e18, 1e19, 3e19):
        lbl = BUDGET_LABELS[b]
        rows = w1_by_b[b]
        fit = fits[lbl]
        col = BUDGET_COLORS[b]
        xs = np.array([r.tokens for r in rows])
        ys = np.array([r.loss_10_1 for r in rows])
        u_grid = np.linspace(math.log10(xs.min()) - 0.05, math.log10(xs.max()) + 0.05, 150)
        y_grid = fit["a"] * u_grid**2 + fit["b"] * u_grid + fit["c"]

        is_holdout = b == 3e19
        ls = "--" if (is_holdout and not fit["is_interior"]) else "-"
        tag = (
            f"{lbl} (held-out, D*={fit['x_opt'] / 1e9:.1f}B)"
            if is_holdout
            else f"{lbl} (D*={fit['x_opt'] / 1e9:.1f}B)"
        )
        ax_iso.plot(10.0**u_grid / 1e9, y_grid, color=col, lw=1.9, ls=ls, label=tag, zorder=2)
        ax_iso.scatter(
            xs / 1e9,
            ys,
            color=col,
            s=36,
            edgecolors="white",
            linewidths=0.6,
            zorder=4,
        )
        if fit["is_interior"]:
            ax_iso.scatter(
                [fit["x_opt"] / 1e9],
                [fit["loss_opt"]],
                marker="*",
                s=140,
                color=col,
                edgecolors="black",
                linewidths=0.6,
                zorder=5,
            )
        else:
            ax_iso.scatter(
                [fit["best_observed_tokens"] / 1e9],
                [fit["best_observed_loss"]],
                marker="o",
                s=85,
                facecolors="none",
                edgecolors=col,
                linewidths=1.8,
                zorder=5,
            )

        r_right = max(rows, key=lambda r: r.tokens)
        r_left = min(rows, key=lambda r: r.tokens)
        right_offsets = {
            3e17: (4, 4),
            1e18: (4, 4),
            3e18: (4, 3),
            1e19: (4, 3),
            3e19: (4, 3),
        }
        left_offsets = {
            3e17: (2, 7),
            1e18: (-8, 5),
            3e18: (-6, 5),
            1e19: (-4, 6),
            3e19: (-4, -12),
        }
        ax_iso.annotate(
            f"d={r_right.hidden_size}",
            xy=(r_right.tokens / 1e9, r_right.loss_10_1),
            xytext=right_offsets[b],
            textcoords="offset points",
            fontsize=7.4,
            color=col,
            fontweight="bold",
        )
        ax_iso.annotate(
            f"d={r_left.hidden_size}",
            xy=(r_left.tokens / 1e9, r_left.loss_10_1),
            xytext=left_offsets[b],
            textcoords="offset points",
            ha="left" if b == 3e17 else "right",
            fontsize=7.4,
            color=col,
        )

    ax_iso.scatter(
        [], [], marker="*", s=95, color="#555555", edgecolors="black", lw=0.6, label="Fitted interior minimum"
    )

    n_w1 = len(waves["w1_unmodified"])
    ax_iso.set_xscale("log")
    ax_iso.set_xlim(0.35, 780.0)
    ax_iso.set_ylim(1.106, 1.216)
    ax_iso.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}B"))
    ax_iso.set_xlabel("Realized Training Tokens (log scale)")
    ax_iso.set_ylabel("Validation Loss (10:1 weighted, nats)")
    ax_iso.set_title(f"A. Centered Baseline IsoFLOP Curves ({n_w1} runs)")
    ax_iso.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.3)

    train_bs = [1e18, 3e18, 1e19]
    d_law = summary["extrapolation_3pt_10_1"]["D_law"]
    c_grid = np.logspace(np.log10(2.5e17), np.log10(4.5e19), 100)
    d_pred = d_law["A"] * (c_grid ** d_law["alpha"])
    ax_d.plot(
        c_grid,
        d_pred / 1e9,
        color="#222222",
        lw=1.7,
        label=f"Fit 1e18-1e19: C^{d_law['alpha']:.3f} (R²={d_law['r2']:.4f})",
    )
    for b in train_bs:
        f = fits[BUDGET_LABELS[b]]
        ax_d.scatter(
            [b], [f["x_opt"] / 1e9], color=BUDGET_COLORS[b], s=55, zorder=5, edgecolors="k", lw=0.6
        )
    f317 = fits["3e17"]
    ax_d.scatter(
        [3e17],
        [f317["x_opt"] / 1e9],
        facecolors="white",
        edgecolors=BUDGET_COLORS[3e17],
        s=55,
        lw=1.6,
        zorder=5,
        label=f"3e17 (d*={f317['d_opt_interp']:.0f} < 384 floor)",
    )
    pred_319 = summary["extrapolation_3pt_10_1"]["predictions"]["3.0e+19"]["pred_D"] / 1e9
    rel_err_319 = summary["extrapolation_3pt_10_1"]["predictions"]["3.0e+19"]["D_rel_err"] * 100.0
    f319 = fits["3e19"]
    ax_d.scatter(
        [3e19], [pred_319], marker="D", color="#222222", s=45, zorder=5, label=f"3e19 pred ({pred_319:.1f}B)"
    )
    ax_d.scatter(
        [3e19],
        [f319["x_opt"] / 1e9],
        marker="*",
        color=BUDGET_COLORS[3e19],
        s=155,
        edgecolors="k",
        lw=0.6,
        zorder=6,
        label=f"3e19 centered ({f319['x_opt'] / 1e9:.1f}B)",
    )
    ax_d.annotate(
        f"Pred: {pred_319:.1f}B\nEmp: {f319['x_opt'] / 1e9:.1f}B ({rel_err_319:+.1f}%)",
        xy=(3e19, f319["x_opt"] / 1e9),
        xytext=(5.0e17, 115.0),
        fontsize=7.6,
        fontweight="bold",
        color=BUDGET_COLORS[3e19],
        arrowprops={"arrowstyle": "->", "color": BUDGET_COLORS[3e19], "lw": 1.0},
    )
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlim(2.2e17, 5.5e19)
    ax_d.set_ylim(0.55, 360.0)
    ax_d.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}B"))
    ax_d.set_xlabel("Compute Budget C (FLOPs)")
    ax_d.set_ylabel("Optimal Tokens D*(C)")
    ax_d.set_title("B. Direct Token Law D*(C) Extrapolates Cleanly")
    ax_d.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=6.8)

    l_law = summary["L_star_law_3pt"]
    l_pred = l_law["A"] * (c_grid ** l_law["alpha"])
    ax_l.plot(
        c_grid,
        l_pred,
        color="#222222",
        lw=1.7,
        label=f"Fit 1e18-1e19: C^{l_law['alpha']:.4f}",
    )
    for b in train_bs:
        f = fits[BUDGET_LABELS[b]]
        ax_l.scatter(
            [b], [f["loss_opt"]], color=BUDGET_COLORS[b], s=55, zorder=5, edgecolors="k", lw=0.6
        )
    ax_l.scatter(
        [3e17],
        [f317["loss_opt"]],
        facecolors="white",
        edgecolors=BUDGET_COLORS[3e17],
        s=55,
        lw=1.6,
        zorder=5,
    )
    ax_l.scatter(
        [3e19],
        [f319["loss_opt"]],
        marker="*",
        color=BUDGET_COLORS[3e19],
        s=155,
        edgecolors="k",
        lw=0.6,
        zorder=6,
        label=f"3e19 fitted L* ({f319['loss_opt']:.4f})",
    )
    ax_l.annotate(
        f"{l_law['emp_minus_pred_3e19_mnats']:+.1f} mnat\nbelow power law",
        xy=(3e19, f319["loss_opt"]),
        xytext=(1.4e18, 1.116),
        fontsize=7.8,
        color=BUDGET_COLORS[3e19],
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": BUDGET_COLORS[3e19], "lw": 1.1},
    )
    ax_l.set_xscale("log")
    ax_l.set_xlim(2.2e17, 5.5e19)
    ax_l.set_ylim(1.104, 1.200)
    ax_l.set_xlabel("Compute Budget C (FLOPs)")
    ax_l.set_ylabel("Minimum Loss L*(C) (nats)")
    ax_l.set_title("C. Optimal Loss L*(C) Steepens at 3e19")
    ax_l.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.4)

    _save_fig(fig, out_svg, preview_dir)


def plot_fig2_cause1(
    waves: dict[str, list[RunRow]],
    summary: dict[str, Any],
    out_svg: Path,
    preview_dir: Path | None,
) -> None:
    """Fig 2: Cause 1 - LR(T) decays too fast + beta2 clamps at 0.80; H3 fixes both."""
    _setup_matplotlib()
    w1_by_b = _group_by_budget(waves["w1_unmodified"])
    w5_by_b = _group_by_budget(waves["w5_t03_b95"])

    fig, (ax_bowl, ax_iso) = plt.subplots(
        1, 2, figsize=(10.6, 4.7), gridspec_kw={"width_ratios": [1.05, 1.25], "wspace": 0.28}
    )

    abls = {row["run_id"]: row for row in summary["cause1_d512_ablation"]}
    b95_ids = [
        "w2-lr-c1e19-d512-x05",
        "w2-b2-c1e19-d512-b295",
        "w2-lr-c1e19-d512-x15",
        "w5-t03-c1e19-d512",
    ]
    b95_rows = [abls[k] for k in b95_ids if k in abls]
    b95_rows.sort(key=lambda r: r["muonh_lr"])
    lrs = [r["muonh_lr"] * 1e3 for r in b95_rows]
    losses = [r["loss_10_1"] for r in b95_rows]
    ax_bowl.plot(
        lrs,
        losses,
        "-o",
        color="#0072B2",
        lw=2.0,
        ms=6.5,
        label="Fixed beta2 = 0.95 (LR sweep)",
        zorder=4,
    )

    base = abls["w1-c1e19-d512"]
    ax_bowl.scatter(
        [base["muonh_lr"] * 1e3],
        [base["loss_10_1"]],
        marker="s",
        s=75,
        color="#D55E00",
        edgecolors="k",
        lw=0.7,
        zorder=5,
        label="Current baseline (beta2 = 0.80)",
    )
    if "w2-b2-c1e19-d512-b2998" in abls:
        hi = abls["w2-b2-c1e19-d512-b2998"]
        ax_bowl.scatter(
            [hi["muonh_lr"] * 1e3],
            [hi["loss_10_1"]],
            marker="D",
            s=65,
            color="#CC79A7",
            edgecolors="k",
            lw=0.7,
            zorder=5,
            label="Delphi beta2 = 0.9984 (+2.6 mnat)",
        )
        ax_bowl.annotate(
            "+2.6 mnat\n(too high)",
            xy=(hi["muonh_lr"] * 1e3, hi["loss_10_1"]),
            xytext=(hi["muonh_lr"] * 1e3 + 0.65, hi["loss_10_1"] + 0.0022),
            fontsize=7.6,
            color="#CC79A7",
            arrowprops={"arrowstyle": "->", "color": "#CC79A7", "lw": 0.9},
        )

    ax_bowl.annotate(
        "Unmodified\n1.1433",
        xy=(base["muonh_lr"] * 1e3, base["loss_10_1"]),
        xytext=(2.25, 1.1445),
        fontsize=7.6,
        color="#D55E00",
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 0.9},
    )
    if "w2-b2-c1e19-d512-b295" in abls:
        r0 = abls["w2-b2-c1e19-d512-b295"]
        ax_bowl.annotate(
            "-1.6 mnat\n(beta2 only)",
            xy=(r0["muonh_lr"] * 1e3, r0["loss_10_1"]),
            xytext=(r0["muonh_lr"] * 1e3 - 2.35, r0["loss_10_1"] - 0.0018),
            fontsize=7.6,
            color="#0072B2",
            arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 0.9},
        )
    if "w2-lr-c1e19-d512-x15" in abls:
        r15 = abls["w2-lr-c1e19-d512-x15"]
        ax_bowl.annotate(
            "1.5x LR + beta2=0.95\n1.1393 (-4.0 mnat)",
            xy=(r15["muonh_lr"] * 1e3, r15["loss_10_1"]),
            xytext=(r15["muonh_lr"] * 1e3 - 2.45, r15["loss_10_1"] + 0.0040),
            fontsize=7.6,
            fontweight="bold",
            color="#0072B2",
            arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 1.0},
        )
    if "w5-t03-c1e19-d512" in abls:
        rt03 = abls["w5-t03-c1e19-d512"]
        ax_bowl.scatter(
            [rt03["muonh_lr"] * 1e3],
            [rt03["loss_10_1"]],
            marker="*",
            s=140,
            color="#009E73",
            edgecolors="k",
            lw=0.6,
            zorder=6,
        )
        ax_bowl.annotate(
            "H3 (T^-0.3)\n-3.0 mnat",
            xy=(rt03["muonh_lr"] * 1e3, rt03["loss_10_1"]),
            xytext=(rt03["muonh_lr"] * 1e3 - 1.35, rt03["loss_10_1"] + 0.0074),
            fontsize=7.6,
            color="#009E73",
            arrowprops={"arrowstyle": "->", "color": "#009E73", "lw": 0.9},
        )

    d384_abls = {row["run_id"]: row for row in summary["cause1_d384_ablation"]}
    note_lines = ["Fixed C=1e19, d=512 (GBS=512, 9,812 steps)"]
    if "w2-b2-c1e19-d384-b295" in d384_abls:
        d384_b = d384_abls["w2-b2-c1e19-d384-b295"]["delta_mnats"]
        note_lines.append(f"d=384 (GBS=1024): beta2=0.95 -> {d384_b:+.1f} mnat")
    if "w5-t03-c1e19-d384" in d384_abls:
        d384_h = d384_abls["w5-t03-c1e19-d384"]["delta_mnats"]
        note_lines.append(f"d=384 (GBS=1024): H3 -> {d384_h:+.1f} mnat")
    ax_bowl.text(
        0.03,
        0.04,
        "\n".join(note_lines),
        transform=ax_bowl.transAxes,
        fontsize=7.4,
        va="bottom",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )

    ax_bowl.set_xlim(2.0, 9.7)
    ax_bowl.set_ylim(1.1332, 1.1585)
    ax_bowl.set_xlabel("MuonH Learning Rate (× 10⁻³)")
    ax_bowl.set_ylabel("Validation Loss (10:1 weighted, nats)")
    ax_bowl.set_title("A. Controlled Causal Ablation at 1e19, d=512")
    ax_bowl.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.4)

    for b, col in ((1e18, "#0072B2"), (3e18, "#009E73")):
        w1_rows = [r for r in w1_by_b.get(b, []) if not (b == 3e18 and r.hidden_size == 192)]
        w5_rows = w5_by_b.get(b, [])
        ax_iso.plot(
            [r.tokens / 1e9 for r in w1_rows],
            [r.loss_10_1 for r in w1_rows],
            "--o",
            color=col,
            alpha=0.55,
            lw=1.4,
            ms=4.8,
            label=f"{BUDGET_LABELS[b]} Baseline (H1: T^-0.5, beta2>=0.80)",
        )
        if w5_rows:
            ax_iso.plot(
                [r.tokens / 1e9 for r in w5_rows],
                [r.loss_10_1 for r in w5_rows],
                "-s",
                color=col,
                lw=2.0,
                ms=5.4,
                label=f"{BUDGET_LABELS[b]} H3 (T^-0.3, beta2>=0.95)",
            )

    ax_iso.annotate(
        "Short T (<3.5B):\nT^-0.5 over-scales LR\n(H3 saves 1.1-1.6 mnat)",
        xy=(2.35, 1.1798),
        xytext=(0.75, 1.1920),
        fontsize=7.4,
        color="#0072B2",
        arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 0.9},
    )
    ax_iso.annotate(
        "Long T (>=30B):\nT^-0.5 under-scales LR\n& beta2 clamps at 0.80",
        xy=(82.7, 1.1696),
        xytext=(19.0, 1.1552),
        fontsize=7.4,
        color="#009E73",
        arrowprops={"arrowstyle": "->", "color": "#009E73", "lw": 0.9},
    )

    ax_iso.set_xscale("log")
    ax_iso.set_xlim(0.65, 185.0)
    ax_iso.set_ylim(1.1535, 1.2165)
    ax_iso.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}B"))
    ax_iso.set_xlabel("Realized Training Tokens (log scale)")
    ax_iso.set_ylabel("Validation Loss (10:1 weighted, nats)")
    ax_iso.set_title("B. Shallower LR Decay + beta2 Floor Beats Baseline")
    ax_iso.legend(loc="upper center", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=7.2)

    _save_fig(fig, out_svg, preview_dir)


def plot_fig3_cause2(
    waves: dict[str, list[RunRow]],
    summary: dict[str, Any],
    out_svg: Path,
    preview_dir: Path | None,
) -> None:
    """Fig 3: Cause 2 - pow2_ceil 2x step jumps vs residuals, and why 2^16 alone fails at d=768."""
    _setup_matplotlib()
    w1_by_b = _group_by_budget(waves["w1_unmodified"])
    w3_by_b = _group_by_budget(waves["w3_t16"])
    w5_by_b = _group_by_budget(waves["w5_t03_b95"])

    fig = plt.figure(figsize=(10.6, 4.7))
    gs = GridSpec(2, 2, width_ratios=[1.08, 1.0], hspace=0.14, wspace=0.30, figure=fig)
    ax_steps = fig.add_subplot(gs[0, 0])
    ax_res = fig.add_subplot(gs[1, 0], sharex=ax_steps)
    ax_cmp = fig.add_subplot(gs[:, 1])

    rows_319 = w1_by_b[3e19]
    ds = [r.hidden_size for r in rows_319]
    xi_319 = np.arange(len(ds))
    steps_k = [r.total_steps / 1e3 for r in rows_319]
    gbs = [r.global_batch_size for r in rows_319]
    res_map = summary["w1_residuals_mnats"]["3e19"]
    res_vals = [res_map[d] for d in ds]

    ax_steps.plot(xi_319, steps_k, "-o", color="#0072B2", lw=1.9, ms=5.8)
    for idx_k, (d, sk, bval) in enumerate(zip(ds, steps_k, gbs)):
        if sk < 9.5:
            dx, dy = (0, -13)
        elif d == 448:
            dx, dy = (-12, 6)
        elif d == 576:
            dx, dy = (14, 4)
        else:
            dx, dy = (0, 7)
        ax_steps.annotate(
            f"{bval}",
            xy=(idx_k, sk),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=6.9,
            color="#333333",
        )
    ax_steps.text(0.02, 0.94, "Numbers = GBS (seq)", transform=ax_steps.transAxes, va="top", fontsize=7.0, color="#444444")
    ax_steps.axhline(10.0, color="#D55E00", ls=":", lw=1.1, alpha=0.8)
    ax_steps.text(6.6, 9.5, "10k steps", ha="center", va="top", fontsize=7.2, color="#D55E00")
    ax_steps.set_ylim(6.0, 17.5)
    ax_steps.set_ylabel("Training Steps (k)")
    ax_steps.set_title("A. 3e19 Power-of-Two Step Sawtooth (10 widths)")
    plt.setp(ax_steps.get_xticklabels(), visible=False)

    bar_cols = ["#D55E00" if v > 1.5 else "#56B4E9" for v in res_vals]
    ax_res.axhline(0.0, color="#444444", lw=0.9)
    bars = ax_res.bar(xi_319, res_vals, width=0.62, color=bar_cols, edgecolor="k", lw=0.6, alpha=0.9)
    for idx_k, (_bar, d, val) in enumerate(zip(bars, ds, res_vals)):
        if val > 1.5:
            extra = "\n(45 dead)" if d == 1024 else ""
            ax_res.text(
                idx_k,
                val + 0.25,
                f"+{val:.1f}{extra}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color="#D55E00",
            )
    ax_res.set_ylim(-5.2, 8.2)
    ax_res.set_xticks(xi_319)
    ax_res.set_xticklabels([str(d) for d in ds], fontsize=7.6)
    ax_res.set_xlabel("Model Hidden Width d (at C = 3e19)")
    ax_res.set_ylabel("Parabola Residual\n(obs - fit, mnat)")

    w1_318 = {r.hidden_size: r for r in w1_by_b[3e18] if r.hidden_size >= 256}
    w3_318 = {r.hidden_size: r for r in w3_by_b.get(3e18, [])}
    w5_318 = {r.hidden_size: r for r in w5_by_b.get(3e18, [])}

    all_ds = sorted(w1_318)
    x = np.arange(len(all_ds))
    w = 0.34

    h2_deltas: list[float] = []
    h2_mask: list[bool] = []
    for d in all_ds:
        if d in w3_318:
            h2_deltas.append((w3_318[d].loss_10_1 - w1_318[d].loss_10_1) * 1000.0)
            h2_mask.append(True)
        else:
            h2_deltas.append(0.0)
            h2_mask.append(False)

    h3_deltas: list[float] = []
    h3_mask: list[bool] = []
    for d in all_ds:
        if d in w5_318:
            h3_deltas.append((w5_318[d].loss_10_1 - w1_318[d].loss_10_1) * 1000.0)
            h3_mask.append(True)
        else:
            h3_deltas.append(0.0)
            h3_mask.append(False)

    ax_cmp.axhline(0.0, color="#333333", lw=1.0)
    ax_cmp.bar(
        x - w / 2,
        h2_deltas,
        width=w,
        color="#E69F00",
        edgecolor="k",
        lw=0.6,
        label="H2: 2^16 step target (keeps T^-0.5 LR)",
    )
    ax_cmp.bar(
        x + w / 2,
        h3_deltas,
        width=w,
        color="#009E73",
        edgecolor="k",
        lw=0.6,
        label="H3: T^-0.3 LR + beta2 >= 0.95 (2^14 target)",
    )

    for idx_i, (xi, val, ok) in enumerate(zip(x - w / 2, h2_deltas, h2_mask)):
        if ok:
            va = "bottom" if val >= 0 else "top"
            dy_bar = 0.14 if val >= 0 else -0.14
            dx_nudge = -0.08 if all_ds[idx_i] == 384 else 0.0
            ax_cmp.text(xi + dx_nudge, val + dy_bar, f"{val:+.2f}", ha="center", va=va, fontsize=7.2, color="#8A5A00")
        elif all_ds[idx_i] == 256:
            ax_cmp.text(xi, 0.14, "n/a", ha="center", va="bottom", fontsize=7.1, color="#777777", style="italic")
        elif all_ds[idx_i] == 896:
            ax_cmp.text(xi, 0.14, "0.00\n(B=32)", ha="center", va="bottom", fontsize=6.7, color="#777777")
    for idx_i, (xi, val, ok) in enumerate(zip(x + w / 2, h3_deltas, h3_mask)):
        if ok:
            va = "bottom" if val >= 0 else "top"
            dy_bar = 0.14 if val >= 0 else -0.14
            dx_nudge = 0.08 if all_ds[idx_i] == 384 else 0.0
            ax_cmp.text(xi + dx_nudge, val + dy_bar, f"{val:+.2f}", ha="center", va=va, fontsize=7.2, color="#00664B")

    idx_768 = all_ds.index(768)
    ax_cmp.annotate(
        "H2 RMS spike\n(RMS = 808,\nlr = 0.00412)",
        xy=(idx_768 - w / 2, h2_deltas[idx_768]),
        xytext=(idx_768 - 2.35, 2.75),
        fontsize=7.5,
        fontweight="bold",
        color="#B85D00",
        arrowprops={"arrowstyle": "->", "color": "#B85D00", "lw": 1.0},
    )

    ax_cmp.set_xticks(x)
    ax_cmp.set_xticklabels([f"d={d}" for d in all_ds])
    ax_cmp.set_ylim(-2.4, 5.15)
    ax_cmp.set_xlabel("Model Hidden Width at C = 3e18")
    ax_cmp.set_ylabel("Validation Loss Change vs Baseline (mnat)\n(negative = better)")
    ax_cmp.set_title("B. Raising Step Target Alone Is Not Uniformly Better")
    ax_cmp.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.4)

    _save_fig(fig, out_svg, preview_dir)


def plot_fig4_cause3(
    waves: dict[str, list[RunRow]],
    summary: dict[str, Any],
    out_svg: Path,
    preview_dir: Path | None,
) -> None:
    """Fig 4: Cause 3 - Low-budget curvature & grid floor vs diminishing H100 wall-clock savings."""
    _setup_matplotlib()
    fits = summary["w1_parabolas_10_1"]
    wc = summary["wallclock_stats"]

    fig = plt.figure(figsize=(10.6, 4.8))
    gs = GridSpec(2, 2, width_ratios=[1.0, 1.15], height_ratios=[1.25, 0.85], hspace=0.16, wspace=0.28, figure=fig)
    ax_curv = fig.add_subplot(gs[:, 0])
    ax_wc = fig.add_subplot(gs[0, 1])
    ax_mfu = fig.add_subplot(gs[1, 1], sharex=ax_wc)

    steps_lbl = ["3e17 -> 1e18", "1e18 -> 3e18", "3e18 -> 1e19", "1e19 -> 3e19"]
    l_vals = [
        fits["3e17"]["loss_opt"],
        fits["1e18"]["loss_opt"],
        fits["3e18"]["loss_opt"],
        fits["1e19"]["loss_opt"],
        fits["3e19"]["loss_opt"],
    ]
    drops_mnat = [(l_vals[i] - l_vals[i + 1]) * 1000.0 for i in range(4)]
    bar_cols = ["#8C8C8C", "#0072B2", "#009E73", "#D55E00"]
    xs = np.arange(len(steps_lbl))
    bars = ax_curv.bar(xs, drops_mnat, width=0.58, color=bar_cols, edgecolor="k", lw=0.6)
    for bar, val in zip(bars, drops_mnat):
        ax_curv.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.6,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax_curv.set_xticks(xs)
    ax_curv.set_xticklabels(steps_lbl, fontsize=8.0)
    ax_curv.set_ylim(0, 34.5)
    ax_curv.set_ylabel("Optimal Loss Reduction |ΔL*| (mnat)")
    ax_curv.set_title("A. Loss Reduction Accelerates Above 3e18")

    bs1 = summary["boundary_sensitivity"]["1e18"]["rel_shift_pct"]
    ax_curv.text(
        0.03,
        0.96,
        f"Scale floor & centering effects:\n"
        f"• 3e17: d* = {fits['3e17']['d_opt_interp']:.0f} (< 384 floor)\n"
        f"• Drop d=128 at 1e18: D* shifts {bs1:+.1f}%\n"
        f"• Add L=2 d=192 at 3e18: RMSE 0.5 -> 1.9 mnat\n"
        f"• Unbracketed 3e19 (d>=512): 244B -> 91.5B",
        transform=ax_curv.transAxes,
        va="top",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.34", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )

    budgets = ["3e17", "1e18", "3e18", "1e19", "3e19"]
    xb = np.arange(len(budgets))
    max_wall_ge256 = [wc[b]["d_ge_256_max_wall_min"] for b in budgets]
    max_wall_all = [wc[b]["max_wall_min"] for b in budgets]
    mean_mfu = [wc[b]["mean_mfu_pct"] for b in budgets]

    b1 = ax_wc.bar(
        xb,
        max_wall_ge256,
        width=0.52,
        color="#56B4E9",
        edgecolor="k",
        lw=0.6,
        label="Slowest run (d >= 256, parallel wall time)",
    )
    for i, (bar, val) in enumerate(zip(b1, max_wall_ge256)):
        if i == 0:
            ax_wc.text(
                bar.get_x() + bar.get_width() + 0.05,
                val - 2.0,
                f"{val:.0f}m",
                ha="left",
                va="bottom",
                fontsize=7.8,
                color="#005580",
                fontweight="bold",
            )
        else:
            ax_wc.text(
                bar.get_x() + bar.get_width() / 2,
                val + 5.0,
                f"{val:.0f}m",
                ha="center",
                va="bottom",
                fontsize=7.9,
                color="#005580",
                fontweight="bold",
            )
    for i, _b in enumerate(budgets):
        if max_wall_all[i] > max_wall_ge256[i] + 1.0:
            ax_wc.scatter(
                [xb[i]],
                [max_wall_all[i]],
                marker="^",
                s=65,
                color="#D55E00",
                edgecolors="k",
                lw=0.6,
                zorder=5,
                label="Slowest w/ d=128 (2.7% MFU)" if i == 0 else None,
            )
            dx_t, dy_t = (0, 26) if i == 0 else (6, 9)
            ax_wc.annotate(
                f"{max_wall_all[i]:.0f}m (d=128)",
                xy=(xb[i], max_wall_all[i]),
                xytext=(dx_t, dy_t),
                textcoords="offset points",
                ha="center",
                fontsize=7.3,
                color="#D55E00",
                arrowprops={"arrowstyle": "-", "color": "#D55E00", "lw": 0.7} if i == 0 else None,
            )

    ax_wc.set_ylim(0, 315)
    ax_wc.set_ylabel("Wall-Clock Time\nper Curve (min)")
    ax_wc.set_title("B. Low Small-Width H100 MFU Caps Savings Below 1e18")
    ax_wc.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=7.3)
    plt.setp(ax_wc.get_xticklabels(), visible=False)

    ax_mfu.plot(
        xb,
        mean_mfu,
        "-D",
        color="#009E73",
        lw=2.0,
        ms=6,
        label="Mean H100 MFU (%)",
        zorder=5,
    )
    ax_mfu.fill_between(xb, 0, mean_mfu, color="#009E73", alpha=0.12)
    for xi, mv in zip(xb, mean_mfu):
        ax_mfu.annotate(
            f"{mv:.1f}%",
            xy=(xi, mv),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
            color="#00664B",
            fontweight="bold",
        )
    ax_mfu.set_xticks(xb)
    ax_mfu.set_xticklabels(budgets)
    ax_mfu.set_ylim(0, 17.5)
    ax_mfu.set_xlabel("Compute Budget C (FLOPs)")
    ax_mfu.set_ylabel("Mean H100\nMFU (%)")

    _save_fig(fig, out_svg, preview_dir)


def generate_markdown_tables(waves: dict[str, list[RunRow]], summary: dict[str, Any]) -> str:
    """Auto-generate exact markdown tables from JSON receipts so zero numbers are hand-copied."""
    lines: list[str] = []

    lines.append("### Auto-Generated Table 1: Unmodified #629 IsoFLOP Parabola Fits (10:1 val loss)")
    lines.append(
        "| Budget | Widths | Best obs d | Best obs loss | D* (tokens) | d* (interp) | L* (nats) | RMSE (mnat) | Interior | Mean MFU | Max wall (d>=256) |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |")
    for b in ("3e17", "1e18", "3e18", "1e19", "3e19"):
        f = summary["w1_parabolas_10_1"][b]
        wc = summary["wallclock_stats"][b]
        w_str = f"{min(wc['widths'])}..{max(wc['widths'])} ({wc['n_runs']}w)"
        if f["is_interior"]:
            interior = "Yes"
        elif f["x_opt"] > f["x_max"]:
            interior = f"No (d={f['best_observed_d']} / high-token edge)"
        else:
            interior = f"No (d={f['best_observed_d']} / low-token edge)"
        lines.append(
            f"| {b} | {w_str} | {f['best_observed_d']} | {f['best_observed_loss']:.5f} | "
            f"{f['x_opt'] / 1e9:.2f}B | {f['d_opt_interp']:.1f} | {f['loss_opt']:.5f} | "
            f"{f['rmse'] * 1000:.2f} | {interior} | {wc['mean_mfu_pct']:.1f}% | "
            f"{wc['d_ge_256_max_wall_min']:.1f}m |"
        )
    lines.append("")

    lines.append("### Auto-Generated Table 2: Controlled Cause 1 Ablations (1e19 d=512 & d=384)")
    lines.append(
        "| Run | Setting | MuonH LR | beta2 | Val loss (10:1) | Delta vs #629 (mnat) | Tail RMS | Peak dead exp |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary["cause1_d512_ablation"]:
        lines.append(
            f"| `{row['run_id']}` | {row['desc']} | {row['muonh_lr']:.5f} ({row['lr_ratio']:.2f}x) | "
            f"{row['beta2']:.4f} | {row['loss_10_1']:.5f} | {row['delta_mnats']:+.2f} | "
            f"{row['rms']:.1f} | {row['dead']:.0f} |"
        )
    for row in summary["cause1_d384_ablation"]:
        lines.append(
            f"| `{row['run_id']}` | d=384: {row['desc']} | {row['muonh_lr']:.5f} ({row['lr_ratio']:.2f}x) | "
            f"{row['beta2']:.4f} | {row['loss_10_1']:.5f} | {row['delta_mnats']:+.2f} | "
            f"{row['rms']:.1f} | {row['dead']:.0f} |"
        )
    lines.append("")

    lines.append("### Auto-Generated Table 3: H3 (T^-0.3 + min_beta2=0.95) vs Unmodified #629")
    lines.append(
        "| Budget | d | GBS | Steps | #629 LR / b2 | H3 LR / b2 | #629 loss | H3 loss | Delta (mnat) |"
    )
    lines.append("| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |")
    for row in summary["h3_paired_deltas"]:
        lines.append(
            f"| {row['budget']} | {row['d']} | {row['gbs']} | {row['steps']:,} | "
            f"{row['w1_lr']:.5f} / {row['w1_b2']:.4f} | {row['h3_lr']:.5f} / {row['h3_b2']:.4f} | "
            f"{row['w1_loss']:.5f} | {row['h3_loss']:.5f} | {row['delta_mnats']:+.2f} |"
        )
    lines.append("")

    lines.append("### Auto-Generated Table 4: Complete Raw Run Log (All Waves)")
    lines.append(
        "| Wave | Run ID | C | d | GBS | Steps | Tokens | MuonH LR | beta2 | Val 10:1 | Val 1:1 | MFU | Wall | GPUs | RMS | Dead |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for wave in WAVE_DIRS:
        for r in waves[wave]:
            lines.append(
                f"| {wave} | `{r.run_id}` | {BUDGET_LABELS[r.budget_flops]} | {r.hidden_size} | "
                f"{r.global_batch_size} | {r.total_steps:,} | {r.tokens / 1e9:.2f}B | "
                f"{r.muonh_lr:.5f} | {r.beta2:.4f} | {r.loss_10_1:.5f} | {r.loss_1_1:.5f} | "
                f"{r.mfu_percent:.1f}% | {r.wall_seconds / 60:.1f}m | {r.world_size} | "
                f"{r.residual_rms_final:.1f} | {r.dead_experts_max:.0f} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Issue #642 summary metrics and SVGs")
    parser.add_argument("--evidence-dir", type=Path, default=Path("evidence"))
    parser.add_argument("--assets-dir", type=Path, default=Path("assets"))
    parser.add_argument("--preview-dir", type=Path, default=Path("evidence/previews"))
    args = parser.parse_args(argv)

    waves = load_all_runs(args.evidence_dir)
    summary = compute_summary(waves)

    (args.evidence_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.evidence_dir / "generated_tables.md").write_text(generate_markdown_tables(waves, summary))

    plot_fig1_unmodified(
        waves, summary, args.assets_dir / "fig1_unmodified_isoflops.svg", args.preview_dir
    )
    plot_fig2_cause1(
        waves, summary, args.assets_dir / "fig2_cause1_lr_and_beta2.svg", args.preview_dir
    )
    plot_fig3_cause2(
        waves, summary, args.assets_dir / "fig3_cause2_pow2_step_sawtooth.svg", args.preview_dir
    )
    plot_fig4_cause3(
        waves, summary, args.assets_dir / "fig4_cause3_scale_floor_and_wallclock.svg", args.preview_dir
    )

    print(f"Generated summary_metrics.json + 4 SVGs from {summary['counts']['total']} completed runs.")
    print("Counts:", summary["counts"])
    print(f"Total H100 hours: {summary['total_h100_hours']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
