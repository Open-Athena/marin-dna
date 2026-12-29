"""Generate 6-budget (3e17-1e20) summary metrics and publication figures for Issue #642."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from isoflops_pilot.analysis import (
    IsoFlopRecord,
    ParabolaFit,
    evaluate_extrapolation_subset,
    fit_isoflop_parabola,
    fit_power_law,
)

WAVES = (
    "w1_unmodified",
    "w2_diagnostics",
    "w3_t16",
    "w4_delphi_lr",
    "w5_t03_b95",
    "w6_fig2_diag",
    "w7_noise",
)
BUDGET_COLORS: dict[float, str] = {
    3e17: "#7F8C8D",
    1e18: "#0072B2",
    3e18: "#009E73",
    1e19: "#E69F00",
    3e19: "#D55E00",
    1e20: "#7E2F8E",
}
BUDGET_LABELS: dict[float, str] = {
    3e17: "3e17",
    1e18: "1e18",
    3e18: "3e18",
    1e19: "1e19",
    3e19: "3e19",
    1e20: "1e20",
}


@dataclass(frozen=True)
class RunRow:
    """Flattened completed run receipt for analysis and plotting."""

    wave: str
    run_id: str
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
    seed: int
    data_seed: int
    loss_10_1: float
    loss_1_1: float
    loss_novel: float
    loss_homologous: float
    wall_seconds: float
    world_size: int
    gpu_hours: float
    mfu_percent: float
    peak_mem_gb: float
    tail_residual_rms: float
    final_residual_rms: float
    max_dead_experts: float
    final_dead_experts: float

    def to_record(self, loss_override: float | None = None) -> IsoFlopRecord:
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
            loss_10_1=self.loss_10_1 if loss_override is None else loss_override,
            loss_1_1=self.loss_1_1,
            global_batch_size=self.global_batch_size,
            wall_seconds=self.wall_seconds,
            mfu_percent=self.mfu_percent,
            peak_mem_gb=self.peak_mem_gb,
            label=self.label,
        )


def _setup_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "svg.fonttype": "path",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _fmt_tokens(val: float, _pos: int = 0) -> str:
    if val >= 1e12:
        return f"{val / 1e12:g}T"
    if val >= 1e9:
        return f"{val / 1e9:g}B"
    if val >= 1e6:
        return f"{val / 1e6:g}M"
    return f"{val:g}"


def _fmt_flops(val: float, _pos: int = 0) -> str:
    if val <= 0:
        return ""
    exp = round(math.log10(val))
    coeff = val / (10.0**exp)
    if abs(coeff - 1.0) < 0.05:
        return f"1e{exp}"
    if abs(coeff - 3.0) < 0.15:
        return f"3e{exp}"
    return f"{val:.0e}"


def load_all_runs(evidence_dir: Path) -> dict[str, list[RunRow]]:
    waves: dict[str, list[RunRow]] = {}
    for w in WAVES:
        wdir = evidence_dir / w
        rows: list[RunRow] = []
        if not wdir.is_dir():
            waves[w] = rows
            continue
        for p in sorted(wdir.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("status") != "completed":
                continue
            sp = d["spec"]
            tags = sp["tags"]
            ms = d["metrics_summary"]
            summ = ms.get("summary", {})
            vf = ms.get("val_wsm", {}).get("final", {})
            world_size = int(sp["nproc_per_node"]) * int(sp["replicas"])
            wall_s = float(d["wall_seconds"])
            tokens = (
                float(sp["total_steps"])
                * float(sp["global_batch_size"])
                * float(sp["seq_len"])
            )
            rows.append(
                RunRow(
                    wave=w,
                    run_id=str(sp["run_id"]),
                    label=str(sp.get("label", w)),
                    budget_flops=float(sp["budget_flops"]),
                    realized_flops=float(tags["realized_flops"]),
                    hidden_size=int(sp["hidden_size"]),
                    num_layers=int(tags["num_layers"]),
                    active_params=int(tags["active_params"]),
                    total_params=int(tags["total_params"]),
                    dense_equiv_params=float(tags["dense_equiv_params"]),
                    train_flops_per_token=int(tags["train_flops_per_token"]),
                    tokens=tokens,
                    global_batch_size=int(sp["global_batch_size"]),
                    total_steps=int(sp["total_steps"]),
                    muonh_lr=float(sp["muonh_lr"]),
                    adam_lr=float(sp["adam_lr"]),
                    beta2=float(sp["beta2"]),
                    seed=int(sp.get("seed", 42)),
                    data_seed=(
                        int(sp["data_seed"])
                        if sp.get("data_seed") is not None
                        else int(sp.get("seed", 42))
                    ),
                    loss_10_1=float(d["primary_loss"]),
                    loss_1_1=float(d["primary_loss_unweighted"]),
                    loss_novel=float(vf.get("tier/novel/loss", float("nan"))),
                    loss_homologous=float(vf.get("tier/homologous/loss", float("nan"))),
                    wall_seconds=wall_s,
                    world_size=world_size,
                    gpu_hours=wall_s * world_size / 3600.0,
                    mfu_percent=float(
                        summ.get("throughput/mfu", {}).get("steady_mean", 0.0)
                    ),
                    peak_mem_gb=float(
                        summ.get("system/peak_mem_gb", {}).get("max", 0.0)
                    ),
                    tail_residual_rms=float(
                        summ.get("activations/residual_rms", {}).get(
                            "last_10pct_mean", 0.0
                        )
                    ),
                    final_residual_rms=float(
                        summ.get("activations/residual_rms", {}).get("final", 0.0)
                    ),
                    max_dead_experts=float(
                        summ.get("moe/dead_experts", {}).get("max", 0.0)
                    ),
                    final_dead_experts=float(
                        summ.get("moe/dead_experts", {}).get("final", 0.0)
                    ),
                )
            )
        rows.sort(key=lambda r: (r.budget_flops, r.hidden_size, r.run_id))
        waves[w] = rows
    return waves


def _group_by_budget(rows: list[RunRow]) -> dict[float, list[RunRow]]:
    grouped: dict[float, list[RunRow]] = {}
    for r in rows:
        grouped.setdefault(r.budget_flops, []).append(r)
    for vals in grouped.values():
        vals.sort(key=lambda r: r.hidden_size)
    return dict(sorted(grouped.items()))


def _parabola_residuals_mnats(rows: list[RunRow], fit: ParabolaFit) -> dict[int, float]:
    out: dict[int, float] = {}
    for r in rows:
        u = math.log10(r.tokens)
        pred = fit.a * u * u + fit.b * u + fit.c
        out[r.hidden_size] = (r.loss_10_1 - pred) * 1000.0
    return out


def _bootstrap_fit_se(
    recs: list[IsoFlopRecord], *, n_boot: int = 500, seed: int = 42
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    d_vals: list[float] = []
    l_vals: list[float] = []
    n = len(recs)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len({recs[int(i)].hidden_size for i in idx}) < 3:
            continue
        bf = fit_isoflop_parabola([recs[int(i)] for i in idx])
        if bf.is_interior and bf.a > 0:
            d_vals.append(bf.x_opt)
            l_vals.append(bf.loss_opt)
    d_se = float(np.std(d_vals)) if len(d_vals) >= 20 else float("nan")
    l_se = float(np.std(l_vals)) if len(l_vals) >= 20 else float("nan")
    return d_se, l_se


def _fit_metric_ladder(
    grouped: dict[float, list[RunRow]],
    getter: Any,
    *,
    only_d128: bool = False,
) -> tuple[dict[float, ParabolaFit], dict[float, tuple[float, float]]]:
    fits: dict[float, ParabolaFit] = {}
    ses: dict[float, tuple[float, float]] = {}
    for b, rows in grouped.items():
        sub = [r for r in rows if (not only_d128) or (r.hidden_size % 128 == 0)]
        recs = [r.to_record(loss_override=float(getter(r))) for r in sub]
        fits[b] = fit_isoflop_parabola(recs)
        ses[b] = _bootstrap_fit_se(recs)
    return fits, ses


def _mnat_per_decade(fits: dict[float, ParabolaFit]) -> list[dict[str, Any]]:
    bs = sorted(fits)
    out: list[dict[str, Any]] = []
    for b1, b2 in itertools.pairwise(bs):
        dl_mnat = (fits[b1].loss_opt - fits[b2].loss_opt) * 1000.0
        dlog = math.log10(b2 / b1)
        out.append(
            {
                "from": BUDGET_LABELS[b1],
                "to": BUDGET_LABELS[b2],
                "delta_mnat": dl_mnat,
                "mnat_per_decade": dl_mnat / dlog,
            }
        )
    return out


def load_exact_reruns(
    evidence_dir: Path, waves: dict[str, list[RunRow]]
) -> list[dict[str, Any]]:
    """Load exact hardware-identical same-seed rerun pairs (#640 vs #642 plus Wave 7 3e17 repeat)."""
    pairs: list[dict[str, Any]] = []
    reruns_path = evidence_dir / "exact_reruns_640_vs_642.json"
    if reruns_path.exists():
        raw = json.loads(reruns_path.read_text(encoding="utf-8"))
        pairs.extend(raw.get("pairs", []))

    w1_map = {(r.budget_flops, r.hidden_size): r for r in waves["w1_unmodified"]}
    w7_map = {r.run_id: r for r in waves.get("w7_noise", [])}
    r2_3e17 = w7_map.get("w7-n-c3e17-d256-m42-d42-r2")
    ref_3e17 = w1_map.get((3e17, 256))
    if r2_3e17 is not None and ref_3e17 is not None:
        diff_m = (r2_3e17.loss_10_1 - ref_3e17.loss_10_1) * 1000.0
        pairs.append(
            {
                "run_id_640": ref_3e17.run_id,
                "run_id_642": r2_3e17.run_id,
                "source_640_path": "w1_unmodified/w1-c3e17-d256.json",
                "budget_flops": 3e17,
                "hidden_size": 256,
                "ep": 1,
                "world_size": r2_3e17.world_size,
                "global_batch_size": r2_3e17.global_batch_size,
                "loss_640": ref_3e17.loss_10_1,
                "loss_642": r2_3e17.loss_10_1,
                "diff_mnat": diff_m,
                "est_single_sd_mnat": abs(diff_m) / math.sqrt(2.0),
            }
        )
    pairs.sort(key=lambda r: (float(r["budget_flops"]), int(r["hidden_size"])))
    return pairs


def compute_noise_summary(
    waves: dict[str, list[RunRow]], exact_reruns: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compute two-way random-effects ANOVA variance decomposition for Wave 7 crossed seed grids."""
    w1_map = {(r.budget_flops, r.hidden_size): r for r in waves["w1_unmodified"]}
    w7_map = {r.run_id: r for r in waves.get("w7_noise", [])}
    seeds = (42, 101, 202)
    grid_specs = [("3e17", 3e17, 256), ("1e18", 1e18, 384), ("3e18", 3e18, 512)]

    by_budget: dict[str, Any] = {}
    combined_sds: list[float] = []
    for b_lbl, b_val, d in grid_specs:
        ref = w1_map[(b_val, d)]
        mat = np.zeros((3, 3), dtype=float)
        mat_11 = np.zeros((3, 3), dtype=float)
        for i, ms in enumerate(seeds):
            for j, ds in enumerate(seeds):
                if ms == 42 and ds == 42:
                    mat[i, j] = 0.0
                    mat_11[i, j] = 0.0
                else:
                    rec = w7_map[f"w7-n-c{b_lbl}-d{d}-m{ms}-d{ds}"]
                    mat[i, j] = (rec.loss_10_1 - ref.loss_10_1) * 1000.0
                    mat_11[i, j] = (rec.loss_1_1 - ref.loss_1_1) * 1000.0

        grand = float(np.mean(mat))
        row_m = np.mean(mat, axis=1)
        col_m = np.mean(mat, axis=0)
        ss_row = 3.0 * float(np.sum((row_m - grand) ** 2))
        ss_col = 3.0 * float(np.sum((col_m - grand) ** 2))
        ss_tot = float(np.sum((mat - grand) ** 2))
        ss_err = max(0.0, ss_tot - ss_row - ss_col)
        ms_row = ss_row / 2.0
        ms_col = ss_col / 2.0
        ms_err = ss_err / 4.0

        var_model = max(0.0, (ms_row - ms_err) / 3.0)
        var_data = max(0.0, (ms_col - ms_err) / 3.0)
        var_resid = max(0.0, ms_err)
        sd_model = math.sqrt(var_model)
        sd_data = math.sqrt(var_data)
        sd_resid = math.sqrt(var_resid)
        sd_combined = math.sqrt(var_model + var_data + var_resid)
        combined_sds.append(sd_combined)

        b_reruns = [
            float(p["diff_mnat"])
            for p in exact_reruns
            if abs(float(p["budget_flops"]) - b_val) / b_val < 0.01
        ]
        sd_gpu_nondet = (
            float(np.sqrt(np.mean(np.square(b_reruns))) / math.sqrt(2.0))
            if b_reruns
            else float("nan")
        )

        by_budget[b_lbl] = {
            "budget_flops": b_val,
            "hidden_size": d,
            "seeds": list(seeds),
            "matrix_10_1_mnat": mat.tolist(),
            "matrix_1_1_mnat": mat_11.tolist(),
            "n_gpu_nondet_pairs": len(b_reruns),
            "sd_gpu_nondet_mnat": sd_gpu_nondet,
            "sd_model_anova_mnat": sd_model,
            "sd_data_anova_mnat": sd_data,
            "sd_resid_anova_mnat": sd_resid,
            "sd_combined_mnat": sd_combined,
            "sd_9cell_raw_mnat": float(np.std(mat, ddof=1)),
            "sd_9cell_raw_1_1_mnat": float(np.std(mat_11, ddof=1)),
            "sd_within_col_mnat": math.sqrt(float(np.mean(np.var(mat, axis=0, ddof=1)))),
            "sd_within_row_mnat": math.sqrt(float(np.mean(np.var(mat, axis=1, ddof=1)))),
        }

    all_diffs = [float(p["diff_mnat"]) for p in exact_reruns]
    ep1_diffs = [float(p["diff_mnat"]) for p in exact_reruns if int(p["ep"]) == 1]
    ep8_diffs = [float(p["diff_mnat"]) for p in exact_reruns if int(p["ep"]) == 8]
    pooled_gpu_sd = (
        float(np.sqrt(np.mean(np.square(all_diffs))) / math.sqrt(2.0))
        if all_diffs
        else float("nan")
    )
    pooled_ep1_sd = (
        float(np.sqrt(np.mean(np.square(ep1_diffs))) / math.sqrt(2.0))
        if ep1_diffs
        else float("nan")
    )
    pooled_ep8_sd = (
        float(np.sqrt(np.mean(np.square(ep8_diffs))) / math.sqrt(2.0))
        if ep8_diffs
        else float("nan")
    )
    pooled_single_sd = math.sqrt(float(np.mean(np.square(combined_sds))))
    return {
        "by_budget": by_budget,
        "exact_reruns_count": len(exact_reruns),
        "exact_reruns_ep1_count": len(ep1_diffs),
        "exact_reruns_ep8_count": len(ep8_diffs),
        "pooled_gpu_nondet_sd_mnat": pooled_gpu_sd,
        "pooled_gpu_nondet_ep1_sd_mnat": pooled_ep1_sd,
        "pooled_gpu_nondet_ep8_sd_mnat": pooled_ep8_sd,
        "pooled_single_run_sd_mnat": pooled_single_sd,
        "pooled_paired_diff_sd_mnat": math.sqrt(2.0) * pooled_single_sd,
        "exact_reruns": exact_reruns,
    }


def compute_summary(
    waves: dict[str, list[RunRow]], noise_summary: dict[str, Any]
) -> dict[str, Any]:
    w1 = waves["w1_unmodified"]
    grouped = _group_by_budget(w1)

    fits_all, ses_all = _fit_metric_ladder(grouped, lambda r: r.loss_10_1)
    fits_128, ses_128 = _fit_metric_ladder(
        grouped, lambda r: r.loss_10_1, only_d128=True
    )
    fits_1_1, ses_1_1 = _fit_metric_ladder(grouped, lambda r: r.loss_1_1)
    fits_novel, ses_novel = _fit_metric_ladder(grouped, lambda r: r.loss_novel)
    fits_hom, ses_hom = _fit_metric_ladder(grouped, lambda r: r.loss_homologous)

    def _pack_fits(
        fits: dict[float, ParabolaFit], ses: dict[float, tuple[float, float]]
    ) -> dict[str, Any]:
        return {
            BUDGET_LABELS[b]: {
                "n_points": f.n_points,
                "d_opt_tokens": f.x_opt,
                "d_opt_se_tokens": ses[b][0],
                "d_opt_interp": f.d_opt_interp,
                "n_active_opt_interp": f.n_active_opt_interp,
                "loss_opt": f.loss_opt,
                "loss_opt_se": ses[b][1],
                "rmse_mnat": f.rmse * 1000.0,
                "is_interior": f.is_interior,
                "best_observed_d": f.best_observed_d,
                "best_observed_loss": f.best_observed_loss,
            }
            for b, f in fits.items()
        }

    all_rows = [r for rs in waves.values() for r in rs]
    per_budget_hw: dict[str, Any] = {}
    for b, rows in grouped.items():
        r256 = [r for r in rows if r.hidden_size >= 256]
        per_budget_hw[BUDGET_LABELS[b]] = {
            "n_widths": len(rows),
            "max_wall_min_all": max(r.wall_seconds / 60.0 for r in rows),
            "max_wall_min_d256": max(r.wall_seconds / 60.0 for r in r256),
            "mean_mfu_all": float(np.mean([r.mfu_percent for r in rows])),
            "mean_mfu_d256": float(np.mean([r.mfu_percent for r in r256])),
            "total_gpu_hours": float(sum(r.gpu_hours for r in rows)),
            "gpu_counts": sorted({r.world_size for r in rows}),
        }

    base_map = {(r.budget_flops, r.hidden_size): r for r in w1}
    h3_pairs: list[dict[str, Any]] = []
    for r in waves["w5_t03_b95"]:
        b_row = base_map[(r.budget_flops, r.hidden_size)]
        h3_pairs.append(
            {
                "budget": BUDGET_LABELS[r.budget_flops],
                "budget_flops": r.budget_flops,
                "hidden_size": r.hidden_size,
                "tokens": r.tokens,
                "gbs": r.global_batch_size,
                "steps": r.total_steps,
                "baseline_loss": b_row.loss_10_1,
                "candidate_loss": r.loss_10_1,
                "delta_mnat": (r.loss_10_1 - b_row.loss_10_1) * 1000.0,
            }
        )

    return {
        "counts": {
            "total_completed_runs": len(all_rows),
            "total_gpu_hours": float(sum(r.gpu_hours for r in all_rows)),
            "by_wave": {w: len(rs) for w, rs in waves.items()},
        },
        "parabolas": {
            "primary_10_1_all": _pack_fits(fits_all, ses_all),
            "primary_10_1_d128": _pack_fits(fits_128, ses_128),
            "unweighted_1_1_all": _pack_fits(fits_1_1, ses_1_1),
            "tier_novel_all": _pack_fits(fits_novel, ses_novel),
            "tier_homologous_all": _pack_fits(fits_hom, ses_hom),
        },
        "loss_slopes_mnat_per_decade": {
            "primary_10_1_all": _mnat_per_decade(fits_all),
            "primary_10_1_d128": _mnat_per_decade(fits_128),
            "tier_novel_all": _mnat_per_decade(fits_novel),
            "tier_homologous_all": _mnat_per_decade(fits_hom),
        },
        "extrapolations": {
            "primary_all_1e18_3e19_to_1e20": evaluate_extrapolation_subset(
                fits_all, [1e18, 3e18, 1e19, 3e19], [1e20]
            ),
            "primary_all_1e18_1e19_to_1e20": evaluate_extrapolation_subset(
                fits_all, [1e18, 3e18, 1e19], [1e20]
            ),
            "primary_all_6pt": evaluate_extrapolation_subset(
                fits_all, [3e17, 1e18, 3e18, 1e19, 3e19, 1e20], []
            ),
            "primary_d128_1e18_3e19_to_1e20": evaluate_extrapolation_subset(
                fits_128, [1e18, 3e18, 1e19, 3e19], [1e20]
            ),
            "primary_d128_1e18_1e19_to_1e20": evaluate_extrapolation_subset(
                fits_128, [1e18, 3e18, 1e19], [1e20]
            ),
            "primary_d128_6pt": evaluate_extrapolation_subset(
                fits_128, [3e17, 1e18, 3e18, 1e19, 3e19, 1e20], []
            ),
            "unweighted_1_1_1e18_3e19_to_1e20": evaluate_extrapolation_subset(
                fits_1_1, [1e18, 3e18, 1e19, 3e19], [1e20]
            ),
            "tier_novel_1e18_3e19_to_1e20": evaluate_extrapolation_subset(
                fits_novel, [1e18, 3e18, 1e19, 3e19], [1e20]
            ),
            "tier_novel_1e18_1e19_to_1e20": evaluate_extrapolation_subset(
                fits_novel, [1e18, 3e18, 1e19], [1e20]
            ),
            "tier_homologous_1e18_3e19_to_1e20": evaluate_extrapolation_subset(
                fits_hom, [1e18, 3e18, 1e19, 3e19], [1e20]
            ),
        },
        "hardware_by_budget": per_budget_hw,
        "noise": noise_summary,
        "paired_t03_b95": {
            "wins": sum(1 for p in h3_pairs if p["delta_mnat"] < 0),
            "total": len(h3_pairs),
            "pairs": h3_pairs,
        },
    }


def _save_fig(fig: plt.Figure, out_svg: Path, preview_dir: Path | None) -> None:
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", bbox_inches="tight")
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / f"{out_svg.stem}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _seed_mc_fit_sd(
    grouped: dict[float, list[RunRow]],
    sd_single_nats: float,
    *,
    only_d128: bool = True,
    n_mc: int = 500,
    seed: int = 12345,
) -> tuple[dict[float, tuple[float, float]], float, float]:
    """Propagate Figure 2 single-run seed SD into parabola minima and 1e20 power-law fits."""
    rng = np.random.default_rng(seed)
    per_b: dict[float, tuple[float, float]] = {}
    fit_bs = [1e18, 3e18, 1e19, 3e19]
    d_draws: dict[float, list[float]] = {b: [] for b in grouped}
    l_draws: dict[float, list[float]] = {b: [] for b in grouped}
    for b, rows in grouped.items():
        sub = [r for r in rows if (not only_d128) or (r.hidden_size % 128 == 0)]
        for _ in range(n_mc):
            eps = rng.normal(0.0, sd_single_nats, size=len(sub))
            j_recs = [
                r.to_record(loss_override=r.loss_10_1 + float(e))
                for r, e in zip(sub, eps, strict=True)
            ]
            jf = fit_isoflop_parabola(j_recs)
            if jf.is_interior and jf.a > 0:
                d_draws[b].append(jf.x_opt)
                l_draws[b].append(jf.loss_opt)
        per_b[b] = (float(np.std(d_draws[b])), float(np.std(l_draws[b])))

    n_pl = min(len(d_draws[b]) for b in fit_bs)
    d20_preds = [
        fit_power_law(fit_bs, [d_draws[b][i] for b in fit_bs], y_name="D").predict(1e20)
        for i in range(n_pl)
    ]
    l20_preds = [
        fit_power_law(fit_bs, [l_draws[b][i] for b in fit_bs], y_name="L").predict(1e20)
        for i in range(n_pl)
    ]
    d20_diff_sd_pct = (
        math.hypot(float(np.std(d20_preds)), per_b[1e20][0]) / float(np.mean(d20_preds)) * 100.0
    )
    l20_diff_sd_mnat = math.hypot(float(np.std(l20_preds)), per_b[1e20][1]) * 1000.0
    return per_b, d20_diff_sd_pct, l20_diff_sd_mnat


def plot_fig1_baseline(
    waves: dict[str, list[RunRow]],
    noise_summary: dict[str, Any],
    out_svg: Path,
    preview_dir: Path | None,
) -> None:
    """Figure 1: 6-budget IsoFLOP curves, residuals vs Fig 2 seed noise, D*(C), and L*(C)."""
    w1 = waves["w1_unmodified"]
    grouped = _group_by_budget(w1)
    fits_all, _ses_all = _fit_metric_ladder(grouped, lambda r: r.loss_10_1)
    fits_128, ses_128 = _fit_metric_ladder(
        grouped, lambda r: r.loss_10_1, only_d128=True
    )
    fits_novel, _ses_novel = _fit_metric_ladder(grouped, lambda r: r.loss_novel)
    fits_hom, _ses_hom = _fit_metric_ladder(grouped, lambda r: r.loss_homologous)

    single_sd_m = float(noise_summary["pooled_single_run_sd_mnat"])
    gpu_sd_m = float(noise_summary["pooled_gpu_nondet_sd_mnat"])
    seed_mc_128, d20_seed_pct, l20_seed_m = _seed_mc_fit_sd(
        grouped, single_sd_m / 1000.0, only_d128=True
    )

    fig = plt.figure(figsize=(14.4, 8.8))
    gs_outer = GridSpec(1, 2, width_ratios=[1.26, 1.0], wspace=0.25)
    gs_left = gs_outer[0].subgridspec(2, 1, height_ratios=[2.15, 1.05], hspace=0.28)
    gs_right = gs_outer[1].subgridspec(2, 1, height_ratios=[1.0, 1.08], hspace=0.33)
    ax_a = fig.add_subplot(gs_left[0, 0])
    ax_res = fig.add_subplot(gs_left[1, 0])
    ax_c = fig.add_subplot(gs_right[0, 0])
    ax_d = fig.add_subplot(gs_right[1, 0])

    # =========================================================================
    # Panel A: Centered IsoFLOP Curves
    # =========================================================================
    endpoint_offsets: dict[float, tuple[tuple[int, int], tuple[int, int]]] = {
        3e17: ((-6, 6), (5, 2)),
        1e18: ((-36, -1), (5, 2)),
        3e18: ((-36, 0), (5, 2)),
        1e19: ((-42, 0), (5, 2)),
        3e19: ((-46, -8), (5, -2)),
        1e20: ((-42, 4), (5, 2)),
    }
    for b, rows in grouped.items():
        col = BUDGET_COLORS[b]
        f = fits_all[b]
        xs = np.array([r.tokens for r in rows])
        ys = np.array([r.loss_10_1 for r in rows])
        even_mask = np.array([r.hidden_size % 128 == 0 for r in rows])
        odd_mask = ~even_mask

        u_grid = np.linspace(
            math.log10(float(xs.min())) - 0.04, math.log10(float(xs.max())) + 0.04, 160
        )
        y_grid = f.a * u_grid * u_grid + f.b * u_grid + f.c
        lbl = f"{BUDGET_LABELS[b]} (D*={f.x_opt / 1e9:.1f}B, RMSE {f.rmse * 1000:.1f}m)"
        ax_a.plot(10.0**u_grid, y_grid, color=col, lw=2.0, label=lbl, zorder=2)
        if even_mask.any():
            ax_a.scatter(xs[even_mask], ys[even_mask], color=col, s=28, zorder=3)
        if odd_mask.any():
            ax_a.scatter(
                xs[odd_mask],
                ys[odd_mask],
                facecolors="white",
                edgecolors=col,
                linewidths=1.4,
                s=32,
                zorder=4,
            )
        ax_a.scatter(
            [f.x_opt],
            [f.loss_opt],
            marker="*",
            s=140,
            color=col,
            edgecolors="black",
            linewidths=0.7,
            zorder=5,
        )

        by_tok = sorted(rows, key=lambda r: r.tokens)
        lo_off, hi_off = endpoint_offsets[b]
        ax_a.annotate(
            f"d={by_tok[0].hidden_size}",
            xy=(by_tok[0].tokens, by_tok[0].loss_10_1),
            xytext=lo_off,
            textcoords="offset points",
            fontsize=7.3,
            color=col,
            fontweight="bold",
        )
        ax_a.annotate(
            f"d={by_tok[-1].hidden_size}",
            xy=(by_tok[-1].tokens, by_tok[-1].loss_10_1),
            xytext=hi_off,
            textcoords="offset points",
            fontsize=7.3,
            color=col,
            fontweight="bold",
        )

    ax_a.set_xscale("log")
    ax_a.xaxis.set_major_formatter(FuncFormatter(_fmt_tokens))
    ax_a.set_xlim(4.2e8, 2.8e12)
    ax_a.set_ylim(1.074, 1.216)
    ax_a.set_xlabel("Realized Training Tokens (log scale)")
    ax_a.set_ylabel("Validation Loss (nats)")
    ax_a.set_title("A. Baseline IsoFLOP Curves (3e17 to 1e20, 44 runs)")
    handles_a, _ = ax_a.get_legend_handles_labels()
    handles_a.extend(
        [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#333333",
                markersize=5.2,
                label="d % 128 == 0",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="white",
                markeredgecolor="#333333",
                markeredgewidth=1.3,
                markersize=5.2,
                label="Odd-64 width (+32 expert d_ff)",
            ),
            Line2D(
                [0],
                [0],
                marker="*",
                color="none",
                markerfacecolor="#555555",
                markeredgecolor="black",
                markersize=8.5,
                label="Fitted interior minimum",
            ),
        ]
    )
    ax_a.legend(handles=handles_a, loc="lower left", frameon=True, framealpha=0.94, fontsize=7.0)

    # =========================================================================
    # Panel B: Parabola Residuals Directly Overlaid on Figure 2 Seed Noise
    # =========================================================================
    bs_ord = sorted(grouped)
    ax_res.axhspan(
        -2.0 * single_sd_m,
        2.0 * single_sd_m,
        color="#D5D8DC",
        alpha=0.35,
        zorder=0,
        label=f"±2 SD seed noise (±{2.0 * single_sd_m:.2f}m, Fig 2)",
    )
    ax_res.axhspan(
        -gpu_sd_m,
        gpu_sd_m,
        color="#ABB2B9",
        alpha=0.38,
        zorder=1,
        label=f"±1 SD GPU non-det. (±{gpu_sd_m:.2f}m, Fig 2)",
    )
    ax_res.axhline(0.0, color="#444444", lw=0.9, ls=":", zorder=2)

    by_b_noise = noise_summary["by_budget"]
    for idx, b in enumerate(bs_ord):
        b_lbl = BUDGET_LABELS[b]
        col = BUDGET_COLORS[b]
        rows = grouped[b]
        resids = _parabola_residuals_mnats(rows, fits_all[b])
        n_pts = len(rows)
        offsets = np.linspace(-0.20, 0.20, n_pts)
        for off, r in zip(offsets, rows, strict=True):
            rv = resids[r.hidden_size]
            if r.hidden_size % 128 == 0:
                ax_res.scatter(
                    [idx + off],
                    [rv],
                    s=28,
                    color=col,
                    edgecolors="black",
                    linewidths=0.45,
                    zorder=4,
                )
            else:
                ax_res.scatter(
                    [idx + off],
                    [rv],
                    s=30,
                    facecolors="white",
                    edgecolors=col,
                    linewidths=1.35,
                    zorder=5,
                )

        # Overlay actual 9-run Wave 7 crossed-seed spread (mean-centered) at 3e17, 1e18, 3e18
        if b_lbl in by_b_noise:
            mat = np.array(by_b_noise[b_lbl]["matrix_10_1_mnat"], dtype=float).ravel()
            centered = mat - float(np.mean(mat))
            x_bar = idx + 0.30
            ax_res.plot(
                [x_bar, x_bar],
                [float(centered.min()), float(centered.max())],
                color="#D55E00",
                lw=2.0,
                zorder=6,
                label="Measured 9-seed spread (Fig 2)" if idx == 0 else None,
            )
            ax_res.scatter(
                [x_bar] * len(centered),
                centered,
                s=11,
                color="#D55E00",
                alpha=0.85,
                zorder=7,
            )

    ax_res.annotate(
        "Batch-doubling spikes\n(3x-5x above seed noise)",
        xy=(4.0 - 0.16, 6.27),
        xytext=(2.55, 5.15),
        fontsize=6.9,
        color="#9C3800",
        fontweight="bold",
        ha="center",
        bbox={"boxstyle": "round,pad=0.20", "fc": "#FFF9F5", "ec": "#E5B293", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 0.9, "shrinkB": 5},
    )
    ax_res.set_xticks(range(len(bs_ord)))
    ax_res.set_xticklabels([BUDGET_LABELS[b] for b in bs_ord])
    ax_res.set_xlim(-0.48, 5.48)
    ax_res.set_ylim(-5.6, 7.6)
    ax_res.set_xlabel("Compute Budget C (FLOPs)")
    ax_res.set_ylabel("Residual (obs - fit, mnat)")
    ax_res.set_title(
        "B. Parabola Residuals vs. Measured Seed Noise (Fig 2)\n"
        "(3e17-1e18 scatter near seed noise; 1e19-1e20 outliers stand far outside)",
        fontsize=9.4,
    )
    ax_res.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.6, ncol=1)

    # =========================================================================
    # Panel C: Direct D*(C) — Width-Bootstrap SE vs. Propagated Fig 2 Seed Noise
    # =========================================================================
    fit_bs = [1e18, 3e18, 1e19, 3e19]
    pl_d_all = fit_power_law(fit_bs, [fits_all[b].x_opt for b in fit_bs], y_name="D_all")
    pl_d_128 = fit_power_law(fit_bs, [fits_128[b].x_opt for b in fit_bs], y_name="D_128")
    c_grid = np.logspace(math.log10(2.4e17), math.log10(1.4e20), 120)

    # Shaded +/-2 SD propagated seed-noise envelope around d%128==0 power law
    y_pl_128 = np.array([pl_d_128.predict(float(c)) for c in c_grid])
    ax_c.fill_between(
        c_grid,
        y_pl_128 * (1.0 - 2.0 * d20_seed_pct / 100.0),
        y_pl_128 * (1.0 + 2.0 * d20_seed_pct / 100.0),
        color="#D55E00",
        alpha=0.14,
        zorder=1,
        label=f"±2 SD seed-noise band (±{2.0 * d20_seed_pct:.1f}%, Fig 2)",
    )
    ax_c.plot(
        c_grid,
        y_pl_128,
        color="#111111",
        lw=2.0,
        label=f"d%128==0 fit (1e18-3e19): $C^{{{pl_d_128.alpha:.3f}}}$",
        zorder=2,
    )
    ax_c.plot(
        c_grid,
        [pl_d_all.predict(float(c)) for c in c_grid],
        color="#777777",
        lw=1.4,
        ls="--",
        label=f"All-widths fit (1e18-3e19): $C^{{{pl_d_all.alpha:.3f}}}$",
        zorder=2,
    )

    for b in sorted(grouped):
        col = BUDGET_COLORS[b]
        f = fits_128[b]
        se_boot = ses_128[b][0]
        se_seed = seed_mc_128[b][0]
        # Outer thin gray bar: width-resampling bootstrap SE (grid/outlier sensitivity)
        ax_c.errorbar(
            [b],
            [f.x_opt],
            yerr=[se_boot],
            fmt="none",
            ecolor="#7F8C8D",
            capsize=2.6,
            lw=1.2,
            zorder=3,
            label="Width-bootstrap SE (grid/outlier sensitivity)" if b == 1e18 else None,
        )
        # Inner thick orange bar: propagated Fig 2 seed-noise SD (1.2%-3.5%)
        ax_c.errorbar(
            [b],
            [f.x_opt],
            yerr=[se_seed],
            fmt="none",
            ecolor="#D55E00",
            capsize=3.2,
            lw=2.2,
            zorder=4,
        )
        if b == 3e17:
            ax_c.scatter(
                [b],
                [f.x_opt],
                s=44,
                facecolors="white",
                edgecolors="#666666",
                linewidths=1.3,
                zorder=5,
            )
        elif b == 1e20:
            ax_c.scatter(
                [b],
                [f.x_opt],
                marker="*",
                s=170,
                color=col,
                edgecolors="black",
                linewidths=0.8,
                zorder=6,
                label="Held-out 1e20 fit min (176.3B)",
            )
        else:
            ax_c.scatter(
                [b],
                [f.x_opt],
                s=44,
                color=col,
                edgecolors="black",
                linewidths=0.7,
                zorder=5,
            )

    pred_128 = pl_d_128.predict(1e20)
    pred_all = pl_d_all.predict(1e20)
    ax_c.annotate(
        f"1e20 d%128==0 pred: {pred_128 / 1e9:.1f}B (+2.0%, inside seed SD)\n"
        f"All-widths pred: {pred_all / 1e9:.1f}B (+17.0%, ~7x seed SD)\n"
        f"Seed noise shifts D* only 1.2-3.5% vs 7-36% grid bootstrap",
        xy=(1e20, fits_128[1e20].x_opt),
        xytext=(2.6e17, 1.45e11),
        fontsize=6.9,
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": "#BBBBBB", "alpha": 0.95},
        arrowprops={
            "arrowstyle": "->",
            "color": "#444444",
            "lw": 1.0,
            "connectionstyle": "arc3,rad=-0.08",
        },
    )
    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.xaxis.set_major_formatter(FuncFormatter(_fmt_flops))
    ax_c.yaxis.set_major_formatter(FuncFormatter(_fmt_tokens))
    ax_c.set_xlim(2.2e17, 1.7e20)
    ax_c.set_ylim(2.0e9, 5.2e11)
    ax_c.set_xlabel("Compute Budget C (FLOPs)")
    ax_c.set_ylabel("Optimal Tokens $D^*(C)$")
    ax_c.set_title("C. Direct Token Law $D^*(C)$ (Grid Bootstrap vs. Seed Noise)")
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.6)

    # =========================================================================
    # Panel D: L*(C) comparing Primary 10:1 vs tier/novel vs tier/homologous
    # =========================================================================
    bs_all = sorted(grouped)
    pl_l_prim = fit_power_law(
        fit_bs, [fits_all[b].loss_opt for b in fit_bs], y_name="L_prim"
    )
    pl_l_nov = fit_power_law(
        fit_bs, [fits_novel[b].loss_opt for b in fit_bs], y_name="L_nov"
    )

    y_nov_grid = np.array([pl_l_nov.predict(float(c)) for c in c_grid])
    y_prim_grid = np.array([pl_l_prim.predict(float(c)) for c in c_grid])
    band_l = 2.0 * l20_seed_m / 1000.0  # +/-2 SD propagated seed noise (~+/-1.0 mnat)

    ax_d.fill_between(
        c_grid,
        y_nov_grid - band_l,
        y_nov_grid + band_l,
        color="#009E73",
        alpha=0.22,
        zorder=1,
    )
    ax_d.fill_between(
        c_grid,
        y_prim_grid - band_l,
        y_prim_grid + band_l,
        color="#777777",
        alpha=0.22,
        zorder=1,
        label=f"±2 SD seed-noise band (±{band_l * 1000:.1f} mnat, Fig 2)",
    )
    ax_d.plot(
        c_grid,
        y_nov_grid,
        color="#009E73",
        lw=1.7,
        ls="--",
        alpha=0.88,
        label="tier/novel power law (1e18-3e19)",
        zorder=2,
    )
    ax_d.plot(
        bs_all,
        [fits_novel[b].loss_opt for b in bs_all],
        "s-",
        color="#009E73",
        mfc="#009E73",
        mec="black",
        ms=5.5,
        lw=1.4,
        label="tier/novel (26.6 -> 24.5 mnat/dec)",
        zorder=4,
    )
    ax_d.plot(
        c_grid,
        y_prim_grid,
        color="#222222",
        lw=1.5,
        ls=":",
        alpha=0.88,
        label="Overall loss power law (1e18-3e19)",
        zorder=2,
    )
    ax_d.plot(
        bs_all,
        [fits_all[b].loss_opt for b in bs_all],
        "o-",
        color="#222222",
        mfc="#222222",
        mec="black",
        ms=5.6,
        lw=1.8,
        label="Overall loss (25.8 -> 64.4 mnat/dec)",
        zorder=5,
    )
    ax_d.plot(
        bs_all,
        [fits_hom[b].loss_opt for b in bs_all],
        "^-",
        color="#C0392B",
        mfc="#C0392B",
        mec="black",
        ms=5.6,
        lw=1.4,
        label="tier/homologous (95% val; 30.8 -> 74.2 mnat/dec)",
        zorder=4,
    )

    ax_d.annotate(
        "tier/novel @ 1e20: -1.0 mnat\n(within ±2 SD seed noise)",
        xy=(1e20, fits_novel[1e20].loss_opt),
        xytext=(3.2e18, 1.186),
        fontsize=7.2,
        color="#007A59",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#009E73", "lw": 1.1},
    )
    ax_d.annotate(
        f"Overall @ 1e20: -17.2 mnat\n(~{17.2 / l20_seed_m:.0f}x seed SD; homology bias)",
        xy=(1e20, fits_all[1e20].loss_opt),
        xytext=(3.5e17, 1.095),
        ha="left",
        fontsize=7.2,
        color="#9B2318",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.24", "fc": "white", "ec": "#E6B0AA", "alpha": 0.95},
        arrowprops={
            "arrowstyle": "->",
            "color": "#C0392B",
            "lw": 1.1,
            "connectionstyle": "arc3,rad=0.10",
            "shrinkB": 5,
        },
    )

    ax_d.set_xscale("log")
    ax_d.xaxis.set_major_formatter(FuncFormatter(_fmt_flops))
    ax_d.set_xlim(2.2e17, 1.7e20)
    ax_d.set_ylim(1.012, 1.216)
    ax_d.set_xlabel("Compute Budget C (FLOPs)")
    ax_d.set_ylabel("Fitted Optimal Loss $L^*(C)$ (nats)")
    ax_d.set_title("D. Optimal Loss $L^*(C)$: Novel DNA vs. Homologous Tier")
    ax_d.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.5)

    _save_fig(fig, out_svg, preview_dir)


def plot_fig2_noise(
    noise_summary: dict[str, Any], out_svg: Path, preview_dir: Path | None
) -> None:
    """Figure 2: Measuring run-to-run validation loss noise across sources and compute scale."""
    by_b = noise_summary["by_budget"]
    reruns = noise_summary["exact_reruns"]
    pooled_gpu_sd = float(noise_summary["pooled_gpu_nondet_sd_mnat"])

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1,
        3,
        figsize=(16.8, 5.15),
        gridspec_kw={"width_ratios": [1.06, 0.96, 1.12], "wspace": 0.38},
    )

    # =========================================================================
    # Panel A: Noise by source across all 3 budgets (ordered ascending by mean SD)
    # =========================================================================
    cats = [
        "Data & mask\nseed (ANOVA)",
        "GPU non-det.\n(same seed)",
        "Model init\nseed (ANOVA)",
        "Combined\n(single run)",
    ]
    x = np.arange(len(cats))
    w = 0.24
    b_styles = [
        ("3e17", -w, "#85C1E9", "#2874A6", "3e17 (3x3: d = 256)"),
        ("1e18", 0.0, "#2E86C1", "#1F618D", "1e18 (3x3: d = 384)"),
        ("3e18", +w, "#1B4F72", "#154360", "3e18 (3x3: d = 512)"),
    ]
    for b_lbl, offset, bar_col, txt_col, leg_lbl in b_styles:
        info = by_b[b_lbl]
        vals = [
            float(info["sd_data_anova_mnat"]),
            float(info["sd_gpu_nondet_mnat"]),
            float(info["sd_model_anova_mnat"]),
            float(info["sd_combined_mnat"]),
        ]
        bars = ax_a.bar(
            x + offset,
            vals,
            width=w,
            color=bar_col,
            edgecolor="black",
            linewidth=0.7,
            label=leg_lbl,
            zorder=3,
        )
        for bar in bars:
            h = bar.get_height()
            ax_a.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.018,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.1,
                color=txt_col,
                fontweight="bold",
            )

    ax_a.axhline(
        pooled_gpu_sd,
        color="#666666",
        ls="--",
        lw=1.1,
        zorder=2,
        label=f"All {len(reruns)} same-seed reruns ({pooled_gpu_sd:.2f})",
    )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cats, fontsize=7.6)
    ax_a.set_ylim(0.0, 1.05)
    ax_a.set_ylabel("Single-Run Validation Loss SD (mnat)")
    ax_a.set_title(
        "A. Noise by Source Across 3 Budgets\n(model init dominates; data order near zero)",
        fontsize=9.4,
    )
    ax_a.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.8)

    # =========================================================================
    # Panel B: 3x3 Crossed Seed Grid Heatmap at 3e18, d = 512
    # =========================================================================
    mat_3e18 = np.array(by_b["3e18"]["matrix_10_1_mnat"], dtype=float)
    im = ax_b.imshow(mat_3e18, cmap="RdBu_r", vmin=-1.7, vmax=1.7, aspect="auto")
    ax_b.grid(False)
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels(["42 (ref)", "101", "202"])
    ax_b.set_yticks([0, 1, 2])
    ax_b.set_yticklabels(["42 (ref)", "101", "202"])
    ax_b.set_xlabel("Data & Mask Order Seed")
    ax_b.set_ylabel("Model Init Seed")
    ax_b.set_title(
        "B. 3x3 Crossed Seed Grid at 3e18, d = 512\n(delta vs (42, 42) reference, mnat)",
        fontsize=9.4,
    )
    for i in range(3):
        for j in range(3):
            val = float(mat_3e18[i, j])
            tag = "0.00\n(ref)" if (i == 0 and j == 0) else f"{val:+.2f}"
            txt_color = "white" if abs(val) > 1.15 else "black"
            ax_b.text(
                j,
                i,
                tag,
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=txt_color,
            )
    ax_b.text(
        0.5,
        -0.16,
        "Horizontal bands: model init shifts rows up to 1.4 mnat; columns stay flat",
        transform=ax_b.transAxes,
        ha="center",
        fontsize=6.9,
        color="#444444",
        style="italic",
    )
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.04)
    cbar.set_label("Loss delta (mnat)", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.4)

    # =========================================================================
    # Panel C: Noise Across Compute Scale (19 same-seed pairs + 3 multi-seed grids)
    # =========================================================================
    budgets_ord = [3e17, 1e18, 3e18, 1e19, 3e19]
    x_map = {b: idx for idx, b in enumerate(budgets_ord)}
    x_lbls = ["3e17", "1e18", "3e18", "1e19", "3e19"]

    ep1 = [r for r in reruns if int(r["ep"]) == 1]
    ep8 = [r for r in reruns if int(r["ep"]) == 8]
    rng = np.random.default_rng(7)
    ax_c.scatter(
        [x_map[float(r["budget_flops"])] + float(rng.uniform(-0.10, 0.10)) for r in ep1],
        [float(r["est_single_sd_mnat"]) for r in ep1],
        s=48,
        color="#5D6D7E",
        alpha=0.82,
        edgecolors="black",
        linewidths=0.65,
        marker="o",
        zorder=3,
        label=f"Same-seed rerun, EP = 1 ({len(ep1)} pairs)",
    )
    ax_c.scatter(
        [x_map[float(r["budget_flops"])] + float(rng.uniform(-0.10, 0.10)) for r in ep8],
        [float(r["est_single_sd_mnat"]) for r in ep8],
        s=56,
        color="#CC79A7",
        alpha=0.90,
        edgecolors="black",
        linewidths=0.65,
        marker="^",
        zorder=4,
        label=f"Same-seed rerun, EP = 8 wide ({len(ep8)} pairs)",
    )

    seed_x = [0, 1, 2]
    seed_y = [
        float(by_b["3e17"]["sd_combined_mnat"]),
        float(by_b["1e18"]["sd_combined_mnat"]),
        float(by_b["3e18"]["sd_combined_mnat"]),
    ]
    pooled_single = float(noise_summary["pooled_single_run_sd_mnat"])
    ax_c.plot(
        seed_x,
        seed_y,
        "-D",
        color="#D55E00",
        mfc="#D55E00",
        mec="black",
        mew=0.9,
        ms=7.8,
        lw=2.0,
        zorder=5,
        label=f"Combined seed SD at min (pooled {pooled_single:.2f})",
    )
    ax_c.axhline(
        pooled_single,
        color="#D55E00",
        ls=":",
        lw=1.1,
        alpha=0.75,
        zorder=2,
    )

    p512 = next(
        r
        for r in reruns
        if abs(float(r["budget_flops"]) - 1e19) / 1e19 < 0.01 and int(r["hidden_size"]) == 512
    )
    ax_c.annotate(
        f"1e19 d = 512 same-seed\nrerun: {float(p512['est_single_sd_mnat']):.2f} mnat",
        xy=(x_map[1e19], float(p512["est_single_sd_mnat"])),
        xytext=(3.78, 0.24),
        fontsize=6.9,
        color="#2C3E50",
        ha="center",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#CCCCCC", "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": "#5D6D7E", "lw": 0.9, "shrinkB": 5},
    )

    ax_c.set_xticks(range(len(x_lbls)))
    ax_c.set_xticklabels(x_lbls)
    ax_c.set_xlim(-0.45, 4.45)
    ax_c.set_ylim(-0.04, 1.15)
    ax_c.set_xlabel("Compute Budget (FLOPs)")
    ax_c.set_ylabel("Estimated Single-Run SD (mnat)")
    ax_c.set_title(
        "C. Noise Across Compute Scale\n(individual same-seed pairs + combined seed SD)",
        fontsize=9.4,
    )
    ax_c.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.7)

    _save_fig(fig, out_svg, preview_dir)


def plot_fig3_lr_beta2(
    waves: dict[str, list[RunRow]],
    noise_summary: dict[str, Any],
    out_svg: Path,
    preview_dir: Path | None,
) -> None:
    """Figure 3: Conceptual 3-panel story of beta2 masking, LR token decay, and breadth."""
    sd_diff = float(noise_summary["pooled_paired_diff_sd_mnat"])
    w1_map = {(r.budget_flops, r.hidden_size): r for r in waves["w1_unmodified"]}
    w2_map = {r.run_id: r for r in waves["w2_diagnostics"]}
    w5_map = {(r.budget_flops, r.hidden_size): r for r in waves["w5_t03_b95"]}
    w6_map = {r.run_id: r for r in waves["w6_fig2_diag"]}

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1,
        3,
        figsize=(16.6, 5.35),
        gridspec_kw={"width_ratios": [1.08, 1.06, 1.12], "wspace": 0.27},
    )

    # =========================================================================
    # Panel A: Diverging interaction plot — Clamped beta2 masks the LR optimum
    # =========================================================================
    base_512 = w1_map[(1e19, 512)]
    b2_95 = w2_map["w2-b2-c1e19-d512-b295"]
    lr_only = w6_map["w6-a-c1e19-d512-t03-b280"]
    both_512 = w5_map[(1e19, 512)]
    b2_998 = w2_map["w2-b2-c1e19-d512-b2998"]
    lr_15_b95 = w2_map["w2-lr-c1e19-d512-x15"]

    m_delphi = both_512.muonh_lr / base_512.muonh_lr
    m_x15 = lr_15_b95.muonh_lr / base_512.muonh_lr

    d_b2 = (b2_95.loss_10_1 - base_512.loss_10_1) * 1000.0
    d_lr = (lr_only.loss_10_1 - base_512.loss_10_1) * 1000.0
    d_both = (both_512.loss_10_1 - base_512.loss_10_1) * 1000.0
    d_high = (b2_998.loss_10_1 - base_512.loss_10_1) * 1000.0
    d_x15 = (lr_15_b95.loss_10_1 - base_512.loss_10_1) * 1000.0

    ax_a.axhspan(
        -2.0 * sd_diff,
        2.0 * sd_diff,
        color="#D5D8DC",
        alpha=0.28,
        zorder=0,
        label=f"±2 SD paired noise (±{2.0 * sd_diff:.2f} mnat)",
    )
    ax_a.axhspan(
        -sd_diff,
        sd_diff,
        color="#ABB2B9",
        alpha=0.34,
        zorder=0,
        label=f"±1 SD paired noise (±{sd_diff:.2f} mnat)",
    )
    ax_a.axhline(0.0, color="#666666", ls=":", lw=1.0, zorder=1)
    ax_a.axvline(1.0, color="#CCCCCC", ls="--", lw=0.9, zorder=1)

    # Clamped beta2 = 0.80 curve (shoots UP with higher LR)
    ax_a.plot(
        [1.0, m_delphi],
        [0.0, d_lr],
        "-o",
        color="#D55E00",
        mfc="#D55E00",
        mec="black",
        mew=0.9,
        ms=8.2,
        lw=2.3,
        zorder=4,
        label="Clamped $\\beta_2$ = 0.80 (3-step memory)",
    )
    # Un-clamped beta2 = 0.95 curve (drops DOWN into clean optimum)
    ax_a.plot(
        [1.0, m_x15, m_delphi],
        [d_b2, d_x15, d_both],
        "-s",
        color="#009E73",
        mfc="#009E73",
        mec="black",
        mew=0.9,
        ms=7.8,
        lw=2.3,
        zorder=5,
        label="Un-clamped $\\beta_2$ = 0.95 (13-step memory)",
    )
    # Marin high-beta2 control at baseline LR
    ax_a.scatter(
        [1.0],
        [d_high],
        marker="D",
        s=76,
        color="#CC79A7",
        edgecolors="black",
        linewidths=0.9,
        zorder=6,
        label="Too slow: Marin $\\beta_2$ = 0.9984",
    )

    # Direct conceptual annotations (zero clutter)
    ax_a.annotate(
        f"Too slow: Marin\n0.9984 (+{d_high:.2f})",
        xy=(1.0, d_high),
        xytext=(1.10, 2.78),
        fontsize=7.2,
        color="#8E3B6B",
        fontweight="bold",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#CC79A7", "lw": 0.9, "shrinkB": 6},
    )
    ax_a.annotate(
        f"With $\\beta_2$ = 0.80:\nhigher LR destabilizes routing (+{d_lr:.2f})",
        xy=(m_delphi, d_lr),
        xytext=(1.47, 0.32),
        fontsize=7.0,
        color="#A84300",
        fontweight="bold",
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#FFF8F3", "ec": "#E5B293", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.0, "shrinkB": 7},
    )
    ax_a.annotate(
        f"With $\\beta_2$ = 0.95:\nhigher LR improves loss\n({d_x15:.2f} at 1.5x; {d_both:.2f} at Delphi)",
        xy=(m_x15, d_x15),
        xytext=(1.42, -1.68),
        fontsize=7.0,
        color="#006B4F",
        fontweight="bold",
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#F2FBF8", "ec": "#9FD8C7", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#009E73", "lw": 1.0, "shrinkB": 7},
    )
    ax_a.text(
        0.985,
        0.18,
        "Baseline\n(0.0)",
        ha="right",
        va="bottom",
        fontsize=7.0,
        color="#555555",
    )
    ax_a.text(
        0.985,
        d_b2 - 0.15,
        f"{d_b2:.2f}",
        ha="right",
        va="top",
        fontsize=7.4,
        color="#006B4F",
        fontweight="bold",
    )

    ax_a.set_xlim(0.86, 1.76)
    ax_a.set_ylim(-4.95, 3.65)
    ax_a.set_xticks([1.0, 1.25, 1.5, m_delphi])
    ax_a.set_xticklabels(["1.0x\n(Baseline)", "1.25x", "1.5x", "1.64x\n(Delphi)"])
    ax_a.set_xlabel("Learning Rate Multiplier (vs Baseline $T^{-0.5}$)")
    ax_a.set_ylabel("Validation Loss Change vs Baseline (mnat; lower = better)")
    ax_a.set_title(
        "A. Clamped $\\beta_2$ Masks the Higher-LR Optimum\n"
        "(41.2B tokens, d = 512, batch = 512)",
        fontsize=9.4,
    )
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=6.4)

    # =========================================================================
    # Panel B: Best LR vs Token Count once beta2 is healthy (>= 0.95)
    # =========================================================================
    t_grid = np.logspace(math.log10(2.5e9), math.log10(6.8e10), 120)
    t_anchor = 3.5e9

    y_complete = np.ones_like(t_grid)
    y_marin = (t_grid / t_anchor) ** (0.5 - 0.346)
    y_delphi = (t_grid / t_anchor) ** (0.5 - 0.300)

    ax_b.plot(
        t_grid,
        y_complete,
        "--",
        color="#555555",
        lw=1.7,
        label="Baseline $T^{-0.5}$ (1.0x reference)",
        zorder=2,
    )
    ax_b.plot(
        t_grid,
        y_marin,
        "-.",
        color="#0072B2",
        lw=1.8,
        label="Marin #7856 ($T^{-0.346}$)",
        zorder=2,
    )
    ax_b.plot(
        t_grid,
        y_delphi,
        "-",
        color="#009E73",
        lw=1.8,
        label="Delphi ($T^{-0.30}$)",
        zorder=2,
    )
    ax_b.axvline(t_anchor, color="#999999", ls=":", lw=1.0, zorder=1)
    ax_b.text(
        t_anchor * 0.95,
        0.69,
        "#629 ref\n(3.5B)",
        ha="right",
        va="bottom",
        fontsize=7.0,
        color="#666666",
        bbox={"boxstyle": "square,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.85},
    )

    sweeps_b = [
        (
            "4.1B",
            w1_map[(1e18, 512)],
            [
                w6_map["w6-b-c1e18-d512-x05"],
                w1_map[(1e18, 512)],
                w5_map[(1e18, 512)],
                w6_map["w6-b-c1e18-d512-x15"],
            ],
        ),
        (
            "12.3B",
            w1_map[(3e18, 512)],
            [
                w6_map["w6-b-c3e18-d512-x05-b95"],
                w6_map["w6-b-c3e18-d512-x10-b95"],
                w5_map[(3e18, 512)],
                w6_map["w6-b-c3e18-d512-x15-b95"],
            ],
        ),
        (
            "41.2B",
            base_512,
            [
                w2_map["w2-lr-c1e19-d512-x05"],
                b2_95,
                lr_15_b95,
                both_512,
            ],
        ),
    ]

    ts_b: list[float] = []
    opts_b: list[float] = []
    err_lo: list[float] = []
    err_hi: list[float] = []
    for _lbl, ref_row, rows in sweeps_b:
        xs = np.array([math.log(r.muonh_lr / ref_row.muonh_lr) for r in rows])
        ys = np.array([r.loss_10_1 for r in rows])
        a_q, b_q, _c_q = np.polyfit(xs, ys, 2)
        u_opt = float(-b_q / (2.0 * a_q))
        m_opt = math.exp(u_opt)
        du = math.sqrt(0.0005 / float(a_q))
        ts_b.append(ref_row.tokens)
        opts_b.append(m_opt)
        err_lo.append(m_opt - math.exp(u_opt - du))
        err_hi.append(math.exp(u_opt + du) - m_opt)

    slope_q, _ = np.polyfit(np.log(ts_b), np.log(opts_b), 1)
    p_emp = float(slope_q - 0.5)

    ax_b.errorbar(
        ts_b,
        opts_b,
        yerr=[err_lo, err_hi],
        fmt="o",
        mfc="#D55E00",
        mec="black",
        mew=1.0,
        ecolor="#D55E00",
        ms=8.2,
        capsize=3.5,
        lw=1.4,
        zorder=6,
        label="Sweep min (bars = flat bowl, +0.5 mnat)",
    )

    ax_b.annotate(
        f"4.1B\n({opts_b[0]:.2f}x)",
        xy=(ts_b[0], opts_b[0]),
        xytext=(6.5e9, 0.78),
        fontsize=7.3,
        color="#B84B00",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 0.9, "shrinkB": 11},
    )
    ax_b.annotate(
        f"12.3B\n({opts_b[1]:.2f}x)",
        xy=(ts_b[1], opts_b[1]),
        xytext=(8.6e9, 0.89),
        fontsize=7.3,
        color="#B84B00",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 0.9, "shrinkB": 11},
    )
    ax_b.annotate(
        f"41.2B ({opts_b[2]:.2f}x): clears 1.0x\n3-sweep fit: LR $\\propto T^{{{p_emp:.2f}}}$",
        xy=(ts_b[2], opts_b[2]),
        xytext=(6.4e10, 0.76),
        fontsize=7.1,
        color="#9C3800",
        fontweight="bold",
        ha="right",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#FFF9F5", "ec": "#E5B293", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.0, "shrinkB": 12},
    )

    ax_b.text(
        0.98,
        0.97,
        "Above 1.0x = baseline\ndecays LR too fast",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        color="#444444",
        bbox={"boxstyle": "round,pad=0.24", "fc": "#F8F9F9", "ec": "#CCCCCC", "alpha": 0.95},
    )

    ax_b.set_xscale("log")
    ax_b.set_xticks([3e9, 5e9, 1e10, 2e10, 4e10])
    ax_b.xaxis.set_major_formatter(FuncFormatter(_fmt_tokens))
    ax_b.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_b.set_xlim(2.5e9, 6.8e10)
    ax_b.set_ylim(0.66, 2.12)
    ax_b.set_xlabel("Training Tokens T at Fixed Width d = 512 (log scale)")
    ax_b.set_ylabel("Best LR / Baseline LR (ratio)")
    ax_b.set_title(
        "B. Once $\\beta_2$ Is Healthy, Best LR Outpaces $T^{-0.5}$\n"
        "(fixed width d = 512, $\\beta_2 \\geq 0.95$)",
        fontsize=9.4,
    )
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.6)

    # =========================================================================
    # Panel C: 14 Paired Runs — Soft blue/tan region shading (LR only vs LR + beta2)
    # =========================================================================
    pairs_c: list[tuple[RunRow, float]] = []
    for r5 in waves["w5_t03_b95"]:
        r1 = w1_map[(r5.budget_flops, r5.hidden_size)]
        pairs_c.append((r5, (r5.loss_10_1 - r1.loss_10_1) * 1000.0))

    pure_lr = [(r, d) for r, d in pairs_c if r.global_batch_size == 32]
    combined = [(r, d) for r, d in pairs_c if r.global_batch_size >= 64]

    ax_c.axhline(0.0, color="#333333", lw=1.0, zorder=2)
    ax_c.axvspan(1.0e9, 4.4e9, color="#D6EAF8", alpha=0.45, zorder=0)
    ax_c.axvspan(4.4e9, 1.8e11, color="#FDEBD0", alpha=0.42, zorder=0)
    ax_c.axhspan(
        -sd_diff,
        sd_diff,
        color="#808B96",
        alpha=0.18,
        zorder=1,
        label=f"±1 SD paired noise (±{sd_diff:.2f} mnat)",
    )
    ax_c.axvline(3.5e9, color="#888888", lw=1.0, ls=":", zorder=2)
    ax_c.text(3.25e9, 0.16, "3.5B\nref", ha="right", va="bottom", fontsize=6.8, color="#555555")

    n_pure_win = sum(1 for _, d in pure_lr if d < 0)
    n_comb_win = sum(1 for _, d in combined if d < 0)
    ax_c.text(
        2.1e9,
        0.83,
        f"LR fix alone\n({n_pure_win}/{len(pure_lr)} improved)",
        ha="center",
        va="top",
        fontsize=7.2,
        color="#1B4F72",
        fontweight="bold",
    )
    ax_c.text(
        2.8e10,
        0.83,
        f"LR + $\\beta_2$ together\n({n_comb_win}/{len(combined)} improved)",
        ha="center",
        va="top",
        fontsize=7.2,
        color="#935116",
        fontweight="bold",
    )
    ax_c.text(
        1.12e9,
        -0.42,
        "<3.5B:\n$T^{-0.3}$ lowers LR",
        ha="left",
        va="top",
        fontsize=6.6,
        color="#1B4F72",
    )

    ax_c.scatter(
        [r.tokens for r, _ in pure_lr],
        [d for _, d in pure_lr],
        s=64,
        color="#0072B2",
        edgecolors="black",
        linewidths=0.75,
        marker="o",
        zorder=4,
        label="LR only (batch = 32, $\\beta_2$ healthy & unchanged)",
    )
    b_styles: list[tuple[float, str, str, str]] = [
        (1e18, "s", "#F39C12", "LR + $\\beta_2$: 1e18 FLOPs (batch 128-1,024)"),
        (3e18, "^", "#E67E22", "LR + $\\beta_2$: 3e18 FLOPs (batch 64-1,024)"),
        (1e19, "D", "#C0392B", "LR + $\\beta_2$: 1e19 FLOPs (batch 512-1,024)"),
    ]
    for b_val, mk, col, lbl in b_styles:
        sub = [(r, d) for r, d in combined if r.budget_flops == b_val]
        ax_c.scatter(
            [r.tokens for r, _ in sub],
            [d for _, d in sub],
            s=62 if b_val != 1e19 else 76,
            color=col,
            edgecolors="black",
            linewidths=0.75,
            marker=mk,
            zorder=5,
            label=lbl,
        )

    ax_c.annotate(
        f"Panel A run\n({d_both:.2f} mnat)",
        xy=(both_512.tokens, d_both),
        xytext=(7.0e9, -2.28),
        fontsize=7.2,
        color="#922B21",
        fontweight="bold",
        ha="left",
        arrowprops={"arrowstyle": "->", "color": "#C0392B", "lw": 1.0, "shrinkB": 7},
    )
    non_win = max(combined, key=lambda item: item[1])
    ax_c.annotate(
        f"Only regression\n(+{non_win[1]:.2f} mnat)",
        xy=(non_win[0].tokens, non_win[1]),
        xytext=(1.9e10, 0.22),
        fontsize=7.0,
        color="#444444",
        ha="left",
        arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.9, "shrinkB": 6},
    )

    ax_c.set_xscale("log")
    ax_c.xaxis.set_major_formatter(FuncFormatter(_fmt_tokens))
    ax_c.set_xlim(1.0e9, 1.8e11)
    ax_c.set_ylim(-3.85, 1.05)
    ax_c.set_xlabel("Training Tokens (log scale; dotted = 3.5B ref)")
    ax_c.set_ylabel("Validation Loss Change vs Baseline (mnat)")
    ax_c.set_title(
        "C. Paired Checks Across Budgets\n"
        "(Delphi $T^{-0.3}$ + $\\beta_2 \\geq 0.95$ vs baseline)",
        fontsize=9.4,
    )
    ax_c.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=6.3)

    _save_fig(fig, out_svg, preview_dir)

def plot_fig4_batch_rounding(
    waves: dict[str, list[RunRow]],
    noise_summary: dict[str, Any],
    out_svg: Path,
    preview_dir: Path | None,
) -> None:
    """Figure 4: Batch-doubling step dips on 3e19 and 1e20, plus 3e18 target_steps 2^14 -> 2^16 A/B."""
    sd_single = float(noise_summary["pooled_single_run_sd_mnat"])
    sd_diff = float(noise_summary["pooled_paired_diff_sd_mnat"])
    w1_grouped = _group_by_budget(waves["w1_unmodified"])
    w1_map = {(r.budget_flops, r.hidden_size): r for r in waves["w1_unmodified"]}

    fig = plt.figure(figsize=(14.8, 6.2))
    gs = GridSpec(
        2, 3, width_ratios=[1.15, 0.95, 0.95], height_ratios=[1.0, 1.05], wspace=0.28, hspace=0.14
    )

    def _plot_sawtooth(col_idx: int, budget: float, title: str) -> None:
        rows = w1_grouped[budget]
        fit = fit_isoflop_parabola([r.to_record() for r in rows])
        resids = _parabola_residuals_mnats(rows, fit)
        ax_top = fig.add_subplot(gs[0, col_idx])
        ax_bot = fig.add_subplot(gs[1, col_idx], sharex=ax_top)

        xs = np.arange(len(rows))
        steps_k = [r.total_steps / 1000.0 for r in rows]
        rv = [resids[r.hidden_size] for r in rows]
        is_dip = [r.total_steps < 10000 for r in rows]

        for i in range(1, len(rows)):
            if rows[i].global_batch_size != rows[i - 1].global_batch_size:
                ax_top.axvline(i - 0.5, color="#AAAAAA", ls="--", lw=0.85, zorder=0)
                ax_bot.axvline(i - 0.5, color="#AAAAAA", ls="--", lw=0.85, zorder=0)

        ax_top.plot(xs, steps_k, "-o", color="#0072B2", lw=1.8, ms=5.5, zorder=3)
        for i, r in enumerate(rows):
            if is_dip[i] or (budget == 1e20 and r.hidden_size == 512):
                off_y = -13
            else:
                off_y = 7
            ax_top.annotate(
                f"{r.global_batch_size}",
                xy=(i, steps_k[i]),
                xytext=(0, off_y),
                textcoords="offset points",
                ha="center",
                fontsize=7.1,
                color="#333333",
                bbox={"boxstyle": "square,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.82},
                zorder=5,
            )
            if is_dip[i]:
                ax_top.scatter([i], [steps_k[i]], color="#D55E00", s=52, zorder=4)
        ax_top.axhspan(8.192, 16.384, color="#EBF5FB", alpha=0.45, zorder=0)
        ax_top.set_ylim(6.0, 18.6)
        if col_idx == 0:
            ax_top.set_ylabel("Training Steps (k)")
        ax_top.set_title(title, fontsize=9.8)
        ax_top.text(
            0.02,
            0.91,
            "Labels = GBS (seq); dashed = 2x B boundary",
            transform=ax_top.transAxes,
            fontsize=6.9,
            color="#444444",
            bbox={"boxstyle": "square,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.88},
            zorder=6,
        )
        plt.setp(ax_top.get_xticklabels(), visible=False)

        bar_colors = ["#D55E00" if d else "#56B4E9" for d in is_dip]
        ax_bot.axhspan(
            -sd_single,
            sd_single,
            color="#ABB2B9",
            alpha=0.28,
            zorder=1,
            label=f"±1 SD seed noise (±{sd_single:.2f}m)",
        )
        ax_bot.axhline(0.0, color="#333333", lw=0.9, zorder=2)
        ax_bot.bar(
            xs, rv, width=0.58, color=bar_colors, edgecolor="black", linewidth=0.6, zorder=3
        )
        if col_idx == 1:
            ax_bot.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)
        for i, r in enumerate(rows):
            if is_dip[i]:
                extra = ""
                if budget == 3e19 and r.hidden_size == 1024:
                    extra = "\n(45 dead exp)"
                elif budget == 1e20 and r.hidden_size == 768:
                    extra = "\n(4 dead exp)"
                ax_bot.annotate(
                    f"+{rv[i]:.1f}{extra}",
                    xy=(i, rv[i]),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    color="#B84B00",
                )
        tick_labels = [
            f"{r.hidden_size}*" if (r.hidden_size % 128 != 0) else f"{r.hidden_size}"
            for r in rows
        ]
        ax_bot.set_xticks(xs)
        ax_bot.set_xticklabels(tick_labels, fontsize=7.8)
        ax_bot.set_ylim(-5.5, 8.8)
        if col_idx == 0:
            ax_bot.set_ylabel("Parabola Residual (obs - fit, mnat)")
            ax_bot.set_xlabel("Model Width d at 3e19 (* = odd-64 width)")
        else:
            ax_bot.set_xlabel("Model Width d at 1e20 (all d % 128 == 0)")

    _plot_sawtooth(0, 3e19, "A. 3e19 Batch-Rounding Steps vs Residuals")
    _plot_sawtooth(1, 1e20, "B. 1e20 (Pure d%128==0) Steps vs Residuals")

    ax_c = fig.add_subplot(gs[:, 2])
    w3_3e18 = sorted(
        [r for r in waves["w3_t16"] if abs(r.budget_flops - 3e18) / 3e18 < 0.01],
        key=lambda r: r.hidden_size,
    )
    xs_c = np.arange(len(w3_3e18))
    deltas_c = [
        (r.loss_10_1 - w1_map[(3e18, r.hidden_size)].loss_10_1) * 1000.0
        for r in w3_3e18
    ]
    colors_c = ["#009E73" if d < 0 else "#D55E00" for d in deltas_c]
    ax_c.axhspan(
        -sd_diff,
        sd_diff,
        color="#ABB2B9",
        alpha=0.28,
        zorder=1,
        label=f"±1 SD paired noise (±{sd_diff:.2f}m)",
    )
    ax_c.axhline(0.0, color="#333333", lw=1.0, zorder=2)
    ax_c.bar(
        xs_c, deltas_c, width=0.55, color=colors_c, edgecolor="black", linewidth=0.7, zorder=3
    )
    ax_c.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.0)

    xlabels_c: list[str] = []
    for i, r in enumerate(w3_3e18):
        b_row = w1_map[(3e18, r.hidden_size)]
        val = deltas_c[i]
        va = "bottom" if val >= 0 else "top"
        off = 4 if val >= 0 else -4
        ax_c.annotate(
            f"{val:+.2f}m",
            xy=(i, val),
            xytext=(0, off),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.2,
            fontweight="bold",
            color="#007A59" if val < 0 else "#B84B00",
        )
        xlabels_c.append(
            f"d={r.hidden_size}\nB:{b_row.global_batch_size}->{r.global_batch_size}\nLR:{b_row.muonh_lr * 1e3:.1f}->{r.muonh_lr * 1e3:.1f}"
        )
    ax_c.annotate(
        "Residual activation RMS\nspiked: 1,258 vs 277\n(normal <= 50)",
        xy=(3, deltas_c[3]),
        xytext=(0.55, 2.75),
        fontsize=7.7,
        color="#B84B00",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#D55E00", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.1},
    )
    ax_c.set_xticks(xs_c)
    ax_c.set_xticklabels(xlabels_c, fontsize=7.6)
    ax_c.set_xlabel("Width d at 3e18 (LR shown in 1e-3)")
    ax_c.set_ylim(-2.1, 4.4)
    ax_c.set_ylabel("Validation Loss Change vs Baseline (mnat, negative = better)")
    ax_c.set_title(
        "C. 3e18 A/B: target_steps 2^14 -> 2^16\n(bundles B/4, LR/2, eps*2, beta2 up)",
        fontsize=9.8,
    )

    _save_fig(fig, out_svg, preview_dir)


def plot_fig5_cost_and_mfu(
    waves: dict[str, list[RunRow]], out_svg: Path, preview_dir: Path | None
) -> None:
    """Figure 5: Pure hardware cost, wall clock, and MFU across all 6 budgets (3e17 to 1e20)."""
    grouped = _group_by_budget(waves["w1_unmodified"])
    bs = sorted(grouped)
    labels = [BUDGET_LABELS[b] for b in bs]
    xs = np.arange(len(bs))

    wall_256 = [
        max(r.wall_seconds / 60.0 for r in grouped[b] if r.hidden_size >= 256)
        for b in bs
    ]
    wall_all = [max(r.wall_seconds / 60.0 for r in grouped[b]) for b in bs]
    mfu_256 = [
        float(np.mean([r.mfu_percent for r in grouped[b] if r.hidden_size >= 256]))
        for b in bs
    ]
    mfu_all = [float(np.mean([r.mfu_percent for r in grouped[b]])) for b in bs]
    gpuh = [float(sum(r.gpu_hours for r in grouped[b])) for b in bs]
    gang_lbls = [
        "8x"
        if max(r.world_size for r in grouped[b]) == 8
        else f"{min(r.world_size for r in grouped[b])}-{max(r.world_size for r in grouped[b])}x"
        for b in bs
    ]

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(14.4, 4.5), gridspec_kw={"wspace": 0.28}
    )

    ax_a.bar(
        xs,
        wall_256,
        width=0.58,
        color="#56B4E9",
        edgecolor="black",
        linewidth=0.7,
        label="Slowest run (d >= 256)",
        zorder=3,
    )
    for i, w in enumerate(wall_256):
        lbl = f"{w:.0f}m\n({gang_lbls[i]})" if w < 120 else f"{w / 60:.1f}h\n({gang_lbls[i]})"
        x_txt = i - 0.14 if i in (0, 1) else float(i)
        ax_a.annotate(
            lbl,
            xy=(x_txt, w),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color="#004C78",
        )

    for i in (0, 1):
        x_tri = i + 0.22
        ax_a.plot([x_tri, x_tri], [wall_256[i], wall_all[i]], color="#D55E00", lw=1.2, zorder=4)
        ax_a.scatter(
            [x_tri],
            [wall_all[i]],
            marker="^",
            s=68,
            color="#D55E00",
            edgecolors="black",
            linewidths=0.7,
            zorder=5,
            label="Slowest w/ d=128 (2.6-2.7% MFU)" if i == 0 else None,
        )
    ax_a.annotate(
        f"{wall_all[0]:.0f}m (d=128)",
        xy=(0.22, wall_all[0]),
        xytext=(0.32, 165),
        ha="center",
        fontsize=7.2,
        color="#B84B00",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.0},
    )
    ax_a.annotate(
        f"{wall_all[1]:.0f}m (d=128)",
        xy=(1.22, wall_all[1]),
        xytext=(1.32, 235),
        ha="center",
        fontsize=7.2,
        color="#B84B00",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.0},
    )
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(labels)
    ax_a.set_ylim(0, 630)
    ax_a.set_xlabel("Compute Budget C (FLOPs)")
    ax_a.set_ylabel("Parallel Wall-Clock Time (min)")
    ax_a.set_title("A. Slowest Run per Curve (gang size)")
    ax_a.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.5)

    ax_b.plot(
        xs, mfu_256, "-D", color="#009E73", lw=2.0, ms=6.2, label="Mean MFU (d >= 256)", zorder=4
    )
    ax_b.plot(
        xs,
        mfu_all,
        "--o",
        color="#666666",
        lw=1.3,
        ms=5.0,
        label="Mean MFU (all widths incl. d<256)",
        zorder=3,
    )
    ax_b.fill_between(xs, 0, mfu_256, color="#009E73", alpha=0.10)
    for i, m in enumerate(mfu_256):
        ax_b.annotate(
            f"{m:.1f}%",
            xy=(i, m),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color="#007A59",
        )
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(labels)
    ax_b.set_ylim(0, 16.5)
    ax_b.set_xlabel("Compute Budget C (FLOPs)")
    ax_b.set_ylabel("Mean H100 MFU (%)")
    ax_b.set_title("B. Small Widths Under-Utilize H100s")
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.5)

    def _pack_128_hours(rows: list[RunRow], cap: int = 128) -> float:
        jobs = sorted(
            [(r.wall_seconds / 3600.0, int(r.world_size)) for r in rows if r.hidden_size >= 256],
            reverse=True,
        )
        running: list[tuple[float, int]] = []
        t = 0.0
        rem = list(jobs)
        while rem:
            used = sum(g for _, g in running)
            placed = False
            for idx, (dur, g) in enumerate(rem):
                if used + g <= cap:
                    running.append((t + dur, g))
                    rem.pop(idx)
                    placed = True
                    break
            if not placed:
                t = min(et for et, _ in running)
                running = [(et, g) for et, g in running if et > t + 1e-9]
        return max((et for et, _ in running), default=t)

    wall_128 = [_pack_128_hours(grouped[b]) for b in bs]
    fast_rows = [r for b in bs[1:5] for r in grouped[b]]
    fast_gpuh = sum(gpuh[1:5])
    fast_wall_128 = _pack_128_hours(fast_rows)

    bar_cols = ["#7F8C8D", "#0072B2", "#009E73", "#E69F00", "#D55E00", "#7E2F8E"]
    ax_c.bar(xs, gpuh, width=0.58, color=bar_cols, edgecolor="black", linewidth=0.7, zorder=3)
    for i, g in enumerate(gpuh):
        lbl_c = f"{g:,.0f}h\n(~{wall_128[i]:.1f}h)" if i >= 3 else f"{g:,.0f}h"
        ax_c.annotate(
            lbl_c,
            xy=(i, g),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            linespacing=1.15,
        )
    ax_c.axvspan(
        0.55,
        4.45,
        color="#EBF5FB",
        alpha=0.55,
        zorder=0,
        label=f"Fast ladder (1e18-3e19:\n{fast_gpuh:,.0f} GPU-h, ~{fast_wall_128:.1f}h on 128 H100s)",
    )
    ax_c.set_yscale("log")
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(labels)
    ax_c.set_ylim(5, 9500)
    ax_c.set_xlabel("Compute Budget C (FLOPs)")
    ax_c.set_ylabel("Total Curve Cost (H100 GPU-hours, log)")
    ax_c.set_title("C. GPU-Hours (and 128-H100 Wall Time)")
    ax_c.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2)

    _save_fig(fig, out_svg, preview_dir)


def plot_fig6_weighting(
    waves: dict[str, list[RunRow]], out_svg: Path, preview_dir: Path | None
) -> None:
    """Figure 6: 10:1 non-repeat-to-repeat weighted vs 1:1 unweighted validation loss."""
    w1 = waves["w1_unmodified"]
    grouped = _group_by_budget(w1)
    w1_map = {(r.budget_flops, r.hidden_size): r for r in w1}
    w2_map = {r.run_id: r for r in waves["w2_diagnostics"]}
    w4_map = {r.run_id: r for r in waves["w4_delphi_lr"]}
    w6_map = {r.run_id: r for r in waves["w6_fig2_diag"]}

    fits_w_128, ses_w_128 = _fit_metric_ladder(grouped, lambda r: r.loss_10_1, only_d128=True)
    fits_u_128, ses_u_128 = _fit_metric_ladder(grouped, lambda r: r.loss_1_1, only_d128=True)
    fits_w_all, ses_w_all = _fit_metric_ladder(grouped, lambda r: r.loss_10_1, only_d128=False)
    fits_u_all, ses_u_all = _fit_metric_ladder(grouped, lambda r: r.loss_1_1, only_d128=False)

    bs = sorted(grouped)
    fit_bs = [1e18, 3e18, 1e19, 3e19]
    pl_lw = fit_power_law(fit_bs, [fits_w_all[b].loss_opt for b in fit_bs], y_name="Lw")
    pl_lu = fit_power_law(fit_bs, [fits_u_all[b].loss_opt for b in fit_bs], y_name="Lu")
    pl_dw = fit_power_law(fit_bs, [fits_w_128[b].x_opt for b in fit_bs], y_name="Dw")
    pl_du = fit_power_law(fit_bs, [fits_u_128[b].x_opt for b in fit_bs], y_name="Du")

    ab_pairs: list[tuple[str, float, float]] = []
    for r5 in waves["w5_t03_b95"]:
        r1 = w1_map[(r5.budget_flops, r5.hidden_size)]
        ab_pairs.append(
            (
                "Fig 3C (paired LR + beta2)",
                (r5.loss_10_1 - r1.loss_10_1) * 1000.0,
                (r5.loss_1_1 - r1.loss_1_1) * 1000.0,
            )
        )
    for r3 in waves["w3_t16"]:
        if r3.budget_flops == 3e18:
            r1 = w1_map[(r3.budget_flops, r3.hidden_size)]
            ab_pairs.append(
                (
                    "Fig 4C (target_steps A/B)",
                    (r3.loss_10_1 - r1.loss_10_1) * 1000.0,
                    (r3.loss_1_1 - r1.loss_1_1) * 1000.0,
                )
            )
    extra_pairs: list[tuple[str, RunRow, RunRow]] = [
        ("Fig 3A (beta2 & LR A/Bs)", w1_map[(1e19, 512)], w2_map["w2-b2-c1e19-d512-b295"]),
        ("Fig 3A (beta2 & LR A/Bs)", w1_map[(1e19, 512)], w2_map["w2-b2-c1e19-d512-b2998"]),
        ("Fig 3A (beta2 & LR A/Bs)", w1_map[(1e19, 512)], w2_map["w2-lr-c1e19-d512-x05"]),
        ("Fig 3A (beta2 & LR A/Bs)", w1_map[(1e19, 512)], w2_map["w2-lr-c1e19-d512-x15"]),
        ("Fig 3A (beta2 & LR A/Bs)", w1_map[(1e19, 512)], w6_map["w6-a-c1e19-d512-t03-b280"]),
        ("Fig 3A (beta2 & LR A/Bs)", w1_map[(1e19, 384)], w2_map["w2-b2-c1e19-d384-b295"]),
        ("Fig 3A (beta2 & LR A/Bs)", w1_map[(1e18, 512)], w4_map["w4-d03-c1e18-d512"]),
        ("Fig 3B (LR sweeps)", w1_map[(1e18, 512)], w6_map["w6-b-c1e18-d512-x05"]),
        ("Fig 3B (LR sweeps)", w1_map[(1e18, 512)], w6_map["w6-b-c1e18-d512-x15"]),
        ("Fig 3B (LR sweeps)", w1_map[(3e18, 512)], w6_map["w6-b-c3e18-d512-x05-b95"]),
        ("Fig 3B (LR sweeps)", w1_map[(3e18, 512)], w6_map["w6-b-c3e18-d512-x10-b95"]),
        ("Fig 3B (LR sweeps)", w1_map[(3e18, 512)], w6_map["w6-b-c3e18-d512-x15-b95"]),
    ]
    for grp, rf, r in extra_pairs:
        ab_pairs.append(
            (grp, (r.loss_10_1 - rf.loss_10_1) * 1000.0, (r.loss_1_1 - rf.loss_1_1) * 1000.0)
        )

    dws = np.array([x[1] for x in ab_pairs])
    dus = np.array([x[2] for x in ab_pairs])
    r_ab = float(np.corrcoef(dws, dus)[0, 1])
    n_agree = int(np.sum((dws < 0) == (dus < 0)))

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(16.0, 4.9), gridspec_kw={"width_ratios": [1.05, 1.05, 1.05], "wspace": 0.27}
    )
    c_grid = np.logspace(math.log10(2.4e17), math.log10(1.4e20), 120)

    # Panel A: Optimal Loss Scaling L*(C)
    ax_a.plot(
        c_grid,
        [pl_lw.predict(float(c)) for c in c_grid],
        ":",
        color="#222222",
        lw=1.5,
        alpha=0.85,
        label="10:1 power law (1e18-3e19)",
        zorder=2,
    )
    ax_a.errorbar(
        bs,
        [fits_w_all[b].loss_opt for b in bs],
        yerr=[ses_w_all[b][1] for b in bs],
        fmt="o-",
        color="#222222",
        mfc="#222222",
        mec="black",
        ms=5.8,
        lw=1.8,
        capsize=2.5,
        label="10:1 weighted (used in Figs 1-5)",
        zorder=4,
    )
    ax_a.plot(
        c_grid,
        [pl_lu.predict(float(c)) for c in c_grid],
        "--",
        color="#0072B2",
        lw=1.5,
        alpha=0.85,
        label="1:1 power law (1e18-3e19)",
        zorder=2,
    )
    ax_a.errorbar(
        bs,
        [fits_u_all[b].loss_opt for b in bs],
        yerr=[ses_u_all[b][1] for b in bs],
        fmt="D-",
        color="#0072B2",
        mfc="#0072B2",
        mec="black",
        ms=5.4,
        lw=1.7,
        capsize=2.5,
        label="1:1 unweighted (all bases equal)",
        zorder=5,
    )
    gap_w = (fits_w_all[1e20].loss_opt - pl_lw.predict(1e20)) * 1000.0
    gap_u = (fits_u_all[1e20].loss_opt - pl_lu.predict(1e20)) * 1000.0
    ax_a.text(
        0.97,
        0.96,
        f"Parallel curves (1:1 sits 12-18 mnat lower)\n"
        f"Same superlinear bend at 1e20:\n"
        f"  10:1 weighted: {gap_w:.1f} mnat vs fit\n"
        f"  1:1 unweighted: {gap_u:.1f} mnat vs fit",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=6.9,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#F8F9F9", "ec": "#CCCCCC", "alpha": 0.95},
    )
    ax_a.set_xscale("log")
    ax_a.xaxis.set_major_formatter(FuncFormatter(_fmt_flops))
    ax_a.set_xlim(2.2e17, 1.7e20)
    ax_a.set_ylim(1.045, 1.208)
    ax_a.set_xlabel("Compute Budget C (FLOPs)")
    ax_a.set_ylabel("Fitted Optimal Loss L*(C) (nats)")
    ax_a.set_title("A. Optimal Loss Scaling L*(C)\n(10:1 weighted vs 1:1 unweighted)")
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=6.9)

    # Panel B: Optimal Tokens D*(C)
    ax_b.plot(
        c_grid,
        [pl_dw.predict(float(c)) for c in c_grid],
        "-",
        color="#222222",
        lw=1.9,
        label=f"10:1 fit (1e18-3e19): $C^{{{pl_dw.alpha:.3f}}}$",
        zorder=2,
    )
    ax_b.plot(
        c_grid,
        [pl_du.predict(float(c)) for c in c_grid],
        "--",
        color="#0072B2",
        lw=1.7,
        label=f"1:1 fit (1e18-3e19): $C^{{{pl_du.alpha:.3f}}}$",
        zorder=3,
    )
    bs_arr = np.array(bs, dtype=float)
    ax_b.errorbar(
        bs_arr * 0.93,
        [fits_w_128[b].x_opt for b in bs],
        yerr=[ses_w_128[b][0] for b in bs],
        fmt="o",
        color="#222222",
        mfc="#222222",
        mec="black",
        ms=6.2,
        capsize=2.5,
        lw=1.2,
        label="10:1 fitted $D^*$ (±1 SE)",
        zorder=4,
    )
    ax_b.errorbar(
        bs_arr * 1.07,
        [fits_u_128[b].x_opt for b in bs],
        yerr=[ses_u_128[b][0] for b in bs],
        fmt="D",
        color="#0072B2",
        mfc="white",
        mec="#0072B2",
        mew=1.5,
        ms=6.0,
        capsize=2.5,
        lw=1.2,
        label="1:1 fitted $D^*$ (±1 SE)",
        zorder=5,
    )
    pred_dw_20 = pl_dw.predict(1e20)
    pred_du_20 = pl_du.predict(1e20)
    err_dw = (pred_dw_20 - fits_w_128[1e20].x_opt) / fits_w_128[1e20].x_opt * 100.0
    err_du = (pred_du_20 - fits_u_128[1e20].x_opt) / fits_u_128[1e20].x_opt * 100.0
    ax_b.text(
        0.04,
        0.96,
        f"Held-out 1e20 prediction:\n"
        f"  10:1: {pred_dw_20/1e9:.1f}B vs {fits_w_128[1e20].x_opt/1e9:.1f}B ({err_dw:+.1f}%)\n"
        f"  1:1:  {pred_du_20/1e9:.1f}B vs {fits_u_128[1e20].x_opt/1e9:.1f}B ({err_du:+.1f}%)\n"
        f"Discrete best width matches 6/6",
        transform=ax_b.transAxes,
        va="top",
        fontsize=7.0,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#F8F9F9", "ec": "#CCCCCC", "alpha": 0.95},
    )
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.xaxis.set_major_formatter(FuncFormatter(_fmt_flops))
    ax_b.yaxis.set_major_formatter(FuncFormatter(_fmt_tokens))
    ax_b.set_xlim(2.2e17, 1.7e20)
    ax_b.set_ylim(2.0e9, 4.5e11)
    ax_b.set_xlabel("Compute Budget C (FLOPs)")
    ax_b.set_ylabel("Optimal Tokens $D^*(C)$ (d % 128 == 0)")
    ax_b.set_title("B. Optimal Token Scaling $D^*(C)$\n(points slightly offset horizontally)")
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.9)

    # Panel C: All 30 Paired A/B Loss Deltas
    lim_lo, lim_hi = -4.8, 12.8
    ax_c.plot(
        [lim_lo, lim_hi],
        [lim_lo, lim_hi],
        "--",
        color="#777777",
        lw=1.2,
        label="y = x (exact agreement)",
        zorder=1,
    )
    ax_c.axhline(0.0, color="#BBBBBB", lw=0.8, zorder=1)
    ax_c.axvline(0.0, color="#BBBBBB", lw=0.8, zorder=1)
    styles = {
        "Fig 3A (beta2 & LR A/Bs)": ("s", "#009E73", 58),
        "Fig 3B (LR sweeps)": ("^", "#D55E00", 60),
        "Fig 3C (paired LR + beta2)": ("o", "#0072B2", 56),
        "Fig 4C (target_steps A/B)": ("D", "#CC79A7", 56),
    }
    for grp, (mk, col, sz) in styles.items():
        sub = [x for x in ab_pairs if x[0] == grp]
        ax_c.scatter(
            [x[1] for x in sub],
            [x[2] for x in sub],
            s=sz,
            marker=mk,
            color=col,
            edgecolors="black",
            linewidths=0.65,
            zorder=4,
            label=grp,
        )
    ax_c.text(
        0.04,
        0.96,
        f"{len(ab_pairs)} paired A/B checks (Figs 3-4):\n"
        f"  Pearson r = {r_ab:.4f}\n"
        f"  Sign agreement: {n_agree}/{len(ab_pairs)}\n"
        f"  (2 flips are ties within ±0.07 mnat)",
        transform=ax_c.transAxes,
        va="top",
        fontsize=7.0,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#F8F9F9", "ec": "#CCCCCC", "alpha": 0.95},
    )
    ax_c.set_xlim(lim_lo, lim_hi)
    ax_c.set_ylim(lim_lo, lim_hi)
    ax_c.set_xlabel("Loss Change, 10:1 Weighted (mnat)")
    ax_c.set_ylabel("Loss Change, 1:1 Unweighted (mnat)")
    ax_c.set_title("C. Paired A/B Loss Deltas Across Figs 3-4\n(negative = better than baseline)")
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.8)

    _save_fig(fig, out_svg, preview_dir)

def generate_markdown_tables(
    waves: dict[str, list[RunRow]], summary: dict[str, Any]
) -> str:
    del waves
    n_runs = summary["counts"]["total_completed_runs"]
    lines = [f"# Issue #642 Generated Tables ({n_runs} completed runs, 3e17 to 1e20)", ""]
    lines.append("## Centered Baseline Parabola Fits (Primary 10:1, All Widths)")
    lines.append(
        "| Budget | Widths | D* (B) | d* | L* (nats) | RMSE (mnat) | Mean MFU | GPU-hours |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for b_lbl, info in summary["parabolas"]["primary_10_1_all"].items():
        hw = summary["hardware_by_budget"][b_lbl]
        lines.append(
            f"| {b_lbl} | {info['n_points']} | {info['d_opt_tokens'] / 1e9:.2f} | "
            f"{info['d_opt_interp']:.1f} | {info['loss_opt']:.5f} | {info['rmse_mnat']:.2f} | "
            f"{hw['mean_mfu_all']:.1f}% | {hw['total_gpu_hours']:.1f} |"
        )
    lines.append("")
    lines.append("## Pure d % 128 == 0 Parabola Fits (Primary 10:1)")
    lines.append("| Budget | Widths | D* (B) | d* | L* (nats) | RMSE (mnat) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for b_lbl, info in summary["parabolas"]["primary_10_1_d128"].items():
        lines.append(
            f"| {b_lbl} | {info['n_points']} | {info['d_opt_tokens'] / 1e9:.2f} | "
            f"{info['d_opt_interp']:.1f} | {info['loss_opt']:.5f} | {info['rmse_mnat']:.2f} |"
        )
    lines.append("")
    lines.append("## Run-to-Run Noise Decomposition (Wave 7, 3x3 Crossed Seeds + Exact Reruns)")
    lines.append(
        "| Budget | Width | GPU non-det. SD (mnat) | Model init SD (mnat) | Data/mask SD (mnat) | Residual SD (mnat) | Combined SD (mnat) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for b_lbl, info in summary["noise"]["by_budget"].items():
        lines.append(
            f"| {b_lbl} | {info['hidden_size']} | {info['sd_gpu_nondet_mnat']:.2f} | "
            f"{info['sd_model_anova_mnat']:.2f} | {info['sd_data_anova_mnat']:.2f} | "
            f"{info['sd_resid_anova_mnat']:.2f} | {info['sd_combined_mnat']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Issue #642 analysis and figures")
    parser.add_argument("--evidence-dir", type=Path, default=Path("evidence"))
    parser.add_argument("--assets-dir", type=Path, default=Path("assets"))
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    _setup_matplotlib()
    waves = load_all_runs(args.evidence_dir)
    exact_reruns = load_exact_reruns(args.evidence_dir, waves)
    noise_summary = compute_noise_summary(waves, exact_reruns)
    summary = compute_summary(waves, noise_summary)

    (args.evidence_dir / "summary_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.evidence_dir / "generated_tables.md").write_text(
        generate_markdown_tables(waves, summary), encoding="utf-8"
    )

    plot_fig1_baseline(
        waves, noise_summary, args.assets_dir / "fig1_baseline_isoflops.svg", args.preview_dir
    )
    plot_fig2_noise(
        noise_summary, args.assets_dir / "fig2_run_noise.svg", args.preview_dir
    )
    plot_fig3_lr_beta2(
        waves, noise_summary, args.assets_dir / "fig3_lr_and_beta2.svg", args.preview_dir
    )
    plot_fig4_batch_rounding(
        waves, noise_summary, args.assets_dir / "fig4_batch_rounding_steps.svg", args.preview_dir
    )
    plot_fig5_cost_and_mfu(
        waves, args.assets_dir / "fig5_compute_cost_and_mfu.svg", args.preview_dir
    )
    plot_fig6_weighting(
        waves, args.assets_dir / "fig6_weighting_check.svg", args.preview_dir
    )
    print(
        f"Generated 6 SVGs in {args.assets_dir} for "
        f"{summary['counts']['total_completed_runs']} runs."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
