"""Deterministic publication-grade CDS eval ladder SVG/PNG figure suite (Dropdown 5 invariants)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from marin_dna.evals.cds_ladder.schema import (
    DomainGroup,
    TaskId,
)

MODEL_STYLES: dict[str, dict[str, Any]] = {
    "mdna2": {"color": "#1d4ed8", "marker": "o", "linestyle": "-", "lw": 2.3, "zorder": 6},
    "evo2_7b": {"color": "#d97706", "marker": "s", "linestyle": "-", "lw": 2.0, "zorder": 5},
    "evo2_7b_8kb": {
        "color": "#ea580c",
        "marker": "^",
        "linestyle": "--",
        "lw": 1.6,
        "mfc": "white",
        "mew": 1.5,
        "zorder": 4,
    },
    "evo2_1b": {"color": "#7c3aed", "marker": "D", "linestyle": "-.", "lw": 1.8, "zorder": 4},
    "carbon_a_1.2b": {
        "color": "#059669",
        "marker": "*",
        "linestyle": ":",
        "lw": 1.9,
        "ms": 8.0,
        "zorder": 3,
    },
    "generanno_prok_0.5b": {
        "color": "#0f766e",
        "marker": "*",
        "linestyle": ":",
        "lw": 1.9,
        "ms": 8.0,
        "zorder": 3,
    },
}


def _apply_pub_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "path",
            "svg.hashsalt": "mdna2-issue-664-v1",
        }
    )


def _save_fig(fig: Any, out_svg: Path, out_png: Path | None = None, dpi: int = 200) -> None:
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", metadata={"Date": None}, bbox_inches="tight")
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _extract_domain_task_value(
    summary: dict[str, Any],
    *,
    domain_group: str,
    task_id: str,
    metric: str,
    pos_zone: str = "uniform",
) -> tuple[float | None, float | None]:
    for row in summary.get("domain_summary", []):
        if (
            row.get("domain_group") == domain_group
            and row.get("task_id") == task_id
            and row.get("pos_zone") == pos_zone
        ):
            return row.get(metric), row.get(f"{metric}_se")
    return None, None


def render_overview_figure(
    summaries_by_key: dict[str, dict[str, Any]],
    *,
    display_labels: dict[str, str],
    out_svg: Path,
    out_png: Path | None = None,
) -> None:
    """Figure 1: Side-by-side Eukaryota (P1 + L1-L6) and Prokaryota (P1 + L1-L3) overview."""
    _apply_pub_rc()
    fig, (ax_euk, ax_prok) = plt.subplots(
        1, 2, figsize=(11.2, 4.7), dpi=180, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    # Panel A: Eukaryota (6 clades) — isolated P1 bay + L1..L6 ladder
    euk_ladder = [TaskId.L1, TaskId.L2, TaskId.L3, TaskId.L4, TaskId.L5, TaskId.L6]
    x_ladder_euk = np.arange(1, len(euk_ladder) + 1, dtype=np.float64) + 0.35
    ax_euk.axvspan(-0.45, 0.55, color="#f1f5f9", alpha=0.85, zorder=0)
    ax_euk.axvline(0.55, color="#94a3b8", linestyle="--", linewidth=1.0, zorder=1)

    euk_order = ["carbon_a_1.2b", "evo2_7b", "evo2_7b_8kb", "mdna2", "evo2_1b"]
    for key in euk_order:
        if key not in summaries_by_key:
            continue
        summ = summaries_by_key[key]
        st = MODEL_STYLES[key]
        lbl = display_labels.get(key, key)
        ms = st.get("ms", 6.2)
        mfc = st.get("mfc", st["color"])
        mew = st.get("mew", 1.0)
        p1_val, p1_se = _extract_domain_task_value(
            summ, domain_group=DomainGroup.EUKARYOTA, task_id=TaskId.P1, metric="strand_nt_f1"
        )
        # Small horizontal jitter only for overlapping 8kb control vs 16kb Evo 2 7B on P1
        x_p1 = 0.08 if key == "evo2_7b_8kb" else (-0.06 if key == "evo2_7b" else 0.0)
        if p1_val is not None:
            ax_euk.errorbar(
                [x_p1],
                [p1_val],
                yerr=[p1_se or 0.0],
                fmt=st["marker"],
                color=st["color"],
                markerfacecolor=mfc,
                markeredgewidth=mew,
                markersize=ms,
                capsize=2.8,
                zorder=st["zorder"],
            )
        xs, ys, yerrs = [], [], []
        for x, tid in zip(x_ladder_euk, euk_ladder, strict=True):
            v, se = _extract_domain_task_value(
                summ, domain_group=DomainGroup.EUKARYOTA, task_id=tid, metric="paired_win_rate"
            )
            if v is not None:
                xs.append(x)
                ys.append(v)
                yerrs.append(se or 0.0)
        if xs:
            ax_euk.errorbar(
                xs,
                ys,
                yerr=yerrs,
                label=lbl,
                color=st["color"],
                marker=st["marker"],
                markerfacecolor=mfc,
                markeredgewidth=mew,
                markersize=ms,
                linestyle=st["linestyle"],
                linewidth=st["lw"],
                capsize=2.5,
                zorder=st["zorder"],
            )
    ax_euk.set_xlim(-0.48, x_ladder_euk[-1] + 0.42)
    ax_euk.set_xticks([0.0, *x_ladder_euk.tolist()])
    ax_euk.set_xticklabels(
        [
            "P1\nnt F1",
            "L1\nInterg.",
            "L2\nncRNA",
            "L3\nIntron",
            "L4\nUTR\n(5/6)",
            "L5\nlncRNA\n(4/6)",
            "L6\nPseudo\n(5/6)",
        ]
    )
    ax_euk.set_ylim(0.47, 1.045)
    ax_euk.set_ylabel("Score (P1 strand nt F1  |  L1-L6 paired win-rate)")
    ax_euk.set_title("A. Eukaryota (6 clades; L4/L6: 5/6, L5: 4/6)")
    ax_euk.grid(axis="y", alpha=0.25)
    ax_euk.text(
        0.0, 1.025, "Prevalence\nanchor", ha="center", va="top", fontsize=7.6, color="#475569"
    )
    ax_euk.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 0.02),
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#e2e8f0",
        fontsize=8.0,
    )

    # Panel B: Prokaryota (2 clades) — isolated P1 bay + L1..L3 ladder (zoomed y-axis for legibility)
    prok_ladder = [TaskId.L1, TaskId.L2, TaskId.L3]
    x_ladder_prok = np.arange(1, len(prok_ladder) + 1, dtype=np.float64) + 0.35
    ax_prok.axvspan(-0.45, 0.55, color="#f1f5f9", alpha=0.85, zorder=0)
    ax_prok.axvline(0.55, color="#94a3b8", linestyle="--", linewidth=1.0, zorder=1)

    prok_order = ["generanno_prok_0.5b", "evo2_7b", "evo2_7b_8kb", "mdna2", "evo2_1b"]
    for key in prok_order:
        if key not in summaries_by_key:
            continue
        summ = summaries_by_key[key]
        st = MODEL_STYLES[key]
        lbl = display_labels.get(key, key)
        ms = st.get("ms", 6.2)
        mfc = st.get("mfc", st["color"])
        mew = st.get("mew", 1.0)
        p1_val, p1_se = _extract_domain_task_value(
            summ, domain_group=DomainGroup.PROKARYOTA, task_id=TaskId.P1, metric="strand_nt_f1"
        )
        x_p1 = 0.08 if key == "evo2_7b_8kb" else (-0.06 if key == "evo2_7b" else 0.0)
        if p1_val is not None:
            ax_prok.errorbar(
                [x_p1],
                [p1_val],
                yerr=[p1_se or 0.0],
                fmt=st["marker"],
                color=st["color"],
                markerfacecolor=mfc,
                markeredgewidth=mew,
                markersize=ms,
                capsize=2.8,
                zorder=st["zorder"],
                label=lbl if key == "evo2_7b_8kb" else None,
            )
        xs, ys, yerrs = [], [], []
        for x, tid in zip(x_ladder_prok, prok_ladder, strict=True):
            v, se = _extract_domain_task_value(
                summ, domain_group=DomainGroup.PROKARYOTA, task_id=tid, metric="paired_win_rate"
            )
            if v is not None:
                xs.append(x)
                ys.append(v)
                yerrs.append(se or 0.0)
        if xs:
            ax_prok.errorbar(
                xs,
                ys,
                yerr=yerrs,
                label=lbl,
                color=st["color"],
                marker=st["marker"],
                markerfacecolor=mfc,
                markeredgewidth=mew,
                markersize=ms,
                linestyle=st["linestyle"],
                linewidth=st["lw"],
                capsize=2.5,
                zorder=st["zorder"],
            )
    ax_prok.set_xlim(-0.48, x_ladder_prok[-1] + 0.42)
    ax_prok.set_xticks([0.0, *x_ladder_prok.tolist()])
    ax_prok.set_xticklabels(["P1\nnt F1", "L1\nInterg.", "L2\nncRNA", "L3\nFlank"])
    ax_prok.set_ylim(0.955, 1.003)
    ax_prok.set_ylabel("Score (zoomed 0.955 - 1.00)")
    ax_prok.set_title("B. Prokaryota (2 clades; zoomed scale)")
    ax_prok.grid(axis="y", alpha=0.25)
    ax_prok.text(
        0.5,
        0.03,
        "L6 omitted: 0/33 bacteria & 1/31 archaea >= 50 pairs",
        transform=ax_prok.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.6,
        color="#475569",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax_prok.legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.13),
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#e2e8f0",
        fontsize=7.9,
    )

    fig.tight_layout(w_pad=2.2)
    _save_fig(fig, out_svg, out_png)


def render_diagnostics_figure(
    summaries_by_key: dict[str, dict[str, Any]],
    *,
    display_labels: dict[str, str],
    flops_by_key: dict[str, float],
    out_svg: Path,
    out_png: Path | None = None,
) -> None:
    """Figure 2: 2x2 Compute Scaling, B3/B4 Boundaries, L6 Homology/Tandem, Seen/Unseen + T. thermophila."""
    _apply_pub_rc()
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), dpi=180)
    ax_comp, ax_bnd, ax_l6, ax_gen = axes.flat

    # Panel A: Training Compute Efficiency (Euk Macro vs log10 Training FLOPs)
    for key in ["mdna2", "evo2_1b", "evo2_7b", "carbon_a_1.2b"]:
        if key not in summaries_by_key or key not in flops_by_key:
            continue
        summ = summaries_by_key[key]
        euk_m = summ.get("overall", {}).get("euk_macro")
        fl = flops_by_key[key]
        if euk_m is None:
            continue
        st = MODEL_STYLES[key]
        ms = 10.5 if key == "carbon_a_1.2b" else 8.5
        ax_comp.scatter(
            [fl],
            [euk_m],
            color=st["color"],
            marker=st["marker"],
            s=ms * 11,
            zorder=st["zorder"],
            edgecolors="white" if key != "carbon_a_1.2b" else "#064e3b",
            linewidths=0.9,
        )
    # Connect Evo 2 1B -> 7B with subtle dashed line to highlight scale jump
    if "evo2_1b" in summaries_by_key and "evo2_7b" in summaries_by_key:
        ax_comp.plot(
            [flops_by_key["evo2_1b"], flops_by_key["evo2_7b"]],
            [
                summaries_by_key["evo2_1b"]["overall"]["euk_macro"],
                summaries_by_key["evo2_7b"]["overall"]["euk_macro"],
            ],
            color="#94a3b8",
            linestyle="--",
            linewidth=1.1,
            zorder=1,
        )
    # Clean non-overlapping callout annotations
    ann_offsets = {
        "mdna2": (10, -26, "mdna2 #659 (8 kb MLM)\n0.902 @ 8.6e19 FLOPs"),
        "evo2_1b": (10, -6, "Evo 2 1B-base\n0.775 @ ~6.0e21"),
        "evo2_7b": (-118, -28, "Evo 2 7B-base\n0.926 @ ~8.8e22"),
        "carbon_a_1.2b": (
            -155,
            -22,
            "Carbon-A-1.2B (sup. ceiling)\n0.969 @ >=7.7e21 (pre + >=1 ep SFT)",
        ),
    }
    for key, (dx, dy, txt) in ann_offsets.items():
        if key in summaries_by_key and key in flops_by_key:
            ax_comp.annotate(
                txt,
                xy=(flops_by_key[key], summaries_by_key[key]["overall"]["euk_macro"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.0,
                color=MODEL_STYLES[key]["color"],
                fontweight="bold" if key == "mdna2" else "normal",
                arrowprops={"arrowstyle": "-", "color": "#cbd5e1", "lw": 0.8},
            )
    ax_comp.set_xscale("log")
    ax_comp.set_xlim(3e19, 3e23)
    ax_comp.set_ylim(0.73, 1.005)
    ax_comp.set_xlabel("Training FLOPs (log scale; exact for mdna2, 6ND for baselines)")
    ax_comp.set_ylabel("Eukaryota Macro (P1 + L1-L6)")
    ax_comp.set_title("A. Compute Efficiency on Eukaryota CDS Recognition")
    ax_comp.grid(True, which="major", alpha=0.25)

    # Panel B: Structured Boundary Localization B3 & B4 (Eukaryota) — NO connecting line across B3/B4
    b3_slots = [
        (TaskId.B3, "midpoint", "B3\nMid"),
        (TaskId.B3, "boundary_5p", "B3\n5' Donor"),
        (TaskId.B3, "boundary_3p", "B3\n3' Acc"),
    ]
    b4_slots = [
        (TaskId.B4, "midpoint", "B4\nMid"),
        (TaskId.B4, "boundary_5p", "B4\n5' Start"),
        (TaskId.B4, "boundary_3p", "B4\n3' Stop"),
    ]
    x_b3 = np.array([0.0, 1.0, 2.0])
    x_b4 = np.array([3.3, 4.3, 5.3])
    ax_bnd.axvline(2.65, color="#94a3b8", linestyle="--", linewidth=1.0)
    for key in ["carbon_a_1.2b", "evo2_7b", "mdna2", "evo2_1b"]:
        if key not in summaries_by_key:
            continue
        summ = summaries_by_key[key]
        st = MODEL_STYLES[key]
        for x_arr, slots, do_lbl in ((x_b3, b3_slots, True), (x_b4, b4_slots, False)):
            xs, ys, yerrs = [], [], []
            for x, (tid, zone, _lbl) in zip(x_arr, slots, strict=True):
                v, se = _extract_domain_task_value(
                    summ,
                    domain_group=DomainGroup.EUKARYOTA,
                    task_id=tid,
                    metric="paired_win_rate",
                    pos_zone=zone,
                )
                if v is not None:
                    xs.append(x)
                    ys.append(v)
                    yerrs.append(se or 0.0)
            if xs:
                ax_bnd.errorbar(
                    xs,
                    ys,
                    yerr=yerrs,
                    label=display_labels.get(key, key) if do_lbl else None,
                    color=st["color"],
                    marker=st["marker"],
                    markersize=st.get("ms", 5.8),
                    linestyle=st["linestyle"],
                    linewidth=st["lw"],
                    capsize=2.2,
                )
    ax_bnd.set_xticks([*x_b3.tolist(), *x_b4.tolist()])
    ax_bnd.set_xticklabels([s[2] for s in b3_slots] + [s[2] for s in b4_slots])
    ax_bnd.set_ylim(0.70, 1.015)
    ax_bnd.set_ylabel("Paired win-rate")
    ax_bnd.set_title("B. Boundary Localization (B3: 6/6 clades; B4: 5/6 excl. Protozoa)")
    ax_bnd.grid(axis="y", alpha=0.25)
    ax_bnd.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        edgecolor="#e2e8f0",
        fontsize=7.8,
    )

    # Panel C: L6 Homologous Pseudogene Stratification (Identity Decay + Retrocopy vs Tandem)
    id_bins = ["<75%", "75-85%", "85-95%", ">95%"]
    x_id = np.array([0.0, 1.0, 2.0, 3.0])
    x_type = np.array([4.25, 5.25])
    ax_l6.axvline(3.62, color="#94a3b8", linestyle="--", linewidth=1.0)
    for key in ["carbon_a_1.2b", "evo2_7b", "evo2_7b_8kb", "mdna2", "evo2_1b"]:
        if key not in summaries_by_key:
            continue
        summ = summaries_by_key[key]
        st = MODEL_STYLES[key]
        mfc = st.get("mfc", st["color"])
        mew = st.get("mew", 1.0)
        l6_id = {
            r["identity_bin"]: r["paired_win_rate"]
            for r in summ.get("diagnostics", {}).get("l6_by_local_identity", [])
            if r.get("domain_group") == DomainGroup.EUKARYOTA
        }
        xs = [x for x, b in zip(x_id, id_bins, strict=True) if b in l6_id]
        ys = [l6_id[b] for b in id_bins if b in l6_id]
        if xs:
            ax_l6.plot(
                xs,
                ys,
                label=display_labels.get(key, key),
                color=st["color"],
                marker=st["marker"],
                markerfacecolor=mfc,
                markeredgewidth=mew,
                markersize=st.get("ms", 5.8),
                linestyle=st["linestyle"],
                linewidth=st["lw"],
            )
        l6_sc = {
            r["label"]: r["paired_win_rate"]
            for r in summ.get("diagnostics", {}).get("l6_by_same_contig", [])
            if r.get("domain_group") == DomainGroup.EUKARYOTA
        }
        t_keys = ["retrocopy_cross_contig", "tandem_same_contig"]
        if all(tk in l6_sc for tk in t_keys):
            ax_l6.plot(
                x_type,
                [l6_sc[tk] for tk in t_keys],
                color=st["color"],
                marker=st["marker"],
                markerfacecolor=mfc,
                markeredgewidth=mew,
                markersize=st.get("ms", 5.8),
                linestyle=st["linestyle"],
                linewidth=st["lw"],
            )
    ax_l6.set_xticks([*x_id.tolist(), *x_type.tolist()])
    ax_l6.set_xticklabels(
        ["<75%", "75-85%", "85-95%", ">95%", "Retrocopy\n(diff chr)", "Tandem\n(same chr)"]
    )
    ax_l6.set_ylim(0.44, 0.96)
    ax_l6.set_ylabel("L6 Paired win-rate")
    ax_l6.set_title("C. L6 Pseudogene Homology Decay & Context (Eukaryota, 5/6 clades)")
    ax_l6.grid(axis="y", alpha=0.25)
    ax_l6.legend(
        loc="lower left",
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#e2e8f0",
        fontsize=7.2,
    )

    # Panel D: Generalization (Animal Seen vs Unseen P1 & L6) + T. thermophila Table-6 P1
    groups = [
        "Animal P1\nSeen",
        "Animal P1\nUnseen",
        "Animal L6\nSeen",
        "Animal L6\nUnseen",
        "T. therm.\nP1 (Tbl 6)",
    ]
    x_g = np.arange(len(groups), dtype=np.float64)
    bar_models = ["carbon_a_1.2b", "evo2_7b", "mdna2", "evo2_1b"]
    width = 0.19
    for idx, key in enumerate(bar_models):
        if key not in summaries_by_key:
            continue
        summ = summaries_by_key[key]
        diags = summ.get("diagnostics", {})
        asu = {
            (r["task_id"], r["source_split"]): (r["mean"], r.get("se") or 0.0)
            for r in diags.get("animal_seen_vs_unseen", [])
            if r.get("pos_zone") == "uniform"
        }
        tt_rows = {
            r["task_id"]: r.get("strand_nt_f1")
            for r in diags.get("nonstandard_code_t_thermophila", [])
            if r.get("pos_zone") == "uniform"
        }
        vals = [
            asu.get(("P1", "carbon_a_seen"), (np.nan, 0.0))[0],
            asu.get(("P1", "carbon_a_unseen"), (np.nan, 0.0))[0],
            asu.get(("L6", "carbon_a_seen"), (np.nan, 0.0))[0],
            asu.get(("L6", "carbon_a_unseen"), (np.nan, 0.0))[0],
            tt_rows.get("P1", np.nan),
        ]
        errs = [
            asu.get(("P1", "carbon_a_seen"), (0.0, 0.0))[1],
            asu.get(("P1", "carbon_a_unseen"), (0.0, 0.0))[1],
            asu.get(("L6", "carbon_a_seen"), (0.0, 0.0))[1],
            asu.get(("L6", "carbon_a_unseen"), (0.0, 0.0))[1],
            0.0,
        ]
        offset = (idx - (len(bar_models) - 1) / 2.0) * width
        ax_gen.bar(
            x_g + offset,
            vals,
            width=width * 0.92,
            yerr=errs,
            capsize=2.0,
            color=MODEL_STYLES[key]["color"],
            alpha=0.88 if key != "carbon_a_1.2b" else 0.72,
            hatch="///" if key == "carbon_a_1.2b" else None,
            edgecolor="white",
            label=display_labels.get(key, key),
        )
    ax_gen.axvline(3.5, color="#94a3b8", linestyle="--", linewidth=1.0)
    ax_gen.set_xticks(x_g)
    ax_gen.set_xticklabels(groups)
    ax_gen.set_ylim(0.30, 1.20)
    ax_gen.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_gen.set_ylabel("Score (P1 nt F1  |  L6 win-rate)")
    ax_gen.set_title("D. Seen vs Unseen Generalization & Non-Standard Code")
    ax_gen.grid(axis="y", alpha=0.25)
    ax_gen.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#e2e8f0",
        fontsize=7.2,
    )

    fig.tight_layout(h_pad=2.4, w_pad=2.0)
    _save_fig(fig, out_svg, out_png)


def render_calibration_and_slices_figure(
    step4a_receipt: dict[str, Any],
    summaries_by_key: dict[str, dict[str, Any]],
    *,
    out_svg: Path,
    out_png: Path | None = None,
) -> None:
    """Figure 3 (Collapsed Details): Probe Calibration Ablation + Anti-Shortcut + Clade Delta Heatmap."""
    _apply_pub_rc()
    fig, axes = plt.subplots(
        1, 3, figsize=(12.2, 4.1), dpi=180, gridspec_kw={"width_ratios": [1.1, 1.15, 1.15]}
    )
    ax_ab, ax_zs, ax_hm = axes

    # Panel A: 3-Family Probe Calibration Ablation
    ab_models = [
        ("evo2_1b_base_16kb", "Evo 2 1B\n(16 kb)"),
        ("mdna2_exp659", "mdna2 #659\n(8 kb)"),
        ("evo2_7b_base_16kb", "Evo 2 7B\n(16 kb)"),
    ]
    fams = [
        ("logreg", "L2 logreg (locked)", "#1d4ed8"),
        ("mlp_1h", "1h-MLP", "#059669"),
        ("gbdt", "GBDT", "#94a3b8"),
    ]
    x_m = np.arange(len(ab_models), dtype=np.float64)
    w = 0.25
    for i, (fk, flbl, col) in enumerate(fams):
        vals = [
            step4a_receipt["ablation"][mk][fk]["overall"]["domain_balanced_scalar"]
            for mk, _ in ab_models
        ]
        bars = ax_ab.bar(
            x_m + (i - 1) * w, vals, width=w * 0.92, color=col, label=flbl, edgecolor="white"
        )
        for b, v in zip(bars, vals, strict=True):
            ax_ab.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.003,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )
    ax_ab.set_xticks(x_m)
    ax_ab.set_xticklabels([lbl for _, lbl in ab_models])
    ax_ab.set_ylim(0.82, 1.005)
    ax_ab.set_ylabel("Domain-balanced scalar")
    ax_ab.set_title("A. Probe-Family Calibration Ablation")
    ax_ab.grid(axis="y", alpha=0.25)
    ax_ab.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#e2e8f0",
        fontsize=7.9,
    )

    # Panel B: Anti-Shortcut Check (Task-specific paired win-rate minus P1 zero-shot win-rate on Euk L1-L6)
    euk_ladder = [TaskId.L1, TaskId.L2, TaskId.L3, TaskId.L4, TaskId.L5, TaskId.L6]
    x_l = np.arange(len(euk_ladder), dtype=np.float64)
    ax_zs.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.0)
    for key, lbl in [("evo2_7b", "Evo 2 7B"), ("mdna2", "mdna2 #659"), ("evo2_1b", "Evo 2 1B")]:
        if key not in summaries_by_key:
            continue
        summ = summaries_by_key[key]
        deltas = []
        for tid in euk_ladder:
            pw, _ = _extract_domain_task_value(
                summ, domain_group=DomainGroup.EUKARYOTA, task_id=tid, metric="paired_win_rate"
            )
            zs, _ = _extract_domain_task_value(
                summ, domain_group=DomainGroup.EUKARYOTA, task_id=tid, metric="p1_zs_win_rate"
            )
            deltas.append((pw - zs) if (pw is not None and zs is not None) else np.nan)
        st = MODEL_STYLES[key]
        ax_zs.plot(
            x_l,
            deltas,
            label=lbl,
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=st["lw"],
            markersize=5.5,
        )
    ax_zs.set_xticks(x_l)
    ax_zs.set_xticklabels(euk_ladder)
    ax_zs.set_ylim(-0.04, 0.13)
    ax_zs.set_ylabel("Task probe minus P1 zero-shot")
    ax_zs.set_title("B. Anti-Shortcut Check (Euk L1-L6)")
    ax_zs.grid(axis="y", alpha=0.25)
    ax_zs.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#e2e8f0",
        fontsize=7.8,
    )

    # Panel C: Per-Clade P1 F1 Delta (mdna2 #659 minus Evo 2 7B and Evo 2 1B) — symmetric diverging RdBu around 0
    clades = [
        "mammal",
        "other_vertebrate",
        "invertebrate",
        "plant",
        "fungi",
        "protozoa",
        "bacteria",
        "archaea",
    ]
    clade_labels = [
        "Mammal",
        "Other Vert",
        "Invert.",
        "Plant",
        "Fungi",
        "Protozoa",
        "Bacteria",
        "Archaea",
    ]

    def _p1_map(key: str) -> dict[str, float]:
        return {
            r["clade"]: float(r["strand_nt_f1"])
            for r in summaries_by_key[key].get("clade_summary", [])
            if r.get("task_id") == TaskId.P1
            and r.get("pos_zone") == "uniform"
            and r.get("strand_nt_f1") is not None
        }

    m_p1 = _p1_map("mdna2")
    e7_p1 = _p1_map("evo2_7b")
    e1_p1 = _p1_map("evo2_1b")
    mat = np.array(
        [
            [m_p1.get(c, np.nan) - e1_p1.get(c, np.nan), m_p1.get(c, np.nan) - e7_p1.get(c, np.nan)]
            for c in clades
        ],
        dtype=np.float64,
    )
    vmax = float(np.nanmax(np.abs(mat)))
    vmax = max(vmax, 0.05)
    im = ax_hm.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax_hm.set_xticks([0, 1])
    ax_hm.set_xticklabels(["mdna2 - Evo 2 1B", "mdna2 - Evo 2 7B"], fontsize=8.4)
    ax_hm.set_yticks(np.arange(len(clades)))
    ax_hm.set_yticklabels(clade_labels, fontsize=8.4)
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            val = mat[r_i, c_i]
            if np.isfinite(val):
                txt_col = "white" if abs(val) > 0.55 * vmax else "#0f172a"
                ax_hm.text(
                    c_i,
                    r_i,
                    f"{val:+.3f}",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color=txt_col,
                    fontweight="bold",
                )
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.055, pad=0.04)
    cbar.set_label("P1 F1 delta", fontsize=8.2)
    ax_hm.set_title("C. Clade P1 F1 Delta (Symmetric Scale)")

    fig.tight_layout(w_pad=2.0)
    _save_fig(fig, out_svg, out_png)


def render_cds_ladder_report_figure(
    summaries_by_key: dict[str, dict[str, Any]],
    *,
    display_labels: dict[str, str],
    out_svg: Path,
    out_png: Path | None = None,
) -> None:
    """Backwards-compatible 4-panel entry point preserving all Dropdown 5 structural invariants."""
    _apply_pub_rc()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    ax_euk, ax_prok, ax_bnd, ax_l6 = axes.flat

    euk_ladder = [TaskId.L1, TaskId.L2, TaskId.L3, TaskId.L4, TaskId.L5, TaskId.L6]
    x_ladder_euk = np.arange(1, len(euk_ladder) + 1, dtype=np.float64) + 0.4
    ax_euk.axvline(0.7, color="#94a3b8", linestyle="--", linewidth=1.0)
    for key, summ in summaries_by_key.items():
        if key == "generanno_prok_0.5b":
            continue
        st = MODEL_STYLES.get(key, {"color": "#334155", "marker": "o", "linestyle": "-", "lw": 1.8})
        lbl = display_labels.get(key, key)
        p1_val, p1_se = _extract_domain_task_value(
            summ, domain_group=DomainGroup.EUKARYOTA, task_id=TaskId.P1, metric="strand_nt_f1"
        )
        if p1_val is not None:
            ax_euk.errorbar(
                [0.0],
                [p1_val],
                yerr=[p1_se or 0.0],
                fmt=st["marker"],
                color=st["color"],
                markersize=6.5,
                capsize=3,
            )
        xs, ys, yerrs = [], [], []
        for x, tid in zip(x_ladder_euk, euk_ladder, strict=True):
            v, se = _extract_domain_task_value(
                summ, domain_group=DomainGroup.EUKARYOTA, task_id=tid, metric="paired_win_rate"
            )
            if v is not None:
                xs.append(x)
                ys.append(v)
                yerrs.append(se or 0.0)
        if xs:
            ax_euk.errorbar(
                xs,
                ys,
                yerr=yerrs,
                label=lbl,
                color=st["color"],
                marker=st["marker"],
                linestyle=st["linestyle"],
                linewidth=st["lw"],
                capsize=2.5,
            )
    ax_euk.set_xticks([0.0, *x_ladder_euk.tolist()])
    ax_euk.set_xticklabels(["P1\n(nt F1)", "L1", "L2", "L3", "L4", "L5", "L6"])
    ax_euk.set_ylim(0.45, 1.02)
    ax_euk.set_title("A. Eukaryota (6 clades): P1 Anchor & L1-L6 Ladder")
    ax_euk.grid(axis="y", alpha=0.25)
    if ax_euk.get_legend_handles_labels()[0]:
        ax_euk.legend(loc="lower left", frameon=False, fontsize=8.2)

    prok_ladder = [TaskId.L1, TaskId.L2, TaskId.L3, TaskId.L6]
    x_ladder_prok = np.arange(1, len(prok_ladder) + 1, dtype=np.float64) + 0.4
    ax_prok.axvline(0.7, color="#94a3b8", linestyle="--", linewidth=1.0)
    for key, summ in summaries_by_key.items():
        if key == "carbon_a_1.2b":
            continue
        st = MODEL_STYLES.get(key, {"color": "#334155", "marker": "o", "linestyle": "-", "lw": 1.8})
        lbl = display_labels.get(key, key)
        p1_val, p1_se = _extract_domain_task_value(
            summ, domain_group=DomainGroup.PROKARYOTA, task_id=TaskId.P1, metric="strand_nt_f1"
        )
        if p1_val is not None:
            ax_prok.errorbar(
                [0.0],
                [p1_val],
                yerr=[p1_se or 0.0],
                fmt=st["marker"],
                color=st["color"],
                markersize=6.5,
                capsize=3,
            )
        xs, ys, yerrs = [], [], []
        for x, tid in zip(x_ladder_prok, prok_ladder, strict=True):
            v, se = _extract_domain_task_value(
                summ, domain_group=DomainGroup.PROKARYOTA, task_id=tid, metric="paired_win_rate"
            )
            if v is not None:
                xs.append(x)
                ys.append(v)
                yerrs.append(se or 0.0)
        if xs:
            ax_prok.errorbar(
                xs,
                ys,
                yerr=yerrs,
                label=lbl,
                color=st["color"],
                marker=st["marker"],
                linestyle=st["linestyle"],
                linewidth=st["lw"],
                capsize=2.5,
            )
    ax_prok.set_xticks([0.0, *x_ladder_prok.tolist()])
    ax_prok.set_xticklabels(["P1\n(nt F1)", "L1", "L2", "L3\n(flank)", "L6"])
    ax_prok.set_ylim(0.45, 1.02)
    ax_prok.set_title("B. Prokaryota (2 clades): P1 Anchor & L1-L3, L6 Ladder")
    ax_prok.grid(axis="y", alpha=0.25)
    if ax_prok.get_legend_handles_labels()[0]:
        ax_prok.legend(loc="lower left", frameon=False, fontsize=8.2)

    b_slots = [
        (TaskId.B3, "midpoint", "B3\nMid"),
        (TaskId.B3, "boundary_5p", "B3\n5' Donor"),
        (TaskId.B3, "boundary_3p", "B3\n3' Acc"),
        (TaskId.B4, "midpoint", "B4\nMid"),
        (TaskId.B4, "boundary_5p", "B4\n5' Start"),
        (TaskId.B4, "boundary_3p", "B4\n3' Stop"),
    ]
    x_b = np.arange(len(b_slots), dtype=np.float64)
    ax_bnd.axvline(2.5, color="#94a3b8", linestyle="--", linewidth=1.0)
    for key, summ in summaries_by_key.items():
        if key == "generanno_prok_0.5b":
            continue
        st = MODEL_STYLES.get(key, {"color": "#334155", "marker": "o", "linestyle": "-", "lw": 1.8})
        xs, ys, yerrs = [], [], []
        for x, (tid, zone, _lbl) in zip(x_b, b_slots, strict=True):
            v, se = _extract_domain_task_value(
                summ,
                domain_group=DomainGroup.EUKARYOTA,
                task_id=tid,
                metric="paired_win_rate",
                pos_zone=zone,
            )
            if v is not None:
                xs.append(x)
                ys.append(v)
                yerrs.append(se or 0.0)
        if xs:
            ax_bnd.errorbar(
                xs,
                ys,
                yerr=yerrs,
                label=display_labels.get(key, key),
                color=st["color"],
                marker=st["marker"],
                linestyle=st["linestyle"],
                linewidth=st["lw"],
                capsize=2.5,
            )
    ax_bnd.set_xticks(x_b)
    ax_bnd.set_xticklabels([s[2] for s in b_slots])
    ax_bnd.set_ylim(0.45, 1.02)
    ax_bnd.set_title("C. Boundary Localization (Euk B3 Splice & B4 Start/Stop)")
    ax_bnd.grid(axis="y", alpha=0.25)

    id_bins = ["<75%", "75-85%", "85-95%", ">95%"]
    x_id = np.arange(len(id_bins), dtype=np.float64)
    for key, summ in summaries_by_key.items():
        if key == "generanno_prok_0.5b":
            continue
        st = MODEL_STYLES.get(key, {"color": "#334155", "marker": "o", "linestyle": "-", "lw": 1.8})
        l6_rows = summ.get("diagnostics", {}).get("l6_by_local_identity", [])
        by_bin = {
            r["identity_bin"]: r["paired_win_rate"]
            for r in l6_rows
            if r.get("domain_group") == DomainGroup.EUKARYOTA
        }
        xs = [x for x, b in zip(x_id, id_bins, strict=True) if b in by_bin]
        ys = [by_bin[b] for b in id_bins if b in by_bin]
        if xs:
            ax_l6.plot(
                xs,
                ys,
                label=display_labels.get(key, key),
                color=st["color"],
                marker=st["marker"],
                linestyle=st["linestyle"],
                linewidth=st["lw"],
            )
    ax_l6.set_xticks(x_id)
    ax_l6.set_xticklabels(id_bins)
    ax_l6.set_ylim(0.45, 1.02)
    ax_l6.set_title("D. L6 Pseudogene Homology Decay (Eukaryota)")
    ax_l6.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save_fig(fig, out_svg, out_png, dpi=180)
