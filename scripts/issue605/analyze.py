# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.2.6", "scipy==1.17.0", "matplotlib==3.10.8"]
# ///
"""Build the issue 605 tables and figures from the frozen CSVs."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from paper_fit import _fit_kaplan_law

BASE = Path(__file__).resolve().parent
OUT = BASE / "results"
WINDOWS = (10, 50, 100)
SOURCES = ("monitor", "train10", "train50", "train100")
LABELS = ("Human monitoring", "Final 10 steps", "Final 50 steps", "Final 100 steps")
COLORS = ("#5b676e", "#006da5", "#b25a13", "#007c67")
mpl.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "marindna605",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
    }
)


def read(name):
    with (BASE / "input" / (name + ".csv")).open() as file:
        return list(csv.DictReader(file))


def write(name, rows):
    with (OUT / (name + ".csv")).open("w") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save(fig, name):
    fig.savefig(OUT / (name + ".svg"), metadata={"Date": None}, bbox_inches="tight")
    plt.close(fig)


def extract():
    configs = {r["run_name"]: r for r in read("sequence_loss_scaling_results")}
    raw = defaultdict(dict)
    for r in read("training_steps"):
        run, step, loss = r["run_id"], int(r["step"]), float(r["train_loss"])
        assert step not in raw[run] and np.isfinite(loss)
        raw[run][step] = loss
    endpoints, trajectories = [], []
    for r in read("scaling_history"):
        run, t = r["run_id"], int(r["_step"])
        c = configs[run.rsplit("-", 1)[0]]
        params = int(c["params"])
        assert abs(raw[run][t] - float(r["train/loss"])) < 1e-7

        def trailing(n):
            return np.mean([raw[run][s] for s in range(max(0, t - n + 1), t + 1)])

        trajectories.append(
            dict(
                run_id=run,
                params=params,
                step=t,
                n_steps=min(10, t + 1),
                train10=trailing(10),
                monitor=float(r["eval/loss"]),
            )
        )
        if t == max(raw[run]):
            assert (
                t == 215573
                and abs(float(c["eval_loss"]) - float(r["eval/loss"])) < 1e-7
            )
            endpoints.append(
                dict(
                    run_id=run,
                    params=params,
                    step=t,
                    monitor=float(c["eval_loss"]),
                    **{f"train{n}": trailing(n) for n in WINDOWS},
                )
            )
    assert (
        len(raw)
        == len(configs)
        == len({r["params"] for r in endpoints})
        == len(endpoints)
        == 8
    )
    assert (
        len({(r["run_id"], r["step"]) for r in trajectories})
        == len(trajectories)
        == 272
    )
    endpoints.sort(key=lambda r: r["params"])
    write("endpoints", endpoints)
    write("trajectories", trajectories)
    return endpoints, trajectories


def scaling(endpoints):
    p = np.array([r["params"] for r in endpoints], dtype=float)
    grid = np.geomspace(min(p), max(p), 200)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7), layout="constrained")
    fits, residuals = [], []
    for i, (key, label, color) in enumerate(zip(SOURCES, LABELS, COLORS, strict=True)):
        y = np.array([r[key] for r in endpoints])
        ax = axes[int(i > 0)]
        ax.scatter(
            p,
            y,
            s=22,
            facecolors="none" if i >= 2 else color,
            edgecolors=color,
            marker=("o", "o", "s", "^")[i],
            label=label,
        )
        try:
            A, alpha, floor = _fit_kaplan_law(p, y, OUT / (key + "_fit.txt"))
        except RuntimeError as e:
            fits.append(
                dict(
                    metric=key, A=None, alpha=None, L_inf=None, RMSE=None, status=str(e)
                )
            )
            continue
        resid = y - (floor + A * p ** (-alpha))
        rmse = np.sqrt(np.mean(resid**2))
        fits.append(
            dict(metric=key, A=A, alpha=alpha, L_inf=floor, RMSE=rmse, status="ok")
        )
        residuals.extend(
            dict(metric=key, params=int(n), observed=v, residual=d)
            for n, v, d in zip(p, y, resid, strict=True)
        )
        ax.plot(
            grid,
            floor + A * grid ** (-alpha),
            color=color,
            linestyle=("-", "-", "--", ":")[i],
        )
    assert fits[0]["status"] == "ok" and abs(fits[0]["alpha"] - 0.169713) < 1e-5
    assert abs(fits[0]["RMSE"] - 0.005875) < 1e-6
    for ax, title in zip(
        axes, ["Fixed human sequences", "Final training batches"], strict=True
    ):
        ax.set(title=title, xscale="log", xlabel="Parameters", ylabel="Loss")
        ax.legend(frameon=False)
    write("fits", fits)
    write("residuals", residuals)
    save(fig, "scaling")


def history_plot(endpoints, trajectories):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for i, r in enumerate(endpoints):
        points = sorted(
            (s for s in trajectories if s["run_id"] == r["run_id"]),
            key=lambda s: s["step"],
        )
        assert len(points) == 34
        for ax, metric in zip(axes, ["train10", "monitor"], strict=True):
            ax.plot(
                [s["step"] / 1000 for s in points],
                [s[metric] for s in points],
                label=f"{r['params'] / 1e6:.0f}M",
                color=plt.cm.viridis(i / 8),
                lw=1.25,
            )
    for ax, title in zip(
        axes,
        ["Training objective · trailing 10 steps", "Human monitoring loss"],
        strict=True,
    ):
        ax.set(title=title, xlabel="Optimizer step (thousands)")
    axes[0].set_ylabel("Loss")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=8, frameon=False
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, "trajectories")


def vep(endpoints):
    groups = defaultdict(list)
    for row in read("vep_by_sequence_likelihood"):
        groups[(row["dataset"], row["subset"], row["score_type"])].append(row)
    params = [r["params"] for r in endpoints]
    train_x = -np.array([r["train10"] for r in endpoints])
    panels = [
        ("missense_variant", "Missense", "cds"),
        ("splicing", "Splicing", "cds"),
        ("synonymous_variant", "Synonymous", "cds"),
        ("tss_proximal", "Promoter", "upstream"),
        ("5_prime_UTR_variant", "5′ UTR", "upstream"),
        ("3_prime_UTR_variant", "3′ UTR", "downstream"),
    ]
    panels = [("mendelian_traits", *p) for p in panels] + [
        ("sge", *p) for p in panels[:2]
    ]
    readouts = [
        ("minus_llr_avg", "Zero-shot", "#a34f0f"),
        ("probe_score", "Linear probe", "#1265a1"),
    ]
    fig, axes = plt.subplots(4, 4, figsize=(14.5, 12))
    correlations = []
    for i, (dataset, subset, title, region) in enumerate(panels):
        pair = axes[i // 2, 2 * (i % 2) : 2 * (i % 2) + 2]
        pair[1].sharey(pair[0])
        for score, _, color in readouts:
            rows = sorted(
                groups[(dataset, subset, score)], key=lambda r: int(r["params"])
            )
            assert [int(r["params"]) for r in rows] == params
            region_x = np.array([float(r["ll"]) for r in rows])
            assert np.allclose(
                region_x, [-float(r["eval_loss_" + region]) for r in rows]
            )
            y = np.array([float(r["value"]) for r in rows]) * 100
            se = np.array([float(r["se"]) for r in rows]) * 100
            corr = dict(
                benchmark=dataset,
                subset=subset,
                region=region,
                readout=score,
                n_models=len(y),
            )
            for ax, key, x in zip(
                pair, ["regional_r", "mixture_r"], [region_x, train_x], strict=True
            ):
                ax.errorbar(
                    x,
                    y,
                    yerr=se,
                    fmt="o",
                    ms=3.5,
                    capsize=0,
                    elinewidth=0.8,
                    color=color,
                )
                xx = np.array([min(x), max(x)])
                ax.plot(xx, np.polyval(np.polyfit(x, y, 1), xx), lw=1, color=color)
                corr[key] = np.corrcoef(x, y)[0, 1]
            corr["delta_r"] = corr["mixture_r"] - corr["regional_r"]
            correlations.append(corr)
        for ax, label in zip(
            pair,
            [
                f"−{region.upper() if region == 'cds' else region} monitoring loss",
                "−Mixture training loss",
            ],
            strict=True,
        ):
            ax.set(
                title=f"{'Mendelian' if dataset == 'mendelian_traits' else 'SGE'} · {title}",
                xlabel=label,
            )
        pair[0].set_ylabel("AUPRC (%)")
    assert len(groups) == len(correlations) == 16
    fig.legend(
        [Line2D([], [], color=c, marker="o") for _, _, c in readouts],
        [label for _, label, _ in readouts],
        loc="upper center",
        ncol=2,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2)
    write("vep_correlations", correlations)
    save(fig, "vep")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ends, paths = extract()
    scaling(ends)
    history_plot(ends, paths)
    vep(ends)
