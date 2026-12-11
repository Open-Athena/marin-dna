# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.2.6", "scipy==1.17.0", "matplotlib==3.10.8", "pandas==2.2.2", "seaborn==0.13.2"]
# ///
"""Build the issue 605 tables and figures from the frozen CSVs."""

import csv
import gzip
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

from paper_fit import _fit_kaplan_law

BASE = Path(__file__).resolve().parent
OUT = BASE / "results"
WINDOWS = (10, 50, 100)
SOURCES = ("monitor", "train10", "train50", "train100")


def read(name):
    with (BASE / "input" / (name + ".csv")).open() as file:
        return list(csv.DictReader(file))


def write(name, rows, *, columns=None):
    with (OUT / (name + ".csv")).open("w") as file:
        writer = csv.DictWriter(file, columns or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def extract():
    configs = {r["run_name"]: r for r in read("sequence_loss_scaling_results")}
    raw = defaultdict(dict)
    with gzip.open(BASE / "input/training_steps.csv.gz", "rt") as file:
        for r in csv.DictReader(file):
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
                n_steps=min(100, t + 1),
                train100=trailing(100),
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
    fits, residuals = [], []
    for key in SOURCES:
        y = np.array([r[key] for r in endpoints])
        report = OUT / (key + "_fit.txt")
        try:
            A, alpha, floor = _fit_kaplan_law(p, y, report)
        except (RuntimeError, Warning) as error:
            # The paper fitter promotes numerical warnings to exceptions.
            status = f"{type(error).__name__}: {error}"
            report.write_text(f"Fit failed for {key}\n{status}\n")
            fits.append(
                dict(
                    metric=key,
                    A=None,
                    alpha=None,
                    L_inf=None,
                    RMSE=None,
                    fitted_observed_r=None,
                    status=status,
                )
            )
            continue
        predicted = floor + A * p ** (-alpha)
        resid = y - predicted
        rmse = np.sqrt(np.mean(resid**2))
        fits.append(
            dict(
                metric=key,
                A=A,
                alpha=alpha,
                L_inf=floor,
                RMSE=rmse,
                fitted_observed_r=np.corrcoef(predicted, y)[0, 1],
                status="ok",
            )
        )
        residuals.extend(
            dict(metric=key, params=int(n), observed=v, residual=d)
            for n, v, d in zip(p, y, resid, strict=True)
        )
    write("fits", fits)
    write("residuals", residuals, columns=["metric", "params", "observed", "residual"])
    assert fits[0]["status"] == "ok", fits[0]["status"]
    assert abs(fits[0]["alpha"] - 0.169713) < 1e-5
    assert abs(fits[0]["RMSE"] - 0.005875) < 1e-6
    return fits


def vep(endpoints):
    groups = defaultdict(list)
    for row in read("vep_by_sequence_likelihood"):
        groups[(row["dataset"], row["subset"], row["score_type"])].append(row)
    params = [r["params"] for r in endpoints]
    expected_models = [
        f"{r['run_id'].removeprefix('dna-bolinas-').rsplit('-', 1)[0]}-step-{r['step']}"
        for r in endpoints
    ]
    window_x = {n: -np.array([r[f"train{n}"] for r in endpoints]) for n in WINDOWS}
    train_x = window_x[100]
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
    charts = []
    correlations = []
    for dataset, subset, title, region in panels:
        series = []
        for score, label, color in readouts:
            rows = sorted(
                groups[(dataset, subset, score)], key=lambda r: int(r["params"])
            )
            assert [int(r["params"]) for r in rows] == params
            if [r["model"] for r in rows] != expected_models:
                raise ValueError(
                    f"VEP checkpoint mismatch for {dataset}/{subset}/{score}"
                )
            region_x = np.array([float(r["ll"]) for r in rows])
            assert np.allclose(
                region_x, [-float(r["eval_loss_" + region]) for r in rows]
            )
            y = np.array([float(r["value"]) for r in rows]) * 100
            se = np.array([float(r["se"]) for r in rows]) * 100
            if not (
                np.all(np.isfinite(y) & (y >= 0) & (y <= 100))
                and np.all(np.isfinite(se) & (se >= 0))
            ):
                raise ValueError(
                    f"Invalid AUPRC or standard error for {dataset}/{subset}/{score}"
                )
            corr = dict(
                benchmark=dataset,
                subset=subset,
                region=region,
                readout=score,
                n_models=len(y),
            )
            series.append((label, color, region_x, train_x, y, se))
            corr["regional_r"] = np.corrcoef(region_x, y)[0, 1]
            for n, x in window_x.items():
                corr[f"train{n}_r"] = np.corrcoef(x, y)[0, 1]
            corr["delta_r_100_vs_regional"] = corr["train100_r"] - corr["regional_r"]
            correlations.append(corr)
        charts.append((dataset, title, region, series))
    assert len(groups) == len(correlations) == 16
    write("vep_correlations", correlations)
    return charts


PALETTE = {"Zero-shot": "#ac541b", "Linear probe": "#1269a2"}
LOSS_AXES = ["Regional monitoring", "Final 100-step mixture"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def scaling_figure(endpoints, fits):
    titles = {
        "monitor": "Fixed human monitoring loss",
        "train100": "Final 100-step training loss",
    }
    frame = pd.DataFrame(endpoints).melt(
        id_vars="params", value_vars=list(titles), var_name="metric", value_name="loss"
    )
    frame["measure"] = frame.metric.map(titles)
    chart = sns.relplot(
        data=frame,
        x="params",
        y="loss",
        col="measure",
        col_order=list(titles.values()),
        kind="scatter",
        color="#1269a2",
        s=45,
        zorder=3,
        height=3.55,
        aspect=1.15,
        facet_kws={"sharex": True, "sharey": False},
    )
    chart.set_titles("{col_name}").set(xscale="log").set_axis_labels(
        "Parameters", "Loss"
    )
    params = np.geomspace(frame.params.min(), frame.params.max(), 100)
    for fit in fits:
        if fit["metric"] in titles and fit["status"] == "ok":
            ax = chart.axes_dict[titles[fit["metric"]]]
            predicted = fit["L_inf"] + fit["A"] * params ** -fit["alpha"]
            ax.plot(params, predicted, color="#1269a2", lw=1.5)
    chart.axes.flat[0].set_xticks(
        [5e7, 1e8, 5e8, 1e9, 4e9], ["50M", "100M", "500M", "1B", "4B"]
    )
    chart.tight_layout()
    save(chart.figure, "scaling")


def trajectory_figure(trajectories):
    frame = pd.DataFrame(trajectories).sort_values(["params", "step"])
    frame["Model size"] = frame.params.map(
        lambda n: f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.0f}M"
    )
    frame["step_k"] = frame.step / 1000
    frame = frame.melt(
        id_vars=["Model size", "step_k"],
        value_vars=["train100", "monitor"],
        var_name="measure",
        value_name="loss",
    )
    frame["measure"] = frame.measure.map(
        {
            "train100": "Training loss · trailing 100 steps",
            "monitor": "Human monitoring loss",
        }
    )
    grid = sns.relplot(
        data=frame,
        x="step_k",
        y="loss",
        col="measure",
        hue="Model size",
        kind="line",
        estimator=None,
        palette="viridis",
        height=3.6,
        aspect=1.12,
        facet_kws={"sharey": False},
    )
    grid.set_titles("{col_name}").set_axis_labels("Optimizer step (thousands)", "Loss")
    save(grid.figure, "trajectories")


def vep_panels(charts):
    rows = []
    for dataset, title, region, series in charts:
        row_name = (
            f"{'Mendelian' if dataset == 'mendelian_traits' else 'SGE'} · {title}"
        )
        for label, _, region_x, train_x, y, se in series:
            for measure, x in zip(LOSS_AXES, (region_x, train_x), strict=True):
                rows.extend(
                    dict(
                        panel=row_name,
                        measure=measure,
                        readout=label,
                        neg_loss=a,
                        auprc=b,
                        se=c,
                    )
                    for a, b, c in zip(x, y, se, strict=True)
                )
    frame = pd.DataFrame(rows)
    grid = sns.FacetGrid(
        frame,
        row="panel",
        col="measure",
        col_order=LOSS_AXES,
        height=2.15,
        aspect=1.64,
        sharex=False,
        sharey="row",
    )

    def panel(data, **kwargs):
        ax = plt.gca()
        for label, observations in data.groupby("readout", sort=False):
            color = PALETTE[label]
            ax.errorbar(
                observations.neg_loss,
                observations.auprc,
                yerr=observations.se,
                fmt="none",
                ecolor=color,
                elinewidth=0.85,
                capsize=0,
            )
            sns.regplot(
                data=observations,
                x="neg_loss",
                y="auprc",
                ci=None,
                ax=ax,
                color=color,
                scatter_kws={"s": 18},
                line_kws={"lw": 1.2},
                label=label,
            )

    grid.map_dataframe(panel)
    grid.set_titles("").set_axis_labels("Negative loss", "AUPRC (%)")
    for i, row in enumerate(grid.row_names):
        grid.axes[i, 0].set_title(row, loc="left", fontsize=10, weight="bold", pad=3)
    fig = grid.figure
    fig.subplots_adjust(
        left=0.12, right=0.98, top=0.948, bottom=0.035, hspace=0.53, wspace=0.24
    )
    for ax, title in zip(grid.axes[0], LOSS_AXES, strict=True):
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, 0.973, title, ha="center", weight="bold")
    handles, labels = grid.axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.55, 1.002),
        ncol=2,
        frameon=False,
    )
    save(fig, "vep")


def correlation_figure():
    frame = pd.read_csv(OUT / "vep_correlations.csv")
    frame["Readout"] = frame.readout.map(
        {"minus_llr_avg": "Zero-shot", "probe_score": "Linear probe"}
    )
    frame["Benchmark"] = frame.benchmark.map(
        {"mendelian_traits": "Mendelian", "sge": "SGE"}
    )
    chart = sns.relplot(
        data=frame,
        x="regional_r",
        y="train100_r",
        hue="Readout",
        style="Benchmark",
        kind="scatter",
        palette=PALETTE,
        markers={"Mendelian": "o", "SGE": "s"},
        s=50,
        zorder=3,
        height=4.6,
        aspect=1,
    )
    ax = chart.ax
    limits = (-1.03, 1.03)
    ax.plot(limits, limits, ls="--", color="0.45", lw=1, zorder=1)
    ax.set(
        xlim=limits,
        ylim=limits,
        aspect="equal",
        xlabel="r(AUPRC, −regional loss)",
        ylabel="r(AUPRC, −mixture loss)",
    )
    point = frame[
        (frame.subset == "3_prime_UTR_variant") & (frame.readout == "probe_score")
    ].iloc[0]
    ax.annotate(
        "3′ UTR probe",
        (point.regional_r, point.train100_r),
        xytext=(-10, 8),
        ha="right",
        textcoords="offset points",
        fontsize=9,
    )
    save(chart.figure, "correlations")


if __name__ == "__main__":
    sns.set_theme(style="ticks", context="paper", font_scale=1.12)
    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "marindna605",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    OUT.mkdir(exist_ok=True)
    endpoints, trajectories = extract()
    scaling_figure(endpoints, scaling(endpoints))
    trajectory_figure(trajectories)
    vep_panels(vep(endpoints))
    correlation_figure()
