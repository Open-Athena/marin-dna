# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.2.6", "scipy==1.17.0"]
# ///
"""Build the issue 605 tables and figures from the frozen CSVs."""

import csv
from collections import defaultdict
from pathlib import Path

import os
import subprocess
import numpy as np

from paper_fit import _fit_kaplan_law

BASE = Path(__file__).resolve().parent
OUT = BASE / "results"
WINDOWS = (10, 50, 100)
SOURCES = ("monitor", "train10", "train50", "train100")
LABELS = ("Human monitoring", "Final 10 steps", "Final 50 steps", "Final 100 steps")
COLORS = ("#5b676e", "#006da5", "#b25a13", "#007c67")


def read(name):
    with (BASE / "input" / (name + ".csv")).open() as file:
        return list(csv.DictReader(file))


def write(name, rows):
    with (OUT / (name + ".csv")).open("w") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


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
    fits, residuals = [], []
    for key in SOURCES:
        y = np.array([r[key] for r in endpoints])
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
    assert fits[0]["status"] == "ok" and abs(fits[0]["alpha"] - 0.169713) < 1e-5
    assert abs(fits[0]["RMSE"] - 0.005875) < 1e-6
    write("fits", fits)
    write("residuals", residuals)
    return fits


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
    charts = []
    correlations = []
    for dataset, subset, title, region in panels:
        series = []
        for score, label, color in readouts:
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
            series.append((label, color, region_x, train_x, y, se))
            for key, x in [("regional_r", region_x), ("mixture_r", train_x)]:
                corr[key] = np.corrcoef(x, y)[0, 1]
            corr["delta_r"] = corr["mixture_r"] - corr["regional_r"]
            correlations.append(corr)
        charts.append((dataset, title, region, series))
    assert len(groups) == len(correlations) == 16
    write("vep_correlations", correlations)
    return charts


class Figure:
    """Assemble a small standalone SVG using gnuplot's vector terminal."""

    def __init__(self, name, size, layout):
        self.cmd = [
            f"set terminal svg size {size} fixed noenhanced font 'sans-serif,13' background rgb 'white'",
            f"set output '{name}.svg'",
            "set encoding utf8",
            "set border 3",
            "set tics out nomirror",
            "set bars 0",
            "set key opaque nobox samplen 1.4",
            f"set multiplot layout {layout} rowsfirst",
        ]
        self.blocks = 0

    def data(self, rows):
        name = f"$d{self.blocks}"
        self.blocks += 1
        self.cmd.append(name + " << EOD")
        self.cmd.extend(" ".join(str(v) for v in row) for row in rows)
        self.cmd.append("EOD")
        return name

    def panel(self, title, xlabel, ylabel, series):
        self.cmd.extend(
            [
                f"set title '{title}'",
                f"set xlabel '{xlabel}'",
                f"set ylabel '{ylabel}'",
                "plot " + ", ".join(series),
            ]
        )

    def save(self):
        self.cmd += ["unset multiplot", "unset output"]
        subprocess.run(
            [os.environ.get("GNUPLOT", "gnuplot")],
            cwd=OUT,
            input="\n".join(self.cmd) + "\n",
            text=True,
            check=True,
        )


def render(endpoints, trajectories, fits, charts):
    fig = Figure("scaling", "950,395", "1,2")
    fig.cmd += [
        "set logscale x",
        "set xtics ('50M' 5e7, '100M' 1e8, '500M' 5e8, '1B' 1e9, '4B' 4e9)",
        "set xrange [3.8e7:5e9]",
    ]
    series = []
    for i, (key, label, color, fit) in enumerate(
        zip(SOURCES, LABELS, COLORS, fits, strict=True)
    ):
        data = fig.data((r["params"], r[key]) for r in endpoints)
        style = f"lc rgb '{color}'"
        series.append(
            f"{data} u 1:2 w points pt {(7, 7, 4, 8)[i]} ps 1 {style} title '{label}'"
        )
        if fit["status"] == "ok":
            lo, hi = endpoints[0]["params"], endpoints[-1]["params"]
            grid = np.geomspace(lo, hi, 96)
            curve = fig.data(
                zip(
                    grid, fit["L_inf"] + fit["A"] * grid ** (-fit["alpha"]), strict=True
                )
            )
            series.append(
                f"{curve} u 1:2 w lines dt {(1, 1, 2, 3)[i]} lw 1.6 {style} notitle"
            )
        if i in (0, 3):
            fig.panel(
                "Fixed human sequences" if i == 0 else "Final training batches",
                "Parameters",
                "Loss",
                series,
            )
            series = []
    fig.save()

    fig = Figure("trajectories", "1000,410", "1,2")
    colors = [
        "#440154",
        "#46327e",
        "#365c8d",
        "#277f8e",
        "#1fa187",
        "#4ac16d",
        "#83b82f",
        "#a57600",
    ]
    ymax = max(max(r["train10"], r["monitor"]) for r in trajectories)
    ymin = min(min(r["train10"], r["monitor"]) for r in trajectories)
    fig.cmd += [
        f"set yrange [{ymin - 0.08}:{ymax + 0.08}]",
        "set key right top maxrows 4",
    ]
    for metric, title in [
        ("train10", "Training objective · trailing 10 steps"),
        ("monitor", "Human monitoring loss"),
    ]:
        series = []
        for r, color in zip(endpoints, colors, strict=True):
            rows = sorted(
                (a for a in trajectories if a["params"] == r["params"]),
                key=lambda a: a["step"],
            )
            data = fig.data((a["step"] / 1000, a[metric]) for a in rows)
            series.append(
                f"{data} u 1:2 w lines lw 1.6 lc rgb '{color}' title '{r['params'] / 1e6:.0f}M'"
            )
        fig.panel(title, "Optimizer step (thousands)", "Loss", series)
    fig.save()

    fig = Figure("vep", "1570,1250", "4,4")
    fig.cmd.append("set key font 'sans-serif,11' outside top center horizontal")
    for dataset, title, region, series in charts:
        bounds = [(min(y - se), max(y + se)) for _, _, _, _, y, se in series]
        low = min(a for a, _ in bounds)
        high = max(b for _, b in bounds)
        pad = 0.08 * (high - low)
        fig.cmd.append(f"set yrange [{low - pad}:{high + pad}]")
        for axis, xlabel in [
            (0, f"−{region.upper() if region == 'cds' else region} monitoring loss"),
            (1, "−Mixture training loss"),
        ]:
            traces = []
            for label, color, region_x, train_x, y, se in series:
                x = (region_x, train_x)[axis]
                data = fig.data(zip(x, y, se, strict=True))
                xx = np.array([min(x), max(x)])
                line = fig.data(
                    zip(xx, np.polyval(np.polyfit(x, y, 1), xx), strict=True)
                )
                traces.extend(
                    [
                        f"{data} u 1:2:3 w yerrorbars pt 7 ps .65 lc rgb '{color}' title '{label}'",
                        f"{line} u 1:2 w lines lc rgb '{color}' notitle",
                    ]
                )
            fig.panel(
                f"{'Mendelian' if dataset == 'mendelian_traits' else 'SGE'} · {title}",
                xlabel,
                "AUPRC (%)",
                traces,
            )
    fig.save()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    endpoints, trajectories = extract()
    render(endpoints, trajectories, scaling(endpoints), vep(endpoints))
