# Scaling with final-batch training loss

This analysis uses the eight v0.5 runs in [MarinDNA #605](https://github.com/Open-Athena/marin-dna/issues/605).
The figures use Seaborn and the Python dependencies pinned in analyze.py.
The checked-in inputs suffice to build all result tables and SVGs offline once these dependencies are installed.

```sh
cd scripts/issue605
uv run --script analyze.py
```

To refresh the W&B history using curl with access to the eight runs, run `python fetch_history.py`.
The exporter requests dense history over each short window and checks every requested step, including all anchor values from the paper.

## Inputs

- `input/training_steps.csv.gz` contains one W&B observation per run ID and optimizer step.
  The 3,222 distinct steps per run cover all 34 S11 trailing 100-step windows, including a single observation at step zero and an overlap near the endpoint.
- `input/scaling_history.csv` is the pinned paper's [co-recorded history](https://github.com/Open-Athena/marin-dna-paper/blob/0520a453a9a046cd045670ea4f42112d6cf2440e/data/figure_reproduction/scaling_history.csv).
- The other two input CSVs retain the named columns from the [model table](https://github.com/Open-Athena/marin-dna-paper/blob/0520a453a9a046cd045670ea4f42112d6cf2440e/plot_data/sequence_loss_scaling_results.csv) and the [S8 table](https://github.com/Open-Athena/marin-dna-paper/blob/0520a453a9a046cd045670ea4f42112d6cf2440e/plot_data/vep_by_sequence_likelihood.csv).
- `paper_fit.py` contains the two fit and reporting functions from the [paper plotting code](https://github.com/Open-Athena/marin-dna-paper/blob/0520a453a9a046cd045670ea4f42112d6cf2440e/src/plot.py#L799-L919).
  The analysis checks the paper's monitoring-loss exponent and RMSE before interpreting the new fits.

## Interpreting the figures

The endpoint is an arithmetic mean over optimizer steps.
Within the configured loss reduction, weighted token losses (including the squared-log-normalizer penalty) are summed and divided by the sum of effective weights.
When gradient accumulation is active, the trainer averages the normalized microbatch losses.
The terminal mean then gives equal weight to each logged optimizer step. [Gradient accumulation](https://github.com/marin-community/marin/blob/a638849fa837f924aaac66ff3d0c1f581dfdd49e/lib/levanter/src/levanter/grad_accum.py#L160-L165)
The three training dataset weights were fixed at 0.7319 CDS, 0.2062 upstream and 0.0619 downstream.
The loss histories do not identify individual samples or realized regional shares, so they cannot establish whether a restart replayed examples or whether the terminal batches matched those proportions. [Sweep datasets and weights](https://github.com/marin-community/marin/blob/a638849fa837f924aaac66ff3d0c1f581dfdd49e/experiments/dna/exp109_bolinas_scaling_sweep.py#L65-L76) · [Loss reduction](https://github.com/marin-community/marin/blob/a638849fa837f924aaac66ff3d0c1f581dfdd49e/lib/haliax/src/haliax/nn/loss.py#L126-L139)

The two panels of the scaling plot compare terminal loss on the fixed human monitoring set with the final 100-step mean training loss at the same token exposure.
Each panel fits its own power law to the same eight model sizes.
The fit table includes the 10- and 50-step sensitivity analyses and the fixed human monitoring baseline.
Its `fitted_observed_r` column gives the in-sample Pearson correlation between fitted and observed losses across eight model sizes.
Each point represents one run per model size.
Differences between window lengths measure sensitivity to smoothing.
The trajectory plot gives the two measures independent y-axes and a shared model-size legend.
It uses the trailing 100 steps at each of the 34 archived points for each model, except at step zero where only one observation exists.
The VEP plot pairs negative regional monitoring loss and negative final 100-step mixture loss, with the same eight models and AUPRC measurements in each pair.
Bars in those panels show the standard errors supplied by the paper, and lines are unweighted ordinary least squares.
Each row is one benchmark and variant type, and the two loss definitions share its AUPRC scale.
The paired correlation plot places each readout’s regional-loss correlation on the x-axis and its mixture-loss correlation on the y-axis, with both losses negated.
The identity line marks identical correlations.


## Historical monitoring weights

The analysis fits the global and regional monitoring scalars as recorded by W&B.
The manuscript describes a weighted mean of token cross-entropies, `sum(w × CE) / sum(w)`, with weights 1 and 0.01.
In the April 17 scaling-sweep source snapshot, the default evaluator receives unreduced losses already multiplied by the token weights, then multiplies by the weights again during accumulation.
For a monitoring batch with these weights and total weight at least one, that path gives `sum(w² × CE) / sum(w)`.
A token with weight 0.01 enters the numerator with coefficient 0.0001.
The May reference snapshot contains the same code path.
[MarinDNA #499](https://github.com/Open-Athena/marin-dna/issues/499) documents this behavior and reports a separate reproduction on the m5.1 model.
The W&B Git commit field was empty for all eight runs, so the historical runtime formula remains unconfirmed.
Recovering the exact worker code or independently rescoring a checkpoint on the original monitoring sets would distinguish these cases. [Manuscript definition](https://github.com/Open-Athena/marin-dna-paper/blob/0520a453a9a046cd045670ea4f42112d6cf2440e/paper.tex#L990-L1003) · [Unreduced model loss](https://github.com/marin-community/marin/blob/5fb47ba4226c91d9369ecd873aee6dd63e7ac1f3/lib/levanter/src/levanter/eval.py#L189-L196) · [Token weights](https://github.com/marin-community/marin/blob/5fb47ba4226c91d9369ecd873aee6dd63e7ac1f3/lib/haliax/src/haliax/nn/loss.py#L143-L146) · [Evaluator accumulation](https://github.com/marin-community/marin/blob/5fb47ba4226c91d9369ecd873aee6dd63e7ac1f3/lib/levanter/src/levanter/eval.py#L430-L451)
