---
topic: scaling with final-batch training loss
issue: https://github.com/Open-Athena/marin-dna/issues/605
description: Eight-model W&B loss-history analysis for the Marin DNA paper.
author: Codex on behalf of the MarinDNA authors
---

# Final-batch scaling analysis logbook

## 2026-12-11 · LOSS-605-001

Does mean terminal training loss support the same fixed-exposure scaling pattern as the human monitoring loss?
The primary endpoint uses 10 steps, with 50- and 100-step sensitivity checks.

The source snapshot pins the paper at `0520a453a9a046cd045670ea4f42112d6cf2440e` and uses the stable W&B IDs archived at that revision.
From `scripts/issue605`, `python fetch_history.py` collected 3,288 finite, distinct run-step records across all eight runs.
All 272 S11 anchor values matched the archive to absolute tolerance 1e-7.
The terminal and S11 windows are complete, including both anchors in the final 100 steps.

The offline analysis entry point is `uv run --script analyze.py`.
At this milestone, the shared local compute lock was occupied, so the fit and figure command exited before Python started.
The next milestone is to reproduce the monitoring baseline, inspect the three figures, and post verified fit and correlation results to the issue.
The choice of figure for the manuscript remains a follow-up.

## 2026-12-11 · LOSS-605-002

The offline build used the pinned paper fit, NumPy 2.2.6, SciPy 1.17.0 and gnuplot 6.0.0 with a single numerical thread.
The small SVG build took 1.23 s and 81,948 KiB peak RSS; the final white-background render took 1.02 s and 81,268 KiB.
Both builds exited successfully.
Run `cd scripts/issue605 && uv run --script analyze.py` with gnuplot on PATH to regenerate the tables and figures.
All three rendered figures were visually inspected.

| Endpoint | Exponent | RMSE |
| --- | ---: | ---: |
| Fixed human monitoring | 0.169713 | 0.005875 |
| Last 10 steps | 0.106040 | 0.002840 |
| Last 50 steps | 0.094893 | 0.002731 |
| Last 100 steps | 0.093905 | 0.002701 |

The fixed-exposure power law describes all three training windows over the observed parameter range.
The model ordering is identical for every window, while the fitted exponent depends on the loss definition and smoothing window.
Every fit passed the paper's convergence, covariance and bounds checks.
The Pearson correlation kept its sign in all 16 S8 benchmark/subset/readout comparisons.
The largest absolute change was 0.116 for the Mendelian 3′ UTR probe (0.645 regional, 0.762 mixed).
These are descriptive fits across eight model sizes, each with one run.
The final-batch figure describes the logged training objective on incoming examples; sample replay and realized regional proportions cannot be established from these scalars.

## 2026-12-11 · LOSS-605-003

We selected 100 steps for presentation after comparing the three endpoint fits.
All model orderings agreed, and the residual RMSE was slightly lower for 100 than for 50 steps.
This is a descriptive window choice for the figures and was made after the initial analysis.

Re-running `python fetch_history.py` in `scripts/issue605` produced 25,776 distinct records, covering all 272 trailing windows.
All 3,288 previously frozen observations agreed exactly with the expanded export.
Rebuilding the figures with the same offline command produced a 100-step-only Figure 4A, trailing 100-step S11 curves, and S8 comparisons against the final 100-step means.
All 16 regional-versus-mixture Pearson correlations kept their sign.
The largest change was for the Mendelian 3′ UTR probe (0.6454 to 0.7575).
