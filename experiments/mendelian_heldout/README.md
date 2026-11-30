# Mendelian variant prediction on reserved chromosomes

We compared the selected Marin DNA 1B m5.1 checkpoint (step 59,158) with Evo 2 40B on the pinned Mendelian test release.
The development partition (odd autosomes and chromosome X) supplied the probe fits and the eight eligible consequence classes.
The test partition (even autosomes and chromosome Y) contains 9,490 variants.
The primary analysis covers 9,480 variants in intact 1:9 matched groups, including 948 positives.
It retains synonymous variants (19 test positives) and excludes mature miRNA under the development-defined eligibility rule.
[Study protocol and recovery files](https://github.com/Open-Athena/marin-dna/issues/595) · [Paper issue](https://github.com/Open-Athena/marin-dna-paper/issues/22)

| Independent test readout | Marin DNA 1B | Evo 2 40B | Marin minus Evo, percentage points (paired 95% interval) |
|---|---:|---:|---:|
| Zero-shot macro-AUPRC | 37.90% | 38.16% | −0.25 (−4.50 to +4.09) |
| Frozen-probe macro-AUPRC | 47.23% | 40.08% | +7.15 (−2.54 to +10.32) |

Both intervals include zero.
The [comparison CSV](mendelian_test_comparison.csv) includes the two macro estimates, their standard errors and paired differences, and all class-level results.
AUPRC and SE are fractions. Differences and confidence limits are percentage points.
All 1,000 draws were valid for both macros.
Independent calculations from the predictions reproduced all class and macro estimates, and all 18 Marin estimates and standard errors matched the original Marin-only results to within 1e-12.

## Reproduce the CPU analysis

[sources.json](sources.json) lists the exact input and output locations, sizes and SHA-256 hashes.
Download its inputs under the indicated filenames and verify the hashes before loading the classifiers.
The Marin predictions are from the original A10G run and the Evo score bundle is from the H100 run.
[Marin run](https://github.com/Open-Athena/marin-dna/issues/595) · [Evo worker code, checkpoints and raw output receipt](https://github.com/jeromekelleher-bot/marin-dna/tree/2900797c66ee749d18dae35426244fc57023ec6d/experiments/h100_scoring_rates) · [Development-fitted probe and bootstrap protocol](https://github.com/jeromekelleher-bot/marin-dna/blob/87194acc384c8e34418ffd5bcb4ee3560d299a2d/snakemake/analysis/evals_v2/README.md#mendelian-variant-effect-prediction-on-held-out-chromosomes)

From the repository root, set `DATA` to the absolute path containing the inputs.
These commands use the workflow lockfile and the same single-threaded BLAS setting as the archived run.

```bash
cd snakemake/analysis/evals_v2
export OPENBLAS_NUM_THREADS=1
uvx --from uv==0.11.31 uv run --locked python -m marin_dna_evals.mendelian_holdout \
    --model evo2_40b --test-release "$DATA/test.parquet" --scores "$DATA/evo_scores.parquet" \
    --classifiers "$DATA/evo_development.joblib" --output "$DATA/evo2_test_predictions.parquet"
uvx --from uv==0.11.31 uv run --locked python -m marin_dna_evals.mendelian_holdout_metrics \
    --test-release "$DATA/test.parquet" --marin "$DATA/marin_predictions.parquet" \
    --evo2-40b "$DATA/evo2_test_predictions.parquet" --output "$DATA/mendelian_test_comparison.csv"
cmp "$DATA/mendelian_test_comparison.csv" ../../../experiments/mendelian_heldout/mendelian_test_comparison.csv
```
