# Standard 1B upstream and coding mixture comparison

Each arm starts from the same random seed and uses experiment 135's architecture, case-weighted loss and AdamH transfer heuristic on a common 23,068,672,000-token horizon.
The global batch has 8,192 sequences of 255 bases plus BOS.
The four upstream/CDS sampling weights are 100/0, 0/100, 50/50 and the released example-count ratio (68,286,166 to 242,334,716).
Exhausted components repeat.
Use the eight-class benchmark's development partition for evaluation, selecting promoter and missense as specified below.
[Training tracker](https://github.com/Open-Athena/marin-dna/issues/602) · [Paper issue](https://github.com/Open-Athena/marin-dna-paper/issues/24)

## Prepare a dedicated runtime

Set EXP to this experiment directory's absolute path and run the following from an empty working directory.
The pinned Marin checkout supplies experiment 135, Iris worker dependencies and their uv.lock.
The small Levanter patch selects HF exports at exact completed updates. Native and HF step labels start at zero.
The bundled tokenizer comes from marin-dna/tokenizer-char-bos at a73e9d9ee636f722b4c378703c9e2997857809b2.

```bash
git clone https://github.com/marin-community/marin.git runtime
cd runtime
git switch --detach eb6b279bd827b2b239a7a853c2c3764cb98b8cd1
git apply "$EXP/hf-export.patch" "$EXP/repeated-first-row.patch"
cp -r "$EXP/src/two_region" experiments/
uv sync --locked --all-packages --extra cpu
.venv/bin/python -m pytest -q "$EXP/tests"
prefix=gs://marin-us-east5/analysis/exp602
for arm in upstream_only cds_only balanced proportional; do
  .venv/bin/python -m experiments.two_region.experiment --arm "$arm" --mode production --project marin --prefix "$prefix"
done
```

## Submit after approval

From this prepared runtime directory, use the current authenticated Iris launcher by absolute path in IRIS_CLI and its current Marin cluster configuration in IRIS_CONFIG.
The historical training checkout's cluster configuration predates the current controller endpoint.
Use an authorized W&B entity in WANDB_ENTITY and make its key available to the launcher as WANDB_API_KEY.

```bash
"$IRIS_CLI" --config "$IRIS_CONFIG" job run --user jk --priority batch --no-wait \
  --job-name exp602-balanced-smoke --cpu 2 --memory 8G --extra cpu --region us-east5 \
  --secret-behavior isolate --secret WANDB_API_KEY env:WANDB_API_KEY \
  -e WANDB_ENTITY "$WANDB_ENTITY" -e MARIN_PREFIX "$prefix" \
  -- python -m experiments.two_region.experiment --arm balanced --mode smoke --project marin --prefix "$prefix" --run
```

Smoke mode tokenizes the first pinned shard of each input on CPU, then requests one preemptible v5p-8 slice with 128 GiB host RAM.
It trains for 20 updates and exports steps 9 and 19.
Verify finite loss, actual model size and token exposure, load the final HF model, and verify native checkpoint restoration before production.
Record the job IDs, W&B URL, storage paths, startup time, median steady-state seconds per update and checkpoint overhead on the tracker.
Estimate occupied slice-hours per arm from 11,000 updates plus setup and checkpoint time. Multiply by four for the training campaign and quote evaluation separately.
Obtain approval before submitting production or evaluation.
For production use distinct job names, the four arm names above, and mode production. Retrying the same configuration reuses its output prefix.

## Evaluate matched exposures

The six native and HF checkpoint labels for each production run are 999, 2999, 4999, 6999, 8999, and 10999.
Register the HF directories in the existing evals_v2 workflow using 255 bases and mendelian_traits.
Score the same development alleles with minus_llr_avg at every checkpoint.
Report pooled AUPRC for tss_proximal and missense_variant, matched-group bootstrap uncertainty and the unweighted two-class mean.
Compare balanced and proportional at 11,000 completed updates and use the specialists to interpret class-specific trade-offs.
The paper export should pin the 24 score artifact locations, checksums and this experiment commit.

## Batch-priority H100 smoke on CoreWeave

The H100 smoke uses one 80 GB H100 on cw-us-east-02a, global batch 8,192, BF16 compute and a per-device microbatch of 32.
It reuses the balanced configuration, optimizer and 20-update smoke horizon.
It takes 98,304 consecutive 255-base examples from the first pinned upstream shard and the same number from the first CDS shard.
The local DNA preprocessor preserves case-dependent loss weights and inserts BOS.
This small input supports measuring the training loop and checkpoint behavior. Production input preprocessing needs a separate time estimate.
The worker writes structured Levanter metrics to Iris stdout and archives the log, native state and HF weights in the CoreWeave bucket.
It starts a second trainer process to restore the terminal native state and also opens the terminal HF model.

From the prepared runtime above, stage a fresh bundle as follows.
The launcher uses an authenticated current Iris CLI and CoreWeave object storage credentials in CW_KEY_ID and CW_KEY_SECRET.
Choose a fresh job name per submission. Only submit after obtaining approval.

```bash
scratch=$(mktemp -d)
mkdir "$scratch/runtime"
git archive HEAD | tar -x -C "$scratch/runtime"
git -C "$scratch/runtime" apply "$EXP/hf-export.patch" "$EXP/repeated-first-row.patch" "$EXP/h100/wait-for-checkpoint.patch"
cp -r "$EXP/src/two_region" "$scratch/runtime/experiments/"
cp "$(command -v uv)" "$scratch/uv"
.venv/bin/python -m experiments.two_region.prepare_smoke "$scratch/data"
tar -czf "$scratch/input.tar.gz" -C "$scratch" runtime data uv
uv run --no-project --isolated --with boto3==1.44.1 python "$EXP/h100/submit.py" "$scratch/input.tar.gz" --launcher "$CURRENT_MARIN" --job-name "$JOB_NAME"
```

When recovering from an archived update-10 checkpoint, pass `--resume-job PREVIOUS_JOB_NAME` to the H100 submitter. The receipt pins the checkpoint key and SHA-256. The replacement runs updates 11 through 20 and writes the final checkpoint to its own output prefix.
