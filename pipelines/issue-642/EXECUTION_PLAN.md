# Execution Plan and Experimental Record (Issue #642 / PR #643)

## Objective

Execute an unconfounded pilot IsoFLOP ladder for `Bi-Mamba-2 MoE` (`E = 256`, `k = 4`, `seq_len = 8192`) under the unmodified `ScalingHeuristic` from [#629](https://github.com/Open-Athena/marin-dna/pull/629), expand each budget's width grid until every parabola minimum is cleanly centered on both wings, fit direct log-log power laws through Huber-robust quadratic minima in `log10(tokens)` using exact analytic `compute_flops()`, evaluate Marin-compatible alternative scaling heuristics, and experimentally isolate at most three root causes explaining what remains unclean in the readout.

## Reference Material

- `marin-community/marin`:
  - `lib/marin/src/marin/scaling_laws/isoflop_analysis.py` (Huber quadratic fitting in `log10(tokens)` and direct power-law regression through empirical minima)
  - `lib/marin/src/marin/scaling_laws/scaling_plots.py` (IsoFLOP curve and power-law presentation structure)
  - `experiments/references/reference_scaling_suite.py` and `experiments/references/completed_adamh.py` (Complete(d) / Delphi `T^-0.3 * B^0.5` LR and `target_steps = 2^16` / `beta2` formulas)
  - `experiments/grug/moe_hero_ep/launch_scaling_ladder.py` (MoE scaling ladder layout)
- `Open-Athena/marin-dna`:
  - `src/marin_dna/models/bimamba_moe/{scaling.py,flops.py,spec.py}` ([#629](https://github.com/Open-Athena/marin-dna/pull/629))
  - `refs/archive/issue-640` (unconfounded H100 hardware execution policy and Iris runner scaffolding; closed as failed attempt due to ad-hoc `GBS <= 256` cap)
  - `refs/archive/issue-620` (multi-node gang coordination)
  - `refs/archive/issue-628` (S3 bus and W&B uploader patterns)

## Experimental Waves (66 Completed H100 Runs, 1,631.0 GPU-Hours)

All runs trained on `s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-8k-v1` (`seed = 42`, deterministic multi-epoch wrapping with epoch-salted MLM masking for `T > 300B`) and evaluated on the full 35,399-window `opengenome2-phase1-decontam-v1` validation set (10:1 repeat-weighted primary loss, 1:1 unweighted sanity check), with 20% uniform (`mean`) WSM weight-averaging windows (`snapshot_every = window_steps // 20`) and zero changes to `src/marin_dna/`.

1. **Wave 1 (`w1_unmodified` + `w1_expand`, 37 runs):** Strictly unmodified `ScalingHeuristic.recommend(hidden_size=d, target_flops=C)` (`target_steps = 16384`, `pow2_ceil`, `muonh_lr = 0.532888 / sqrt(S)`, `beta2 = clip(0.9738^(B/32), 0.80, 0.9999)`):
   - `3e17` (5 widths): `d in {128, 256, 384, 512, 640}` (`8x H100`)
   - `1e18` (6 widths): `d in {128, 256, 384, 512, 640, 768}` (`8x H100`)
   - `3e18` (7 widths): `d in {192, 256, 384, 512, 640, 768, 896}` (`8x-16x H100`)
   - `1e19` (9 widths): `d in {256, 320, 384, 448, 512, 640, 768, 896, 1024}` (`8x-32x H100`)
   - `3e19` (10 widths, held-out): `d in {320, 384, 448, 512, 576, 640, 768, 896, 1024, 1152}` (`16x-32x H100`)
2. **Wave 2 (`w2_diagnostics`, 6 runs):** Controlled fixed-`(C, d, GBS, S)` causal ablations isolating `beta2` clamping (`0.80` vs `0.95` vs Delphi `0.9984`) and LR scaling (`0.5x`, `1.0x`, `1.5x` at fixed `beta2 = 0.95`) at `1e19 d = 512` (`GBS = 512, 9,812 steps`) and `1e19 d = 384` (`GBS = 1024, 12,302 steps`), plus `1e18 d = 768` at `0.5x` LR to test high-width RMS sensitivity.
3. **Wave 3 (`w3_t16`, 6 runs):** Marin-compatible alternative `H2` (`target_steps = 2^16 = 65536`, keeping [#629](https://github.com/Open-Athena/marin-dna/pull/629) `T^-0.5` LR and `beta2`) on `1e18` (`d = 256, 384`, reusing bit-for-bit identical `GBS = 32` points at `d = 512, 640, 768`) and `3e18` (`d = 384, 512, 640, 768`, reusing `d = 896`).
4. **Wave 4 (`w4_delphi_lr`, 3 runs):** Marin/Delphi AdamH `beta2 = 0.9999^(B/32)` control (`H4`, `target_steps = 2^16`, `T^-0.3 * B^0.5` LR) on `1e18` (`d = 256, 384, 512`).
5. **Wave 5 (`w5_t03_b95`, 14 runs):** Marin-compatible alternative `H3` (`target_steps = 2^14`, `T^-0.3 * B^0.5` LR anchored identically to [#629](https://github.com/Open-Athena/marin-dna/pull/629) Stage 1 `d = 384, B = 32, T = 3.5B, eta = 0.0046121`, `min_beta2 = 0.95`) across `1e18`, `3e18`, and `1e19` (`d = 384, 512`).

## Prior Hypotheses Falsified by Controlled Evidence

1. **"`GBS = 256` hard batch-size ceiling" (from [#640](https://github.com/Open-Athena/marin-dna/issues/640)):** Falsified. At `1e19 d = 512`, `GBS = 512` with `beta2 = 0.95` and `1.5x` LR (`w2-lr-c1e19-d512-x15`) reached `1.13932` in 9,812 steps, matching [#640](https://github.com/Open-Athena/marin-dna/issues/640)'s `GBS = 256` run (`1.13944` in 19,624 steps). The degradation at `GBS = 512` came from `beta2` clamping at `0.80` (`-1.61 mnat`) and `T^-0.5` under-scaling LR (`-2.37 mnat` more).
2. **"Lower LR alone eliminates `d = 768` residual RMS spikes":** Falsified. Both `w3-t16-c3e18-d768` (`lr = 0.00412`, `RMS = 807.6`, `+3.47 mnat`) and `w2-lr-c1e18-d768-x05` (`lr = 0.00357`, `RMS = 175.1`, `+1.09 mnat`) showed elevated tail residual RMS and worse loss at lower learning rates.
3. **"Unmodified 3e19 collapses non-interiorly to 244B tokens":** Falsified by grid centering. Stopping `3e19` at `d = 512` left the right wing unbracketed; expanding to `d = 448, 384, 320` (and adding `d = 576`) restored a clean interior minimum at `D* = 91.5B`, matching the `1e18..1e19` power-law extrapolation (`86.6B`) within `-5.4%` (`0.03 mnat` regret).

## Operational Notes

- Early Wave 1 submissions routed to `cw-us-east-02a` stayed queued (`JOB_STATE_PENDING`) for 95 minutes; those jobs were terminated and all runs executed cleanly on `cw-us-west-01a` and `cw-rno2a`.
- `w1-c3e19-d384` hit a transient NCCL/network error on attempt 1 at 20m and completed cleanly on attempt 2 (`mdna-exp642-w1-c3e19-d384-r2`, 212.8m on `32x H100`).
- All ephemeral transport artifacts and temporary checkpoints lived under `s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp642/`.
- All 66 completed runs were synced to CoreWeave W&B (`https://forge.coreweave.com/wandb/eric-czech/marin-dna-2`, prefix `mdna-exp642-*`) via batch CPU uploader jobs (`mdna-exp642-wandb-{w1,w1-expand,w2-v2,w3,w4,w5}`).

## Reproducibility

```bash
cd pipelines/issue-642
uv run --locked python -m isoflops_pilot.report
uv run --locked pytest tests/
uv run --locked ruff check src/ tests/
uv run --locked mypy src/
```

## Complete Raw Run Log (66 Runs)

| Wave | Run ID | C | d | GBS | Steps | Tokens | MuonH LR | beta2 | Val 10:1 | Val 1:1 | MFU | Wall | GPUs | RMS | Dead |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| w1_unmodified | `w1-c3e17-d128` | 3e17 | 128 | 512 | 8,753 | 36.71B | 0.00570 | 0.8000 | 1.20668 | 1.19443 | 2.6% | 26.5m | 8 | 9.2 | 2 |
| w1_unmodified | `w1-c3e17-d256` | 3e17 | 256 | 64 | 15,780 | 8.27B | 0.00424 | 0.9483 | 1.18874 | 1.17596 | 4.2% | 16.8m | 8 | 12.2 | 1 |
| w1_unmodified | `w1-c3e17-d384` | 3e17 | 384 | 32 | 11,810 | 3.10B | 0.00490 | 0.9738 | 1.19024 | 1.17844 | 4.5% | 15.9m | 8 | 27.9 | 1 |
| w1_unmodified | `w1-c3e17-d512` | 3e17 | 512 | 32 | 4,710 | 1.23B | 0.00776 | 0.9738 | 1.19386 | 1.18196 | 7.9% | 10.0m | 8 | 38.6 | 76 |
| w1_unmodified | `w1-c3e17-d640` | 3e17 | 640 | 32 | 2,684 | 0.70B | 0.01029 | 0.9738 | 1.19824 | 1.18646 | 7.8% | 10.3m | 8 | 42.0 | 37 |
| w1_unmodified | `w1-c1e18-d128` | 1e18 | 128 | 1024 | 14,588 | 122.37B | 0.00441 | 0.8000 | 1.20103 | 1.18806 | 2.7% | 79.9m | 8 | 8.4 | 1 |
| w1_unmodified | `w1-c1e18-d256` | 1e18 | 256 | 256 | 13,150 | 27.58B | 0.00465 | 0.8086 | 1.17817 | 1.16472 | 5.5% | 40.0m | 8 | 10.2 | 0 |
| w1_unmodified | `w1-c1e18-d384` | 1e18 | 384 | 128 | 9,842 | 10.32B | 0.00537 | 0.8992 | 1.17626 | 1.16301 | 7.0% | 32.0m | 8 | 17.2 | 1 |
| w1_unmodified | `w1-c1e18-d512` | 1e18 | 512 | 32 | 15,699 | 4.12B | 0.00425 | 0.9738 | 1.17821 | 1.16527 | 7.9% | 28.8m | 8 | 65.5 | 9 |
| w1_unmodified | `w1-c1e18-d640` | 1e18 | 640 | 32 | 8,946 | 2.35B | 0.00563 | 0.9738 | 1.18143 | 1.16913 | 7.8% | 29.3m | 8 | 36.1 | 9 |
| w1_unmodified | `w1-c1e18-d768` | 1e18 | 768 | 32 | 5,579 | 1.46B | 0.00713 | 0.9738 | 1.18756 | 1.17578 | 10.8% | 22.0m | 8 | 47.8 | 26 |
| w1_unmodified | `w1-c3e18-d192` | 3e18 | 192 | 2048 | 11,149 | 187.05B | 0.00505 | 0.8000 | 1.19244 | 1.17921 | 4.0% | 80.2m | 16 | 8.3 | 0 |
| w1_unmodified | `w1-c3e18-d256` | 3e18 | 256 | 1024 | 9,862 | 82.73B | 0.00537 | 0.8000 | 1.17059 | 1.15656 | 5.5% | 59.5m | 16 | 8.7 | 0 |
| w1_unmodified | `w1-c3e18-d384` | 3e18 | 384 | 256 | 14,762 | 30.96B | 0.00439 | 0.8086 | 1.16353 | 1.14967 | 7.3% | 88.0m | 8 | 12.6 | 0 |
| w1_unmodified | `w1-c3e18-d512` | 3e18 | 512 | 128 | 11,775 | 12.35B | 0.00491 | 0.8992 | 1.16310 | 1.14944 | 11.1% | 59.2m | 8 | 35.1 | 4 |
| w1_unmodified | `w1-c3e18-d640` | 3e18 | 640 | 64 | 13,419 | 7.04B | 0.00460 | 0.9483 | 1.16727 | 1.15396 | 9.6% | 68.3m | 8 | 42.6 | 1 |
| w1_unmodified | `w1-c3e18-d768` | 3e18 | 768 | 64 | 8,368 | 4.39B | 0.00583 | 0.9483 | 1.17170 | 1.15875 | 13.1% | 50.9m | 8 | 280.2 | 4 |
| w1_unmodified | `w1-c3e18-d896` | 3e18 | 896 | 32 | 10,024 | 2.63B | 0.00532 | 0.9738 | 1.17687 | 1.16439 | 10.9% | 61.8m | 8 | 419.3 | 22 |
| w1_unmodified | `w1-c1e19-d256` | 1e19 | 256 | 4096 | 8,219 | 275.78B | 0.00588 | 0.8000 | 1.16583 | 1.15118 | 5.6% | 95.3m | 32 | 9.7 | 0 |
| w1_unmodified | `w1-c1e19-d320` | 1e19 | 320 | 1024 | 16,222 | 136.08B | 0.00418 | 0.8000 | 1.14596 | 1.13055 | 6.3% | 168.6m | 16 | 12.0 | 1 |
| w1_unmodified | `w1-c1e19-d384` | 1e19 | 384 | 1024 | 12,302 | 103.20B | 0.00480 | 0.8000 | 1.14780 | 1.13254 | 7.5% | 143.0m | 16 | 10.7 | 0 |
| w1_unmodified | `w1-c1e19-d448` | 1e19 | 448 | 512 | 14,504 | 60.83B | 0.00442 | 0.8000 | 1.14059 | 1.12524 | 8.5% | 127.2m | 16 | 12.8 | 0 |
| w1_unmodified | `w1-c1e19-d512` | 1e19 | 512 | 512 | 9,812 | 41.15B | 0.00538 | 0.8000 | 1.14330 | 1.12816 | 11.1% | 97.2m | 16 | 14.7 | 2 |
| w1_unmodified | `w1-c1e19-d640` | 1e19 | 640 | 256 | 11,183 | 23.45B | 0.00504 | 0.8086 | 1.14630 | 1.13159 | 10.0% | 108.2m | 16 | 24.7 | 11 |
| w1_unmodified | `w1-c1e19-d768` | 1e19 | 768 | 128 | 13,947 | 14.62B | 0.00451 | 0.8992 | 1.15148 | 1.13744 | 13.6% | 159.1m | 8 | 550.4 | 1 |
| w1_unmodified | `w1-c1e19-d896` | 1e19 | 896 | 128 | 8,353 | 8.76B | 0.00583 | 0.8992 | 1.15858 | 1.14504 | 12.3% | 176.9m | 8 | 212.0 | 16 |
| w1_unmodified | `w1-c1e19-d1024` | 1e19 | 1024 | 64 | 11,795 | 6.18B | 0.00491 | 0.9483 | 1.16196 | 1.14846 | 16.1% | 137.3m | 8 | 328.3 | 4 |
| w1_unmodified | `w1-c3e19-d320` | 3e19 | 320 | 4096 | 12,166 | 408.22B | 0.00483 | 0.8000 | 1.13339 | 1.11717 | 6.4% | 248.9m | 32 | 10.8 | 1 |
| w1_unmodified | `w1-c3e19-d384` | 3e19 | 384 | 4096 | 9,226 | 309.57B | 0.00555 | 0.8000 | 1.13638 | 1.12039 | 7.5% | 212.8m | 32 | 11.3 | 1 |
| w1_unmodified | `w1-c3e19-d448` | 3e19 | 448 | 2048 | 10,878 | 182.50B | 0.00511 | 0.8000 | 1.12044 | 1.10414 | 8.6% | 185.0m | 32 | 13.0 | 9 |
| w1_unmodified | `w1-c3e19-d512` | 3e19 | 512 | 1024 | 14,718 | 123.46B | 0.00439 | 0.8000 | 1.11376 | 1.09713 | 10.8% | 149.4m | 32 | 13.3 | 2 |
| w1_unmodified | `w1-c3e19-d576` | 3e19 | 576 | 1024 | 11,569 | 97.05B | 0.00495 | 0.8000 | 1.11670 | 1.10038 | 9.3% | 173.8m | 32 | 13.9 | 22 |
| w1_unmodified | `w1-c3e19-d640` | 3e19 | 640 | 1024 | 8,387 | 70.36B | 0.00582 | 0.8000 | 1.12036 | 1.10436 | 10.2% | 157.9m | 32 | 14.6 | 7 |
| w1_unmodified | `w1-c3e19-d768` | 3e19 | 768 | 512 | 10,460 | 43.87B | 0.00521 | 0.8000 | 1.12312 | 1.10718 | 13.8% | 232.4m | 16 | 19.5 | 4 |
| w1_unmodified | `w1-c3e19-d896` | 3e19 | 896 | 256 | 12,529 | 26.28B | 0.00476 | 0.8086 | 1.13026 | 1.11493 | 12.3% | 262.1m | 16 | 74.5 | 1 |
| w1_unmodified | `w1-c3e19-d1024` | 3e19 | 1024 | 256 | 8,846 | 18.55B | 0.00567 | 0.8086 | 1.14307 | 1.12846 | 16.7% | 194.0m | 16 | 79.5 | 45 |
| w1_unmodified | `w1-c3e19-d1152` | 3e19 | 1152 | 128 | 12,958 | 13.59B | 0.00468 | 0.8992 | 1.14478 | 1.13068 | 13.9% | 234.2m | 16 | 141.9 | 9 |
| w2_diagnostics | `w2-lr-c1e18-d768-x05` | 1e18 | 768 | 32 | 5,579 | 1.46B | 0.00357 | 0.9738 | 1.18865 | 1.17696 | 10.8% | 22.1m | 8 | 175.1 | 4 |
| w2_diagnostics | `w2-b2-c1e19-d384-b295` | 1e19 | 384 | 1024 | 12,302 | 103.20B | 0.00480 | 0.9500 | 1.14707 | 1.13158 | 7.5% | 143.1m | 16 | 9.8 | 0 |
| w2_diagnostics | `w2-b2-c1e19-d512-b295` | 1e19 | 512 | 512 | 9,812 | 41.15B | 0.00538 | 0.9500 | 1.14169 | 1.12659 | 11.1% | 97.0m | 16 | 14.3 | 2 |
| w2_diagnostics | `w2-b2-c1e19-d512-b2998` | 1e19 | 512 | 512 | 9,812 | 41.15B | 0.00538 | 0.9984 | 1.14591 | 1.13098 | 11.1% | 97.0m | 16 | 22.1 | 3 |
| w2_diagnostics | `w2-lr-c1e19-d512-x05` | 1e19 | 512 | 512 | 9,812 | 41.15B | 0.00269 | 0.9500 | 1.15443 | 1.14018 | 11.1% | 97.0m | 16 | 23.3 | 2 |
| w2_diagnostics | `w2-lr-c1e19-d512-x15` | 1e19 | 512 | 512 | 9,812 | 41.15B | 0.00807 | 0.9500 | 1.13932 | 1.12411 | 11.1% | 97.1m | 16 | 13.6 | 8 |
| w3_t16 | `w3-t16-c1e18-d256` | 1e18 | 256 | 64 | 52,599 | 27.58B | 0.00232 | 0.9483 | 1.17685 | 1.16339 | 4.1% | 53.1m | 8 | 10.3 | 1 |
| w3_t16 | `w3-t16-c1e18-d384` | 1e18 | 384 | 32 | 39,366 | 10.32B | 0.00269 | 0.9738 | 1.17645 | 1.16340 | 4.5% | 49.3m | 8 | 18.8 | 3 |
| w3_t16 | `w3-t16-c3e18-d384` | 3e18 | 384 | 64 | 59,049 | 30.96B | 0.00219 | 0.9483 | 1.16228 | 1.14829 | 5.8% | 110.7m | 8 | 13.5 | 2 |
| w3_t16 | `w3-t16-c3e18-d512` | 3e18 | 512 | 32 | 47,098 | 12.35B | 0.00246 | 0.9738 | 1.16318 | 1.14959 | 7.9% | 82.1m | 8 | 46.6 | 5 |
| w3_t16 | `w3-t16-c3e18-d640` | 3e18 | 640 | 32 | 26,838 | 7.04B | 0.00325 | 0.9738 | 1.16660 | 1.15318 | 7.8% | 83.3m | 8 | 47.7 | 4 |
| w3_t16 | `w3-t16-c3e18-d768` | 3e18 | 768 | 32 | 16,736 | 4.39B | 0.00412 | 0.9738 | 1.17517 | 1.16214 | 10.8% | 61.2m | 8 | 807.6 | 4 |
| w4_delphi_lr | `w4-d03-c1e18-d256` | 1e18 | 256 | 64 | 52,599 | 27.58B | 0.00351 | 0.9998 | 1.17805 | 1.16463 | 4.2% | 52.2m | 8 | 8.5 | 1 |
| w4_delphi_lr | `w4-d03-c1e18-d384` | 1e18 | 384 | 32 | 39,366 | 10.32B | 0.00333 | 0.9999 | 1.17863 | 1.16577 | 4.5% | 48.7m | 8 | 463.3 | 3 |
| w4_delphi_lr | `w4-d03-c1e18-d512` | 1e18 | 512 | 32 | 15,699 | 4.12B | 0.00439 | 0.9999 | 1.18016 | 1.16745 | 7.9% | 28.9m | 8 | 703.4 | 6 |
| w5_t03_b95 | `w5-t03-c1e18-d128` | 1e18 | 128 | 1024 | 14,588 | 122.37B | 0.00898 | 0.9500 | 1.19824 | 1.18512 | 2.7% | 80.4m | 8 | 5.4 | 1 |
| w5_t03_b95 | `w5-t03-c1e18-d256` | 1e18 | 256 | 256 | 13,150 | 27.58B | 0.00702 | 0.9500 | 1.17767 | 1.16431 | 5.5% | 40.1m | 8 | 7.0 | 0 |
| w5_t03_b95 | `w5-t03-c1e18-d384` | 1e18 | 384 | 128 | 9,842 | 10.32B | 0.00667 | 0.9500 | 1.17595 | 1.16276 | 7.0% | 32.0m | 8 | 19.2 | 1 |
| w5_t03_b95 | `w5-t03-c1e18-d512` | 1e18 | 512 | 32 | 15,699 | 4.12B | 0.00439 | 0.9738 | 1.17779 | 1.16483 | 7.9% | 28.9m | 8 | 206.3 | 6 |
| w5_t03_b95 | `w5-t03-c1e18-d640` | 1e18 | 640 | 32 | 8,946 | 2.35B | 0.00520 | 0.9738 | 1.17982 | 1.16732 | 7.8% | 29.2m | 8 | 38.1 | 5 |
| w5_t03_b95 | `w5-t03-c1e18-d768` | 1e18 | 768 | 32 | 5,579 | 1.46B | 0.00599 | 0.9738 | 1.18643 | 1.17445 | 10.8% | 22.2m | 8 | 68.6 | 10 |
| w5_t03_b95 | `w5-t03-c3e18-d256` | 3e18 | 256 | 1024 | 9,862 | 82.73B | 0.01010 | 0.9500 | 1.16962 | 1.15534 | 5.5% | 59.2m | 16 | 6.7 | 1 |
| w5_t03_b95 | `w5-t03-c3e18-d384` | 3e18 | 384 | 256 | 14,762 | 30.96B | 0.00678 | 0.9500 | 1.16254 | 1.14876 | 7.3% | 88.2m | 8 | 9.3 | 2 |
| w5_t03_b95 | `w5-t03-c3e18-d512` | 3e18 | 512 | 128 | 11,775 | 12.35B | 0.00632 | 0.9500 | 1.16254 | 1.14891 | 11.1% | 59.2m | 8 | 89.6 | 4 |
| w5_t03_b95 | `w5-t03-c3e18-d640` | 3e18 | 640 | 64 | 13,419 | 7.04B | 0.00529 | 0.9500 | 1.16733 | 1.15394 | 9.6% | 68.6m | 8 | 35.4 | 3 |
| w5_t03_b95 | `w5-t03-c3e18-d768` | 3e18 | 768 | 64 | 8,368 | 4.39B | 0.00609 | 0.9500 | 1.17150 | 1.15860 | 13.1% | 50.9m | 8 | 144.4 | 7 |
| w5_t03_b95 | `w5-t03-c3e18-d896` | 3e18 | 896 | 32 | 10,024 | 2.63B | 0.00503 | 0.9738 | 1.17541 | 1.16276 | 10.9% | 61.4m | 8 | 192.9 | 16 |
| w5_t03_b95 | `w5-t03-c1e19-d384` | 1e19 | 384 | 1024 | 12,302 | 103.20B | 0.00945 | 0.9500 | 1.14609 | 1.13051 | 7.5% | 143.1m | 16 | 8.3 | 2 |
| w5_t03_b95 | `w5-t03-c1e19-d512` | 1e19 | 512 | 512 | 9,812 | 41.15B | 0.00881 | 0.9500 | 1.14026 | 1.12498 | 11.1% | 97.0m | 16 | 13.1 | 19 |

## Wave 1 Extension: 1e20 FLOPs (`w1_1e20`, 7 runs)

Added a centered 7-width pure `d % 128 == 0` curve at `1e20` FLOPs (`d in {384, 512, 640, 768, 896, 1024, 1280}`, `32x`–`64x H100`, `1,715.8` GPU-hours, bringing the full archive to 73 completed runs / `3,346.7` GPU-hours, all synced to CoreWeave W&B under `mdna-exp642-*`). `d = 512` attempt 1 hit CUDA fragmentation OOM at `mb = 16` after 3 minutes and reran cleanly as `w1-c1e20-d512-r2` with `mb = 8, ga = 16` (identical `GBS = 4096`).
