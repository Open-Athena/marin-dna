## Results

The cross-kingdom CDS evaluation benchmark is published at [`marin-dna/evals-cds-ladder-v1`](https://huggingface.co/datasets/marin-dna/evals-cds-ladder-v1), spanning 109 genomes across six eukaryotic clades and two prokaryotic domains (33 bacteria and 31 archaea) together with five precomputed reference baselines (Carbon-A-1.2B, GENERanno-prok-0.5b, Evo 2 7B-base, Evo 2 1B-base, and an 8 kb span control for Evo 2 7B-base). The bidirectional masked language model checkpoint from issue [#659](https://github.com/Open-Athena/marin-dna/issues/659) (104.4M active / 1.89B total parameters, step 30,000) is exported in portable Hugging Face format at [`marin-dna/marin-dna-exp659-d768_t128b-wsd-m1p25`](https://huggingface.co/marin-dna/marin-dna-exp659-d768_t128b-wsd-m1p25) and scored end-to-end through `src/marin_dna/evals/cds_ladder/` using nested cross-validated L2 logistic regression probes.

On the combined cross-kingdom score, mdna2 reaches 0.9435 at 8.60e19 exact training FLOPs, ahead of Evo 2 1B-base (0.8817 at roughly 6.0e21 FLOPs, or 70x more pretraining compute) by 0.0618 overall and 0.1264 on Eukaryota. Evo 2 7B-base leads all frozen backbones at 0.9572 (roughly 8.8e22 FLOPs, or 1,025x more compute than mdna2), while both mdna2 and Evo 2 7B-base still leave substantial headroom beneath the supervised eukaryotic ceiling Carbon-A-1.2B (0.9691 Eukaryota macro), concentrated in genome-wide nucleotide F1 (P1) and homologous pseudogenes (L6). Shrinking Evo 2 7B-base from 16 kb to a span-matched 8 kb window shifts its Eukaryota P1 and L4 to L6 average by only 0.0018 (0.8895 to 0.8877), which rules out evaluation context length as the driver of the gap between mdna2 and Evo 2 7B-base and points instead to backbone representation differences.

| Model | Category | Eval Span | Train FLOPs[^1] | Domain Scalar | Euk Macro | Euk P1 (nt F1) | Euk L6 (Pseudo) | Prok Macro | Prok P1 (nt F1) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Carbon-A-1.2B | Supervised ceiling (Euk) | 98 kb (6-mer) | ~2.7e21 pre + ~5.0e21/ep SFT | - | 0.9691 | 0.9517 | 0.8977 | - | - |
| GENERanno-prok-0.5b | Supervised ceiling (Prok) | 8 kb (1-bp) | ~4.2e21 pre + SFT | - | - | - | - | 0.9958 | 0.9881 |
| Evo 2 7B-base | Frozen backbone (L2 logreg, `blocks.26`) | 16 kb (1-bp) | ~8.8e22 (6ND) | 0.9572 | 0.9262 | 0.8988 | 0.7741 | 0.9881 | 0.9833 |
| mdna2 ([#659](https://github.com/Open-Athena/marin-dna/issues/659)) | Frozen backbone (L2 logreg, `blocks.6`) | 8 kb (1-bp) | 8.60e19 (exact) | 0.9435 | 0.9016 | 0.8580 | 0.6978 | 0.9853 | 0.9792 |
| Evo 2 1B-base | Frozen backbone (L2 logreg, `blocks.18`) | 16 kb (1-bp) | ~6.0e21 (6ND) | 0.8817 | 0.7752 | 0.5601 | 0.5884 | 0.9882 | 0.9814 |

[^1]: Exact training FLOPs for mdna2 ([#659](https://github.com/Open-Athena/marin-dna/issues/659)) come from step 30,000 telemetry (125.83B tokens at 683.80 MFLOPs/tok; 104.4M active / 1.89B total / 443.8M dense-equivalent parameters). Reference FLOPs use 6ND over model tokens (dividing base pairs by 6 for 6-mer Carbon-A-1.2B); full citations and formulas appear in the training compute table below.

### Eukaryota drives model separation across the difficulty ladder

![Eukaryota and Prokaryota CDS ladder overview](https://raw.githubusercontent.com/Open-Athena/marin-dna/<archive-sha>/pipelines/issue-664/assets/cds_ladder_overview.svg)

* **Eukaryota (Panel A):** All three frozen backbones peak on L2 structural ncRNAs (rising from L1 to L2) before declining steadily from L2 through L3 introns, L4 UTRs, L5 lncRNAs, and L6 homologous pseudogenes. mdna2 tracks within 0.01 to 0.02 of Evo 2 7B-base from L1 through L4 before widening to a 0.076 gap on L6 pseudogenes and a 0.041 gap on genome-wide P1 F1, while Evo 2 1B-base collapses on P1 F1 in sparse-coding vertebrate genomes.
* **Prokaryota (Panel B):** All three frozen backbones cluster tightly between 0.979 and 0.983 on P1 F1 and 0.981 to 0.999 on L1 through L3, sitting within 0.01 of the supervised GENERanno-prok-0.5b ceiling. Prokaryotic L6 is omitted from the rollup curve because zero of 33 bacterial species and only one of 31 archaeal species (*Acidianus brierleyi*, 54 pairs) reach the 50-pair eligibility floor.

### Compute efficiency, boundary precision, homology decay, and robustness

![Compute efficiency, boundary localization, L6 homology decay, and generalization diagnostics](https://raw.githubusercontent.com/Open-Athena/marin-dna/<archive-sha>/pipelines/issue-664/assets/cds_ladder_diagnostics.svg)

* **Compute efficiency (Panel A):** mdna2 reaches 0.9016 Eukaryota macro at 8.60e19 training FLOPs, sitting roughly two orders of magnitude below Evo 2 1B-base in pretraining compute while outperforming it by 0.1264.
* **Boundary localization (Panel B):** Moving from coding-vs-intron splice junctions (B3, 6/6 clades) to coding-vs-UTR translation boundaries (B4, 5/6 clades excluding Protozoa) lowers scores across all frozen backbones, with the sharpest drop at translation starts (B4 5' Start: mdna2 0.919, Evo 2 7B-base 0.934, Carbon-A-1.2B 0.989).
* **Pseudogene homology decay and genomic context (Panel C):** Performance drops steeply once local 50-bp sequence identity exceeds 95%, and same-contig tandem pseudogenes (2,532 pairs) score 0.04 to 0.09 lower than cross-contig retrocopies (3,932 pairs) across every evaluated model.
* **Generalization and non-standard genetic code (Panel D):** Carbon-A-1.2B generalizes cleanly from seen to unseen animal species on P1 (0.929 to 0.907), and its 0.080 drop on unseen animal L6 matches the 0.076 drop of Evo 2 7B-base on the same species. On the translation-table-6 ciliate *Tetrahymena thermophila*, both mdna2 (0.9085 P1 F1) and Evo 2 7B-base (0.9134) infer coding regions accurately while Evo 2 1B-base falls to 0.3942.

<details>
<summary><strong>Observed vs. published sanity checks and dataset provenance</strong></summary>

Dataset commit: `marin-dna/evals-cds-ladder-v1` at `83f97343` (1,014,344 positions and 138,172 matched pairs across 109 genomes: 45 Eukaryota, 33 Bacteria, 31 Archaea). Checkpoint commit: `marin-dna/marin-dna-exp659-d768_t128b-wsd-m1p25` at `f76598c1` (`d=768, L=8, E=256, k=4`, step 30,000 of 30,518).

| Check | Slice | Observed | Published / Reference | Notes |
| --- | --- | ---: | ---: | --- |
| Carbon-A-1.2B raw head (`ee635999`, BF16 + FA2) | *S. cerevisiae* (`GCF_000146045.2`) P1 nt F1 | 0.9987 | 0.998 (post-Viterbi) | Raw per-base probability head at 0.5 cutoff (AUPRC 0.9996); published figures include Viterbi post-processing |
| Carbon-A-1.2B raw head | *D. melanogaster* (`GCF_000001215.4`) P1 nt F1 | 0.9799 | ~0.98 (post-Viterbi) | Raw per-base probability head (AUPRC 0.9855); published figures include Viterbi post-processing |
| GENERanno-prok-0.5b (`29a93db3`, `k=1`, 8,192 bp) | *E. coli* (`NC_000913.3`) argmax parity vs. `cds_annotation.py --no_postprocess` | 1.0000 (+) / 1.0000 (-) | 1.0000 | Exact per-base argmax parity on both strands |
| GENERanno-prok-0.5b raw head | *E. coli* P1 nt F1 vs. RefSeq GFF3 / native `GenerTeam label_cds` | 0.9848 / 0.9877 | ~0.98+ (post-stair) | Raw head; published figures include stair refinement. Native `label_cds` parity across 64 prokaryotes: Bacteria 0.9483, Archaea 0.9177 (mean 0.9330); RefSeq GFF3 P1 F1 = 0.9881 |
| Evo 2 7B-base (`blocks.26`) + `schmojo/evo2-exon-classifier` | ArcInstitute `samplePositions.tsv` (122 rows, `53f19599`) | 0.9406 AUROC / 0.8770 Acc@0.5 | 0.9406 AUROC / 0.8770 Acc@0.5 | Exact 4-decimal match to Cell 7 of pinned `exon_classifier.ipynb` |
| Evo 2 7B-base (`blocks.26`) + `schmojo/evo2-exon-classifier` | Benchmark P2 Evo 2 8-species slice (500 pos/species) | 0.9783 mean AUROC | ~0.97-0.98 | Range 0.9536 (*S. oleracea*) to 0.9901 (*M. musculus*); nested-CV `logreg` P2 on same 8 species: Evo 2 7B-base 0.9813 (SE 0.0031), mdna2 0.9766 (SE 0.0038), Evo 2 1B-base 0.8695 (SE 0.0103) |

**Prokaryotic annotation reconciliation (64 RefSeq genomes: 33 Bacteria, 31 Archaea):** Live RefSeq GFF3 non-pseudo CDS masks were verified for exact nucleotide identity against all 64 deduplicated `GenerTeam/cds-annotation` replicons (zero mismatches). Decomposing `GenerTeam label_cds` differences on the true strand-pooled `2 * L` denominator showed that `label_cds` includes RefSeq `CDS;pseudo=true` annotations (median 0.3203%, max 3.0330%) and omits `hypothetical protein` CDSs; unexplained `label_cds` positives outside all RefSeq CDS rows stayed below 0.0797% across all 64 genomes (median 0.0064%, strict 0.50% gate passed on 64/64).

</details>

<details>
<summary><strong>Full per-task, per-clade, and triangulation breakdown (locked L2 logreg probes &amp; supervised ceilings)</strong></summary>

#### Eukaryota per-task scores (equal-clade macro; 6/6 clades except L4 and B4 over 5/6 excl. Protozoa, L5 over 4/6 excl. Fungi and Protozoa, L6 over 5/6 excl. Fungi)

| Model | P1 (nt F1) | L1 | L2 | L3 | L4 (5/6) | L5 (4/6) | L6 (5/6) | P2 All (AUROC) | P2 8-sp (AUROC) | B3 Mid / 5' / 3' | B4 (5/6) Mid / 5' / 3' |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Carbon-A-1.2B | 0.9517 | 0.9954 | 0.9953 | 0.9881 | 0.9886 | 0.9670 | 0.8977 | - | - | 0.990 / 0.994 / 0.991 | 0.992 / 0.989 / 0.991 |
| Evo 2 7B-base (16 kb) | 0.8988 | 0.9722 | 0.9867 | 0.9666 | 0.9550 | 0.9300 | 0.7741 | 0.9739 | 0.9813 | 0.970 / 0.970 / 0.975 | 0.958 / 0.934 / 0.961 |
| Evo 2 7B-base (8 kb ctrl) | 0.8964 | - | - | - | 0.9539 | 0.9267 | 0.7737 | - | - | - | - |
| mdna2 ([#659](https://github.com/Open-Athena/marin-dna/issues/659), 8 kb) | 0.8580 | 0.9583 | 0.9810 | 0.9651 | 0.9465 | 0.9047 | 0.6978 | 0.9725 | 0.9766 | 0.968 / 0.971 / 0.967 | 0.946 / 0.919 / 0.936 |
| Evo 2 1B-base (16 kb) | 0.5601 | 0.8728 | 0.9380 | 0.8485 | 0.8132 | 0.8052 | 0.5884 | 0.8451 | 0.8695 | 0.856 / 0.907 / 0.849 | 0.797 / 0.764 / 0.778 |

#### Prokaryota per-task scores (equal-clade macro over Bacteria and Archaea; 33 Bacteria, 31 Archaea)

| Model | P1 (nt F1) | L1 | L2 | L3 (flank) | B3 Mid / 5' / 3' |
| --- | ---: | ---: | ---: | ---: | --- |
| GENERanno-prok-0.5b | 0.9881 | 0.9974 | 0.9995 | 0.9983 | 0.998 / 0.997 / 0.998 |
| Evo 2 7B-base (16 kb) | 0.9833 | 0.9846 | 0.9991 | 0.9855 | 0.988 / 0.963 / 0.987 |
| Evo 2 7B-base (8 kb ctrl) | 0.9832 | - | - | - | - |
| Evo 2 1B-base (16 kb) | 0.9814 | 0.9870 | 0.9994 | 0.9848 | 0.991 / 0.959 / 0.988 |
| mdna2 ([#659](https://github.com/Open-Athena/marin-dna/issues/659), 8 kb) | 0.9792 | 0.9806 | 0.9993 | 0.9821 | 0.979 / 0.963 / 0.976 |

#### Per-clade P1 strand nucleotide F1

| Model | Mammal | Other Vert | Invertebrates | Plant | Fungi | Protozoa | Bacteria | Archaea |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Carbon-A-1.2B | 0.9481 | 0.9220 | 0.8940 | 0.9568 | 0.9902 | 0.9990 | - | - |
| GENERanno-prok-0.5b | - | - | - | - | - | - | 0.9875 | 0.9887 |
| Evo 2 7B-base (16 kb) | 0.8956 | 0.8435 | 0.8469 | 0.9199 | 0.9248 | 0.9622 | 0.9833 | 0.9834 |
| mdna2 ([#659](https://github.com/Open-Athena/marin-dna/issues/659), 8 kb) | 0.8316 | 0.7648 | 0.8040 | 0.8788 | 0.9170 | 0.9517 | 0.9787 | 0.9796 |
| Evo 2 1B-base (16 kb) | 0.3628 | 0.3809 | 0.5152 | 0.5287 | 0.7749 | 0.7979 | 0.9822 | 0.9806 |

#### Prevalence, calibration, and anti-shortcut triangulation (Mammal P1, Euk L4, Euk L6)

On Mammal P1 (~1.5% coding prevalence), balanced AUROC masks severe false-positive collapse on Evo 2 1B-base (0.8829 AUROC vs. 0.3256 AUPRC and 0.3628 F1). On L4 and L6, domain-calibrated accuracy tracks paired win-rate in the same model order, and task-specific probes stay within 0.015 of zero-shot P1 (`p1_zs_win_rate`).

| Model | Mammal P1 AUROC | Mammal P1 AUPRC | Mammal P1 F1 (Prec / Rec) | Euk L4 Win-Rate / Acc / P1-ZS | Euk L6 Win-Rate / Acc / P1-ZS |
| --- | ---: | ---: | --- | --- | --- |
| Carbon-A-1.2B | 0.9991 | 0.9764 | 0.9481 (0.9508 / 0.9459) | 0.9886 / 0.9378 / - | 0.8977 / 0.7955 / - |
| Evo 2 7B-base (16 kb) | 0.9948 | 0.9241 | 0.8956 (0.9184 / 0.8759) | 0.9550 / 0.9135 / 0.9540 | 0.7741 / 0.6637 / 0.7696 |
| mdna2 ([#659](https://github.com/Open-Athena/marin-dna/issues/659), 8 kb) | 0.9914 | 0.8525 | 0.8316 (0.8279 / 0.8394) | 0.9465 / 0.9038 / 0.9403 | 0.6978 / 0.6099 / 0.7130 |
| Evo 2 1B-base (16 kb) | 0.8829 | 0.3256 | 0.3628 (0.4348 / 0.3192) | 0.8132 / 0.7180 / 0.8035 | 0.5884 / 0.5432 / 0.5990 |

</details>

<details>
<summary><strong>One-time probe-family calibration ablation, anti-shortcut check, and clade delta heatmap</strong></summary>

![Probe calibration ablation, anti-shortcut delta, and clade P1 delta heatmap](https://raw.githubusercontent.com/Open-Athena/marin-dna/<archive-sha>/pipelines/issue-664/assets/cds_ladder_calibration_and_slices.svg)

All three candidate probe families (`logreg`, `mlp_1h`, `gbdt`) were evaluated through identical nested 5-fold cross-validation across all four frozen-base models before locking `logreg` as the benchmark default. Model ordering is identical under every probe family (Evo 2 7B-base > mdna2 > Evo 2 1B-base), and `logreg` matches `mlp_1h` on consensus layer selection for every model while avoiding small-sample overfitting on L5 and L6.

| Model | Probe Family | Consensus Layer (5 Folds) | Domain Scalar | Euk Macro | Euk P1 | Euk L6 | Prok Macro | Prok P1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Evo 2 7B-base (16 kb) | `logreg` (locked) | `blocks.26` (27,26,26,26,27) | 0.9572 | 0.9262 | 0.8988 | 0.7741 | 0.9881 | 0.9833 |
| Evo 2 7B-base (16 kb) | `mlp_1h` | `blocks.26` (27,26,27,26,26) | 0.9592 | 0.9295 | 0.9075 | 0.7879 | 0.9889 | 0.9833 |
| Evo 2 7B-base (16 kb) | `gbdt` | `blocks.27` (27 x5) | 0.9361 | 0.8913 | 0.7914 | 0.7103 | 0.9808 | 0.9682 |
| mdna2 ([#659](https://github.com/Open-Athena/marin-dna/issues/659), 8 kb) | `logreg` (locked) | `blocks.6` (5,5,6,6,6) | 0.9435 | 0.9016 | 0.8580 | 0.6978 | 0.9853 | 0.9792 |
| mdna2 ([#659](https://github.com/Open-Athena/marin-dna/issues/659), 8 kb) | `mlp_1h` | `blocks.6` (6 x5) | 0.9477 | 0.9077 | 0.8802 | 0.7151 | 0.9877 | 0.9828 |
| mdna2 ([#659](https://github.com/Open-Athena/marin-dna/issues/659), 8 kb) | `gbdt` | `blocks.5` (5,6,5,5,6) | 0.9310 | 0.8815 | 0.7799 | 0.6615 | 0.9805 | 0.9629 |
| Evo 2 1B-base (16 kb) | `logreg` (locked) | `blocks.18` (18 x5) | 0.8817 | 0.7752 | 0.5601 | 0.5884 | 0.9882 | 0.9814 |
| Evo 2 1B-base (16 kb) | `mlp_1h` | `blocks.18` (11,18,18,11,18) | 0.8864 | 0.7836 | 0.6403 | 0.5667 | 0.9892 | 0.9828 |
| Evo 2 1B-base (16 kb) | `gbdt` | `blocks.18` (21,18,21,18,18) | 0.8670 | 0.7494 | 0.4948 | 0.5581 | 0.9846 | 0.9753 |
| Evo 2 7B-base (8 kb ctrl) | `logreg` (locked) | `blocks.27` (27,27,27,26,27) | 0.9354 | 0.8877 | 0.8964 | 0.7737 | 0.9832 | 0.9832 |
| Evo 2 7B-base (8 kb ctrl) | `mlp_1h` | `blocks.27` (27 x5) | 0.9391 | 0.8945 | 0.9065 | 0.7905 | 0.9837 | 0.9837 |
| Evo 2 7B-base (8 kb ctrl) | `gbdt` | `blocks.27` (27 x5) | 0.9042 | 0.8399 | 0.7892 | 0.7218 | 0.9685 | 0.9685 |

*Note:* `logreg` and `mlp_1h` swept their full inner-CV regularization grids, whereas the supplementary `gbdt` ablation rows evaluated inner-OOF predictions at fixed `reg_lambda = 10.0` (the inner-loop indentation bug in `probes.py` was fixed and verified across all three families in `tests/evals/test_cds_ladder.py` before release). Running `python -m marin_dna.evals.cds_ladder.evaluator` end-to-end directly from Hugging Face on `marin-dna/marin-dna-exp659-d768_t128b-wsd-m1p25` and `marin-dna/evals-cds-ladder-v1` reproduced the locked `logreg` numbers with 0.000000 absolute difference across scalar (0.9435), Eukaryota macro (0.9016), Prokaryota macro (0.9853), and all five outer-fold layer selections (`blocks.5,5,6,6,6`, consensus `blocks.6`).

**Anti-shortcut check (`p1_zs_win_rate`):** On Eukaryota L1, L3, L4, L5, and L6 under `logreg`, task-specific probes stay within 0.015 of the zero-shot P1 probe on both mdna2 (for example L6 0.698 vs. 0.713 zero-shot) and Evo 2 7B-base (L6 0.774 vs. 0.770 zero-shot). Only L2 structural ncRNA shows a clear task-probe lift (+0.062 to +0.100), consistent with the rarity of structural ncRNAs in genome-wide P1 samples.

</details>

<details>
<summary><strong>Diagnostic slices (T. thermophila, L6 stratification, seen vs. unseen animals, 8 kb span control)</strong></summary>

* **Non-standard genetic code (*Tetrahymena thermophila*, translation table 6):** Carbon-A-1.2B P1 F1 = 0.9947 (L1 0.9980, L3 0.9820, L4 1.0000); Evo 2 7B-base (16 kb) P1 F1 = 0.9134 (L1 0.9040, L3 0.9560, L4 0.9600, P2 0.9765); mdna2 P1 F1 = 0.9085 (L1 0.9120, L3 0.9560, L4 0.9480, P2 0.9670); Evo 2 1B-base P1 F1 = 0.3942 (L1 0.8040, L3 0.8960, L4 0.7480, P2 0.8420).
* **L6 eukaryotic local 50-bp identity bins (<75% n=229 / 75-85% n=880 / 85-95% n=2,210 / >95% n=3,145):**
  * Carbon-A-1.2B: 0.8930 / 0.9085 / 0.8891 / 0.8428
  * Evo 2 7B-base (16 kb): 0.7817 / 0.7875 / 0.8018 / 0.7482
  * mdna2: 0.6769 / 0.7261 / 0.7285 / 0.6706
  * Evo 2 1B-base: 0.6681 / 0.6114 / 0.5887 / 0.5590
* **L6 eukaryotic genomic context (cross-contig retrocopy n=3,932 vs. same-contig tandem n=2,532):** Carbon-A-1.2B 0.8849 vs. 0.8452; Evo 2 7B-base 0.8001 vs. 0.7310; mdna2 0.7330 vs. 0.6442; Evo 2 1B-base 0.5977 vs. 0.5529.
* **Animal `eval/seen` (11 species) vs. `eval/unseen` (13 species):** Carbon-A-1.2B P1 0.929 +/- 0.014 vs. 0.907 +/- 0.016, L6 0.886 +/- 0.023 vs. 0.807 +/- 0.027; Evo 2 7B-base P1 0.878 +/- 0.016 vs. 0.841 +/- 0.027, L6 0.806 +/- 0.029 vs. 0.731 +/- 0.027; mdna2 P1 0.837 +/- 0.018 vs. 0.765 +/- 0.046, L6 0.707 +/- 0.037 vs. 0.680 +/- 0.025.
* **Span-matched 8 kb control on Eukaryota P1 and L4 to L6 (4-task average, locked `logreg`):** Evo 2 7B-base (16 kb) = 0.8895 (P1 0.8988, L4 0.9550, L5 0.9300, L6 0.7741) vs. Evo 2 7B-base (8 kb ctrl) = 0.8877 (P1 0.8964, L4 0.9539, L5 0.9267, L6 0.7737) vs. mdna2 (8 kb) = 0.8518 vs. Evo 2 1B-base (16 kb) = 0.6917.

</details>

<details>
<summary><strong>Training FLOPs, parameter counts, and primary-source formulas</strong></summary>

| Model | Parameters | Tokenizer | Training Tokens (D) | Training FLOPs | Source &amp; Formula |
| --- | --- | --- | --- | --- | --- |
| mdna2 ([#659](https://github.com/Open-Athena/marin-dna/issues/659)) | 104.4M active / 1.89B total / 443.8M dense-eq | 1-bp | 125.83B (step 30,000 of 30,518) | 8.604e19 (exact) | Exact DCP telemetry from `FlopBreakdown.train_flops_per_token` (683.80 MFLOPs/tok x 125.83B tokens; full run ~8.75e19 FLOPs / 128B tokens) |
| Evo 2 1B-base | ~1.0B nominal | 1-bp | 1.0T (8,192 context) | ~6.0e21 (6ND) | Brixi et al. (2025/2026), [Nature](https://www.nature.com/articles/s41586-026-10176-5) / [HF card](https://huggingface.co/arcinstitute/evo2_1b_base): `6 * 1e9 * 1.0e12` |
| Evo 2 7B-base | ~7.0B nominal (6.48B block params logged) | 1-bp | 2.1T base at 8,192 context (2.4T w/ 1M midtraining for `evo2_7b`) | ~8.8e22 (6ND) | Brixi et al. (2025/2026), [Nature](https://www.nature.com/articles/s41586-026-10176-5) / [HF card](https://huggingface.co/arcinstitute/evo2_7b_base): `6 * 7e9 * 2.1e12` (8.16e22 at 6.48B block params) |
| Carbon-A-1.2B | 1.154B (`safetensors` total; base 1.162B) | 6-mer (1 tok = 6 bp) | Pretrain: 386B 6-mer tokens (386B bp x 6 ep / 6); SFT corpus: 725.4B 6-mer tokens/ep (4.352 Tbp / 6) | ~2.7e21 pretrain + ~5.0e21/ep SFT | Base `GENERator-eukaryote-1.2b-base` ([arXiv:2502.07272](https://arxiv.org/abs/2502.07272)) + [Carbon-A training bucket README](https://huggingface.co/buckets/HuggingFaceBio/Carbon-A-training-data/resolve/README.md) &amp; [bioRxiv 2026.10.20.760448v1](https://www.biorxiv.org/content/10.64898/2026.10.20.760448v1); exact SFT epoch count unreported |
| GENERanno-prok-0.5b | 493.3M (`safetensors` total; base 493.4M) | 1-bp | Pretrain: 1.43T 1-bp tokens (715B bp x 2 ep); SFT tokens unreported | ~4.2e21 pretrain + SFT | Base `GENERanno-prokaryote-0.5b-base` ([HF card](https://huggingface.co/GenerTeam/GENERanno-prokaryote-0.5b-base), [bioRxiv 2025.06.04.656517](https://www.biorxiv.org/content/10.1101/2025.06.04.656517)): `6 * 493.4e6 * 1.43e12` |

</details>
