"""Export reserved-test zero-shot accuracy for the five H100 timing configurations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from marin_dna_evals.mendelian_holdout import HEADLINE, IDENTITY, TEST_SHA256, check_digest
from marin_dna_evals.mendelian_holdout_metrics import pooled_results

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("archive", type=Path, help="Verified scoring artifacts in their archived directory layout")
    parser.add_argument("sources", type=Path, help="H100 scoring experiment sources.json")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check_digest(args.release, TEST_SHA256)
    frame = pd.read_parquet(args.release, columns=[*IDENTITY, "label", "match_group"]).set_index(IDENTITY)
    sources = json.loads(args.sources.read_text())
    for segment, label in [("01-bf16", "Compiled BF16"), ("02-fp8", "Optimized FP8"),
                           ("03-fp8", "Optimized FP8"), ("04-bf16", "Compiled BF16"),
                           ("evo1b", "Evo 2 1B base"), ("evo7b", "Evo 2 7B"), ("evo40b", "Evo 2 40B")]:
        if segment.startswith("evo"):
            spec = sources["runs"][segment]["scores"]
            path = args.archive / segment / Path(spec["uri"]).name
            column = "minus_llr"
        else:
            spec = sources["paired_control"]["segments"][segment]["scores.parquet"]
            path = args.archive / "paired" / segment / "scores.parquet"
            column = "minus_llr_avg"
        check_digest(path, spec["sha256"])
        values = pd.read_parquet(path, columns=[*IDENTITY, column]).set_index(IDENTITY)[column]
        if not values.index.is_unique or len(values) != 9490 or len(frame) != 9490:
            raise ValueError(f"Unexpected score identities in {segment}")
        aligned = values.reindex(frame.index)
        if not np.isfinite(aligned).all():
            raise ValueError(f"Missing reserved-test scores in {segment}")
        if label in frame:
            np.testing.assert_array_equal(frame[label], aligned)
        frame[label] = aligned

    eligible = frame.reset_index().query("subset in @HEADLINE")
    n, positives = len(eligible), int(eligible.label.sum())
    if (n, positives) != (9480, 948):
        raise ValueError("Unexpected eight-class test cohort")
    comparison = pd.read_csv(HERE / "mendelian_test_comparison.csv")
    macro = comparison.query("readout == 'minus_llr_avg' and subset == '_macro_avg_'").iloc[0]
    result = []
    for configs in (["Compiled BF16", "Optimized FP8"], ["Evo 2 1B base", "Evo 2 7B"]):
        rng = np.random.default_rng(0)
        points, bootstraps = [], []
        for subset in HEADLINE:
            rows = eligible[eligible.subset == subset]
            point, samples = pooled_results(rows, rows[configs].to_numpy(), rng, 1000)
            points.append(point)
            bootstraps.append(samples)
        means = np.mean(points, axis=0)
        errors = np.mean(bootstraps, axis=0).std(axis=0, ddof=1)
        result.extend(zip(configs, means, errors, strict=True))
    evo = np.mean([average_precision_score(g.label, g["Evo 2 40B"])
                   for _, g in eligible.groupby("subset", observed=True)])
    np.testing.assert_allclose(evo, macro.evo2_40b, atol=1e-12, rtol=0)
    result.append(("Evo 2 40B", evo, macro.evo2_40b_se))
    table = pd.DataFrame(result, columns=["configuration", "zero_shot_macro_auprc", "se"])
    table.assign(split="test", n=n, n_positives=positives).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
