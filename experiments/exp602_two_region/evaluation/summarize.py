"""Verify the per-allele artifacts and reconstruct the matched-exposure estimates."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
KEY = ["chrom", "pos", "ref", "alt", "subset", "label", "match_group"]
CLASSES = ("missense_variant", "tss_proximal")
ARMS = ("balanced", "proportional", "cds_only", "upstream_only")
STEPS = range(1000, 11001, 2000)


def read_scores(
    directory: Path, release: Path, fetch: bool
) -> tuple[pd.DataFrame, list[dict]]:
    manifest = json.loads((HERE / "inputs.json").read_text())
    jobs = json.loads((HERE / "jobs.json").read_text())
    if (
        hashlib.sha256(release.read_bytes()).hexdigest()
        != manifest["inputs"]["train.parquet"]["sha256"]
    ):
        raise ValueError("Wrong development release")
    alleles = pd.read_parquet(release, columns=KEY)
    rows = alleles[alleles.subset.isin(CLASSES)].reset_index(drop=True)
    expected = {(c["arm"], c["completed_updates"]): c for c in manifest["checkpoints"]}
    bucket = manifest["bucket"]
    if fetch:
        import boto3
        from botocore.config import Config

        client = boto3.client(
            "s3",
            endpoint_url="https://cwobject.com",
            region_name="US-EAST-02A",
            aws_access_key_id=os.environ["CW_KEY_ID"],
            aws_secret_access_key=os.environ["CW_KEY_SECRET"],
            config=Config(s3={"addressing_style": "virtual"}),
        )
    artifacts = []
    for arm in ARMS:
        prefix = f"marin/experiments/issue-602/{jobs[arm]}"
        local = directory / arm
        local.mkdir(parents=True, exist_ok=True)
        receipt = local / "results.json"
        if fetch:
            client.download_file(bucket, f"{prefix}/results.json", str(receipt))
        results = json.loads(receipt.read_text())
        if results["arm"] != arm or results["split"] != "train":
            raise ValueError(f"Unexpected arm or split in receipt for {arm}")
        for step, result in zip(STEPS, results["artifacts"], strict=True):
            scores = result["scores"]
            if (
                result["checkpoint"] != expected[arm, step]
                or scores["key"] != f"{prefix}/scores-{step}.parquet"
            ):
                raise ValueError(f"Wrong artifact for {arm} at update {step}")
            path = local / f"scores-{step}.parquet"
            if fetch:
                client.download_file(bucket, scores["key"], str(path))
            if (
                path.stat().st_size != scores["bytes"]
                or hashlib.sha256(path.read_bytes()).hexdigest() != scores["sha256"]
            ):
                raise ValueError(f"Bad score checksum for {arm} at update {step}")
            frame = pd.read_parquet(path)
            pd.testing.assert_frame_equal(rows[KEY], frame[KEY])
            np.testing.assert_array_equal(
                frame.minus_llr_avg, -(frame.llr_fwd + frame.llr_rc) / 2
            )
            if (
                not np.isfinite(frame[["llr_fwd", "llr_rc", "minus_llr_avg"]])
                .all()
                .all()
            ):
                raise ValueError(f"Nonfinite scores for {arm} at update {step}")
            rows[f"{arm}-{step}"] = frame.minus_llr_avg
            artifacts.append(
                {
                    "arm": arm,
                    "step": step,
                    "job": f"/jk/{jobs[arm]}",
                    "checkpoint_sha256": result["checkpoint"]["sha256"],
                    "source_uri": f"s3://{bucket}/{scores['key']}",
                    "sha256": scores["sha256"],
                }
            )
    return rows, artifacts


def bootstrap(
    rows: pd.DataFrame, columns: list[str], rng: np.random.Generator, draws: int
) -> tuple[np.ndarray, np.ndarray]:
    """Resample intact groups and use the same weights for every model and checkpoint."""
    codes, groups = pd.factorize(rows.match_group, sort=True)
    labels = rows.label.to_numpy()
    group_sizes = np.bincount(codes)
    if (
        not (group_sizes == 10).all()
        or not (np.bincount(codes, weights=labels) == 1).all()
    ):
        raise ValueError(
            "Expected one positive and nine controls in each matched group"
        )
    weights = np.stack(
        [
            np.bincount(
                rng.integers(len(groups), size=len(groups)), minlength=len(groups)
            )
            for _ in range(draws)
        ]
    )
    points, samples = [], []
    for col in columns:
        scores = rows[col].to_numpy()
        points.append(average_precision_score(labels, scores))
        # Tied scores must enter the precision-recall curve together.
        order = np.argsort(-scores, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
        by_model = []
        for block in np.array_split(weights, max(1, (draws + 63) // 64)):
            w = block[:, codes[order]]
            positives = np.add.reduceat(w * labels[order], starts, axis=1)
            cumulative = np.cumsum(np.add.reduceat(w, starts, axis=1), axis=1)
            precision = np.cumsum(positives, axis=1) / np.maximum(cumulative, 1)
            by_model.extend((precision * positives).sum(axis=1) / positives.sum(axis=1))
        samples.append(by_model)
    return np.array(points), np.array(samples).T


def summarize(rows: pd.DataFrame, artifacts: list[dict], output: Path) -> None:
    rng = np.random.default_rng(0)
    columns = [f"{a['arm']}-{a['step']}" for a in artifacts]
    classes = {
        c: bootstrap(rows[rows.subset == c], columns, rng, 1000) for c in CLASSES
    }
    classes["two_class_mean"] = tuple(
        np.mean(values, axis=0) for values in zip(*classes.values(), strict=True)
    )
    records, differences = [], []
    balanced, proportional = (columns.index(f"{arm}-11000") for arm in ARMS[:2])
    for subset, (points, draws) in classes.items():
        for index, a in enumerate(artifacts):
            records.append(
                {
                    "arm": a["arm"],
                    "subset": subset,
                    "value": points[index],
                    "se": draws[:, index].std(ddof=1),
                    "step": a["step"],
                    "tokens": a["step"] * 8192 * 256,
                    "split": "train",
                    "score_type": "minus_llr_avg",
                    "aggregation": "unweighted_two_class_mean"
                    if subset == "two_class_mean"
                    else "measured",
                    "source_uri": a["source_uri"],
                }
            )
        paired = draws[:, balanced] - draws[:, proportional]
        lo, hi = np.quantile(paired, [0.025, 0.975])
        differences.append(
            {
                "subset": subset,
                "balanced_minus_proportional": points[balanced] - points[proportional],
                "se": paired.std(ddof=1),
                "lower_95": lo,
                "upper_95": hi,
                "draws": len(draws),
                "seed": 0,
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).sort_values(["arm", "step", "subset"]).to_csv(
        output / "trajectory.csv", index=False
    )
    pd.DataFrame(differences).to_csv(output / "paired_endpoint.csv", index=False)
    pd.DataFrame(artifacts).to_csv(output / "score_artifacts.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    summarize(*read_scores(args.cache, args.release, args.fetch), args.output)
