"""Refresh the checked-in W&B windows. Requires curl with W&B access."""

import csv
import gzip
import io
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

INPUT = Path(__file__).resolve().parent / "input"


def fetch(run_id, intervals):
    specs = [
        json.dumps(
            {
                "keys": ["_step", "train/loss"],
                "minStep": lo,
                "maxStep": hi + 1,
                "samples": hi - lo + 3,
            }
        )
        for lo, hi in intervals
    ]
    query = """query ($run: String!, $specs: [JSONString!]!) {
      project(name: "marin", entityName: "eric-czech") {
        run(name: $run) { sampledHistory(specs: $specs) }
      }
    }"""
    payload = {"query": query, "variables": {"run": run_id, "specs": specs}}
    response = subprocess.run(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--max-time",
            "60",
            "--retry",
            "2",
            "--netrc-optional",
            "-H",
            "Content-Type: application/json",
            "--data-binary",
            "@-",
            "https://api.wandb.ai/graphql",
        ],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    data = json.loads(response.stdout)
    if data.get("errors"):
        raise ValueError(data["errors"])
    found = {}
    for (lo, hi), rows in zip(
        intervals, data["data"]["project"]["run"]["sampledHistory"], strict=True
    ):
        window = {r["_step"]: r["train/loss"] for r in rows if lo <= r["_step"] <= hi}
        assert len(window) == sum(lo <= r["_step"] <= hi for r in rows)
        assert sorted(window) == list(range(lo, hi + 1)), (
            run_id,
            lo,
            hi,
            sorted(window),
        )
        assert all(map(math.isfinite, window.values()))
        assert not found.keys() & window.keys()
        found.update(window)
    return found


def main():
    archived = defaultdict(dict)
    with (INPUT / "scaling_history.csv").open() as file:
        for row in csv.DictReader(file):
            archived[row["run_id"]][int(row["_step"])] = float(row["train/loss"])
    assert len(archived) == 8
    output = []
    for run, anchors in sorted(archived.items()):
        end = max(anchors)
        assert len(anchors) == 34 and end == 215573
        intervals = []
        for step in sorted(anchors):
            lo = max(0, step - 99)
            if intervals and lo <= intervals[-1][1] + 1:
                intervals[-1] = (intervals[-1][0], step)
            else:
                intervals.append((lo, step))
        found = fetch(run, intervals)
        assert all(
            math.isclose(found[s], loss, abs_tol=1e-7, rel_tol=0)
            for s, loss in anchors.items()
        )
        output.extend((run, step, loss) for step, loss in sorted(found.items()))
        print(f"{run}: {len(found)} unique steps", flush=True)
    with (
        gzip.GzipFile(INPUT / "training_steps.csv.gz", "wb", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as file,
    ):
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["run_id", "step", "train_loss"])
        writer.writerows(output)


if __name__ == "__main__":
    main()
