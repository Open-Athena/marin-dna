"""Score a production arm's six frozen checkpoints on the pinned development release."""

import hashlib
import json
import os
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from marin_dna_evals.inference import compute_variant_scores
from storage import bucket, client, prefix, upload

HERE = Path(__file__).resolve().parent
IDENTITY = ["chrom", "pos", "ref", "alt", "subset", "label", "match_group"]
GROUP_COUNTS = {"missense_variant": 580, "tss_proximal": 205}


def verify(path: Path, record: dict) -> None:
    with path.open("rb") as stream:
        if (
            path.stat().st_size != record["bytes"]
            or hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]
        ):
            raise ValueError(f"Size or SHA-256 mismatch for {path.name}")


def development_rows(data: Path) -> pd.DataFrame:
    release = pd.read_parquet(data / "train.parquet", columns=IDENTITY)
    rows = release[release.subset.isin(GROUP_COUNTS)].reset_index(drop=True)
    groups = rows.groupby(["subset", "match_group"]).label
    if (
        rows.isna().any().any()
        or rows.duplicated(IDENTITY[:4]).any()
        or not groups.size().eq(10).all()
        or not groups.sum().eq(1).all()
        or rows.groupby("subset").match_group.nunique().to_dict() != GROUP_COUNTS
    ):
        raise ValueError("Incomplete development alleles or matched groups")
    return rows


def main() -> None:
    manifest = json.loads((HERE / "inputs.json").read_text())
    data = Path(os.environ["DATA"])
    for name, record in manifest["inputs"].items():
        verify(data / name, record)
    rows = development_rows(data)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA evaluation requires a GPU")
    checkpoints = [c for c in manifest["checkpoints"] if c["arm"] == os.environ["ARM"]]
    if [c["completed_updates"] for c in checkpoints] != list(range(1000, 11001, 2000)):
        raise ValueError("Expected all six matched exposures")
    artifacts = []
    for checkpoint in checkpoints:
        label = checkpoint["label"]
        print(f"Staging {checkpoint['key']}", flush=True)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            archive = root / "checkpoint.tar"
            client.download_file(bucket, checkpoint["key"], str(archive))
            verify(archive, checkpoint)
            folder = f"hf/step-{label}"
            with tarfile.open(archive) as packed:
                members = [
                    m for m in packed if m.name.startswith(folder + "/") and m.isfile()
                ]
                packed.extractall(root, members=members, filter="data")
            genome = data / "genome.fa.gz"
            scores = compute_variant_scores(
                root / folder,
                rows,
                genome,
                context_size=255,
                batch_size=64,
                num_workers=2,
                torch_compile=False,
                data_transform_on_the_fly=True,
                rc=True,
                bf16=True,
            )
            if (
                not scores.index.equals(rows.index)
                or not np.isfinite(scores.to_numpy()).all()
            ):
                raise ValueError("Score count, index or finite-value check failed")
            frame = rows.join(scores[["llr_fwd", "llr_rc"]])
            frame["minus_llr_avg"] = -(frame.llr_fwd + frame.llr_rc) / 2
            path = root / f"scores-{label + 1}.parquet"
            frame.to_parquet(path, index=False)
            artifact = upload(path, f"{prefix}/{path.name}")
            artifacts.append({"checkpoint": checkpoint, "scores": artifact})
    receipt = {
        "arm": os.environ["ARM"],
        "split": "train",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "artifacts": artifacts,
    }
    client.put_object(
        Bucket=bucket, Key=f"{prefix}/results.json", Body=json.dumps(receipt).encode()
    )


if __name__ == "__main__":
    main()
