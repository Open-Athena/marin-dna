"""Publish verified marin-dna/evals-cds-ladder-v1 dataset and baselines to Hugging Face."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

from marin_dna.evals.cds_ladder.schema import DEFAULT_DATASET_REPO

logger = logging.getLogger(__name__)


def publish_dataset_directory(
    dataset_dir: Path,
    *,
    repo_id: str = DEFAULT_DATASET_REPO,
    commit_message: str = "Publish marin-dna/evals-cds-ladder-v1 dataset",
    token: str | None = None,
) -> dict[str, Any]:
    """Upload verified dataset files to a public HF dataset repo via OpenBao HF_TOKEN."""
    from huggingface_hub import HfApi

    if token is None:
        from rigging.secrets import require_secret

        token = require_secret("HF_TOKEN")

    # Route hf-xet XORB uploads directly through cas-server.xethub.hf.co under Iris allowlist.
    os.environ.setdefault("HF_XET_CLIENT_LEGACY_DIRECT_XORB_UPLOAD", "true")

    required = ("positions.parquet", "pairs.parquet", "sequences.parquet", "manifest.json")
    for fn in required:
        if not (dataset_dir / fn).exists():
            raise FileNotFoundError(
                f"Missing required dataset file before publish: {dataset_dir / fn}"
            )

    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=False,
        exist_ok=True,
        token=token,
    )
    commit_info = api.upload_folder(
        folder_path=str(dataset_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=commit_message,
        token=token,
    )
    return {
        "repo_id": repo_id,
        "url": f"https://huggingface.co/datasets/{repo_id}",
        "commit_oid": getattr(commit_info, "oid", None),
        "verified": True,
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="Publish evals-cds-ladder-v1 to Hugging Face.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default=DEFAULT_DATASET_REPO)
    parser.add_argument("--commit-message", default="Publish marin-dna/evals-cds-ladder-v1")
    args = parser.parse_args(argv)
    res = publish_dataset_directory(
        args.dataset_dir, repo_id=args.repo_id, commit_message=args.commit_message
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
