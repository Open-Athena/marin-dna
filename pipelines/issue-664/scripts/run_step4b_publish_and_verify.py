"""Step 4b: Publish locked logreg baselines to HF and run primary evaluator end-to-end on #659."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("step4b")

HF_DATASET_REPO = "marin-dna/evals-cds-ladder-v1"
MDNA2_CHECKPOINT = "marin-dna/marin-dna-exp659-d768_t128b-wsd-m1p25"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _s3_download(uri: str, dst: Path) -> None:
    from rigging.filesystem.storage_path import StoragePath

    sp = StoragePath(uri)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with sp.open("rb") as src, dst.open("wb") as out:
        while True:
            buf = src.read(1 << 23)
            if not buf:
                break
            out.write(buf)


def _s3_upload(src: Path, uri: str) -> None:
    from rigging.filesystem.storage_path import StoragePath

    sp = StoragePath(uri)
    with src.open("rb") as inp, sp.open("wb") as out:
        while True:
            buf = inp.read(1 << 23)
            if not buf:
                break
            out.write(buf)


def publish_locked_baselines_to_hf(
    *,
    s3_stage_prefix: str,
    step4a_receipt_path: Path,
    dataset_repo: str = HF_DATASET_REPO,
) -> dict[str, Any]:
    """Publish locked logreg frozen-base baselines + updated manifest.json to Hugging Face."""
    from huggingface_hub import HfApi, hf_hub_download
    from rigging.secrets import require_secret

    os.environ["HF_XET_CLIENT_LEGACY_DIRECT_XORB_UPLOAD"] = "true"
    token = require_secret("HF_TOKEN")
    api = HfApi(token=token)

    step4a = json.loads(step4a_receipt_path.read_text(encoding="utf-8"))
    s3_ablation = f"{s3_stage_prefix.rstrip('/')}/ablation_v1"

    # Spec Dropdown 1 exact baseline directory names on HF.
    mapping: list[tuple[str, str]] = [
        ("evo2_1b_base_16kb", "evo2_1b"),
        ("evo2_7b_base_16kb", "evo2_7b"),
        ("evo2_7b_base_8kb_ctrl", "evo2_7b_8kb_ctrl"),
    ]

    with tempfile.TemporaryDirectory(prefix="step4b_hf_pub_") as tmp_str:
        stage = Path(tmp_str)
        # Fetch existing manifest.json from HF so we preserve all Step 3b fields cleanly.
        orig_manifest_path = Path(
            hf_hub_download(repo_id=dataset_repo, repo_type="dataset", filename="manifest.json")
        )
        manifest: dict[str, Any] = json.loads(orig_manifest_path.read_text(encoding="utf-8"))

        baseline_shas: dict[str, dict[str, str]] = dict(manifest.get("baseline_sha256", {}))
        for src_key, hf_key in mapping:
            bdir = stage / "baselines" / hf_key
            bdir.mkdir(parents=True, exist_ok=True)
            baseline_shas[hf_key] = {}
            for fname in ("predictions.parquet", "metrics.parquet", "summary.json"):
                dst = bdir / fname
                _s3_download(f"{s3_ablation}/{src_key}/logreg/{fname}", dst)
                baseline_shas[hf_key][fname] = _sha256(dst)
                logger.info(
                    "Staged baselines/%s/%s (%.2f MB)", hf_key, fname, dst.stat().st_size / 1e6
                )

        # Also record SHA-256 of existing supervised ceilings already on HF.
        for ceil_key in ("carbon_a_1.2b", "generanno_prok_0.5b"):
            baseline_shas.setdefault(ceil_key, {})
            for fname in ("predictions.parquet", "metrics.parquet", "summary.json"):
                p = Path(
                    hf_hub_download(
                        repo_id=dataset_repo,
                        repo_type="dataset",
                        filename=f"baselines/{ceil_key}/{fname}",
                    )
                )
                baseline_shas[ceil_key][fname] = _sha256(p)

        # Record locked probe family, compact 3-family calibration summary, and schmojo P2 8-species receipt.
        ablation_compact: dict[str, dict[str, Any]] = {}
        for m_key, fam_map in step4a["ablation"].items():
            ablation_compact[m_key] = {
                fam: {
                    "consensus_layer": res["consensus_layer"],
                    "domain_balanced_scalar": res["overall"].get("domain_balanced_scalar"),
                    "euk_macro": res["overall"].get("euk_macro"),
                    "prok_macro": res["overall"].get("prok_macro"),
                    "elapsed_sec": res["elapsed_sec"],
                }
                for fam, res in fam_map.items()
            }

        manifest["locked_probe_family"] = "logreg"
        manifest["probe_family_ablation_summary"] = ablation_compact
        manifest["schmojo_p2_eight_species"] = step4a["schmojo_p2_eight_species"]
        manifest["baseline_sha256"] = baseline_shas

        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        commit_info = api.upload_folder(
            folder_path=str(stage),
            repo_id=dataset_repo,
            repo_type="dataset",
            commit_message="Publish locked L2 logreg Evo 2 baselines and update manifest with calibration ablation & schmojo P2 receipt",
        )
        commit_oid = getattr(commit_info, "oid", None) or str(commit_info)
        files = sorted(api.list_repo_files(repo_id=dataset_repo, repo_type="dataset"))
        receipt = {
            "step": "4b_publish_locked_baselines_to_hf",
            "hf_repo_id": dataset_repo,
            "hf_url": f"https://huggingface.co/datasets/{dataset_repo}",
            "hf_commit_oid": commit_oid,
            "locked_probe_family": "logreg",
            "hf_files": files,
            "baseline_sha256": baseline_shas,
        }
        payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        from rigging.filesystem.storage_path import StoragePath

        StoragePath(f"{s3_stage_prefix.rstrip('/')}/step4b_hf_publish_receipt.json").write_text(
            payload, encoding="utf-8"
        )
        print("=== STEP4B_HF_PUBLISH_RECEIPT_START ===")
        print(payload)
        print("=== STEP4B_HF_PUBLISH_RECEIPT_END ===")
        return receipt


def run_primary_evaluator_end_to_end(
    *,
    checkpoint: str,
    dataset_repo: str,
    s3_out_prefix: str,
    step4a_receipt_path: Path,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Execute primary src/marin_dna/evals/cds_ladder/evaluator.py CLI end-to-end from HF and verify parity."""
    step4a = json.loads(step4a_receipt_path.read_text(encoding="utf-8"))
    ref = step4a["ablation"]["mdna2_exp659"]["logreg"]

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="step4b_primary_eval_") as tmp_str:
        out_dir = Path(tmp_str) / "eval_out"
        cmd = [
            sys.executable,
            "-m",
            "marin_dna.evals.cds_ladder.evaluator",
            "--checkpoint",
            checkpoint,
            "--dataset",
            dataset_repo,
            "--output-dir",
            str(out_dir),
            "--model-name",
            "mdna2_exp659",
            "--batch-size",
            str(batch_size),
            "--device",
            "cuda",
        ]
        logger.info("Executing primary evaluator CLI end-to-end: %s", " ".join(cmd))
        proc = subprocess.run(cmd, check=False, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Primary evaluator CLI failed with rc={proc.returncode}")

        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        # Verify locked default probe family and exact parity with Step 4a logreg receipt.
        assert summary["probe_family"] == "logreg", (
            f"Expected default logreg, got {summary['probe_family']}"
        )
        scalar_diff = abs(
            float(summary["overall"]["domain_balanced_scalar"])
            - float(ref["overall"]["domain_balanced_scalar"])
        )
        euk_diff = abs(float(summary["overall"]["euk_macro"]) - float(ref["overall"]["euk_macro"]))
        prok_diff = abs(
            float(summary["overall"]["prok_macro"]) - float(ref["overall"]["prok_macro"])
        )
        logger.info(
            "Primary evaluator parity vs Step 4a logreg: scalar_diff=%.6f euk_diff=%.6f prok_diff=%.6f consensus=%s vs %s",
            scalar_diff,
            euk_diff,
            prok_diff,
            summary["consensus_layer"],
            ref["consensus_layer"],
        )
        if scalar_diff > 5e-3 or euk_diff > 5e-3 or prok_diff > 5e-3:
            raise RuntimeError(
                f"Primary evaluator parity drift exceeded 5e-3: scalar={scalar_diff}, euk={euk_diff}, prok={prok_diff}"
            )

        for fname in ("summary.json", "metrics.parquet", "predictions.parquet"):
            fp = out_dir / fname
            if fp.exists():
                _s3_upload(fp, f"{s3_out_prefix.rstrip('/')}/{fname}")

        receipt = {
            "step": "4b_primary_evaluator_end_to_end_verification",
            "command": "python -m marin_dna.evals.cds_ladder.evaluator --checkpoint marin-dna/marin-dna-exp659-d768_t128b-wsd-m1p25 --dataset marin-dna/evals-cds-ladder-v1 --batch-size 64 --device cuda",
            "checkpoint": checkpoint,
            "dataset": dataset_repo,
            "probe_family": summary["probe_family"],
            "consensus_layer": summary["consensus_layer"],
            "selected_layers_by_fold": summary["selected_layers_by_fold"],
            "elapsed_seconds": round(time.monotonic() - t0, 1),
            "overall": summary["overall"],
            "parity_vs_step4a_logreg": {
                "scalar_abs_diff": round(scalar_diff, 6),
                "euk_macro_abs_diff": round(euk_diff, 6),
                "prok_macro_abs_diff": round(prok_diff, 6),
                "consensus_layer_match": summary["consensus_layer"] == ref["consensus_layer"],
            },
        }
        payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        from rigging.filesystem.storage_path import StoragePath

        StoragePath(
            f"{s3_out_prefix.rstrip('/')}/mdna2_exp659_primary_eval_receipt.json"
        ).write_text(payload, encoding="utf-8")
        print("=== STEP4B_PRIMARY_EVAL_RECEIPT_START ===")
        print(payload)
        print("=== STEP4B_PRIMARY_EVAL_RECEIPT_END ===")
        return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["publish-hf", "verify-primary-eval"], required=True)
    parser.add_argument("--s3-stage-prefix", type=str, required=True)
    parser.add_argument("--step4a-receipt", type=Path, required=True)
    parser.add_argument("--dataset-repo", type=str, default=HF_DATASET_REPO)
    parser.add_argument("--checkpoint", type=str, default=MDNA2_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.mode == "publish-hf":
        publish_locked_baselines_to_hf(
            s3_stage_prefix=args.s3_stage_prefix,
            step4a_receipt_path=args.step4a_receipt,
            dataset_repo=args.dataset_repo,
        )
    else:
        run_primary_evaluator_end_to_end(
            checkpoint=args.checkpoint,
            dataset_repo=args.dataset_repo,
            s3_out_prefix=f"{args.s3_stage_prefix.rstrip('/')}/primary_eval_659",
            step4a_receipt_path=args.step4a_receipt,
            batch_size=args.batch_size,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
