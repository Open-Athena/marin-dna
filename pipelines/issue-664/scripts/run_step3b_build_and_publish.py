"""Step 3b: Full 109-genome ephemeral build + native ceilings (Carbon-A, GENERanno-prok) + HF publish."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import queue
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from marin_dna.evals.cds_ladder.metrics import (
    aggregate_hierarchy,
    compute_diagnostic_slices,
    compute_strand_nt_metrics,
    evaluate_predictions_table,
)
from marin_dna.evals.cds_ladder.probes import tune_supervised_ceiling_ladder_thresholds
from marin_dna.evals.cds_ladder.schema import TaskId

from cds_eval_ladder.build_dataset import (
    build_single_genome_shard,
    merge_genome_shards,
)
from cds_eval_ladder.homolog_l6 import ensure_minimap2_binary
from cds_eval_ladder.publish_dataset import publish_dataset_directory
from cds_eval_ladder.roster import GenomeEntry, load_roster_json, save_roster_json

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("step3b_build")

FLASH_ATTN_TAG = "v2.8.3.post2"


def _run(cmd: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def _setup_venv_gener(venv_dir: Path) -> Path:
    """Create isolated Python 3.12 venv with torch 2.8 + prebuilt flash-attn + transformers<5."""
    py = venv_dir / "bin" / "python"
    if py.exists():
        return py
    _run(["uv", "venv", "--python", "3.12", str(venv_dir)])
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(py),
            "torch==2.8.0",
            "--index-url",
            "https://download.pytorch.org/whl/cu128",
        ]
    )
    abi_proc = _run(
        [
            str(py),
            "-c",
            'import torch; print("TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE")',
        ]
    )
    abi = abi_proc.stdout.strip()
    fa_whl = (
        f"https://github.com/Dao-AILab/flash-attention/releases/download/{FLASH_ATTN_TAG}/"
        f"flash_attn-2.8.3.post2+cu12torch2.8cxx11abi{abi}-cp312-cp312-linux_x86_64.whl"
    )
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(py),
            fa_whl,
            "transformers==4.56.2",
            "huggingface_hub>=0.34,<2",
            "safetensors>=0.4.3",
            "numpy>=1.26,<3",
            "biopython>=1.83,<2",
            "pyarrow>=18.0",
            "polars>=1.20",
            "pandas>=2.2",
            "tqdm",
            "numba",
            "ninja",
            "requests",
            "packaging",
        ]
    )
    return py


def _sync_shard_to_s3(local_shard: Path, s3_shards_prefix: str) -> None:
    from rigging.filesystem.storage_path import StoragePath

    dest_prefix = f"{s3_shards_prefix.rstrip('/')}/{local_shard.name}"
    for fp in sorted(local_shard.iterdir()):
        if fp.is_file():
            StoragePath(f"{dest_prefix}/{fp.name}").write_bytes(fp.read_bytes())


def _try_restore_shard_from_s3(
    assembly: str, local_shards_dir: Path, s3_shards_prefix: str
) -> bool:
    from rigging.filesystem.storage_path import StoragePath

    src_prefix = f"{s3_shards_prefix.rstrip('/')}/{assembly}"
    summ_sp = StoragePath(f"{src_prefix}/summary.json")
    if not summ_sp.exists():
        return False
    dst = local_shards_dir / assembly
    dst.mkdir(parents=True, exist_ok=True)
    for fname in (
        "summary.json",
        "positions.parquet",
        "pairs.parquet",
        "sequences.parquet",
        "carbon_a_predictions.parquet",
        "generanno_prok_predictions.parquet",
    ):
        sp = StoragePath(f"{src_prefix}/{fname}")
        if sp.exists():
            (dst / fname).write_bytes(sp.read_bytes())
    return (dst / "summary.json").exists() and (dst / "positions.parquet").exists()


def _euk_worker_loop(
    gpu_id: int,
    work_q: queue.Queue[GenomeEntry],
    *,
    shards_dir: Path,
    s3_shards_prefix: str,
    gener_py: Path,
    scripts_cache: Path,
    carbon_a_batch_size: int,
) -> list[dict[str, Any]]:
    """Dynamically pull eukaryotic genomes from a shared work queue onto one dedicated H100."""
    wrapper = scripts_cache / f"gener_py_gpu{gpu_id}.sh"
    wrapper.write_text(
        f'#!/usr/bin/env bash\nexport CUDA_VISIBLE_DEVICES={gpu_id}\nexec {gener_py} "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)

    summaries: list[dict[str, Any]] = []
    while True:
        try:
            entry = work_q.get_nowait()
        except queue.Empty:
            break
        if _try_restore_shard_from_s3(entry.assembly, shards_dir, s3_shards_prefix):
            shard = shards_dir / entry.assembly
            needs_ca = entry.source_split != "evo2_a39_extra"
            if (not needs_ca) or (shard / "carbon_a_predictions.parquet").exists():
                logger.info("[GPU %d] Restored completed shard %s from S3", gpu_id, entry.assembly)
                summaries.append(json.loads((shard / "summary.json").read_text(encoding="utf-8")))
                continue
        t0 = time.monotonic()
        logger.info("[GPU %d] Building eukaryote %s (%s)", gpu_id, entry.assembly, entry.species)
        summ = build_single_genome_shard(
            entry,
            output_dir=shards_dir,
            minimap2_threads=4,
            carbon_a_python=str(wrapper),
            carbon_a_scripts_dir=scripts_cache,
            carbon_a_batch_size=carbon_a_batch_size,
            carbon_a_num_gpus=1,
        )
        _sync_shard_to_s3(shards_dir / entry.assembly, s3_shards_prefix)
        logger.info(
            "[GPU %d] Completed %s (%s) in %.1fs (%d positions)",
            gpu_id,
            entry.assembly,
            entry.species,
            time.monotonic() - t0,
            summ["num_positions"],
        )
        summaries.append(summ)
    return summaries


def _score_all_prokaryotes_generanno(
    *,
    prok_entries: list[GenomeEntry],
    shards_dir: Path,
    s3_shards_prefix: str,
    gener_py: Path,
    repo_root: Path,
    num_gpus: int = 8,
    batch_size: int = 8,
) -> None:
    """Build all 64 prokaryotes (Option A exact match + <=2% gate) and score GENERanno-prok-0.5b."""
    to_build: list[GenomeEntry] = []
    for entry in prok_entries:
        if _try_restore_shard_from_s3(entry.assembly, shards_dir, s3_shards_prefix):
            logger.info("[Prok] Restored shard %s from S3", entry.assembly)
        else:
            to_build.append(entry)

    if to_build:
        logger.info(
            "[Prok] Building %d prokaryotic shards (Option A reconciliation)...", len(to_build)
        )
        failures: list[dict[str, str]] = []

        def _build_one(e: GenomeEntry) -> dict[str, Any]:
            summ = build_single_genome_shard(e, output_dir=shards_dir, minimap2_threads=2)
            _sync_shard_to_s3(shards_dir / e.assembly, s3_shards_prefix)
            return summ

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = {pool.submit(_build_one, e): e for e in to_build}
            for fut in concurrent.futures.as_completed(futs):
                e = futs[fut]
                try:
                    summ = fut.result()
                    rec_s = summ.get("reconciliation_stats", {})
                    logger.info(
                        "[Prok] Built %s (%s): unexplained=%.3f%%, in_pseudo=%.3f%%, L6=%d",
                        e.assembly,
                        e.species,
                        rec_s.get("only_in_gener_unexplained_pct", -1.0),
                        rec_s.get("only_in_gener_in_pseudo_cds_pct", -1.0),
                        summ.get("pairs_by_task", {}).get("L6", 0),
                    )
                except (RuntimeError, ValueError, OSError) as exc:
                    failures.append(
                        {"assembly": e.assembly, "species": e.species, "error": str(exc)}
                    )
        if failures:
            raise RuntimeError(
                f"Prokaryotic Option A reconciliation failed on {len(failures)} genomes:\n"
                + json.dumps(failures, indent=2)
            )

    pending = [
        e
        for e in prok_entries
        if not (shards_dir / e.assembly / "generanno_prok_predictions.parquet").exists()
    ]
    if not pending:
        logger.info("[Prok] All %d GENERanno-prok predictions already restored.", len(prok_entries))
        return

    n_workers = min(max(1, num_gpus), len(pending))
    logger.info(
        "[Prok] Scoring GENERanno-prok-0.5b on %d prokaryotes across %d GPU(s)...",
        len(pending),
        n_workers,
    )
    roster_tmp = shards_dir / "_prok_roster.json"
    save_roster_json(prok_entries, [], roster_tmp)
    gpu_buckets: list[list[GenomeEntry]] = [[] for _ in range(n_workers)]
    for i, e in enumerate(pending):
        gpu_buckets[i % n_workers].append(e)

    def _run_prok_gpu(gid: int, chunk: list[GenomeEntry]) -> None:
        pj = shards_dir / f"_prok_pending_gpu{gid}.json"
        pj.write_text(json.dumps([e.assembly for e in chunk]), encoding="utf-8")
        helper = f"""
import json, sys, time
from pathlib import Path
import polars as pl
sys.path.insert(0, {str(repo_root / "src")!r})
sys.path.insert(0, {str(repo_root / "pipelines/issue-664/src")!r})
from cds_eval_ladder.roster import load_roster_json
from cds_eval_ladder.build_dataset import _load_generteam_prok_replicons
from cds_eval_ladder.baselines.generanno_prok import (
    load_generanno_prok_model,
    run_generanno_prok_for_genome,
)
entries = {{e.assembly: e for e in load_roster_json(Path({str(roster_tmp)!r}))}}
pending = json.loads(Path({str(pj)!r}).read_text())
model, tok = load_generanno_prok_model(device="cuda", dtype="bfloat16")
shards_dir = Path({str(shards_dir)!r})
for idx, acc in enumerate(pending, 1):
    t0 = time.monotonic()
    e = entries[acc]
    reps = _load_generteam_prok_replicons(e)
    seqs = {{str(r["accession"]): str(r["sequence"]) for r in reps}}
    pos_df = pl.read_parquet(shards_dir / acc / "positions.parquet")
    preds = run_generanno_prok_for_genome(
        seqs_by_contig=seqs,
        positions=pos_df,
        model=model,
        tokenizer=tok,
        batch_size={batch_size},
        device="cuda",
    )
    preds.write_parquet(shards_dir / acc / "generanno_prok_predictions.parquet", compression="zstd")
    print(f"[GPU {gid} GENERanno {{idx}}/{{len(pending)}}] {{acc}} ({{e.species}}): {{preds.height}} rows in {{time.monotonic()-t0:.1f}}s", flush=True)
"""
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gid)
        _run([str(gener_py), "-c", helper], env=env)
        for e in chunk:
            _sync_shard_to_s3(shards_dir / e.assembly, s3_shards_prefix)
        pj.unlink(missing_ok=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        gpu_futs = [pool.submit(_run_prok_gpu, gid, gpu_buckets[gid]) for gid in range(n_workers)]
        for gpu_fut in concurrent.futures.as_completed(gpu_futs):
            gpu_fut.result()
    roster_tmp.unlink(missing_ok=True)


def _evaluate_native_ceilings(
    *,
    merged_dir: Path,
    shards_dir: Path,
) -> dict[str, Any]:
    """Merge GENERanno-prok predictions and compute standardized metrics/rollups for both ceilings."""
    positions = pl.read_parquet(merged_dir / "positions.parquet")
    pairs = pl.read_parquet(merged_dir / "pairs.parquet")
    ceiling_summaries: dict[str, Any] = {}

    ga_paths = sorted(shards_dir.glob("*/generanno_prok_predictions.parquet"))
    if ga_paths:
        ga_dir = merged_dir / "baselines" / "generanno_prok_0.5b"
        ga_dir.mkdir(parents=True, exist_ok=True)
        pl.concat([pl.read_parquet(p) for p in ga_paths], how="vertical").write_parquet(
            ga_dir / "predictions.parquet", compression="zstd"
        )

    for key, label, layer_desc in (
        ("carbon_a_1.2b", "Carbon-A-1.2B (98 kb, 6-mer)", "native_head_98kb"),
        ("generanno_prok_0.5b", "GENERanno-prok-0.5b (8 kb, 1-bp)", "native_head_8kb"),
    ):
        bdir = merged_dir / "baselines" / key
        pred_path = bdir / "predictions.parquet"
        if not pred_path.exists():
            continue
        preds = pl.read_parquet(pred_path)
        ladder_cuts = tune_supervised_ceiling_ladder_thresholds(positions, preds, pairs=pairs)
        metrics_df = evaluate_predictions_table(
            positions,
            pairs,
            preds,
            model_name=key,
            layer_name=layer_desc,
            probe_name="native_supervised_ceiling",
            ladder_thresholds_by_fold_domain_task=ladder_cuts,
            p1_default_threshold=0.5,
        )
        rollups = aggregate_hierarchy(metrics_df)
        diags = compute_diagnostic_slices(positions, pairs, preds, metrics_df)
        metrics_df.write_parquet(bdir / "metrics.parquet", compression="zstd")

        extra: dict[str, Any] = {}
        if key == "generanno_prok_0.5b":
            prok_p1 = positions.filter(
                (pl.col("domain") != "eukaryota") & (pl.col("task_id") == TaskId.P1)
            ).join(preds, on="position_id", how="inner")
            per_sp_gener: list[dict[str, Any]] = []
            for (dom, sp), grp in prok_p1.group_by(["domain", "species"], maintain_order=False):
                nt_g = compute_strand_nt_metrics(
                    grp["p_plus"].to_numpy(),
                    grp["p_minus"].to_numpy(),
                    grp["gener_label_plus"].to_numpy(),
                    grp["gener_label_minus"].to_numpy(),
                    threshold=0.5,
                )
                nt_r = compute_strand_nt_metrics(
                    grp["p_plus"].to_numpy(),
                    grp["p_minus"].to_numpy(),
                    grp["cds_plus"].to_numpy(),
                    grp["cds_minus"].to_numpy(),
                    threshold=0.5,
                )
                per_sp_gener.append(
                    {
                        "domain": str(dom),
                        "species": str(sp),
                        "gener_label_cds_f1": round(nt_g.f1, 4),
                        "refseq_gff3_f1": round(nt_r.f1, 4),
                    }
                )
            bact_g = [r["gener_label_cds_f1"] for r in per_sp_gener if r["domain"] == "bacteria"]
            arch_g = [r["gener_label_cds_f1"] for r in per_sp_gener if r["domain"] == "archaea"]
            extra["gener_label_cds_parity"] = {
                "bacteria_mean_f1": round(float(np.mean(bact_g)), 4) if bact_g else None,
                "archaea_mean_f1": round(float(np.mean(arch_g)), 4) if arch_g else None,
                "prok_domain_mean_f1": round(
                    0.5 * (float(np.mean(bact_g)) + float(np.mean(arch_g))), 4
                )
                if bact_g and arch_g
                else None,
                "n_species": len(per_sp_gener),
            }

        summ = {
            "model": key,
            "display_label": label,
            "layer": layer_desc,
            "overall": rollups["overall"],
            "domain_summary": rollups["domain_summary"],
            "clade_summary": rollups["clade_summary"],
            "diagnostics": diags,
            **extra,
        }
        (bdir / "summary.json").write_text(
            json.dumps(summ, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        ceiling_summaries[key] = summ
    return ceiling_summaries


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--s3-stage-prefix", type=str, required=True)
    parser.add_argument("--hf-repo-id", type=str, default="marin-dna/evals-cds-ladder-v1")
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--carbon-a-batch-size", type=int, default=8)
    parser.add_argument("--skip-hf-publish", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    entries = load_roster_json(args.roster)
    euk_entries = [e for e in entries if e.domain == "eukaryota"]
    prok_entries = [e for e in entries if e.domain != "eukaryota"]
    logger.info(
        "Loaded roster: %d total (%d eukaryota, %d prokaryota)",
        len(entries),
        len(euk_entries),
        len(prok_entries),
    )

    ensure_minimap2_binary()
    gener_py = _setup_venv_gener(Path("/tmp/venv_gener"))

    s3_shards_prefix = f"{args.s3_stage_prefix.rstrip('/')}/shards_v1"
    s3_dataset_prefix = f"{args.s3_stage_prefix.rstrip('/')}/dataset_v1"

    with tempfile.TemporaryDirectory(prefix="step3b_build_") as tmp_str:
        work = Path(tmp_str)
        shards_dir = work / "shards"
        shards_dir.mkdir(parents=True, exist_ok=True)
        scripts_cache = work / "carbon_a_scripts"
        from cds_eval_ladder.baselines.carbon_a import stage_pinned_carbon_a_scripts

        stage_pinned_carbon_a_scripts(scripts_cache)

        n_gpus = max(1, args.num_gpus)
        _score_all_prokaryotes_generanno(
            prok_entries=prok_entries,
            shards_dir=shards_dir,
            s3_shards_prefix=s3_shards_prefix,
            gener_py=gener_py,
            repo_root=args.repo_root.resolve(),
            num_gpus=n_gpus,
            batch_size=16,
        )

        clade_weight = {
            "mammal": 0,
            "plant": 1,
            "other_vertebrate": 2,
            "invertebrate": 3,
            "protozoa": 4,
            "fungi": 5,
        }
        euk_sorted = sorted(euk_entries, key=lambda e: (clade_weight.get(e.clade, 9), e.assembly))
        work_q: queue.Queue[GenomeEntry] = queue.Queue()
        for e in euk_sorted:
            work_q.put(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_gpus) as pool:
            futs = [
                pool.submit(
                    _euk_worker_loop,
                    gid,
                    work_q,
                    shards_dir=shards_dir,
                    s3_shards_prefix=s3_shards_prefix,
                    gener_py=gener_py,
                    scripts_cache=scripts_cache,
                    carbon_a_batch_size=args.carbon_a_batch_size,
                )
                for gid in range(n_gpus)
            ]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

        merged_dir = work / "merged"
        manifest = merge_genome_shards(
            shards_dir, merged_dir, roster_path=args.roster, allow_partial=False
        )
        ceiling_summaries = _evaluate_native_ceilings(merged_dir=merged_dir, shards_dir=shards_dir)

        from rigging.filesystem.storage_path import StoragePath

        for fp in sorted(merged_dir.rglob("*")):
            if fp.is_file():
                rel = fp.relative_to(merged_dir).as_posix()
                with (
                    fp.open("rb") as src_fh,
                    StoragePath(f"{s3_dataset_prefix}/{rel}").open("wb") as dst_fh,
                ):
                    shutil.copyfileobj(src_fh, dst_fh, length=16 * 1024 * 1024)

        hf_receipt: dict[str, Any] = {"skipped": args.skip_hf_publish}
        if not args.skip_hf_publish:
            from rigging.secrets import require_secret

            os.environ["HF_TOKEN"] = require_secret("HF_TOKEN")
            os.environ["HF_XET_CLIENT_LEGACY_DIRECT_XORB_UPLOAD"] = "true"
            hf_receipt = publish_dataset_directory(merged_dir, repo_id=args.hf_repo_id)

        receipt = {
            "step": "3b_full_109_genome_build_and_publish",
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "s3_dataset_prefix": s3_dataset_prefix,
            "hf_publish": hf_receipt,
            "manifest_summary": {
                "num_genomes": manifest["num_genomes"],
                "num_positions": manifest["num_positions"],
                "num_pairs": manifest["num_pairs"],
                "positions_by_task": manifest["positions_by_task"],
                "pairs_by_task": manifest["pairs_by_task"],
                "l6_minimap2_config": manifest["l6_minimap2_config"],
                "excluded_short_replicons": manifest["excluded_short_replicons"],
            },
            "native_ceilings_overall": {
                k: {
                    "display_label": v["display_label"],
                    "overall": v["overall"],
                    "gener_label_cds_parity": v.get("gener_label_cds_parity"),
                }
                for k, v in ceiling_summaries.items()
            },
        }
        payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        StoragePath(f"{args.s3_stage_prefix.rstrip('/')}/step3b_receipt.json").write_text(
            payload, encoding="utf-8"
        )
        print("=== STEP3B_RECEIPT_START ===")
        print(payload)
        print("=== STEP3B_RECEIPT_END ===")
        shutil.rmtree(merged_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
