"""Ephemeral single-genome streaming dataset builder and shard merger for evals-cds-ladder-v1."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import platform
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import requests

from cds_eval_ladder.gff_masks import (
    parse_eukaryote_gff,
    reconcile_prokaryote_replicons,
)
from cds_eval_ladder.homolog_l6 import (
    MIN_L6_ALN_LENGTH_BP,
    MINIMAP2_EUK_L6_FLAGS,
    MINIMAP2_PROK_L6_FLAGS,
    MINIMAP2_VERSION,
    ensure_minimap2_binary,
)
from cds_eval_ladder.roster import (
    CARBON_A_BUCKET,
    CARBON_A_MODEL_REVISION,
    CV_SPLIT_SEED,
    EVO2_GIT_REVISION,
    GENERANNO_GIT_REVISION,
    GENERTEAM_DATASET,
    GENERTEAM_REVISION,
    RAW_EUKARYOTIC_ASSEMBLIES,
    GenomeEntry,
    deduplicate_and_assign_folds,
    discover_generteam_prokaryotes,
    load_roster_json,
    save_roster_json,
)
from cds_eval_ladder.sampler import (
    PAIRS_SCHEMA,
    POSITIONS_SCHEMA,
    SEQUENCES_SCHEMA,
    fetch_evo2_sample_positions_parquet,
    sample_genome_tracks,
)

logger = logging.getLogger(__name__)


def read_fasta_dict(fasta_path: Path) -> dict[str, str]:
    """Read a FASTA file into {record_id: sequence} preserving case."""
    seqs: dict[str, list[str]] = {}
    cur_id: str | None = None
    with fasta_path.open("rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(">"):
                cur_id = line[1:].strip().split()[0]
                seqs[cur_id] = []
            elif cur_id is not None:
                seqs[cur_id].append(line.strip())
    return {k: "".join(v) for k, v in seqs.items()}


def _download_carbon_a_genome(entry: GenomeEntry, dest_dir: Path) -> tuple[Path, Path, Path | None]:
    """Download only genomic FASTA, GFF3, and sequence_report.jsonl from Carbon-A HF bucket."""
    from huggingface_hub import HfApi

    assert entry.bucket_prefix is not None
    api = HfApi()
    prefix = entry.bucket_prefix.rstrip("/") + "/"
    tree = list(api.list_bucket_tree(CARBON_A_BUCKET, prefix=prefix, recursive=False))
    wanted: list[tuple[Any, str | Path]] = []
    fasta_local: Path | None = None
    gff_local: Path | None = None
    report_local: Path | None = None
    for item in tree:
        if getattr(item, "type", None) != "file":
            continue
        rpath = str(getattr(item, "path", ""))
        fname = rpath.rsplit("/", 1)[-1]
        if fname.endswith("_genomic.fna") and not fname.startswith("cds_from_"):
            fasta_local = dest_dir / fname
            wanted.append((rpath, fasta_local))
        elif fname == "genomic.gff":
            gff_local = dest_dir / fname
            wanted.append((rpath, gff_local))
        elif fname == "sequence_report.jsonl":
            report_local = dest_dir / fname
            wanted.append((rpath, report_local))

    if fasta_local is None or gff_local is None:
        raise FileNotFoundError(
            f"Missing genomic.fna or genomic.gff under {CARBON_A_BUCKET}/{prefix}"
        )
    api.download_bucket_files(CARBON_A_BUCKET, wanted)
    return fasta_local, gff_local, report_local


def _download_ncbi_refseq_genome(assembly: str, dest_dir: Path) -> tuple[Path, Path, Path | None]:
    """Download FASTA, GFF3, and sequence_report.jsonl via NCBI Datasets v2 zip stream."""
    url = (
        f"https://api.ncbi.nlm.nih.gov/datasets/v2/genome/accession/{assembly}/download"
        "?include_annotation_type=GENOME_FASTA,GENOME_GFF,SEQUENCE_REPORT"
    )
    zip_path = dest_dir / f"{assembly}.zip"
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                with zip_path.open("wb") as fh:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        fh.write(chunk)
            last_exc = None
            break
        except requests.RequestException as exc:
            last_exc = exc
            zip_path.unlink(missing_ok=True)
            if attempt < 3:
                time.sleep(2.0 ** (attempt + 1))
    if last_exc is not None:
        raise RuntimeError(
            f"Failed NCBI Datasets download for {assembly}: {last_exc}"
        ) from last_exc

    fasta_local: Path | None = None
    gff_local: Path | None = None
    report_local: Path | None = None
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            name = member.rsplit("/", 1)[-1]
            if name.endswith("_genomic.fna") and not name.startswith("cds_from_"):
                fasta_local = dest_dir / name
                with zf.open(member) as src, fasta_local.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            elif name == "genomic.gff":
                gff_local = dest_dir / name
                with zf.open(member) as src, gff_local.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            elif name == "sequence_report.jsonl":
                report_local = dest_dir / name
                with zf.open(member) as src, report_local.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    zip_path.unlink(missing_ok=True)
    if fasta_local is None or gff_local is None:
        raise FileNotFoundError(f"NCBI Datasets zip missing FASTA/GFF for {assembly}")
    return fasta_local, gff_local, report_local


def _load_generteam_prok_replicons(entry: GenomeEntry) -> list[dict[str, Any]]:
    """Stream one prokaryotic species' replicons from GenerTeam/cds-annotation (batch_size=1)."""
    from huggingface_hub import HfFileSystem

    assert entry.generteam_parquet is not None and entry.generteam_base_name is not None
    fs = HfFileSystem()
    path = f"datasets/{GENERTEAM_DATASET}@{GENERTEAM_REVISION}/{entry.generteam_parquet}"
    replicons: list[dict[str, Any]] = []
    with fs.open(path, "rb") as fh:
        pf = pq.ParquetFile(fh)
        for batch in pf.iter_batches(
            batch_size=1,
            columns=["species_name", "description", "type", "sequence", "label_cds"],
        ):
            sp_row = str(batch["species_name"][0].as_py())
            base = sp_row.rsplit("_", 2)[0]
            if base != entry.generteam_base_name:
                continue
            desc = str(batch["description"][0].as_py())
            acc = desc.split()[0]
            seq = str(batch["sequence"][0].as_py())
            lbl = np.asarray(batch["label_cds"][0].values, dtype=np.uint8).copy()
            replicons.append(
                {
                    "accession": acc,
                    "type": str(batch["type"][0].as_py()),
                    "sequence": seq,
                    "label_cds": lbl,
                }
            )
    if not replicons:
        raise RuntimeError(f"No GenerTeam replicons found for {entry.generteam_base_name}")
    return replicons


def build_single_genome_shard(
    entry: GenomeEntry,
    *,
    output_dir: Path,
    base_seed: int = 20260664,
    p1_target_override: int | None = None,
    pair_target: int = 250,
    boundary_loci_target: int = 100,
    minimap2_bin: Path | None = None,
    minimap2_threads: int = 4,
    carbon_a_python: str | None = None,
    carbon_a_scripts_dir: Path | None = None,
    carbon_a_batch_size: int = 8,
    carbon_a_num_gpus: int = 1,
) -> dict[str, Any]:
    """Stream one genome into ephemeral scratch, sample tracks, optionally run Carbon-A, and clean up."""
    t0 = time.monotonic()
    shard_dir = output_dir / entry.assembly
    shard_dir.mkdir(parents=True, exist_ok=True)
    mm2 = minimap2_bin or ensure_minimap2_binary()

    with tempfile.TemporaryDirectory(prefix=f"cds_build_{entry.assembly}_") as tmp_str:
        tmp = Path(tmp_str)
        fasta_path: Path | None = None
        gff_path: Path | None = None
        if entry.source_kind == "carbon_a_bucket":
            fasta_path, gff_path, report_path = _download_carbon_a_genome(entry, tmp)
            seqs_by_contig = read_fasta_dict(fasta_path)
            contig_lengths = {k: len(v) for k, v in seqs_by_contig.items()}
            annotations = parse_eukaryote_gff(
                gff_path, contig_lengths, sequence_report_path=report_path
            )
        elif entry.source_kind == "ncbi_refseq":
            fasta_path, gff_path, report_path = _download_ncbi_refseq_genome(entry.assembly, tmp)
            seqs_by_contig = read_fasta_dict(fasta_path)
            contig_lengths = {k: len(v) for k, v in seqs_by_contig.items()}
            annotations = parse_eukaryote_gff(
                gff_path, contig_lengths, sequence_report_path=report_path
            )
        elif entry.source_kind == "generteam_prok":
            replicons = _load_generteam_prok_replicons(entry)
            seqs_by_contig = {r["accession"]: r["sequence"] for r in replicons}
            annotations = reconcile_prokaryote_replicons(replicons)
        else:
            raise ValueError(f"Unsupported source_kind: {entry.source_kind!r}")

        positions_df, pairs_df, sequences_df, summary = sample_genome_tracks(
            entry,
            annotations,
            seqs_by_contig,
            base_seed=base_seed,
            p1_target_override=p1_target_override,
            pair_target=pair_target,
            boundary_loci_target=boundary_loci_target,
            minimap2_bin=mm2,
            minimap2_threads=minimap2_threads,
        )

        # Free GFF file and full-genome masks/sequences from scratch & RAM before Carbon-A.
        if gff_path is not None:
            gff_path.unlink(missing_ok=True)
        del annotations, seqs_by_contig
        gc.collect()

        # Optionally run native tiled Carbon-A-1.2B contig-by-contig (<7 GB peak scratch).
        if (
            carbon_a_python is not None
            and fasta_path is not None
            and entry.domain == "eukaryota"
            and entry.source_split != "evo2_a39_extra"
        ):
            from cds_eval_ladder.baselines.carbon_a import run_carbon_a_for_genome

            try:
                ca_preds = run_carbon_a_for_genome(
                    fasta_path=fasta_path,
                    positions=positions_df,
                    python_executable=carbon_a_python,
                    scripts_cache_dir=carbon_a_scripts_dir or (tmp / "carbon_a_scripts"),
                    batch_size=carbon_a_batch_size,
                    gpu_count=carbon_a_num_gpus,
                )
            finally:
                fasta_path.unlink(missing_ok=True)
            ca_preds.write_parquet(shard_dir / "carbon_a_predictions.parquet", compression="zstd")
            summary["carbon_a_predictions_rows"] = int(ca_preds.height)
        elif fasta_path is not None:
            fasta_path.unlink(missing_ok=True)

        positions_df.write_parquet(shard_dir / "positions.parquet", compression="zstd")
        pairs_df.write_parquet(shard_dir / "pairs.parquet", compression="zstd")
        sequences_df.write_parquet(shard_dir / "sequences.parquet", compression="zstd")
        summary["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        (shard_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        # TemporaryDirectory exit immediately deletes all downloaded raw FASTAs and GFFs.
    return summary


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def merge_genome_shards(
    shards_root: Path,
    output_dir: Path,
    *,
    roster_path: Path | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Merge per-genome Parquet shards into final positions, pairs, sequences, and manifest.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_dirs = sorted(
        d for d in shards_root.iterdir() if d.is_dir() and (d / "summary.json").exists()
    )
    if not shard_dirs:
        raise FileNotFoundError(f"No completed genome shards found under {shards_root}")

    if roster_path is not None and not allow_partial:
        expected_assemblies = {e.assembly for e in load_roster_json(roster_path)}
        present_assemblies = {d.name for d in shard_dirs}
        missing = sorted(expected_assemblies - present_assemblies)
        if missing:
            raise RuntimeError(
                f"Incomplete dataset build: {len(missing)}/{len(expected_assemblies)} roster "
                f"shards missing (pass --allow-partial for dry-runs). First missing: {missing[:10]}"
            )

    pos_frames = [pl.read_parquet(d / "positions.parquet") for d in shard_dirs]
    pair_frames = [pl.read_parquet(d / "pairs.parquet") for d in shard_dirs]
    seq_frames = [pl.read_parquet(d / "sequences.parquet") for d in shard_dirs]
    summaries = [json.loads((d / "summary.json").read_text(encoding="utf-8")) for d in shard_dirs]

    positions = (
        pl.concat(pos_frames, how="vertical")
        if pos_frames
        else pl.DataFrame(schema=POSITIONS_SCHEMA)
    )
    pairs = (
        pl.concat(pair_frames, how="vertical") if pair_frames else pl.DataFrame(schema=PAIRS_SCHEMA)
    )
    sequences = (
        pl.concat(seq_frames, how="vertical")
        if seq_frames
        else pl.DataFrame(schema=SEQUENCES_SCHEMA)
    )

    # Global uniqueness and referential integrity checks.
    if positions["position_id"].n_unique() != positions.height:
        raise RuntimeError("Duplicate position_id detected after shard merge")
    if sequences.height != positions.height:
        raise RuntimeError(
            f"sequences row count ({sequences.height}) != positions row count ({positions.height})"
        )

    pos_path = output_dir / "positions.parquet"
    pair_path = output_dir / "pairs.parquet"
    seq_path = output_dir / "sequences.parquet"
    evo2_sample_path = output_dir / "sample_positions_evo2.parquet"

    positions.write_parquet(pos_path, compression="zstd")
    pairs.write_parquet(pair_path, compression="zstd")
    sequences.write_parquet(seq_path, compression="zstd")
    fetch_evo2_sample_positions_parquet(evo2_sample_path)

    # Merge optional Carbon-A predictions if present across eukaryotic shards.
    ca_paths = [
        d / "carbon_a_predictions.parquet"
        for d in shard_dirs
        if (d / "carbon_a_predictions.parquet").exists()
    ]
    if ca_paths:
        ca_dir = output_dir / "baselines" / "carbon_a_1.2b"
        ca_dir.mkdir(parents=True, exist_ok=True)
        pl.concat([pl.read_parquet(p) for p in ca_paths], how="vertical").write_parquet(
            ca_dir / "predictions.parquet", compression="zstd"
        )

    excluded_short = [item for s in summaries for item in s.get("excluded_short_replicons", [])]
    prok_recon = [
        {"assembly": s["assembly"], "species": s["species"], **s["reconciliation_stats"]}
        for s in summaries
        if s.get("reconciliation_stats")
    ]
    l6_summary = [
        {"assembly": s["assembly"], "species": s["species"], **s["l6_alignment_stats"]}
        for s in summaries
        if s.get("l6_alignment_stats")
    ]

    manifest: dict[str, Any] = {
        "schema_version": "marin-dna-evals-cds-ladder-v1",
        "built_at_unix": time.time(),
        "cv_split_seed": CV_SPLIT_SEED,
        "sampling_base_seed": 20260664,
        "pinned_sources": {
            "carbon_a_bucket": CARBON_A_BUCKET,
            "carbon_a_model_revision": CARBON_A_MODEL_REVISION,
            "generteam_dataset": GENERTEAM_DATASET,
            "generteam_revision": GENERTEAM_REVISION,
            "generanno_git_revision": GENERANNO_GIT_REVISION,
            "evo2_git_revision": EVO2_GIT_REVISION,
        },
        "software_versions": {
            "python": platform.python_version(),
            "polars": pl.__version__,
            "numpy": np.__version__,
            "minimap2": MINIMAP2_VERSION,
        },
        "num_genomes": len(shard_dirs),
        "num_positions": int(positions.height),
        "num_pairs": int(pairs.height),
        "positions_by_task": {
            str(r["task_id"]): int(r["len"])
            for r in positions.group_by("task_id").len().sort("task_id").iter_rows(named=True)
        },
        "pairs_by_task": {
            str(r["task_id"]): int(r["len"])
            for r in pairs.group_by("task_id").len().sort("task_id").iter_rows(named=True)
        },
        "excluded_short_replicons": excluded_short,
        "prokaryote_gff_reconciliation": prok_recon,
        "l6_minimap2_config": {
            "eukaryota_flags": list(MINIMAP2_EUK_L6_FLAGS),
            "prokaryota_flags": list(MINIMAP2_PROK_L6_FLAGS),
            "min_aln_length_bp": MIN_L6_ALN_LENGTH_BP,
        },
        "l6_alignment_summary": l6_summary,
        "files": {
            "positions.parquet": {
                "bytes": pos_path.stat().st_size,
                "sha256": _sha256_file(pos_path),
            },
            "pairs.parquet": {"bytes": pair_path.stat().st_size, "sha256": _sha256_file(pair_path)},
            "sequences.parquet": {
                "bytes": seq_path.stat().st_size,
                "sha256": _sha256_file(seq_path),
            },
            "sample_positions_evo2.parquet": {
                "bytes": evo2_sample_path.stat().st_size,
                "sha256": _sha256_file(evo2_sample_path),
            },
        },
    }
    if roster_path is not None and roster_path.exists():
        manifest["roster"] = json.loads(roster_path.read_text(encoding="utf-8"))

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="Build marin-dna/evals-cds-ladder-v1 dataset.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_roster = sub.add_parser("build-roster", help="Resolve 109 deduplicated species and CV folds.")
    p_roster.add_argument("--output", type=Path, required=True)

    p_gen = sub.add_parser("build-genome", help="Build one or more genome shards ephemerally.")
    p_gen.add_argument("--roster", type=Path, required=True)
    p_gen.add_argument("--assembly", action="append", required=True)
    p_gen.add_argument("--output-dir", type=Path, required=True)
    p_gen.add_argument("--p1-target", type=int, default=None)
    p_gen.add_argument("--pair-target", type=int, default=250)
    p_gen.add_argument("--boundary-loci", type=int, default=100)
    p_gen.add_argument("--threads", type=int, default=4)
    p_gen.add_argument("--carbon-a-python", default=None)
    p_gen.add_argument("--carbon-a-scripts-dir", type=Path, default=None)

    p_merge = sub.add_parser("merge", help="Merge per-genome shards into final dataset dir.")
    p_merge.add_argument("--shards-dir", type=Path, required=True)
    p_merge.add_argument("--output-dir", type=Path, required=True)
    p_merge.add_argument("--roster", type=Path, default=None)
    p_merge.add_argument("--allow-partial", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "build-roster":
        proks = discover_generteam_prokaryotes()
        entries, dropped = deduplicate_and_assign_folds(RAW_EUKARYOTIC_ASSEMBLIES, proks)
        save_roster_json(entries, dropped, args.output)
        print(json.dumps({"num_genomes": len(entries), "dropped_duplicates": dropped}, indent=2))
        return 0

    if args.cmd == "build-genome":
        entries_by_acc = {e.assembly: e for e in load_roster_json(args.roster)}
        out = []
        for acc in args.assembly:
            if acc not in entries_by_acc:
                raise KeyError(f"Assembly {acc!r} not in roster {args.roster}")
            res = build_single_genome_shard(
                entries_by_acc[acc],
                output_dir=args.output_dir,
                p1_target_override=args.p1_target,
                pair_target=args.pair_target,
                boundary_loci_target=args.boundary_loci,
                minimap2_threads=args.threads,
                carbon_a_python=args.carbon_a_python,
                carbon_a_scripts_dir=args.carbon_a_scripts_dir,
            )
            out.append(res)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    if args.cmd == "merge":
        manifest = merge_genome_shards(
            args.shards_dir,
            args.output_dir,
            roster_path=args.roster,
            allow_partial=args.allow_partial,
        )
        print(
            json.dumps(
                {
                    "num_genomes": manifest["num_genomes"],
                    "num_positions": manifest["num_positions"],
                    "num_pairs": manifest["num_pairs"],
                    "positions_by_task": manifest["positions_by_task"],
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
