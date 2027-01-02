"""Pinned Carbon-A-1.2B (98,304 bp, 6-mer) ephemeral batched single-pass inference adapter."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq
import requests
from marin_dna.evals.cds_ladder.schema import TaskId

from cds_eval_ladder.roster import CARBON_A_MODEL_REVISION

logger = logging.getLogger(__name__)

CARBON_A_MODEL_ID = "HuggingFaceBio/Carbon-A-1.2B"
CARBON_A_CONTEXT_TOKENS = 16_384  # 98,304 bp (6-mer)
CARBON_A_OVERLAP_TOKENS = 1_024  # 6,144 bp overlap
CARBON_A_MAX_BATCH_BP = (
    250_000_000  # ~1 GB float16 *.raw_probs.arrow per batch (<7 GB peak scratch)
)
_PINNED_FILES = (
    "annotation_pipeline/src/constants.py",
    "annotation_pipeline/src/utils.py",
    "annotation_pipeline/src/model_inference.py",
)


def stage_pinned_carbon_a_scripts(dest_dir: Path) -> Path:
    """Download pinned Carbon-A-1.2B inference scripts at commit ee635999."""
    src_dir = dest_dir / "annotation_pipeline" / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    for rel in _PINNED_FILES:
        target = dest_dir / rel
        if target.exists() and target.stat().st_size > 0:
            continue
        url = f"https://huggingface.co/{CARBON_A_MODEL_ID}/raw/{CARBON_A_MODEL_REVISION}/{rel}"
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        target.write_text(r.text, encoding="utf-8")
    return src_dir / "model_inference.py"


def _iter_raw_prob_batches(raw_probs_path: Path):
    """Yield pyarrow RecordBatches from either Arrow IPC (.arrow) or Parquet (.parquet)."""
    cols = [
        "record_name",
        "pred_prob_positive_strand_cds",
        "pred_prob_negative_strand_cds",
    ]
    if raw_probs_path.suffix == ".arrow":
        with pa.memory_map(str(raw_probs_path), "r") as source:
            reader = pa_ipc.open_file(source)
            for i in range(reader.num_record_batches):
                batch = reader.get_batch(i)
                yield batch.select(cols)
    else:
        pf = pq.ParquetFile(raw_probs_path)
        yield from pf.iter_batches(batch_size=1, columns=cols)


def index_carbon_a_raw_probs(
    raw_probs_path: Path,
    positions: pl.DataFrame,
) -> pl.DataFrame:
    """Index Carbon-A tiled raw chromosome probabilities at positions.parquet coordinates.

    Omit P2 (evo2_exon) rows per spec because Carbon-A native head is CDS-only
    while P2 pools 5\x27/3\x27 UTR exons with CDS.
    """
    non_p2 = positions.filter(pl.col("task_id") != TaskId.P2)
    if non_p2.is_empty():
        return pl.DataFrame(
            schema={"position_id": pl.String, "p_plus": pl.Float32, "p_minus": pl.Float32}
        )

    needed_by_contig: dict[str, list[tuple[str, int]]] = {}
    for pid, seq_id, pos0 in zip(
        non_p2["position_id"].to_list(),
        non_p2["seq_id"].to_list(),
        non_p2["pos_0based"].to_list(),
        strict=True,
    ):
        needed_by_contig.setdefault(str(seq_id), []).append((str(pid), int(pos0)))

    out_pids: list[str] = []
    out_pp: list[float] = []
    out_pm: list[float] = []

    for batch in _iter_raw_prob_batches(raw_probs_path):
        for row_idx in range(batch.num_rows):
            rec_raw = str(batch["record_name"][row_idx].as_py())
            rec = rec_raw.lstrip(">").split()[0]
            if rec not in needed_by_contig:
                if rec_raw in needed_by_contig:
                    rec = rec_raw
                else:
                    continue
            pp_arr = np.asarray(
                batch["pred_prob_positive_strand_cds"][row_idx].values, dtype=np.float32
            )
            pm_arr = np.asarray(
                batch["pred_prob_negative_strand_cds"][row_idx].values, dtype=np.float32
            )
            for pid, pos0 in needed_by_contig[rec]:
                if not (0 <= pos0 < pp_arr.size):
                    raise IndexError(
                        f"Carbon-A coordinate out of bounds for {rec}: pos={pos0}, len={pp_arr.size}"
                    )
                out_pids.append(pid)
                out_pp.append(float(pp_arr[pos0]))
                out_pm.append(float(pm_arr[pos0]))

    if len(out_pids) != non_p2.height:
        raise RuntimeError(
            f"Carbon-A raw probs covered {len(out_pids)}/{non_p2.height} non-P2 positions"
        )
    return pl.DataFrame(
        {
            "position_id": pl.Series("position_id", out_pids, dtype=pl.String),
            "p_plus": pl.Series("p_plus", out_pp, dtype=pl.Float32),
            "p_minus": pl.Series("p_minus", out_pm, dtype=pl.Float32),
        }
    )


def build_carbon_a_command(
    *,
    python_executable: str,
    script_path: Path,
    fasta_path: Path,
    output_dir: Path,
    batch_size: int = 8,
    gpu_count: int = 1,
    attn_implementation: str = "flash_attention_2",
    prob_dtype: str = "float16",
    raw_probs_format: str = "arrow",
) -> list[str]:
    """Build exact CLI command matching pinned Carbon-A model_inference.py (ee635999)."""
    return [
        python_executable,
        str(script_path),
        "--input",
        str(fasta_path),
        "--output_path",
        str(output_dir),
        "--model_name",
        CARBON_A_MODEL_ID,
        "--revision",
        CARBON_A_MODEL_REVISION,
        "--batch_size",
        str(batch_size),
        "--gpu_count",
        str(gpu_count),
        "--attn_implementation",
        attn_implementation,
        "--context_length",
        str(CARBON_A_CONTEXT_TOKENS),
        "--overlap_length",
        str(CARBON_A_OVERLAP_TOKENS),
        "--prob_dtype",
        prob_dtype,
        "--raw_probs_format",
        raw_probs_format,
    ]


def _iter_needed_fasta_records(
    fasta_path: Path, needed_contigs: set[str]
) -> Iterator[tuple[str, str, list[str], int]]:
    """Stream fasta_path in a single pass, yielding (cid, header, seq_lines, seq_bp) for needed contigs."""
    cur_cid: str | None = None
    cur_header = ""
    cur_lines: list[str] = []
    cur_bp = 0
    with fasta_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if line.startswith(">"):
                if cur_cid is not None:
                    yield cur_cid, cur_header, cur_lines, cur_bp
                cid = line[1:].strip().split()[0]
                if cid in needed_contigs:
                    cur_cid = cid
                    cur_header = line
                    cur_lines = []
                    cur_bp = 0
                else:
                    cur_cid = None
                    cur_header = ""
                    cur_lines = []
                    cur_bp = 0
            elif cur_cid is not None:
                cur_lines.append(line)
                cur_bp += len(line.strip())
    if cur_cid is not None:
        yield cur_cid, cur_header, cur_lines, cur_bp


def run_carbon_a_for_genome(
    *,
    fasta_path: Path,
    positions: pl.DataFrame,
    python_executable: str,
    scripts_cache_dir: Path,
    batch_size: int = 8,
    gpu_count: int = 1,
    attn_implementation: str = "flash_attention_2",
    raw_probs_format: str = "arrow",
    max_batch_bp: int = CARBON_A_MAX_BATCH_BP,
    runner: Callable[[list[str]], Any] | None = None,
) -> pl.DataFrame:
    """Run pinned Carbon-A-1.2B in single-pass ~250 Mbp FASTA batches (<7 GB peak scratch).

    Streams fasta_path once, packing needed contigs into multi-contig batches up to
    max_batch_bp (or solo if a single chromosome exceeds max_batch_bp), runs
    model_inference.py once per batch, indexes all contigs in the batch, and deletes
    both the batch FASTA and its *.raw_probs.{arrow,parquet} before continuing the scan.
    """
    non_p2 = positions.filter(pl.col("task_id") != TaskId.P2)
    if non_p2.is_empty():
        return pl.DataFrame(
            schema={"position_id": pl.String, "p_plus": pl.Float32, "p_minus": pl.Float32}
        )

    script = (
        scripts_cache_dir / "annotation_pipeline" / "src" / "model_inference.py"
        if runner is not None
        else stage_pinned_carbon_a_scripts(scripts_cache_dir)
    )
    needed_contigs = {str(c) for c in non_p2["seq_id"].unique().to_list()}
    seen_contigs: set[str] = set()
    per_batch_frames: list[pl.DataFrame] = []

    with tempfile.TemporaryDirectory(prefix="carbon_a_infer_") as tmp_str:
        tmp = Path(tmp_str)
        batch_idx = 0
        batch_cids: list[str] = []
        batch_bp = 0
        batch_fa = tmp / f"batch_{batch_idx}.fa"
        batch_fh = batch_fa.open("w", encoding="utf-8")

        def _flush_batch() -> None:
            nonlocal batch_idx, batch_cids, batch_bp, batch_fa, batch_fh
            batch_fh.close()
            if not batch_cids:
                batch_fa.unlink(missing_ok=True)
                return
            raw_out_dir = tmp / f"out_batch_{batch_idx}"
            try:
                batch_pos = non_p2.filter(pl.col("seq_id").is_in(batch_cids))
                raw_out_dir.mkdir(parents=True, exist_ok=True)
                cmd = build_carbon_a_command(
                    python_executable=python_executable,
                    script_path=script,
                    fasta_path=batch_fa,
                    output_dir=raw_out_dir,
                    batch_size=batch_size,
                    gpu_count=gpu_count,
                    attn_implementation=attn_implementation,
                    raw_probs_format=raw_probs_format,
                )
                logger.info(
                    "Running Carbon-A-1.2B batch %d (%d contigs, %.2f Mbp, %d positions)",
                    batch_idx,
                    len(batch_cids),
                    batch_bp / 1e6,
                    batch_pos.height,
                )
                if runner is not None:
                    runner(cmd)
                else:
                    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
                    if proc.returncode != 0:
                        raise RuntimeError(
                            f"Carbon-A model_inference.py failed on batch {batch_idx} "
                            f"(rc={proc.returncode}): {proc.stderr[-1000:]}"
                        )
                raw_files = sorted(raw_out_dir.rglob("*.raw_probs.arrow")) + sorted(
                    raw_out_dir.rglob("*.raw_probs.parquet")
                )
                if not raw_files:
                    raise FileNotFoundError(
                        f"Carbon-A produced no *.raw_probs.{{arrow,parquet}} under {raw_out_dir}"
                    )
                per_batch_frames.append(index_carbon_a_raw_probs(raw_files[0], batch_pos))
            finally:
                batch_fa.unlink(missing_ok=True)
                shutil.rmtree(raw_out_dir, ignore_errors=True)
                batch_idx += 1
                batch_cids = []
                batch_bp = 0
                batch_fa = tmp / f"batch_{batch_idx}.fa"
                batch_fh = batch_fa.open("w", encoding="utf-8")

        try:
            for cid, header, seq_lines, seq_bp in _iter_needed_fasta_records(
                fasta_path, needed_contigs
            ):
                if batch_cids and (batch_bp + seq_bp > max_batch_bp):
                    _flush_batch()
                batch_fh.write(header)
                batch_fh.writelines(seq_lines)
                batch_cids.append(cid)
                batch_bp += seq_bp
                seen_contigs.add(cid)
            _flush_batch()
        finally:
            batch_fh.close()
            batch_fa.unlink(missing_ok=True)

    missing_contigs = sorted(needed_contigs - seen_contigs)
    if missing_contigs:
        raise FileNotFoundError(f"Contigs missing from FASTA {fasta_path}: {missing_contigs[:10]}")
    merged = pl.concat(per_batch_frames, how="vertical")
    if merged.height != non_p2.height:
        raise RuntimeError(
            f"Carbon-A batched run covered {merged.height}/{non_p2.height} non-P2 positions"
        )
    return merged
