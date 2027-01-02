"""Step 3a single-GPU parity smoke for Carbon-A-1.2B, GENERanno-prok-0.5b, and Evo 2 7B + schmojo."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import requests
from marin_dna.evals.cds_ladder.metrics import compute_auroc, compute_strand_nt_metrics
from marin_dna.evals.cds_ladder.schema import TaskId

from cds_eval_ladder.build_dataset import (
    _load_generteam_prok_replicons,
    build_single_genome_shard,
)
from cds_eval_ladder.roster import GENERANNO_GIT_REVISION, load_roster_json
from cds_eval_ladder.sampler import fetch_evo2_sample_positions_parquet

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("step3a_smoke")

FLASH_ATTN_TAG = "v2.8.3.post2"


def _run(
    cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    logger.info("Running: %s", " ".join(cmd))
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {chr(32).join(cmd)}\n"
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
    # Detect cxx11 ABI dynamically to pick the matching prebuilt flash-attn wheel (3s install).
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


def _setup_venv_evo2(venv_dir: Path) -> Path:
    """Create isolated Python 3.12 venv matching Evo 2 README (torch 2.7.1 + flash-attn 2.8.0.post2)."""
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
            "torch==2.7.1",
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
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.0.post2/"
        f"flash_attn-2.8.0.post2+cu12torch2.7cxx11abi{abi}-cp312-cp312-linux_x86_64.whl"
    )
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(py),
            fa_whl,
            "evo2==0.6.0",
            "transformers==4.56.2",
            "huggingface_hub>=0.34,<2",
            "safetensors>=0.4.3",
            "polars>=1.20",
            "pyarrow>=18.0",
            "scikit-learn>=1.6",
            "requests",
        ]
    )
    # Work around upstream Zymrael/vortex#83: vortex vendors flash_attn custom ops under
    # the colliding "flash_attn::" namespace, causing PyTorch dispatcher schema_.has_value()
    # assertion failures whenever flash_attn is also installed.
    _run(
        [
            str(py),
            "-c",
            (
                "import pathlib, vortex.ops.attn_interface as m; "
                "fp = pathlib.Path(m.__file__); "
                "txt = fp.read_text(); "
                "txt = txt.replace('\"flash_attn::', '\"vortex_flash_attn::'); "
                "txt = txt.replace('torch.ops.flash_attn.', 'torch.ops.vortex_flash_attn.'); "
                "fp.write_text(txt); "
                "print('Patched vortex namespace:', fp)"
            ),
        ]
    )
    return py


def _smoke_carbon_a(
    *,
    roster_entries: dict[str, Any],
    gener_py: Path,
    work_dir: Path,
) -> dict[str, Any]:
    """Smoke 1: Carbon-A-1.2B raw P1 nt F1 on yeast (GCF_000146045.2) and fly (GCF_000001215.4)."""
    results: dict[str, Any] = {}
    scripts_cache = work_dir / "carbon_a_scripts"
    shards_dir = work_dir / "carbon_a_shards"
    for acc in ("GCF_000146045.2", "GCF_000001215.4"):
        t0 = time.monotonic()
        entry = roster_entries[acc]
        summ = build_single_genome_shard(
            entry,
            output_dir=shards_dir,
            minimap2_threads=4,
            carbon_a_python=str(gener_py),
            carbon_a_scripts_dir=scripts_cache,
            carbon_a_batch_size=8,
            carbon_a_num_gpus=1,
        )
        shard = shards_dir / acc
        pos_df = pl.read_parquet(shard / "positions.parquet")
        pred_df = pl.read_parquet(shard / "carbon_a_predictions.parquet")
        p1 = pos_df.filter(pl.col("task_id") == TaskId.P1).join(
            pred_df, on="position_id", how="inner"
        )
        assert p1.height == pos_df.filter(pl.col("task_id") == TaskId.P1).height
        pp = p1["p_plus"].to_numpy()
        pm = p1["p_minus"].to_numpy()
        cp = p1["cds_plus"].to_numpy()
        cm = p1["cds_minus"].to_numpy()
        assert np.all(np.isfinite(pp)) and np.all(np.isfinite(pm))
        nt = compute_strand_nt_metrics(pp, pm, cp, cm, threshold=0.5)
        auroc = compute_auroc(np.maximum(pp, pm), ((cp > 0) | (cm > 0)).astype(np.int8))
        results[acc] = {
            "species": entry.species,
            "n_p1_positions": int(p1.height),
            "n_total_predictions": int(pred_df.height),
            "p1_strand_nt_f1_at_0p5": round(nt.f1, 4),
            "p1_strand_nt_prec_at_0p5": round(nt.precision, 4),
            "p1_strand_nt_rec_at_0p5": round(nt.recall, 4),
            "p1_strand_auprc": round(nt.auprc, 4),
            "p1_pos_auroc": round(auroc, 4),
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "shard_summary_positions": summ["num_positions"],
        }
        logger.info("Carbon-A smoke %s (%s): %s", acc, entry.species, results[acc])
    return results


def _smoke_generanno_prok(
    *,
    roster_entries: dict[str, Any],
    gener_py: Path,
    work_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    """Smoke 2: GENERanno-prok-0.5b upstream cds_annotation.py parity + E. coli P1 F1."""
    acc = "NC_000913.3"
    entry = roster_entries[acc]
    shards_dir = work_dir / "prok_shards"
    t0 = time.monotonic()
    build_single_genome_shard(entry, output_dir=shards_dir, minimap2_threads=4)
    pos_path = shards_dir / acc / "positions.parquet"

    # Load E. coli sequence from GenerTeam parquet (in-memory) and write ephemeral FASTA for parity test.
    reps = _load_generteam_prok_replicons(entry)
    ecoli_seq = str(reps[0]["sequence"])
    ecoli_fa = work_dir / "ecoli.fa"
    ecoli_fa.write_text(f">{acc}\n{ecoli_seq}\n", encoding="utf-8")

    # Download pinned upstream cds_annotation.py @ 29a93db3
    upstream_script = work_dir / "cds_annotation.py"
    url = (
        f"https://raw.githubusercontent.com/GenerTeam/GENERanno/{GENERANNO_GIT_REVISION}/"
        "src/tasks/downstream/cds_annotation.py"
    )
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    upstream_script.write_text(r.text, encoding="utf-8")

    upstream_out = work_dir / "upstream_generanno_out"
    upstream_out.mkdir(parents=True, exist_ok=True)
    _run(
        [
            str(gener_py),
            str(upstream_script),
            "--organism",
            "prokaryote",
            "--input",
            str(ecoli_fa),
            "--output_path",
            str(upstream_out),
            "--batch_size",
            "8",
            "--gpu_count",
            "1",
            "--bf16",
            "--no_postprocess",
        ]
    )

    # Run our adapter inside gener_py and compare argmax parity + score against RefSeq GFF3 & GenerTeam label_cds!
    our_preds_pq = work_dir / "our_generanno_ecoli.parquet"
    helper_code = f"""
import sys, json
from pathlib import Path
import numpy as np
import polars as pl
sys.path.insert(0, {str(repo_root / "src")!r})
sys.path.insert(0, {str(repo_root / "pipelines/issue-664/src")!r})
from cds_eval_ladder.baselines.generanno_prok import (
    load_generanno_prok_model,
    tile_sequence_probabilities_generanno,
)
pos_df = pl.read_parquet({str(pos_path)!r})
seq = Path({str(ecoli_fa)!r}).read_text().splitlines()[1].strip()
model, tok = load_generanno_prok_model(device="cuda", dtype="bfloat16")
pp, pm = tile_sequence_probabilities_generanno(model, tok, seq, batch_size=8, device="cuda")

# Check full-replicon argmax parity against upstream cds_annotation.py --no_postprocess output
up_files = sorted(Path({str(upstream_out)!r}).rglob("*.parquet"))
assert up_files, "No upstream parquet found"
up_df = pl.read_parquet(up_files[0])
up_cols = up_df.columns
print("UPSTREAM_COLS:", up_cols)
# Upstream writes pred_positive_strand / pred_negative_strand numeric arrays (0/1)
up_plus = np.asarray(up_df["pred_positive_strand"][0], dtype=np.int8)
up_minus = np.asarray(up_df["pred_negative_strand"][0], dtype=np.int8)
agree_plus = float(np.mean((pp >= 0.5).astype(np.int8) == up_plus))
agree_minus = float(np.mean((pm >= 0.5).astype(np.int8) == up_minus))

idxs = pos_df["pos_0based"].to_numpy()
pl.DataFrame({{
    "position_id": pos_df["position_id"],
    "p_plus": pl.Series("p_plus", pp[idxs], dtype=pl.Float32),
    "p_minus": pl.Series("p_minus", pm[idxs], dtype=pl.Float32),
}}).write_parquet({str(our_preds_pq)!r})
print("PARITY_JSON:" + json.dumps({{"agree_plus": agree_plus, "agree_minus": agree_minus, "seq_len": len(seq)}}))
"""
    proc = _run([str(gener_py), "-c", helper_code])
    parity_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("PARITY_JSON:")][-1]
    parity = json.loads(parity_line.split("PARITY_JSON:", 1)[1])

    pos_df = pl.read_parquet(pos_path)
    pred_df = pl.read_parquet(our_preds_pq)
    p1 = pos_df.filter(pl.col("task_id") == TaskId.P1).join(pred_df, on="position_id", how="inner")
    pp = p1["p_plus"].to_numpy()
    pm = p1["p_minus"].to_numpy()
    nt_refseq = compute_strand_nt_metrics(
        pp, pm, p1["cds_plus"].to_numpy(), p1["cds_minus"].to_numpy(), threshold=0.5
    )
    nt_gener = compute_strand_nt_metrics(
        pp,
        pm,
        p1["gener_label_plus"].to_numpy(),
        p1["gener_label_minus"].to_numpy(),
        threshold=0.5,
    )
    ecoli_fa.unlink(missing_ok=True)
    res = {
        "accession": acc,
        "species": entry.species,
        "context_bp": 8192,
        "overlap_bp": 512,
        "upstream_argmax_agree_plus": round(parity["agree_plus"], 6),
        "upstream_argmax_agree_minus": round(parity["agree_minus"], 6),
        "p1_refseq_gff3_f1_at_0p5": round(nt_refseq.f1, 4),
        "p1_refseq_gff3_auprc": round(nt_refseq.auprc, 4),
        "p1_gener_label_cds_f1_at_0p5": round(nt_gener.f1, 4),
        "p1_gener_label_cds_auprc": round(nt_gener.auprc, 4),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    logger.info("GENERanno-prok smoke: %s", res)
    return res


def _smoke_evo2_schmojo(*, evo2_py: Path, work_dir: Path, repo_root: Path) -> dict[str, Any]:
    """Smoke 3: Evo 2 7B-base + schmojo/evo2-exon-classifier on 122-row samplePositions.tsv."""
    t0 = time.monotonic()
    sample_pq = work_dir / "sample_positions_evo2.parquet"
    fetch_evo2_sample_positions_parquet(sample_pq)
    helper_code = f"""
import sys, json
from pathlib import Path
sys.path.insert(0, {str(repo_root / "src")!r})
sys.path.insert(0, {str(repo_root / "pipelines/issue-664/src")!r})
from evo2 import Evo2
from cds_eval_ladder.baselines.evo2_runner import verify_schmojo_on_sample_positions

model = Evo2("evo2_7b_base")
res = verify_schmojo_on_sample_positions(model, Path({str(sample_pq)!r}), device="cuda")
print("SCHMOJO_JSON:" + json.dumps(res))
"""
    proc = _run([str(evo2_py), "-c", helper_code])
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("SCHMOJO_JSON:")][-1]
    res = json.loads(line.split("SCHMOJO_JSON:", 1)[1])

    # Check Evo 2 1B-base in a fresh subprocess (no transformers imported).
    helper_1b = """
import json, torch
from evo2 import Evo2
out = {}
try:
    m1b = Evo2("evo2_1b_base")
    toks = torch.tensor(m1b.tokenizer.tokenize("ACGT" * 256), dtype=torch.int).unsqueeze(0).to("cuda")
    _, embs = m1b(toks, return_embeddings=True, layer_names=["blocks.12", "blocks.24"])
    out["evo2_1b_smoke"] = {k: list(v.shape) for k, v in embs.items()}
    out["evo2_1b_finite"] = all(bool(torch.isfinite(v).all().item()) for v in embs.values())
except Exception as exc:
    out["evo2_1b_error"] = f"{type(exc).__name__}: {exc}"
print("EVO2_1B_JSON:" + json.dumps(out))
"""
    proc1b = _run([str(evo2_py), "-c", helper_1b], check=False)
    lines1b = [ln for ln in proc1b.stdout.splitlines() if ln.startswith("EVO2_1B_JSON:")]
    if lines1b:
        res.update(json.loads(lines1b[-1].split("EVO2_1B_JSON:", 1)[1]))
    else:
        res["evo2_1b_error"] = f"rc={proc1b.returncode}: {proc1b.stderr[-500:]}"
    res["elapsed_sec"] = round(time.monotonic() - t0, 1)
    logger.info("Evo 2 7B + schmojo smoke: %s", res)
    return res


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-uri", type=str, required=True)
    parser.add_argument("--skip-carbon-a", action="store_true")
    parser.add_argument("--skip-generanno", action="store_true")
    args = parser.parse_args()

    roster_entries = {e.assembly: e for e in load_roster_json(args.roster)}
    t_all = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="step3a_smoke_") as tmp_str:
        work = Path(tmp_str)
        gener_py = (
            None
            if (args.skip_carbon_a and args.skip_generanno)
            else _setup_venv_gener(Path("/tmp/venv_gener"))
        )
        evo2_py = _setup_venv_evo2(Path("/tmp/venv_evo2"))

        if args.skip_carbon_a:
            ca_res: dict[str, Any] = {"skipped": "verified_in_r5"}
        else:
            assert gener_py is not None
            ca_res = _smoke_carbon_a(
                roster_entries=roster_entries, gener_py=gener_py, work_dir=work
            )

        if args.skip_generanno:
            ga_res: dict[str, Any] = {"skipped": "verified_in_r6"}
        else:
            assert gener_py is not None
            ga_res = _smoke_generanno_prok(
                roster_entries=roster_entries,
                gener_py=gener_py,
                work_dir=work,
                repo_root=args.repo_root.resolve(),
            )
        ev_res = _smoke_evo2_schmojo(
            evo2_py=evo2_py, work_dir=work, repo_root=args.repo_root.resolve()
        )

    receipt = {
        "step": "3a_single_gpu_baseline_parity_smoke",
        "total_elapsed_sec": round(time.monotonic() - t_all, 1),
        "carbon_a_1.2b": ca_res,
        "generanno_prok_0.5b": ga_res,
        "evo2_7b_schmojo_sample_positions": ev_res,
    }
    payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    print("=== STEP3A_RECEIPT_START ===")
    print(payload)
    print("=== STEP3A_RECEIPT_END ===")

    if args.output_uri.startswith("s3://"):
        from rigging.filesystem.storage_path import StoragePath

        StoragePath(args.output_uri).write_text(payload, encoding="utf-8")
    else:
        out_p = Path(args.output_uri)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
