"""Step 4a: Multi-GPU embedding extraction + one-time probe-family calibration ablation.

Extracts and caches frozen-base embeddings ONCE at 50%, 75%, 87.5%, 100% blocks
(+ blocks.26 for Evo 2 7B-base) across all 8 H100s for:
  1. mdna2 #659 (8 kb bidirectional MLM, Triton/grouped_mm BackendConfig)
  2. Evo 2 1B-base (16 kb = 2x 8,192 bp, FP8 via Transformer Engine)
  3. Evo 2 7B-base (16 kb = 2x 8,192 bp, BF16) + schmojo P2 8-species check
  4. Evo 2 7B-base 8 kb span control (P1 + L4-L6)

Then runs the one-time probe-family calibration ablation (logreg vs mlp_1h vs gbdt)
and writes all receipts to S3 WITHOUT locking a primary family or uploading frozen-base
predictions to Hugging Face (mandatory stop for Initiator sign-off).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from marin_dna.evals.cds_ladder.evaluator import load_cds_ladder_dataset
from marin_dna.evals.cds_ladder.metrics import compute_diagnostic_slices
from marin_dna.evals.cds_ladder.probes import (
    ProbeConfig,
    evaluate_probe_run,
    merge_probe_run_results,
    run_nested_cv_probes,
)
from marin_dna.evals.cds_ladder.schema import (
    CLM_HALF_SPAN_8KB,
    CLM_HALF_SPAN_16KB,
    ProbeFamily,
    assert_embeddings_finite,
    default_candidate_block_indices,
)

from cds_eval_ladder.baselines.evo2_runner import (
    SCHMOJO_LAYER,
    candidate_layers_for_evo2,
    filter_positions_for_8kb_control,
    score_schmojo_on_p2_eight_species,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("step4a_ablation")

TE_RELEASE_TAG = "v2.21.0"
TE_VERSION = "2.21.0"
FLASH_ATTN_TAG = "v2.8.3.post2"


def _run(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    check: bool = True,
    stream: bool = False,
) -> subprocess.CompletedProcess[str]:
    logger.info("Running: %s", " ".join(cmd[:6]) + (" ..." if len(cmd) > 6 else ""))
    if stream:
        proc = subprocess.run(cmd, env=env, text=True, check=False)
        if check and proc.returncode != 0:
            raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd[:6]}")
        return proc
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {cmd[:6]}\n"
            f"STDOUT:\n{proc.stdout[-2500:]}\nSTDERR:\n{proc.stderr[-2500:]}"
        )
    return proc


def _evo2_env(venv_dir: Path, *, gpu_id: int | None = None) -> dict[str, str]:
    """Return env with all pip-installed nvidia/*/lib dirs on LD_LIBRARY_PATH for TE dlopen."""
    env = dict(os.environ)
    # Required by TE>=2.21 to load official arcinstitute/evo2_1b_base FP8 _extra_state blobs.
    env["NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE"] = "1"
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    nvidia_root = venv_dir / "lib" / "python3.12" / "site-packages" / "nvidia"
    lib_dirs: list[str] = []
    if nvidia_root.is_dir():
        for sub in sorted(nvidia_root.iterdir()):
            ld = sub / "lib"
            if ld.is_dir():
                lib_dirs.append(str(ld))
    if lib_dirs:
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([cur] if cur else []))
    return env


def _setup_venv_evo2_te(venv_dir: Path) -> Path:
    """Create Python 3.12 venv with torch 2.8+cu129, flash-attn, prebuilt TE, and evo2==0.6.0."""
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
            "https://download.pytorch.org/whl/cu129",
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
    te_torch_url = (
        f"https://github.com/NVIDIA/TransformerEngine/releases/download/{TE_RELEASE_TAG}/"
        f"transformer_engine_torch-{TE_VERSION}%2Bcu12torch2.8.0%2Bcu129cxx11abi{abi}"
        "-cp312-cp312-linux_x86_64.whl"
    )
    # NVIDIA release filename uses two "+" local segments, which strict PEP-440 rejects;
    # internal wheel METADATA Version is exact TE_VERSION (2.21.0), so download under clean filename.
    te_torch_local = Path(
        f"/tmp/transformer_engine_torch-{TE_VERSION}-cp312-cp312-linux_x86_64.whl"
    )
    if not te_torch_local.exists():
        import requests

        resp = requests.get(te_torch_url, timeout=180)
        resp.raise_for_status()
        te_torch_local.write_bytes(resp.content)
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(py),
            fa_whl,
            f"transformer-engine-cu12=={TE_VERSION}",
            str(te_torch_local),
            f"transformer-engine=={TE_VERSION}",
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
    # TE 2.21 requires cuDNN >= 9.12.0 (ABI-compatible with PyTorch 2.8 cuDNN 9.x).
    _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(py),
            "--no-deps",
            "nvidia-cudnn-cu12>=9.12.0,<10",
        ]
    )
    # PyTorch cu129 installs libcudart under site-packages/nvidia/cuda_runtime, while
    # transformer_engine_cu12 2.21 looks under site-packages/nvidia/cudart when no system CTK exists.
    _run(
        [
            str(py),
            "-c",
            (
                "import os, sysconfig; "
                "nd = os.path.join(sysconfig.get_path('purelib'), 'nvidia'); "
                "src = os.path.join(nd, 'cuda_runtime'); "
                "dst = os.path.join(nd, 'cudart'); "
                "os.path.isdir(src) and not os.path.exists(dst) and os.symlink(src, dst); "
                "import torch, transformer_engine, transformer_engine.pytorch; "
                "print('TE OK:', transformer_engine.__version__)"
            ),
        ],
        env=_evo2_env(venv_dir),
    )
    # Work around upstream Zymrael/vortex#83 custom_op namespace collision with flash_attn.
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


def _s3_upload_file(local_path: Path, s3_uri: str) -> None:
    from rigging.filesystem.storage_path import StoragePath

    with local_path.open("rb") as src, StoragePath(s3_uri).open("wb") as dst:
        shutil.copyfileobj(src, dst, length=32 * 1024 * 1024)


def _s3_download_file(s3_uri: str, local_path: Path) -> bool:
    from rigging.filesystem.storage_path import StoragePath

    sp = StoragePath(s3_uri)
    if not sp.exists():
        return False
    local_path.parent.mkdir(parents=True, exist_ok=True)
    with sp.open("rb") as src, local_path.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=32 * 1024 * 1024)
    return True


def _emb_files_for_layers(emb_dir: Path, layers: list[str]) -> list[Path]:
    out: list[Path] = []
    for lname in layers:
        safe = lname.replace(".", "_")
        out.append(emb_dir / f"{safe}_u.npy")
        out.append(emb_dir / f"{safe}_v.npy")
    return out


def _try_restore_model_embs(emb_dir: Path, layers: list[str], s3_model_prefix: str) -> bool:
    emb_dir.mkdir(parents=True, exist_ok=True)
    needed = _emb_files_for_layers(emb_dir, layers)
    if not all(p.exists() for p in needed):
        for p in needed:
            if not _s3_download_file(f"{s3_model_prefix}/{p.name}", p):
                return False
    if not all(p.exists() for p in needed):
        return False
    # Verify every restored embedding file is strictly finite (rejecting any legacy fp16 overflow).
    for p in needed:
        arr = np.load(p, mmap_mode="r")
        try:
            assert_embeddings_finite(arr, label=p.name)
        except ValueError as exc:
            logger.warning("Discarding non-finite cached embedding %s: %s", p.name, exc)
            for q in needed:
                q.unlink(missing_ok=True)
            return False
    return True


def _load_memmap_embs(emb_dir: Path, layers: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for lname in layers:
        safe = lname.replace(".", "_")
        u = np.load(emb_dir / f"{safe}_u.npy", mmap_mode="r")
        v = np.load(emb_dir / f"{safe}_v.npy", mmap_mode="r")
        out[lname] = (u, v)
    return out


def _stitch_shards(
    shard_dirs: list[Path], out_dir: Path, layers: list[str], s3_model_prefix: str
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for lname in layers:
        safe = lname.replace(".", "_")
        for suffix in ("u", "v"):
            parts = [np.load(sd / f"{safe}_{suffix}.npy") for sd in shard_dirs]
            full = np.concatenate(parts, axis=0)
            dst = out_dir / f"{safe}_{suffix}.npy"
            np.save(dst, full)
            del parts, full
            _s3_upload_file(dst, f"{s3_model_prefix}/{dst.name}")
    for sd in shard_dirs:
        shutil.rmtree(sd, ignore_errors=True)


def _extract_mdna2_multi_gpu(
    *,
    checkpoint_id: str,
    aligned_seqs_parquet: Path,
    out_dir: Path,
    s3_model_prefix: str,
    repo_root: Path,
    num_gpus: int,
    batch_size: int = 32,
) -> tuple[list[str], float]:
    """Extract mdna2 center embeddings across all GPUs with explicit Triton/grouped_mm BackendConfig."""
    from marin_dna.models.bimamba_moe import BiMamba2MoeConfig

    cfg = BiMamba2MoeConfig.from_pretrained(checkpoint_id)
    blocks = default_candidate_block_indices(int(cfg.num_hidden_layers))
    layers = [f"blocks.{i}" for i in blocks]
    t0 = time.monotonic()
    if _try_restore_model_embs(out_dir, layers, s3_model_prefix):
        logger.info("[mdna2] Restored cached embeddings from S3: %s", layers)
        return layers, 0.0

    # Pre-warm HF snapshot once on main process before spawning GPU workers.
    from huggingface_hub import snapshot_download

    local_ckpt = Path(snapshot_download(checkpoint_id))
    n_total = pl.read_parquet(aligned_seqs_parquet, columns=["position_id"]).height
    n_workers = min(max(1, num_gpus), max(1, n_total))
    bounds = np.linspace(0, n_total, n_workers + 1, dtype=np.int64)
    shard_dirs: list[Path] = []
    main_py = Path(shutil.which("python") or sys.executable)

    def _run_shard(gid: int, s_idx: int, e_idx: int, sdir: Path) -> None:
        sdir.mkdir(parents=True, exist_ok=True)
        code = f"""
import sys, time
from pathlib import Path
import numpy as np, polars as pl
sys.path.insert(0, {str(repo_root / "src")!r})
from marin_dna.models.bimamba_moe import BiMamba2MoeForMaskedLM
from marin_dna.evals.cds_ladder.evaluator import extract_mdna2_embeddings

t0 = time.monotonic()
seqs = pl.read_parquet({str(aligned_seqs_parquet)!r}, columns=["sequence"])["sequence"].slice({s_idx}, {e_idx - s_idx}).to_list()
model = BiMamba2MoeForMaskedLM.from_pretrained({str(local_ckpt)!r})
embs = extract_mdna2_embeddings(model, seqs, block_indices={blocks!r}, batch_size={batch_size}, device="cuda")
out = Path({str(sdir)!r})
for lname, (u, v) in embs.items():
    safe = lname.replace(".", "_")
    np.save(out / f"{{safe}}_u.npy", u)
    np.save(out / f"{{safe}}_v.npy", v)
print(f"[mdna2 GPU {gid}] Extracted {{len(seqs)}} seqs in {{time.monotonic()-t0:.1f}}s", flush=True)
"""
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gid)
        _run([str(main_py), "-c", code], env=env)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = []
        for gid in range(n_workers):
            sd = out_dir / f"_shard_{gid}"
            shard_dirs.append(sd)
            futs.append(pool.submit(_run_shard, gid, int(bounds[gid]), int(bounds[gid + 1]), sd))
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    _stitch_shards(shard_dirs, out_dir, layers, s3_model_prefix)
    elapsed = round(time.monotonic() - t0, 1)
    logger.info("[mdna2] Finished extraction & S3 sync in %.1fs", elapsed)
    return layers, elapsed


def _check_evo2_use_kernels_parity(
    *,
    evo2_py: Path,
    model_variant: str,
    layers: list[str],
    sample_seqs: list[str],
    half_span: int,
    candidate_batch_sizes: list[int],
) -> dict[str, Any]:
    """Verify Vortex PR #77 use_kernels=True parity and auto-tune fastest non-OOM batch size."""
    helper = f"""
import gc, json, time, numpy as np, torch
from evo2 import Evo2
seqs = {sample_seqs[:4]!r}
layers = {layers!r}
seq_len = {half_span}
cand_bs = {candidate_batch_sizes!r}
def _run_mode(use_k):
    m = Evo2({model_variant!r}, use_kernels=use_k)
    ids = torch.tensor([m.tokenizer.tokenize(s[:seq_len]) for s in seqs], dtype=torch.long, device="cuda")
    with torch.inference_mode():
        _, embs = m(ids, return_embeddings=True, layer_names=layers)
    out = {{k: v[:, -1, :].float().cpu().numpy() for k, v in embs.items()}}
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return out
ref = _run_mode(False)
try:
    fast = _run_mode(True)
    cos_min = 1.0
    max_diff = 0.0
    all_fin = True
    for k in layers:
        a, b = ref[k], fast[k]
        all_fin = all_fin and bool(np.all(np.isfinite(b)))
        max_diff = max(max_diff, float(np.max(np.abs(a - b))))
        num = np.sum(a * b, axis=1)
        den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
        cos_min = min(cos_min, float(np.min(num / den)))
    use_k = bool(all_fin and cos_min > 0.995)
    res = {{"ok": use_k, "cos_min": cos_min, "max_diff": max_diff}}
except Exception as exc:
    use_k = False
    res = {{"ok": False, "error": f"{{type(exc).__name__}}: {{exc}}"}}

# Auto-tune batch size on 1 H100 (measure seq/s and peak HBM across candidate batch sizes).
m = Evo2({model_variant!r}, use_kernels=use_k)
base_toks = m.tokenizer.tokenize(seqs[0][:seq_len])
bench = []
best_bs = cand_bs[0]
best_rate = 0.0
for bs in cand_bs:
    try:
        torch.cuda.reset_peak_memory_stats()
        ids = torch.tensor([base_toks] * bs, dtype=torch.long, device="cuda")
        with torch.inference_mode():
            _ = m(ids, return_embeddings=True, layer_names=layers)
            torch.cuda.synchronize()
            t0 = time.monotonic()
            _ = m(ids, return_embeddings=True, layer_names=layers)
            torch.cuda.synchronize()
            dt = max(time.monotonic() - t0, 1e-6)
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        pos_per_sec = (bs / dt) / 2.0  # 2 passes (fwd + rc) per position
        bench.append({{"bs": bs, "pos_per_sec": round(pos_per_sec, 2), "peak_gb": round(peak_gb, 2)}})
        if peak_gb < 72.0 and pos_per_sec > best_rate:
            best_rate = pos_per_sec
            best_bs = bs
        del ids
        torch.cuda.empty_cache()
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        torch.cuda.empty_cache()
        bench.append({{"bs": bs, "skipped": f"{{type(exc).__name__}}: {{str(exc)[:120]}}"}})
        break
res["batch_bench"] = bench
res["tuned_batch_size"] = best_bs
print("KERNEL_PARITY:" + json.dumps(res))
"""
    env = _evo2_env(evo2_py.parent.parent, gpu_id=0)
    proc = _run([str(evo2_py), "-c", helper], env=env)
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("KERNEL_PARITY:")][-1]
    res: dict[str, Any] = json.loads(line.split("KERNEL_PARITY:", 1)[1])
    logger.info("[%s span=%d] use_kernels parity & batch bench: %s", model_variant, half_span, res)
    return res


def _extract_evo2_multi_gpu(
    *,
    model_variant: str,
    aligned_seqs_parquet: Path,
    out_dir: Path,
    s3_model_prefix: str,
    evo2_py: Path,
    repo_root: Path,
    num_gpus: int,
    half_span: int,
    batch_size: int,
) -> tuple[list[str], float, dict[str, Any]]:
    """Extract Evo 2 endpoint embeddings across all GPUs into memmap-ready float16 .npy files."""
    layers = candidate_layers_for_evo2(model_variant)
    t0 = time.monotonic()
    if _try_restore_model_embs(out_dir, layers, s3_model_prefix):
        logger.info("[%s span=%d] Restored cached embeddings from S3", model_variant, half_span)
        return layers, 0.0, {"restored_from_s3": True}

    sample_seqs = (
        pl.read_parquet(aligned_seqs_parquet, columns=["sequence"])["sequence"]
        .slice(0, 4)
        .to_list()
    )
    if "1b" in model_variant.lower() or half_span <= 4200:
        cand_bs = [16, 24, 32, 40]
    else:
        cand_bs = [8, 12, 16, 20]
    kernel_parity = _check_evo2_use_kernels_parity(
        evo2_py=evo2_py,
        model_variant=model_variant,
        layers=layers,
        sample_seqs=sample_seqs,
        half_span=half_span,
        candidate_batch_sizes=cand_bs,
    )
    use_kernels = bool(kernel_parity.get("ok", False))
    batch_size = int(kernel_parity.get("tuned_batch_size", batch_size))
    logger.info(
        "[%s span=%d] Using use_kernels=%s, batch_size=%d",
        model_variant,
        half_span,
        use_kernels,
        batch_size,
    )

    n_total = pl.read_parquet(aligned_seqs_parquet, columns=["position_id"]).height
    n_workers = min(max(1, num_gpus), max(1, n_total))
    bounds = np.linspace(0, n_total, n_workers + 1, dtype=np.int64)
    shard_dirs: list[Path] = []

    def _run_shard(gid: int, s_idx: int, e_idx: int, sdir: Path) -> None:
        sdir.mkdir(parents=True, exist_ok=True)
        code = f"""
import sys, time
from pathlib import Path
import numpy as np, polars as pl
sys.path.insert(0, {str(repo_root / "src")!r})
sys.path.insert(0, {str(repo_root / "pipelines/issue-664/src")!r})
from evo2 import Evo2
from cds_eval_ladder.baselines.evo2_runner import extract_evo2_endpoint_embeddings

t0 = time.monotonic()
seqs = pl.read_parquet({str(aligned_seqs_parquet)!r}, columns=["sequence"])["sequence"].slice({s_idx}, {e_idx - s_idx}).to_list()
model = Evo2({model_variant!r}, use_kernels={use_kernels!r})
embs = extract_evo2_endpoint_embeddings(
    model,
    seqs,
    layer_names={layers!r},
    half_span={half_span},
    batch_size={batch_size},
    device="cuda",
)
out = Path({str(sdir)!r})
for lname, (u, v) in embs.items():
    safe = lname.replace(".", "_")
    np.save(out / f"{{safe}}_u.npy", u)
    np.save(out / f"{{safe}}_v.npy", v)
print(f"[{model_variant} span={half_span} GPU {gid}] Extracted {{len(seqs)}} seqs in {{time.monotonic()-t0:.1f}}s", flush=True)
"""
        env = _evo2_env(evo2_py.parent.parent, gpu_id=gid)
        _run([str(evo2_py), "-c", code], env=env, stream=(gid == 0))

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = []
        for gid in range(n_workers):
            sd = out_dir / f"_shard_{gid}"
            shard_dirs.append(sd)
            futs.append(pool.submit(_run_shard, gid, int(bounds[gid]), int(bounds[gid + 1]), sd))
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    _stitch_shards(shard_dirs, out_dir, layers, s3_model_prefix)
    elapsed = round(time.monotonic() - t0, 1)
    logger.info(
        "[%s span=%d] Finished extraction & S3 sync in %.1fs", model_variant, half_span, elapsed
    )
    return layers, elapsed, {"use_kernels": use_kernels, "kernel_parity": kernel_parity}


def _extract_evo2_node_shard(
    *,
    model_key: str,
    model_variant: str,
    aligned_seqs_parquet: Path,
    work_dir: Path,
    s3_embs_prefix: str,
    evo2_py: Path,
    repo_root: Path,
    num_gpus: int,
    half_span: int,
    shard_idx: int,
    num_shards: int,
    skip_kernel_parity: bool,
    force_use_kernels: bool,
    fixed_batch_size: int | None,
) -> dict[str, Any]:
    """Extract one node shard [start_idx, end_idx) of Evo 2 embeddings and upload to S3."""
    layers = candidate_layers_for_evo2(model_variant)
    n_total = pl.read_parquet(aligned_seqs_parquet, columns=["position_id"]).height
    node_bounds = np.linspace(0, n_total, num_shards + 1, dtype=np.int64)
    node_start = int(node_bounds[shard_idx])
    node_end = int(node_bounds[shard_idx + 1])
    n_node = node_end - node_start
    s3_shard_prefix = f"{s3_embs_prefix}/{model_key}_shards/node_{shard_idx:02d}"
    shard_out = work_dir / f"{model_key}_node_{shard_idx:02d}"
    shard_out.mkdir(parents=True, exist_ok=True)

    # Idempotent resume: check if meta.json + all finite layer files already exist on S3.
    meta_local = shard_out / "meta.json"
    if _s3_download_file(f"{s3_shard_prefix}/meta.json", meta_local):
        meta = json.loads(meta_local.read_text(encoding="utf-8"))
        if (
            int(meta.get("start_idx", -1)) == node_start
            and int(meta.get("end_idx", -1)) == node_end
            and int(meta.get("num_shards", -1)) == num_shards
            and _try_restore_model_embs(shard_out, layers, s3_shard_prefix)
        ):
            logger.info(
                "[%s node %d/%d] Already complete on S3 (%d..%d); skipping.",
                model_key,
                shard_idx,
                num_shards,
                node_start,
                node_end,
            )
            return dict(meta)

    t0 = time.monotonic()
    kernel_parity: dict[str, Any] = {"skipped": True}
    if skip_kernel_parity and fixed_batch_size is not None:
        use_kernels = force_use_kernels
        batch_size = fixed_batch_size
    else:
        sample_seqs = (
            pl.read_parquet(aligned_seqs_parquet, columns=["sequence"])["sequence"]
            .slice(node_start, min(4, n_node))
            .to_list()
        )
        if "1b" in model_variant.lower() or half_span <= 4200:
            cand_bs = [12, 16, 20, 24]
        else:
            cand_bs = [8, 12, 16, 20]
        kernel_parity = _check_evo2_use_kernels_parity(
            evo2_py=evo2_py,
            model_variant=model_variant,
            layers=layers,
            sample_seqs=sample_seqs,
            half_span=half_span,
            candidate_batch_sizes=cand_bs,
        )
        use_kernels = bool(kernel_parity.get("ok", False))
        batch_size = int(kernel_parity.get("tuned_batch_size", fixed_batch_size or cand_bs[0]))
    logger.info(
        "[%s node %d/%d rows=%d..%d (%d)] use_kernels=%s batch_size=%d",
        model_key,
        shard_idx,
        num_shards,
        node_start,
        node_end,
        n_node,
        use_kernels,
        batch_size,
    )

    n_workers = min(max(1, num_gpus), max(1, n_node))
    gpu_bounds = np.linspace(node_start, node_end, n_workers + 1, dtype=np.int64)
    gpu_dirs: list[Path] = []

    def _run_gpu(gid: int, s_idx: int, e_idx: int, gdir: Path) -> None:
        gdir.mkdir(parents=True, exist_ok=True)
        code = f"""
import sys, time
from pathlib import Path
import numpy as np, polars as pl
sys.path.insert(0, {str(repo_root / "src")!r})
sys.path.insert(0, {str(repo_root / "pipelines/issue-664/src")!r})
from evo2 import Evo2
from cds_eval_ladder.baselines.evo2_runner import extract_evo2_endpoint_embeddings

t0 = time.monotonic()
seqs = pl.read_parquet({str(aligned_seqs_parquet)!r}, columns=["sequence"])["sequence"].slice({s_idx}, {e_idx - s_idx}).to_list()
model = Evo2({model_variant!r}, use_kernels={use_kernels!r})
embs = extract_evo2_endpoint_embeddings(
    model,
    seqs,
    layer_names={layers!r},
    half_span={half_span},
    batch_size={batch_size},
    device="cuda",
)
out = Path({str(gdir)!r})
for lname, (u, v) in embs.items():
    safe = lname.replace(".", "_")
    np.save(out / f"{{safe}}_u.npy", u)
    np.save(out / f"{{safe}}_v.npy", v)
print(f"[{model_key} node={shard_idx} GPU {gid}] Extracted {{len(seqs)}} seqs in {{time.monotonic()-t0:.1f}}s", flush=True)
"""
        env = _evo2_env(evo2_py.parent.parent, gpu_id=gid)
        _run([str(evo2_py), "-c", code], env=env, stream=(gid == 0))

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = []
        for gid in range(n_workers):
            gd = shard_out / f"_gpu_{gid}"
            gpu_dirs.append(gd)
            futs.append(
                pool.submit(_run_gpu, gid, int(gpu_bounds[gid]), int(gpu_bounds[gid + 1]), gd)
            )
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    # Stitch local 8 GPU parts into node shard files, verify finiteness/shape, and upload to S3.
    hidden_dim: int | None = None
    for lname in layers:
        safe = lname.replace(".", "_")
        for suffix in ("u", "v"):
            parts = [np.load(gd / f"{safe}_{suffix}.npy") for gd in gpu_dirs]
            full = np.concatenate(parts, axis=0)
            if full.shape[0] != n_node or full.dtype != np.uint16:
                raise RuntimeError(
                    f"Shard shape/dtype mismatch for {model_key} {safe}_{suffix}: "
                    f"got {full.shape} {full.dtype}, expected ({n_node}, D) uint16"
                )
            assert_embeddings_finite(
                full, label=f"{model_key}/node_{shard_idx:02d}/{safe}_{suffix}"
            )
            hidden_dim = int(full.shape[1])
            dst = shard_out / f"{safe}_{suffix}.npy"
            np.save(dst, full)
            del parts, full
            _s3_upload_file(dst, f"{s3_shard_prefix}/{dst.name}")
    for gd in gpu_dirs:
        shutil.rmtree(gd, ignore_errors=True)

    meta = {
        "model_key": model_key,
        "model_variant": model_variant,
        "half_span": half_span,
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "start_idx": node_start,
        "end_idx": node_end,
        "n_rows": n_node,
        "n_total": n_total,
        "hidden_dim": hidden_dim,
        "layers": layers,
        "use_kernels": use_kernels,
        "batch_size": batch_size,
        "kernel_parity": kernel_parity,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    meta_local.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _s3_upload_file(meta_local, f"{s3_shard_prefix}/meta.json")
    logger.info(
        "[%s node %d/%d] Uploaded %d rows to %s in %.1fs",
        model_key,
        shard_idx,
        num_shards,
        n_node,
        s3_shard_prefix,
        meta["elapsed_sec"],
    )
    return meta


def _stitch_node_shards_from_s3(
    *,
    model_key: str,
    layers: list[str],
    n_total: int,
    num_shards: int,
    out_dir: Path,
    s3_embs_prefix: str,
) -> dict[str, Any]:
    """Stream-stitch multi-node S3 shards into final full .npy files via open_memmap."""
    s3_model_prefix = f"{s3_embs_prefix}/{model_key}"
    if _try_restore_model_embs(out_dir, layers, s3_model_prefix):
        logger.info("[stitch:%s] Restored already-stitched full embeddings from S3", model_key)
        return {"restored_from_s3": True, "layers": layers}

    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_node_shard_dl"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    metas: list[dict[str, Any]] = []
    expected_start = 0
    hidden_dim: int | None = None
    for idx in range(num_shards):
        m_path = tmp_dir / f"meta_{idx:02d}.json"
        s3_shard_prefix = f"{s3_embs_prefix}/{model_key}_shards/node_{idx:02d}"
        if not _s3_download_file(f"{s3_shard_prefix}/meta.json", m_path):
            raise RuntimeError(f"Missing S3 shard meta: {s3_shard_prefix}/meta.json")
        m = json.loads(m_path.read_text(encoding="utf-8"))
        if int(m["start_idx"]) != expected_start or int(m["n_total"]) != n_total:
            raise RuntimeError(
                f"Non-contiguous shard {idx} for {model_key}: {m} "
                f"(expected start={expected_start}, n_total={n_total})"
            )
        expected_start = int(m["end_idx"])
        hidden_dim = int(m["hidden_dim"])
        metas.append(m)
    if expected_start != n_total or hidden_dim is None:
        raise RuntimeError(
            f"Incomplete shard coverage for {model_key}: covered {expected_start} != {n_total}"
        )

    for lname in layers:
        safe = lname.replace(".", "_")
        for suffix in ("u", "v"):
            dst = out_dir / f"{safe}_{suffix}.npy"
            mm = np.lib.format.open_memmap(
                dst, mode="w+", dtype=np.uint16, shape=(n_total, hidden_dim)
            )
            for idx, m in enumerate(metas):
                s3_shard_prefix = f"{s3_embs_prefix}/{model_key}_shards/node_{idx:02d}"
                local_part = tmp_dir / f"node_{idx:02d}_{safe}_{suffix}.npy"
                if not _s3_download_file(f"{s3_shard_prefix}/{safe}_{suffix}.npy", local_part):
                    raise RuntimeError(
                        f"Missing S3 shard tensor: {s3_shard_prefix}/{safe}_{suffix}.npy"
                    )
                part = np.load(local_part)
                s_i, e_i = int(m["start_idx"]), int(m["end_idx"])
                if part.shape != (e_i - s_i, hidden_dim) or part.dtype != np.uint16:
                    raise RuntimeError(f"Bad shard tensor {local_part}: {part.shape} {part.dtype}")
                assert_embeddings_finite(part, label=f"{model_key}/node_{idx:02d}/{safe}_{suffix}")
                mm[s_i:e_i] = part
                del part
                local_part.unlink(missing_ok=True)
            mm.flush()
            del mm
            _s3_upload_file(dst, f"{s3_model_prefix}/{dst.name}")
            logger.info(
                "[stitch:%s] Stitched & uploaded %s (%dx%d)",
                model_key,
                dst.name,
                n_total,
                hidden_dim,
            )

    shutil.rmtree(tmp_dir, ignore_errors=True)
    elapsed = round(time.monotonic() - t0, 1)
    return {
        "stitched_from_shards": num_shards,
        "layers": layers,
        "n_total": n_total,
        "hidden_dim": hidden_dim,
        "stitch_elapsed_sec": elapsed,
        "max_node_elapsed_sec": max(float(m.get("elapsed_sec", 0.0)) for m in metas),
    }


def _run_probe_ablation_one(
    *,
    model_key: str,
    family: ProbeFamily,
    positions: pl.DataFrame,
    pairs: pl.DataFrame,
    emb_dir: Path,
    layers: list[str],
    out_dir: Path,
    s3_ablation_prefix: str,
    gpu_id: int,
) -> dict[str, Any]:
    """Run nested 5-fold CV for one (model_key, probe_family) pair on a dedicated H100."""
    run_dir = out_dir / model_key / family.value
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    s3_prefix = f"{s3_ablation_prefix}/{model_key}/{family.value}"
    if _s3_download_file(f"{s3_prefix}/summary.json", summary_path):
        logger.info("[Ablation] Restored %s/%s from S3", model_key, family.value)
        return dict(json.loads(summary_path.read_text(encoding="utf-8")))

    t0 = time.monotonic()
    embs = _load_memmap_embs(emb_dir, layers)
    cfg = ProbeConfig(family=family, mlp_device=f"cuda:{gpu_id}")
    probe_res = run_nested_cv_probes(positions, pairs, embs, cfg=cfg)
    metrics_df, rollups = evaluate_probe_run(
        positions,
        pairs,
        probe_res,
        model_name=model_key,
        probe_name=family.value,
    )
    diags = compute_diagnostic_slices(positions, pairs, probe_res.predictions, metrics_df)
    elapsed = round(time.monotonic() - t0, 1)

    pred_pq = run_dir / "predictions.parquet"
    met_pq = run_dir / "metrics.parquet"
    probe_res.predictions.write_parquet(pred_pq, compression="zstd")
    metrics_df.write_parquet(met_pq, compression="zstd")

    summary = {
        "model": model_key,
        "probe_family": family.value,
        "elapsed_sec": elapsed,
        "consensus_layer": probe_res.consensus_layer,
        "selected_layers_by_fold": {
            str(k): v for k, v in probe_res.selected_layers_by_fold.items()
        },
        "selected_p2_layers_by_fold": {
            str(k): v for k, v in probe_res.selected_p2_layers_by_fold.items()
        },
        "overall": rollups["overall"],
        "domain_summary": rollups["domain_summary"],
        "clade_summary": rollups["clade_summary"],
        "diagnostics": diags,
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for fp in (pred_pq, met_pq, summary_path):
        _s3_upload_file(fp, f"{s3_prefix}/{fp.name}")
    logger.info(
        "[Ablation GPU %d] Completed %s / %s in %.1fs | consensus=%s | scalar=%s",
        gpu_id,
        model_key,
        family.value,
        elapsed,
        probe_res.consensus_layer,
        rollups["overall"].get("domain_balanced_scalar"),
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-repo-or-dir", type=str, default="marin-dna/evals-cds-ladder-v1")
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--s3-stage-prefix", type=str, required=True)
    parser.add_argument(
        "--mdna2-checkpoint",
        type=str,
        default="marin-dna/marin-dna-exp659-d768_t128b-wsd-m1p25",
    )
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--mdna2-batch-size", type=int, default=32)
    parser.add_argument("--evo2-1b-batch-size", type=int, default=16)
    parser.add_argument("--evo2-7b-batch-size", type=int, default=8)
    parser.add_argument(
        "--mode",
        choices=[
            "full",
            "extract-shard",
            "stitch-and-ablate",
            "ablate-model",
            "ablate-one",
            "ablate-one-5fold",
            "ablate-fold",
            "collect-ablation",
        ],
        default="full",
    )
    parser.add_argument(
        "--ablate-model",
        choices=["mdna2_exp659", "evo2_1b_base_16kb", "evo2_7b_base_16kb", "evo2_7b_base_8kb_ctrl"],
        default=None,
    )
    parser.add_argument(
        "--ablate-family",
        choices=["logreg", "mlp_1h", "gbdt"],
        default=None,
    )
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--outer-fold", type=int, default=-1)
    parser.add_argument("--fold-out-pkl", type=Path, default=None)
    parser.add_argument("--target-model", choices=["evo2_7b_16kb", "evo2_7b_8kb"], default=None)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--skip-kernel-parity", action="store_true")
    parser.add_argument("--use-kernels", action="store_true")
    parser.add_argument("--fixed-batch-size", type=int, default=None)
    parser.add_argument("--evo2-7b-16kb-shards", type=int, default=0)
    parser.add_argument("--evo2-7b-8kb-shards", type=int, default=0)
    args = parser.parse_args()

    t_all = time.monotonic()
    repo_root = args.repo_root.resolve()
    s3_embs_prefix = f"{args.s3_stage_prefix.rstrip('/')}/embs_v1"
    s3_ablation_prefix = f"{args.s3_stage_prefix.rstrip('/')}/ablation_v1"

    dataset = load_cds_ladder_dataset(args.dataset_repo_or_dir)
    positions = dataset.positions
    pairs = dataset.pairs
    logger.info(
        "Loaded dataset %s: %d positions, %d pairs",
        args.dataset_repo_or_dir,
        positions.height,
        pairs.height,
    )

    with tempfile.TemporaryDirectory(prefix="step4a_ablation_") as tmp_str:
        work = Path(tmp_str)
        # Align sequences.parquet 1:1 to positions.parquet order once.
        seqs_raw = pl.read_parquet(dataset.sequences_path)
        aligned_full = positions.select("position_id").join(
            seqs_raw, on="position_id", how="left", maintain_order="left", validate="1:1"
        )
        assert aligned_full["sequence"].null_count() == 0
        aligned_full_pq = work / "aligned_full_sequences.parquet"
        aligned_full.write_parquet(aligned_full_pq, compression="zstd")

        pos_8kb = filter_positions_for_8kb_control(positions)
        pairs_8kb = pairs.filter(pl.col("task_id").is_in(["L4", "L5", "L6"]))
        aligned_8kb = pos_8kb.select("position_id").join(
            seqs_raw, on="position_id", how="left", maintain_order="left", validate="1:1"
        )
        aligned_8kb_pq = work / "aligned_8kb_sequences.parquet"
        aligned_8kb.write_parquet(aligned_8kb_pq, compression="zstd")
        del seqs_raw, aligned_full, aligned_8kb

        embs_root = work / "embs"
        ablation_root = work / "ablation"
        extraction_receipts: dict[str, Any] = {}

        if args.mode == "extract-shard":
            if args.target_model is None:
                raise ValueError("--target-model is required with --mode extract-shard")
            evo2_py = _setup_venv_evo2_te(Path("/tmp/venv_evo2_te"))
            if args.target_model == "evo2_7b_16kb":
                meta = _extract_evo2_node_shard(
                    model_key="evo2_7b_base_16kb",
                    model_variant="evo2_7b_base",
                    aligned_seqs_parquet=aligned_full_pq,
                    work_dir=work,
                    s3_embs_prefix=s3_embs_prefix,
                    evo2_py=evo2_py,
                    repo_root=repo_root,
                    num_gpus=args.num_gpus,
                    half_span=CLM_HALF_SPAN_16KB,
                    shard_idx=args.shard_idx,
                    num_shards=args.num_shards,
                    skip_kernel_parity=args.skip_kernel_parity,
                    force_use_kernels=args.use_kernels,
                    fixed_batch_size=args.fixed_batch_size,
                )
            else:
                meta = _extract_evo2_node_shard(
                    model_key="evo2_7b_base_8kb_ctrl",
                    model_variant="evo2_7b_base",
                    aligned_seqs_parquet=aligned_8kb_pq,
                    work_dir=work,
                    s3_embs_prefix=s3_embs_prefix,
                    evo2_py=evo2_py,
                    repo_root=repo_root,
                    num_gpus=args.num_gpus,
                    half_span=CLM_HALF_SPAN_8KB,
                    shard_idx=args.shard_idx,
                    num_shards=args.num_shards,
                    skip_kernel_parity=args.skip_kernel_parity,
                    force_use_kernels=args.use_kernels,
                    fixed_batch_size=args.fixed_batch_size,
                )
            print("SHARD_RECEIPT:" + json.dumps(meta, sort_keys=True))
            return 0

        if args.mode == "ablate-fold":
            if (
                args.ablate_model is None
                or args.ablate_family is None
                or args.outer_fold < 0
                or args.fold_out_pkl is None
            ):
                raise ValueError(
                    "--ablate-model, --ablate-family, --outer-fold >= 0, and --fold-out-pkl required"
                )
            import pickle

            from marin_dna.models.bimamba_moe import BiMamba2MoeConfig

            m_key = args.ablate_model
            fam = ProbeFamily(args.ablate_family)
            if m_key == "mdna2_exp659":
                cfg = BiMamba2MoeConfig.from_pretrained(args.mdna2_checkpoint)
                layers = [
                    f"blocks.{i}"
                    for i in default_candidate_block_indices(int(cfg.num_hidden_layers))
                ]
                pos_df, pair_df = positions, pairs
            elif m_key == "evo2_1b_base_16kb":
                layers = candidate_layers_for_evo2("evo2_1b_base")
                pos_df, pair_df = positions, pairs
            elif m_key == "evo2_7b_base_16kb":
                layers = candidate_layers_for_evo2("evo2_7b_base")
                pos_df, pair_df = positions, pairs
            else:
                layers = candidate_layers_for_evo2("evo2_7b_base")
                pos_df, pair_df = pos_8kb, pairs_8kb
            emb_dir = Path(os.environ.get("STEP4A_SHARED_EMBS_DIR", str(embs_root))) / m_key
            embs = _load_memmap_embs(emb_dir, layers)
            pcfg = ProbeConfig(family=fam, mlp_device=f"cuda:{args.gpu_id}")
            t_f = time.monotonic()
            fold_res = run_nested_cv_probes(
                pos_df, pair_df, embs, cfg=pcfg, outer_fold_subset=[args.outer_fold]
            )
            args.fold_out_pkl.parent.mkdir(parents=True, exist_ok=True)
            with args.fold_out_pkl.open("wb") as fh:
                pickle.dump(fold_res, fh)
            logger.info(
                "[ablate-fold] %s/%s fold=%d done in %.1fs -> %s",
                m_key,
                fam.value,
                args.outer_fold,
                time.monotonic() - t_f,
                args.fold_out_pkl,
            )
            return 0

        if args.mode == "ablate-one-5fold":
            if args.ablate_model is None or args.ablate_family is None:
                raise ValueError(
                    "--ablate-model and --ablate-family required for --mode ablate-one-5fold"
                )
            import pickle

            from marin_dna.models.bimamba_moe import BiMamba2MoeConfig

            m_key = args.ablate_model
            fam = ProbeFamily(args.ablate_family)
            run_dir = ablation_root / m_key / fam.value
            run_dir.mkdir(parents=True, exist_ok=True)
            summary_path = run_dir / "summary.json"
            s3_prefix = f"{s3_ablation_prefix}/{m_key}/{fam.value}"
            if _s3_download_file(f"{s3_prefix}/summary.json", summary_path):
                logger.info("[ablate-one-5fold] Already complete on S3: %s/%s", m_key, fam.value)
                return 0

            if m_key == "mdna2_exp659":
                cfg = BiMamba2MoeConfig.from_pretrained(args.mdna2_checkpoint)
                layers = [
                    f"blocks.{i}"
                    for i in default_candidate_block_indices(int(cfg.num_hidden_layers))
                ]
                pos_df, pair_df = positions, pairs
            elif m_key == "evo2_1b_base_16kb":
                layers = candidate_layers_for_evo2("evo2_1b_base")
                pos_df, pair_df = positions, pairs
            elif m_key == "evo2_7b_base_16kb":
                layers = candidate_layers_for_evo2("evo2_7b_base")
                pos_df, pair_df = positions, pairs
            else:
                layers = candidate_layers_for_evo2("evo2_7b_base")
                pos_df, pair_df = pos_8kb, pairs_8kb

            emb_dir = embs_root / m_key
            if not _try_restore_model_embs(emb_dir, layers, f"{s3_embs_prefix}/{m_key}"):
                raise RuntimeError(f"Missing cached embeddings on S3 for {m_key}")
            outer_folds = sorted(
                int(f) for f in pos_df.filter(pl.col("cv_fold") >= 0)["cv_fold"].unique().to_list()
            )
            main_py = Path(shutil.which("python") or sys.executable)
            script_path = Path(__file__).resolve()
            t0_5f = time.monotonic()
            logger.info(
                "[ablate-one-5fold] Launching %d parallel outer-fold GPU workers for %s/%s",
                len(outer_folds),
                m_key,
                fam.value,
            )

            def _spawn_fold(fk: int, gid: int) -> Path:
                out_pkl = run_dir / f"fold_{fk}.pkl"
                env = dict(os.environ)
                env["STEP4A_SHARED_EMBS_DIR"] = str(embs_root)
                cmd = [
                    str(main_py),
                    str(script_path),
                    "--dataset-repo-or-dir",
                    args.dataset_repo_or_dir,
                    "--repo-root",
                    str(repo_root),
                    "--s3-stage-prefix",
                    args.s3_stage_prefix,
                    "--mdna2-checkpoint",
                    args.mdna2_checkpoint,
                    "--mode",
                    "ablate-fold",
                    "--ablate-model",
                    m_key,
                    "--ablate-family",
                    fam.value,
                    "--outer-fold",
                    str(fk),
                    "--gpu-id",
                    str(gid),
                    "--fold-out-pkl",
                    str(out_pkl),
                ]
                _run(cmd, env=env, stream=True)
                return out_pkl

            pkl_paths: list[Path] = []
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(len(outer_folds), max(1, args.num_gpus))
            ) as fpool:
                ffuts = [
                    fpool.submit(_spawn_fold, fk, idx % max(1, args.num_gpus))
                    for idx, fk in enumerate(outer_folds)
                ]
                for ff in concurrent.futures.as_completed(ffuts):
                    pkl_paths.append(ff.result())

            fold_objs = []
            for pkl_p in sorted(pkl_paths):
                with pkl_p.open("rb") as fh:
                    fold_objs.append(pickle.load(fh))
            probe_res = merge_probe_run_results(pos_df, fold_objs)
            metrics_df, rollups = evaluate_probe_run(
                pos_df, pair_df, probe_res, model_name=m_key, probe_name=fam.value
            )
            diags = compute_diagnostic_slices(pos_df, pair_df, probe_res.predictions, metrics_df)
            elapsed = round(time.monotonic() - t0_5f, 1)

            pred_pq = run_dir / "predictions.parquet"
            met_pq = run_dir / "metrics.parquet"
            probe_res.predictions.write_parquet(pred_pq, compression="zstd")
            metrics_df.write_parquet(met_pq, compression="zstd")
            summary = {
                "model": m_key,
                "probe_family": fam.value,
                "elapsed_sec": elapsed,
                "parallel_outer_folds": len(outer_folds),
                "consensus_layer": probe_res.consensus_layer,
                "selected_layers_by_fold": {
                    str(k): v for k, v in probe_res.selected_layers_by_fold.items()
                },
                "selected_p2_layers_by_fold": {
                    str(k): v for k, v in probe_res.selected_p2_layers_by_fold.items()
                },
                "overall": rollups["overall"],
                "domain_summary": rollups["domain_summary"],
                "clade_summary": rollups["clade_summary"],
                "diagnostics": diags,
            }
            summary_path.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            for fp in (pred_pq, met_pq, summary_path):
                _s3_upload_file(fp, f"{s3_prefix}/{fp.name}")
            logger.info(
                "[ablate-one-5fold] Completed %s/%s in %.1fs | consensus=%s | scalar=%s",
                m_key,
                fam.value,
                elapsed,
                probe_res.consensus_layer,
                rollups["overall"].get("domain_balanced_scalar"),
            )
            return 0

        if args.mode == "ablate-one":
            if args.ablate_model is None or args.ablate_family is None:
                raise ValueError(
                    "--ablate-model and --ablate-family required for --mode ablate-one"
                )
            from marin_dna.models.bimamba_moe import BiMamba2MoeConfig

            m_key = args.ablate_model
            fam = ProbeFamily(args.ablate_family)
            if m_key == "mdna2_exp659":
                cfg = BiMamba2MoeConfig.from_pretrained(args.mdna2_checkpoint)
                layers = [
                    f"blocks.{i}"
                    for i in default_candidate_block_indices(int(cfg.num_hidden_layers))
                ]
                pos_df, pair_df = positions, pairs
            elif m_key == "evo2_1b_base_16kb":
                layers = candidate_layers_for_evo2("evo2_1b_base")
                pos_df, pair_df = positions, pairs
            elif m_key == "evo2_7b_base_16kb":
                layers = candidate_layers_for_evo2("evo2_7b_base")
                pos_df, pair_df = positions, pairs
            else:
                layers = candidate_layers_for_evo2("evo2_7b_base")
                pos_df, pair_df = pos_8kb, pairs_8kb
            emb_dir = Path(os.environ.get("STEP4A_SHARED_EMBS_DIR", str(embs_root))) / m_key
            if not _try_restore_model_embs(emb_dir, layers, f"{s3_embs_prefix}/{m_key}"):
                raise RuntimeError(f"Missing cached embeddings on S3 for {m_key}")
            res = _run_probe_ablation_one(
                model_key=m_key,
                family=fam,
                positions=pos_df,
                pairs=pair_df,
                emb_dir=emb_dir,
                layers=layers,
                out_dir=ablation_root,
                s3_ablation_prefix=s3_ablation_prefix,
                gpu_id=args.gpu_id,
            )
            print(
                "ABLATE_ONE_DONE:"
                + json.dumps(
                    {
                        "model": m_key,
                        "family": fam.value,
                        "elapsed_sec": res["elapsed_sec"],
                        "consensus_layer": res["consensus_layer"],
                    }
                )
            )
            return 0

        if args.mode == "ablate-model":
            if args.ablate_model is None:
                raise ValueError("--ablate-model is required for --mode ablate-model")
            from marin_dna.models.bimamba_moe import BiMamba2MoeConfig

            m_key = args.ablate_model
            if m_key == "mdna2_exp659":
                cfg = BiMamba2MoeConfig.from_pretrained(args.mdna2_checkpoint)
                layers = [
                    f"blocks.{i}"
                    for i in default_candidate_block_indices(int(cfg.num_hidden_layers))
                ]
            elif m_key == "evo2_1b_base_16kb":
                layers = candidate_layers_for_evo2("evo2_1b_base")
            else:
                layers = candidate_layers_for_evo2("evo2_7b_base")
            emb_dir = embs_root / m_key
            if not _try_restore_model_embs(emb_dir, layers, f"{s3_embs_prefix}/{m_key}"):
                raise RuntimeError(f"Missing cached embeddings on S3 for {m_key}")
            logger.info(
                "[ablate-model:%s] Restored %d layers; spawning 3 zero-GIL GPU subprocesses",
                m_key,
                len(layers),
            )
            main_py = Path(shutil.which("python") or sys.executable)
            script_path = Path(__file__).resolve()

            def _spawn_fam(fam_str: str, gid: int) -> None:
                env = dict(os.environ)
                env["STEP4A_SHARED_EMBS_DIR"] = str(embs_root)
                cmd = [
                    str(main_py),
                    str(script_path),
                    "--dataset-repo-or-dir",
                    args.dataset_repo_or_dir,
                    "--repo-root",
                    str(repo_root),
                    "--s3-stage-prefix",
                    args.s3_stage_prefix,
                    "--mdna2-checkpoint",
                    args.mdna2_checkpoint,
                    "--mode",
                    "ablate-one",
                    "--ablate-model",
                    m_key,
                    "--ablate-family",
                    fam_str,
                    "--gpu-id",
                    str(gid),
                ]
                _run(cmd, env=env, stream=True)

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as sub_pool:
                sub_futs = [
                    sub_pool.submit(_spawn_fam, fam_str, idx % max(1, args.num_gpus))
                    for idx, fam_str in enumerate(("logreg", "mlp_1h", "gbdt"))
                ]
                for sub_fut in concurrent.futures.as_completed(sub_futs):
                    sub_fut.result()
            logger.info(
                "[ablate-model:%s] All 3 probe families completed in %.1fs",
                m_key,
                time.monotonic() - t_all,
            )
            return 0

        if args.mode == "collect-ablation":
            e7b_layers = candidate_layers_for_evo2("evo2_7b_base")
            b26_safe = SCHMOJO_LAYER.replace(".", "_")
            b26_dir = embs_root / "evo2_7b_base_16kb"
            b26_dir.mkdir(parents=True, exist_ok=True)
            for suf in ("u", "v"):
                dst = b26_dir / f"{b26_safe}_{suf}.npy"
                if not _s3_download_file(f"{s3_embs_prefix}/evo2_7b_base_16kb/{dst.name}", dst):
                    raise RuntimeError(f"Missing {dst.name} on S3")
            b26_u = np.load(b26_dir / f"{b26_safe}_u.npy", mmap_mode="r")
            b26_v = np.load(b26_dir / f"{b26_safe}_v.npy", mmap_mode="r")
            schmojo_p2_res = score_schmojo_on_p2_eight_species(
                positions, b26_u, b26_v, device="cuda:0"
            )
            logger.info("[schmojo P2 8-species] %s", schmojo_p2_res)

            ablation_results_collect: dict[str, dict[str, Any]] = {}
            for m_key in (
                "mdna2_exp659",
                "evo2_1b_base_16kb",
                "evo2_7b_base_16kb",
                "evo2_7b_base_8kb_ctrl",
            ):
                ablation_results_collect[m_key] = {}
                for fam_str in ("logreg", "mlp_1h", "gbdt"):
                    sp = ablation_root / m_key / fam_str / "summary.json"
                    sp.parent.mkdir(parents=True, exist_ok=True)
                    if not _s3_download_file(
                        f"{s3_ablation_prefix}/{m_key}/{fam_str}/summary.json", sp
                    ):
                        raise RuntimeError(
                            f"Missing S3 ablation summary: {m_key}/{fam_str}/summary.json"
                        )
                    res = json.loads(sp.read_text(encoding="utf-8"))
                    ablation_results_collect[m_key][fam_str] = {
                        "consensus_layer": res["consensus_layer"],
                        "selected_layers_by_fold": res.get("selected_layers_by_fold"),
                        "selected_p2_layers_by_fold": res.get("selected_p2_layers_by_fold"),
                        "elapsed_sec": res["elapsed_sec"],
                        "overall": res["overall"],
                        "domain_summary": res["domain_summary"],
                        "clade_summary": res.get("clade_summary"),
                        "diagnostics": res.get("diagnostics"),
                    }
            receipt = {
                "step": "4a_embedding_extraction_and_probe_family_ablation",
                "locked_probe_family": None,
                "total_elapsed_sec": round(time.monotonic() - t_all, 1),
                "s3_stage_prefix": args.s3_stage_prefix,
                "extraction": {"e7b_layers": e7b_layers, "all_4_models_stitched_bf16_u16": True},
                "schmojo_p2_eight_species": schmojo_p2_res,
                "ablation": ablation_results_collect,
            }
            payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
            from rigging.filesystem.storage_path import StoragePath

            StoragePath(
                f"{args.s3_stage_prefix.rstrip('/')}/step4a_ablation_receipt.json"
            ).write_text(payload, encoding="utf-8")
            print("=== STEP4A_ABLATION_RECEIPT_START ===")
            print(payload)
            print("=== STEP4A_ABLATION_RECEIPT_END ===")
            return 0

        if args.mode == "stitch-and-ablate":
            from marin_dna.models.bimamba_moe import BiMamba2MoeConfig

            cfg = BiMamba2MoeConfig.from_pretrained(args.mdna2_checkpoint)
            mdna2_layers = [
                f"blocks.{i}" for i in default_candidate_block_indices(int(cfg.num_hidden_layers))
            ]
            if not _try_restore_model_embs(
                embs_root / "mdna2_exp659", mdna2_layers, f"{s3_embs_prefix}/mdna2_exp659"
            ):
                raise RuntimeError("Missing mdna2_exp659 cached embeddings on S3")
            extraction_receipts["mdna2_exp659"] = {"layers": mdna2_layers, "restored_from_s3": True}

            e1b_layers = candidate_layers_for_evo2("evo2_1b_base")
            if not _try_restore_model_embs(
                embs_root / "evo2_1b_base_16kb",
                e1b_layers,
                f"{s3_embs_prefix}/evo2_1b_base_16kb",
            ):
                raise RuntimeError("Missing evo2_1b_base_16kb cached embeddings on S3")
            extraction_receipts["evo2_1b_base_16kb"] = {
                "layers": e1b_layers,
                "restored_from_s3": True,
            }

            e7b_layers = candidate_layers_for_evo2("evo2_7b_base")
            if args.evo2_7b_16kb_shards > 0:
                extraction_receipts["evo2_7b_base_16kb"] = _stitch_node_shards_from_s3(
                    model_key="evo2_7b_base_16kb",
                    layers=e7b_layers,
                    n_total=positions.height,
                    num_shards=args.evo2_7b_16kb_shards,
                    out_dir=embs_root / "evo2_7b_base_16kb",
                    s3_embs_prefix=s3_embs_prefix,
                )
            elif not _try_restore_model_embs(
                embs_root / "evo2_7b_base_16kb",
                e7b_layers,
                f"{s3_embs_prefix}/evo2_7b_base_16kb",
            ):
                raise RuntimeError("Missing evo2_7b_base_16kb cached embeddings on S3")
            else:
                extraction_receipts["evo2_7b_base_16kb"] = {
                    "layers": e7b_layers,
                    "restored_from_s3": True,
                }

            b26_safe = SCHMOJO_LAYER.replace(".", "_")
            b26_u = np.load(embs_root / "evo2_7b_base_16kb" / f"{b26_safe}_u.npy", mmap_mode="r")
            b26_v = np.load(embs_root / "evo2_7b_base_16kb" / f"{b26_safe}_v.npy", mmap_mode="r")
            schmojo_p2_res = score_schmojo_on_p2_eight_species(
                positions, b26_u, b26_v, device="cuda:0"
            )
            logger.info("[schmojo P2 8-species] %s", schmojo_p2_res)

            e7b_8k_layers = candidate_layers_for_evo2("evo2_7b_base")
            if args.evo2_7b_8kb_shards > 0:
                extraction_receipts["evo2_7b_base_8kb_ctrl"] = _stitch_node_shards_from_s3(
                    model_key="evo2_7b_base_8kb_ctrl",
                    layers=e7b_8k_layers,
                    n_total=pos_8kb.height,
                    num_shards=args.evo2_7b_8kb_shards,
                    out_dir=embs_root / "evo2_7b_base_8kb_ctrl",
                    s3_embs_prefix=s3_embs_prefix,
                )
            elif not _try_restore_model_embs(
                embs_root / "evo2_7b_base_8kb_ctrl",
                e7b_8k_layers,
                f"{s3_embs_prefix}/evo2_7b_base_8kb_ctrl",
            ):
                raise RuntimeError("Missing evo2_7b_base_8kb_ctrl cached embeddings on S3")
            else:
                extraction_receipts["evo2_7b_base_8kb_ctrl"] = {
                    "layers": e7b_8k_layers,
                    "restored_from_s3": True,
                }
        else:
            # 1. Extract mdna2 #659 embeddings (8 GPUs, explicit Triton/grouped_mm BackendConfig).
            mdna2_layers, mdna2_sec = _extract_mdna2_multi_gpu(
                checkpoint_id=args.mdna2_checkpoint,
                aligned_seqs_parquet=aligned_full_pq,
                out_dir=embs_root / "mdna2_exp659",
                s3_model_prefix=f"{s3_embs_prefix}/mdna2_exp659",
                repo_root=repo_root,
                num_gpus=args.num_gpus,
                batch_size=args.mdna2_batch_size,
            )
            extraction_receipts["mdna2_exp659"] = {"layers": mdna2_layers, "elapsed_sec": mdna2_sec}

            # 2. Setup Evo 2 + Transformer Engine isolated venv and extract 1B (16kb), 7B (16kb), 7B (8kb).
            evo2_py = _setup_venv_evo2_te(Path("/tmp/venv_evo2_te"))

            e1b_layers, e1b_sec, e1b_meta = _extract_evo2_multi_gpu(
                model_variant="evo2_1b_base",
                aligned_seqs_parquet=aligned_full_pq,
                out_dir=embs_root / "evo2_1b_base_16kb",
                s3_model_prefix=f"{s3_embs_prefix}/evo2_1b_base_16kb",
                evo2_py=evo2_py,
                repo_root=repo_root,
                num_gpus=args.num_gpus,
                half_span=CLM_HALF_SPAN_16KB,
                batch_size=args.evo2_1b_batch_size,
            )
            extraction_receipts["evo2_1b_base_16kb"] = {
                "layers": e1b_layers,
                "elapsed_sec": e1b_sec,
                **e1b_meta,
            }

            e7b_layers, e7b_sec, e7b_meta = _extract_evo2_multi_gpu(
                model_variant="evo2_7b_base",
                aligned_seqs_parquet=aligned_full_pq,
                out_dir=embs_root / "evo2_7b_base_16kb",
                s3_model_prefix=f"{s3_embs_prefix}/evo2_7b_base_16kb",
                evo2_py=evo2_py,
                repo_root=repo_root,
                num_gpus=args.num_gpus,
                half_span=CLM_HALF_SPAN_16KB,
                batch_size=args.evo2_7b_batch_size,
            )
            extraction_receipts["evo2_7b_base_16kb"] = {
                "layers": e7b_layers,
                "elapsed_sec": e7b_sec,
                **e7b_meta,
            }

            # Score pretrained schmojo/evo2-exon-classifier on Evo 2 7B P2 8-species slice.
            b26_safe = SCHMOJO_LAYER.replace(".", "_")
            b26_u = np.load(embs_root / "evo2_7b_base_16kb" / f"{b26_safe}_u.npy", mmap_mode="r")
            b26_v = np.load(embs_root / "evo2_7b_base_16kb" / f"{b26_safe}_v.npy", mmap_mode="r")
            schmojo_p2_res = score_schmojo_on_p2_eight_species(
                positions, b26_u, b26_v, device="cuda:0"
            )
            logger.info("[schmojo P2 8-species] %s", schmojo_p2_res)

            e7b_8k_layers, e7b_8k_sec, e7b_8k_meta = _extract_evo2_multi_gpu(
                model_variant="evo2_7b_base",
                aligned_seqs_parquet=aligned_8kb_pq,
                out_dir=embs_root / "evo2_7b_base_8kb_ctrl",
                s3_model_prefix=f"{s3_embs_prefix}/evo2_7b_base_8kb_ctrl",
                evo2_py=evo2_py,
                repo_root=repo_root,
                num_gpus=args.num_gpus,
                half_span=CLM_HALF_SPAN_8KB,
                batch_size=args.evo2_7b_batch_size * 2,
            )
            extraction_receipts["evo2_7b_base_8kb_ctrl"] = {
                "layers": e7b_8k_layers,
                "elapsed_sec": e7b_8k_sec,
                **e7b_8k_meta,
            }

        # 3. One-time probe-family calibration ablation: logreg vs mlp_1h vs gbdt.
        families = [ProbeFamily.LOGREG, ProbeFamily.MLP_1H, ProbeFamily.GBDT]
        model_specs: list[tuple[str, pl.DataFrame, pl.DataFrame, Path, list[str]]] = [
            ("mdna2_exp659", positions, pairs, embs_root / "mdna2_exp659", mdna2_layers),
            (
                "evo2_1b_base_16kb",
                positions,
                pairs,
                embs_root / "evo2_1b_base_16kb",
                e1b_layers,
            ),
            (
                "evo2_7b_base_16kb",
                positions,
                pairs,
                embs_root / "evo2_7b_base_16kb",
                e7b_layers,
            ),
            (
                "evo2_7b_base_8kb_ctrl",
                pos_8kb,
                pairs_8kb,
                embs_root / "evo2_7b_base_8kb_ctrl",
                e7b_8k_layers,
            ),
        ]

        # Run up to 3 concurrent GPU probe jobs (caps host RAM cleanly while saturating GPUs).
        ablation_results: dict[str, dict[str, Any]] = {m[0]: {} for m in model_specs}
        jobs = [
            (m_key, pos_df, pair_df, ed, lyr, fam)
            for (m_key, pos_df, pair_df, ed, lyr) in model_specs
            for fam in families
        ]
        max_probe_workers = min(3, max(1, args.num_gpus))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_probe_workers) as pool:
            futs = {}
            for idx, (m_key, pos_df, pair_df, ed, lyr, fam) in enumerate(jobs):
                gid = idx % max(1, args.num_gpus)
                fut = pool.submit(
                    _run_probe_ablation_one,
                    model_key=m_key,
                    family=fam,
                    positions=pos_df,
                    pairs=pair_df,
                    emb_dir=ed,
                    layers=lyr,
                    out_dir=ablation_root,
                    s3_ablation_prefix=s3_ablation_prefix,
                    gpu_id=gid,
                )
                futs[fut] = (m_key, fam.value)
            for fut in concurrent.futures.as_completed(futs):
                m_key, fam_str = futs[fut]
                ablation_results[m_key][fam_str] = fut.result()

        receipt = {
            "step": "4a_embedding_extraction_and_probe_family_ablation",
            "locked_probe_family": None,
            "total_elapsed_sec": round(time.monotonic() - t_all, 1),
            "s3_stage_prefix": args.s3_stage_prefix,
            "extraction": extraction_receipts,
            "schmojo_p2_eight_species": schmojo_p2_res,
            "ablation": {
                m_key: {
                    fam: {
                        "consensus_layer": res["consensus_layer"],
                        "elapsed_sec": res["elapsed_sec"],
                        "overall": res["overall"],
                        "domain_summary": res["domain_summary"],
                    }
                    for fam, res in fam_map.items()
                }
                for m_key, fam_map in ablation_results.items()
            },
        }
        payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        from rigging.filesystem.storage_path import StoragePath

        StoragePath(f"{args.s3_stage_prefix.rstrip('/')}/step4a_ablation_receipt.json").write_text(
            payload, encoding="utf-8"
        )
        print("=== STEP4A_ABLATION_RECEIPT_START ===")
        print(payload)
        print("=== STEP4A_ABLATION_RECEIPT_END ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
