"""Lightweight in-repo mdna2 evaluator for the marin-dna/evals-cds-ladder-v1 benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from marin_dna.evals.cds_ladder.metrics import (
    compute_diagnostic_slices,
)
from marin_dna.evals.cds_ladder.probes import (
    ProbeConfig,
    evaluate_probe_run,
    run_nested_cv_probes,
)
from marin_dna.evals.cds_ladder.schema import (
    DEFAULT_DATASET_REPO,
    MLM_CENTER_INDEX,
    ProbeFamily,
    assert_embeddings_finite,
    default_candidate_block_indices,
    encode_bf16_u16,
    slice_mlm_windows,
)
from marin_dna.models.bimamba_moe.tokenization import encode_dna

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedDataset:
    """In-memory handle to positions, pairs, and sequence table paths."""

    root_dir: Path
    positions: pl.DataFrame
    pairs: pl.DataFrame
    sequences_path: Path
    manifest: dict[str, Any] | None = None


def resolve_dataset_dir(
    dataset_repo_or_dir: str | Path = DEFAULT_DATASET_REPO,
    *,
    revision: str | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Resolve a local dataset directory or download required files from Hugging Face."""
    local_path = Path(dataset_repo_or_dir)
    if local_path.exists() and local_path.is_dir():
        return local_path

    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        repo_id=str(dataset_repo_or_dir),
        repo_type="dataset",
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        allow_patterns=[
            "positions.parquet",
            "pairs.parquet",
            "sequences.parquet",
            "manifest.json",
            "baselines/*/predictions.parquet",
        ],
    )
    return Path(downloaded)


def load_cds_ladder_dataset(
    dataset_repo_or_dir: str | Path = DEFAULT_DATASET_REPO,
    *,
    revision: str | None = None,
    cache_dir: Path | None = None,
) -> LoadedDataset:
    """Load positions, pairs, and manifest metadata from local dir or HF dataset repo."""
    root = resolve_dataset_dir(
        dataset_repo_or_dir, revision=revision, cache_dir=cache_dir
    )
    positions_path = root / "positions.parquet"
    pairs_path = root / "pairs.parquet"
    sequences_path = root / "sequences.parquet"
    for req in (positions_path, pairs_path, sequences_path):
        if not req.exists():
            raise FileNotFoundError(f"Required dataset file missing: {req}")

    positions = pl.read_parquet(positions_path)
    pairs = pl.read_parquet(pairs_path)
    manifest_path = root / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else None
    )
    return LoadedDataset(
        root_dir=root,
        positions=positions,
        pairs=pairs,
        sequences_path=sequences_path,
        manifest=manifest,
    )


def _encode_sequence_pair_batch(
    sequences_16383: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    fwd_rows = []
    rc_rows = []
    for seq in sequences_16383:
        seq_fwd, seq_rc = slice_mlm_windows(seq)
        fwd_rows.append(encode_dna(seq_fwd).input_ids)
        rc_rows.append(encode_dna(seq_rc).input_ids)
    return np.stack(fwd_rows, axis=0), np.stack(rc_rows, axis=0)


def extract_mdna2_embeddings(
    model: Any,
    sequences_16383: Sequence[str],
    *,
    block_indices: Sequence[int] | None = None,
    batch_size: int = 16,
    device: str = "cuda",
    store_dtype: np.dtype[Any] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Extract center-token (index 4096) fwd and 1-bp-shifted RC embeddings for mdna2.

    On CUDA, explicitly attaches ``BackendConfig(ssd=TRITON, moe=GROUPED_MM, conv=TRITON)``
    with BF16 autocast so inference runs at native H100 kernel speed.
    """
    import torch

    from marin_dna.backends.engine import BackendExecutionHooks
    from marin_dna.backends.ops import (
        BackendConfig,
        ConvBackendKind,
        MoeBackendKind,
        ReferenceBlockOps,
        SsdBackendKind,
        TritonGroupedBlockOps,
    )

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    torch_device = torch.device(device if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(torch_device)
    model = model.to(torch_device)
    model.eval()

    num_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    chosen_blocks = (
        list(block_indices)
        if block_indices is not None
        else default_candidate_block_indices(num_layers)
    )
    layer_names = [f"blocks.{idx}" for idx in chosen_blocks]

    if use_cuda:
        backend_cfg = BackendConfig(
            ssd=SsdBackendKind.TRITON,
            moe=MoeBackendKind.GROUPED_MM,
            conv=ConvBackendKind.TRITON,
        )
        block_ops: Any = TritonGroupedBlockOps(backend_cfg)
    else:
        block_ops = ReferenceBlockOps()
    exec_hooks = BackendExecutionHooks(block_ops, parallel_mesh=None)

    resolved_dtype = store_dtype if store_dtype is not None else np.dtype(np.uint16)
    n_total = len(sequences_16383)
    u_bufs = {
        lname: np.empty((n_total, hidden_size), dtype=resolved_dtype)
        for lname in layer_names
    }
    v_bufs = {
        lname: np.empty((n_total, hidden_size), dtype=resolved_dtype)
        for lname in layer_names
    }

    captured: dict[str, Any] = {}
    hook_handles = []

    def _make_hook(lname: str) -> Any:
        def _hook(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            captured[lname] = (
                hidden[:, MLM_CENTER_INDEX, :].detach().to(dtype=torch.float32).cpu()
            )

        return _hook

    for idx, lname in zip(chosen_blocks, layer_names, strict=True):
        handle = model.model.layers[idx].register_forward_hook(_make_hook(lname))
        hook_handles.append(handle)

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_cuda
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    t_extract = time.monotonic()
    log_every = max(batch_size, (n_total // 10 // max(batch_size, 1)) * batch_size)
    next_log = log_every
    try:
        with torch.inference_mode():
            for start in range(0, n_total, batch_size):
                end = min(n_total, start + batch_size)
                fwd_np, rc_np = _encode_sequence_pair_batch(sequences_16383[start:end])

                for ids_np, target_bufs in ((fwd_np, u_bufs), (rc_np, v_bufs)):
                    captured.clear()
                    ids_t = torch.from_numpy(ids_np).to(
                        device=torch_device, dtype=torch.long, non_blocking=True
                    )
                    with amp_ctx:
                        _ = model.model(ids_t, exec_hooks=exec_hooks)
                    for lname in layer_names:
                        vec_f32 = captured[lname].numpy()
                        if resolved_dtype == np.dtype(np.uint16):
                            target_bufs[lname][start:end] = encode_bf16_u16(
                                vec_f32, label=f"mdna2.{lname}"
                            )
                        else:
                            assert_embeddings_finite(vec_f32, label=f"mdna2.{lname}")
                            casted = vec_f32.astype(resolved_dtype, copy=False)
                            assert_embeddings_finite(
                                casted, label=f"mdna2.{lname}[cast]"
                            )
                            target_bufs[lname][start:end] = casted
                if end >= next_log or end == n_total:
                    elapsed = max(time.monotonic() - t_extract, 1e-6)
                    rate = end / elapsed
                    eta_min = (n_total - end) / max(rate, 1e-6) / 60.0
                    logger.info(
                        "[%s] Extracted %d/%d positions (%.1f%%, %.1f pos/s, ETA %.1fm)",
                        device,
                        end,
                        n_total,
                        100.0 * end / max(n_total, 1),
                        rate,
                        eta_min,
                    )
                    next_log = end + log_every
    finally:
        for h in hook_handles:
            h.remove()

    return {lname: (u_bufs[lname], v_bufs[lname]) for lname in layer_names}


def _align_sequences_to_positions(
    positions: pl.DataFrame,
    sequences_path: Path,
) -> list[str]:
    seq_df = pl.read_parquet(sequences_path, columns=["position_id", "sequence"])
    aligned = positions.select(["position_id"]).join(
        seq_df,
        on="position_id",
        how="left",
        maintain_order="left",
        validate="1:1",
    )
    if aligned["sequence"].null_count() > 0:
        missing = int(aligned["sequence"].null_count())
        raise ValueError(
            f"sequences.parquet is missing {missing} position_id entries required by positions.parquet"
        )
    return [str(s) for s in aligned["sequence"].to_list()]


def _save_embeddings_cache(
    cache_dir: Path,
    embeddings_by_layer: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta = {"layers": list(embeddings_by_layer.keys())}
    for lname, (u, v) in embeddings_by_layer.items():
        safe = lname.replace(".", "_")
        np.save(cache_dir / f"{safe}_u.npy", u)
        np.save(cache_dir / f"{safe}_v.npy", v)
    (cache_dir / "layers.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


def _load_embeddings_cache(
    cache_dir: Path,
) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    meta_path = cache_dir / "layers.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for lname in meta["layers"]:
        safe = lname.replace(".", "_")
        u_path = cache_dir / f"{safe}_u.npy"
        v_path = cache_dir / f"{safe}_v.npy"
        if not u_path.exists() or not v_path.exists():
            return None
        out[lname] = (np.load(u_path, mmap_mode="r"), np.load(v_path, mmap_mode="r"))
    return out


def _multi_gpu_extract_worker(
    rank: int,
    checkpoint_dir: str,
    seqs_shard: list[str],
    block_indices: list[int] | None,
    batch_size: int,
    out_dir: str,
) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    import torch

    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM

    torch.cuda.set_device(rank)
    dev = f"cuda:{rank}"
    model = BiMamba2MoeForMaskedLM.from_pretrained(checkpoint_dir)
    embs = extract_mdna2_embeddings(
        model,
        seqs_shard,
        block_indices=block_indices,
        batch_size=batch_size,
        device=dev,
    )
    del model
    shard_dir = Path(out_dir) / f"rank_{rank}"
    _save_embeddings_cache(shard_dir, embs)


def _extract_mdna2_embeddings_multi_gpu(
    checkpoint: str | Path,
    seqs: list[str],
    *,
    num_gpus: int,
    block_indices: Sequence[int] | None,
    batch_size: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    # Resolve HF repo once in parent so spawned workers read local cache without Hub contention.
    ckpt_str = str(checkpoint)
    if not Path(ckpt_str).exists():
        from huggingface_hub import snapshot_download

        ckpt_str = snapshot_download(repo_id=ckpt_str)

    n_total = len(seqs)
    n_workers = min(num_gpus, max(1, n_total))
    bounds = [
        (i * n_total // n_workers, (i + 1) * n_total // n_workers)
        for i in range(n_workers)
    ]
    ctx = multiprocessing.get_context("spawn")
    b_list = list(block_indices) if block_indices is not None else None
    with tempfile.TemporaryDirectory(prefix="mdna2_mgpu_embs_") as tmp_dir:
        procs = []
        try:
            for rank, (lo, hi) in enumerate(bounds):
                proc = ctx.Process(
                    target=_multi_gpu_extract_worker,
                    args=(rank, ckpt_str, seqs[lo:hi], b_list, batch_size, tmp_dir),
                )
                proc.start()
                procs.append(proc)

            failed: tuple[int, int] | None = None
            while True:
                for rank, proc in enumerate(procs):
                    rc = proc.exitcode
                    if rc is not None and rc != 0:
                        failed = (rank, rc)
                        break
                if failed is not None:
                    break
                if not any(proc.is_alive() for proc in procs):
                    break
                time.sleep(0.2)

            if failed is not None:
                for proc in procs:
                    if proc.is_alive():
                        proc.terminate()
                for proc in procs:
                    proc.join(timeout=5.0)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=2.0)
                raise RuntimeError(
                    f"Multi-GPU extraction worker rank={failed[0]} failed with exitcode={failed[1]}"
                )

            for rank, proc in enumerate(procs):
                proc.join()
                if proc.exitcode != 0:
                    raise RuntimeError(
                        f"Multi-GPU extraction worker rank={rank} failed with exitcode={proc.exitcode}"
                    )
        except BaseException:
            for proc in procs:
                if proc.is_alive():
                    proc.terminate()
            for proc in procs:
                proc.join(timeout=2.0)
            raise

        first_meta = json.loads(
            (Path(tmp_dir) / "rank_0" / "layers.json").read_text(encoding="utf-8")
        )
        layers: list[str] = list(first_meta["layers"])
        merged: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for lname in layers:
            safe = lname.replace(".", "_")
            u_parts = [
                np.load(Path(tmp_dir) / f"rank_{rank}" / f"{safe}_u.npy")
                for rank in range(n_workers)
            ]
            v_parts = [
                np.load(Path(tmp_dir) / f"rank_{rank}" / f"{safe}_v.npy")
                for rank in range(n_workers)
            ]
            merged[lname] = (
                np.concatenate(u_parts, axis=0),
                np.concatenate(v_parts, axis=0),
            )
        return merged


def evaluate_mdna2_checkpoint(
    checkpoint: str | Path,
    *,
    dataset_repo_or_dir: str | Path = DEFAULT_DATASET_REPO,
    output_dir: Path,
    model_name: str | None = None,
    probe_cfg: ProbeConfig | None = None,
    block_indices: Sequence[int] | None = None,
    batch_size: int = 16,
    device: str = "cuda",
    save_predictions: bool = True,
    embeddings_cache_dir: Path | None = None,
    dataset_revision: str | None = None,
) -> dict[str, Any]:
    """Evaluate any mdna2 HF checkpoint directly on marin-dna/evals-cds-ladder-v1."""
    from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM

    t0 = time.monotonic()
    cfg = probe_cfg or ProbeConfig(mlp_device=device)
    resolved_model_name = model_name or Path(str(checkpoint)).name
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_cds_ladder_dataset(dataset_repo_or_dir, revision=dataset_revision)

    embeddings_by_layer: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    if embeddings_cache_dir is not None:
        embeddings_by_layer = _load_embeddings_cache(embeddings_cache_dir)

    if embeddings_by_layer is None:
        seqs = _align_sequences_to_positions(dataset.positions, dataset.sequences_path)
        n_gpus = 0
        if device == "cuda":
            import torch

            if torch.cuda.is_available():
                n_gpus = int(torch.cuda.device_count())
        if n_gpus > 1 and len(seqs) >= n_gpus:
            logger.info(
                "Extracting embeddings for %d positions across %d CUDA GPUs from %s",
                len(seqs),
                n_gpus,
                checkpoint,
            )
            embeddings_by_layer = _extract_mdna2_embeddings_multi_gpu(
                checkpoint,
                seqs,
                num_gpus=n_gpus,
                block_indices=block_indices,
                batch_size=batch_size,
            )
        else:
            logger.info("Loading mdna2 checkpoint from %s", checkpoint)
            model = BiMamba2MoeForMaskedLM.from_pretrained(str(checkpoint))
            logger.info("Extracting embeddings for %d positions", len(seqs))
            embeddings_by_layer = extract_mdna2_embeddings(
                model,
                seqs,
                block_indices=block_indices,
                batch_size=batch_size,
                device=device,
            )
            del model
            if device.startswith("cuda"):
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if embeddings_cache_dir is not None:
            _save_embeddings_cache(embeddings_cache_dir, embeddings_by_layer)

    logger.info(
        "Running nested 5-fold CV probes (family=%s, layers=%s)",
        cfg.family,
        list(embeddings_by_layer.keys()),
    )
    probe_result = run_nested_cv_probes(
        dataset.positions,
        dataset.pairs,
        embeddings_by_layer,
        cfg=cfg,
    )
    metrics_df, rollups = evaluate_probe_run(
        dataset.positions,
        dataset.pairs,
        probe_result,
        model_name=resolved_model_name,
        probe_name=str(cfg.family),
    )
    diagnostics = compute_diagnostic_slices(
        dataset.positions,
        dataset.pairs,
        probe_result.predictions,
        metrics_df,
    )

    metrics_path = output_dir / "metrics.parquet"
    metrics_df.write_parquet(metrics_path, compression="zstd")

    predictions_path: Path | None = None
    if save_predictions:
        predictions_path = output_dir / "predictions.parquet"
        probe_result.predictions.write_parquet(predictions_path, compression="zstd")

    summary: dict[str, Any] = {
        "model": resolved_model_name,
        "checkpoint": str(checkpoint),
        "dataset": str(dataset_repo_or_dir),
        "probe_family": str(cfg.family),
        "consensus_layer": probe_result.consensus_layer,
        "selected_layers_by_fold": {
            str(k): v for k, v in sorted(probe_result.selected_layers_by_fold.items())
        },
        "selected_p2_layers_by_fold": {
            str(k): v
            for k, v in sorted(probe_result.selected_p2_layers_by_fold.items())
        },
        "selected_regs": probe_result.selected_regs,
        "p1_thresholds_by_fold_clade": {
            f"fold{k}:{c}": v
            for (k, c), v in sorted(probe_result.p1_thresholds_by_fold_clade.items())
        },
        "ladder_thresholds_by_fold_domain_task": {
            f"fold{k}:{d}:{t}": v
            for (k, d, t), v in sorted(
                probe_result.ladder_thresholds_by_fold_domain_task.items()
            )
        },
        "inner_layer_scores_by_fold": {
            str(k): v
            for k, v in sorted(probe_result.inner_layer_scores_by_fold.items())
        },
        "overall": rollups["overall"],
        "domain_summary": rollups["domain_summary"],
        "clade_summary": rollups["clade_summary"],
        "diagnostics": diagnostics,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "metrics_path": str(metrics_path),
        "predictions_path": str(predictions_path) if predictions_path else None,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Evaluate an mdna2 HF checkpoint on marin-dna/evals-cds-ladder-v1."
    )
    parser.add_argument(
        "--checkpoint", required=True, help="Local HF dir or HF repo ID"
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_REPO,
        help="Local dataset dir or HF dataset repo ID",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", default=None)
    parser.add_argument(
        "--probe-family",
        choices=[f.value for f in ProbeFamily],
        default=ProbeFamily.LOGREG.value,
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-predictions", action="store_true")
    parser.add_argument("--embeddings-cache-dir", type=Path, default=None)
    parser.add_argument("--dataset-revision", default=None)
    args = parser.parse_args(argv)

    summary = evaluate_mdna2_checkpoint(
        checkpoint=args.checkpoint,
        dataset_repo_or_dir=args.dataset,
        output_dir=args.output_dir,
        model_name=args.model_name,
        probe_cfg=ProbeConfig(
            family=ProbeFamily(args.probe_family),
            seed=args.seed,
            mlp_device=args.device,
        ),
        batch_size=args.batch_size,
        device=args.device,
        save_predictions=not args.skip_predictions,
        embeddings_cache_dir=args.embeddings_cache_dir,
        dataset_revision=args.dataset_revision,
    )
    print(json.dumps(summary["overall"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
