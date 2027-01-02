"""Evo 2 (1B-base, 7B-base 16kb & 8kb span control) embedding extractor and schmojo verifier."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from marin_dna.evals.cds_ladder.metrics import (
    EVO2_PAPER_EIGHT_SPECIES,
    compute_auroc,
    compute_diagnostic_slices,
)
from marin_dna.evals.cds_ladder.probes import (
    ProbeConfig,
    evaluate_probe_run,
    run_nested_cv_probes,
)
from marin_dna.evals.cds_ladder.schema import (
    CLM_HALF_SPAN_16KB,
    TaskId,
    assert_embeddings_finite,
    decode_bf16_u16,
    default_candidate_block_indices,
    encode_bf16_u16,
    slice_clm_windows,
)

logger = logging.getLogger(__name__)

EVO2_7B_NUM_LAYERS = 32
EVO2_1B_NUM_LAYERS = 25
SCHMOJO_REPO_ID = "schmojo/evo2-exon-classifier"
SCHMOJO_LAYER = "blocks.26"


def candidate_layers_for_evo2(model_variant: str) -> list[str]:
    """Return 50%, 75%, 87.5%, 100% block names (+ blocks.26 for Evo 2 7B-base)."""
    if "7b" in model_variant.lower():
        idxs = set(default_candidate_block_indices(EVO2_7B_NUM_LAYERS))
        idxs.add(26)
        return [f"blocks.{i}" for i in sorted(idxs)]
    idxs = set(default_candidate_block_indices(EVO2_1B_NUM_LAYERS))
    return [f"blocks.{i}" for i in sorted(idxs)]


def extract_evo2_endpoint_embeddings(
    evo2_model: Any,
    sequences_16383: Sequence[str],
    *,
    layer_names: Sequence[str],
    half_span: int = CLM_HALF_SPAN_16KB,
    batch_size: int = 8,
    device: str = "cuda",
    store_dtype: np.dtype[Any] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Extract endpoint [-1] embeddings for Evo 2 fwd and RC-right passes."""
    import torch

    resolved_dtype = store_dtype if store_dtype is not None else np.dtype(np.uint16)
    n_total = len(sequences_16383)
    if n_total == 0:
        return {
            lname: (
                np.empty((0, 0), dtype=resolved_dtype),
                np.empty((0, 0), dtype=resolved_dtype),
            )
            for lname in layer_names
        }
    u_bufs: dict[str, np.ndarray] = {}
    v_bufs: dict[str, np.ndarray] = {}
    tokenizer = evo2_model.tokenizer

    t_start = time.monotonic()
    next_log = 2000
    with torch.inference_mode():
        for start in range(0, n_total, batch_size):
            end = min(n_total, start + batch_size)
            fwd_seqs: list[str] = []
            rc_seqs: list[str] = []
            for seq in sequences_16383[start:end]:
                sf, sr = slice_clm_windows(seq, half_span=half_span)
                fwd_seqs.append(sf)
                rc_seqs.append(sr)

            for seq_batch, target_bufs in ((fwd_seqs, u_bufs), (rc_seqs, v_bufs)):
                tok_rows = [tokenizer.tokenize(s) for s in seq_batch]
                ids_t = torch.tensor(tok_rows, dtype=torch.long, device=device)
                _, embs = evo2_model(
                    ids_t,
                    return_embeddings=True,
                    layer_names=list(layer_names),
                )
                for lname in layer_names:
                    vec = embs[lname][:, -1, :].detach().float().cpu().numpy()
                    if lname not in target_bufs:
                        target_bufs[lname] = np.empty((n_total, vec.shape[1]), dtype=resolved_dtype)
                    if resolved_dtype == np.dtype(np.uint16):
                        target_bufs[lname][start:end] = encode_bf16_u16(vec, label=f"evo2.{lname}")
                    else:
                        assert_embeddings_finite(vec, label=f"evo2.{lname}")
                        casted = vec.astype(resolved_dtype, copy=False)
                        assert_embeddings_finite(casted, label=f"evo2.{lname}[cast]")
                        target_bufs[lname][start:end] = casted
            if end >= next_log or end == n_total:
                elapsed = max(time.monotonic() - t_start, 1e-6)
                rate = end / elapsed
                eta_min = (n_total - end) / max(rate, 1e-6) / 60.0
                print(
                    f"[evo2] {end}/{n_total} ({100.0 * end / n_total:.1f}%) "
                    f"rate={rate:.1f} pos/s ETA={eta_min:.1f}m",
                    flush=True,
                )
                next_log += 2000

    return {lname: (u_bufs[lname], v_bufs[lname]) for lname in layer_names}


def _load_schmojo_classifier(device: str) -> Any:
    """Load schmojo/evo2-exon-classifier across both transformers 4.x and 5.x."""
    from transformers import AutoConfig, AutoModel

    try:
        clf = AutoModel.from_pretrained(SCHMOJO_REPO_ID, trust_remote_code=True)
    except AttributeError:
        # transformers>=5 expects PreTrainedModel.all_tied_weights_keys during meta-device init;
        # instantiate the upstream Evo2ExonModel class directly and load model.safetensors strictly.
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        cfg = AutoConfig.from_pretrained(SCHMOJO_REPO_ID, trust_remote_code=True)
        class_ref = cfg.auto_map["AutoModel"]
        model_cls = get_class_from_dynamic_module(class_ref, SCHMOJO_REPO_ID)
        clf = model_cls(cfg)
        state = load_file(hf_hub_download(SCHMOJO_REPO_ID, "model.safetensors"))
        clf.load_state_dict(state, strict=True)
    return clf.to(device).eval()


def verify_schmojo_on_sample_positions(
    evo2_7b_model: Any,
    sample_positions_parquet: Path,
    *,
    device: str = "cuda",
    classifier: Any | None = None,
) -> dict[str, Any]:
    """Verify bit-exact exon_classifier.ipynb extraction geometry on 122-row samplePositions.tsv."""
    import torch

    df = pl.read_parquet(sample_positions_parquet)
    tokenizer = evo2_7b_model.tokenizer

    # Run ALL Evo 2 (vortex) forward passes BEFORE importing transformers, because
    # transformers probes flash_attn which re-registers flash_attn::_flash_attn_forward
    # and invalidates vortex.ops.attn_interface custom_op handles in the same process.
    feat_rows: list[torch.Tensor] = []
    with torch.inference_mode():
        for fwd_s, rev_s in zip(
            df["forward_seq"].to_list(), df["reverse_seq"].to_list(), strict=True
        ):
            f_ids = torch.tensor([tokenizer.tokenize(str(fwd_s))], dtype=torch.long, device=device)
            r_ids = torch.tensor([tokenizer.tokenize(str(rev_s))], dtype=torch.long, device=device)
            _, ef = evo2_7b_model(f_ids, return_embeddings=True, layer_names=[SCHMOJO_LAYER])
            _, er = evo2_7b_model(r_ids, return_embeddings=True, layer_names=[SCHMOJO_LAYER])
            feat = torch.cat(
                [ef[SCHMOJO_LAYER][:, -1, :].float(), er[SCHMOJO_LAYER][:, -1, :].float()],
                dim=-1,
            )
            feat_rows.append(feat.cpu())

    if classifier is not None:
        clf = classifier
    else:
        clf = _load_schmojo_classifier(device)

    scores: list[float] = []
    with torch.inference_mode():
        for feat_cpu in feat_rows:
            # schmojo/evo2-exon-classifier expects (B, seq_len, 8192) and returns {"logits": probs}
            # where probs ALREADY passed through nn.Sigmoid() inside Evo2ExonModel.forward().
            out = clf(feat_cpu.unsqueeze(1).to(device))
            raw = out["logits"] if isinstance(out, dict) else out
            prob = float(raw.reshape(-1)[0].item())
            scores.append(prob)

    y_true = df["label"].to_numpy().astype(np.int8)
    y_score = np.array(scores, dtype=np.float64)
    auroc = compute_auroc(y_score, y_true)
    acc05 = float(np.mean((y_score >= 0.5) == (y_true == 1)))
    return {
        "n_rows": int(df.height),
        "layer": SCHMOJO_LAYER,
        "classifier": SCHMOJO_REPO_ID,
        "auroc": auroc,
        "accuracy_at_0p5": acc05,
    }


def score_schmojo_on_p2_eight_species(
    positions: pl.DataFrame,
    blocks26_u: np.ndarray,
    blocks26_v: np.ndarray,
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    """Score pretrained schmojo/evo2-exon-classifier on Evo 2 7B P2 8-species slice."""
    import torch

    pos_idx = positions.with_row_index("_row_idx")
    p2_8 = pos_idx.filter(
        (pl.col("task_id") == TaskId.P2) & pl.col("species").is_in(list(EVO2_PAPER_EIGHT_SPECIES))
    )
    if p2_8.is_empty():
        return {"n_species": 0, "per_species": []}

    clf = _load_schmojo_classifier(device)

    idxs = p2_8["_row_idx"].to_numpy()
    u = decode_bf16_u16(blocks26_u[idxs])
    v = decode_bf16_u16(blocks26_v[idxs])
    is_plus = np.array([s == "+" for s in p2_8["feature_strand"].to_list()], dtype=bool)[:, None]
    x_gene = np.where(is_plus, np.concatenate([u, v], axis=1), np.concatenate([v, u], axis=1))

    probs_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for s in range(0, x_gene.shape[0], 4096):
            xb = torch.from_numpy(x_gene[s : s + 4096]).unsqueeze(1).to(device)
            out = clf(xb)
            raw = out["logits"] if isinstance(out, dict) else out
            probs_chunks.append(raw.reshape(-1).detach().float().cpu().numpy())
    probs = np.concatenate(probs_chunks, axis=0)
    y = (p2_8["role"] == "pos").to_numpy().astype(np.int8)

    per_species: list[dict[str, Any]] = []
    p2_with_score = p2_8.with_columns(pl.Series("score", probs), pl.Series("y", y))
    for sp, grp in p2_with_score.group_by("species", maintain_order=False):
        sp_name = str(sp[0]) if isinstance(sp, tuple) else str(sp)
        auc = compute_auroc(grp["score"].to_numpy(), grp["y"].to_numpy())
        per_species.append(
            {
                "species": sp_name,
                "source_split": str(grp["source_split"][0]),
                "n_positions": int(grp.height),
                "pos_auroc": auc,
            }
        )
    aucs = [r["pos_auroc"] for r in per_species if np.isfinite(r["pos_auroc"])]
    return {
        "n_species": len(per_species),
        "mean_auroc": float(np.mean(aucs)) if aucs else None,
        "per_species": sorted(per_species, key=lambda r: r["species"]),
    }


def evaluate_evo2_from_embeddings(
    *,
    positions: pl.DataFrame,
    pairs: pl.DataFrame,
    embeddings_by_layer: dict[str, tuple[np.ndarray, np.ndarray]],
    output_dir: Path,
    model_name: str,
    probe_cfg: ProbeConfig,
) -> dict[str, Any]:
    """Run shared nested 5-fold CV probes on Evo 2 embeddings and save standardized outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    probe_res = run_nested_cv_probes(positions, pairs, embeddings_by_layer, cfg=probe_cfg)
    metrics_df, rollups = evaluate_probe_run(
        positions,
        pairs,
        probe_res,
        model_name=model_name,
        probe_name=str(probe_cfg.family),
    )
    diagnostics = compute_diagnostic_slices(positions, pairs, probe_res.predictions, metrics_df)
    probe_res.predictions.write_parquet(output_dir / "predictions.parquet", compression="zstd")
    metrics_df.write_parquet(output_dir / "metrics.parquet", compression="zstd")
    summary = {
        "model": model_name,
        "probe_family": str(probe_cfg.family),
        "consensus_layer": probe_res.consensus_layer,
        "selected_layers_by_fold": {
            str(k): v for k, v in sorted(probe_res.selected_layers_by_fold.items())
        },
        "selected_p2_layers_by_fold": {
            str(k): v for k, v in sorted(probe_res.selected_p2_layers_by_fold.items())
        },
        "overall": rollups["overall"],
        "domain_summary": rollups["domain_summary"],
        "clade_summary": rollups["clade_summary"],
        "diagnostics": diagnostics,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def filter_positions_for_8kb_control(positions: pl.DataFrame) -> pl.DataFrame:
    """Restrict Evo 2 7B 8 kb span-matched control to P1 and L4-L6 per Dropdown 4."""
    return positions.filter(pl.col("task_id").is_in([TaskId.P1, TaskId.L4, TaskId.L5, TaskId.L6]))
