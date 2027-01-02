"""Pinned GENERanno-prok-0.5b (8,192 bp, overlap 512 bp) raw tiled probability inference.

Matches GenerTeam/GENERanno commit 29a93db37ec8b9a44e41502de5dbb4e5cf630830
(`src/tasks/downstream/cds_annotation.py::process_sequences_on_gpu`) using the
prokaryote preset (`context_length=8192`, `overlap_length=512`) and extracting
continuous raw softmax probabilities `P(CDS | strand)` before heuristic stair
refinement (`--no_postprocess`).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import polars as pl
import torch

logger = logging.getLogger(__name__)

GENERANNO_PROK_MODEL_ID = "GenerTeam/GENERanno-prokaryote-0.5b-cds-annotator"
GENERANNO_PROK_CONTEXT_TOKENS = 8_192
GENERANNO_PROK_OVERLAP_TOKENS = 512


def load_generanno_prok_model(
    model_id: str = GENERANNO_PROK_MODEL_ID,
    device: str = "cuda",
    dtype: str = "bfloat16",
) -> tuple[Any, Any]:
    """Load GENERanno-prok-0.5b via AutoModelForTokenClassification (trust_remote_code=True)."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForTokenClassification.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
    )
    model.eval()
    model.to(device)
    return model, tokenizer


def _build_generanno_windows(
    seq: str,
    max_char_length: int,
    overlap_char_length: int,
    tokenizer_k: int,
) -> list[tuple[int, str]]:
    """Replicate exact chunk start positions from pinned cds_annotation.py."""
    windows: list[tuple[int, str]] = []
    if len(seq) < tokenizer_k:
        return windows

    if len(seq) < max_char_length:
        trim_len = (len(seq) // tokenizer_k) * tokenizer_k
        windows.append((0, seq[:trim_len]))
        rem = len(seq) % tokenizer_k
        if rem != 0:
            windows.append((rem, seq[rem:]))
        return windows

    seq_work = seq
    while True:
        chrs = seq_work[:max_char_length]
        start_pos = len(seq) - len(seq_work)
        windows.append((start_pos, chrs))
        if len(chrs) == len(seq_work):
            break
        if len(seq_work) - max_char_length + overlap_char_length < max_char_length:
            seq_work = seq_work[-max_char_length:]
        else:
            seq_work = seq_work[max_char_length - overlap_char_length :]
    return windows


def tile_sequence_probabilities_generanno(
    model: Any,
    tokenizer: Any,
    sequence: str,
    *,
    context_tokens: int = GENERANNO_PROK_CONTEXT_TOKENS,
    overlap_tokens: int = GENERANNO_PROK_OVERLAP_TOKENS,
    batch_size: int = 8,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Tile a prokaryotic replicon with exact GENERanno-prok overlap averaging.

    Returns raw continuous softmax probabilities ``(p_plus, p_minus)`` of shape ``(L,)``.
    """
    seq = sequence.upper()
    seq_len = len(seq)
    if seq_len == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    tokenizer_k = int(getattr(tokenizer, "k", 1) or 1)
    model_cfg = getattr(model, "config", None)
    if model_cfg is not None and getattr(model_cfg, "k", None) is not None:
        cfg_k = int(model_cfg.k)
        if cfg_k != tokenizer_k:
            raise ValueError(f"GENERanno config.k={cfg_k} != tokenizer.k={tokenizer_k}")
    num_heads = int(getattr(model, "num_prediction_heads", 2) or 2)
    if num_heads != 2:
        raise ValueError(f"Expected num_prediction_heads=2 for GENERanno-prok, got {num_heads}")
    pad_id = int(tokenizer.pad_token_id)

    max_char_len = context_tokens * tokenizer_k
    overlap_char_len = overlap_tokens * tokenizer_k
    windows = _build_generanno_windows(seq, max_char_len, overlap_char_len, tokenizer_k)
    if not windows:
        return np.zeros(seq_len, dtype=np.float32), np.zeros(seq_len, dtype=np.float32)

    sum_plus = np.zeros(seq_len, dtype=np.float64)
    sum_minus = np.zeros(seq_len, dtype=np.float64)
    counts = np.zeros(seq_len, dtype=np.float64)

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.startswith("cuda") and torch.cuda.is_available()
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )
    with torch.inference_mode():
        for b_start in range(0, len(windows), batch_size):
            batch_wins = windows[b_start : b_start + batch_size]
            seq_chunks: list[list[int]] = []
            seq_masks: list[list[int]] = []
            max_tok_in_batch = 0
            for _, chrs in batch_wins:
                ids = tokenizer(chrs, add_special_tokens=False)["input_ids"]
                seq_chunks.append(ids)
                seq_masks.append([1] * len(ids))
                max_tok_in_batch = max(max_tok_in_batch, len(ids))

            # Pad to context_tokens (or max_tok_in_batch for short test mocks).
            pad_target = (
                max(max_tok_in_batch, context_tokens)
                if seq_len >= max_char_len
                else max_tok_in_batch
            )
            for idx in range(len(seq_chunks)):
                pad_len = pad_target - len(seq_chunks[idx])
                if pad_len > 0:
                    seq_chunks[idx] = seq_chunks[idx] + [pad_id] * pad_len
                    seq_masks[idx] = seq_masks[idx] + [0] * pad_len

            inp = torch.tensor(seq_chunks, dtype=torch.long, device=device)
            att = torch.tensor(seq_masks, dtype=torch.long, device=device)
            with amp_ctx:
                logits = model(input_ids=inp, attention_mask=att).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu()

            for i, (start_pos, chrs) in enumerate(batch_wins):
                valid_len = int(att[i].sum().item()) * tokenizer_k
                total_pred_len = valid_len * num_heads
                # Contract verified against GenerTeam/GENERanno-prokaryote-0.5b-cds-annotator
                # modeling_generanno.py: per sample i, logits packs head 0 at [0 : valid_len] and
                # head 1 at [valid_len : 2 * valid_len] with -inf trailing padding beyond 2 * valid_len.
                if probs.ndim == 3 and probs.shape[1] >= total_pred_len:
                    chunk_probs = probs[i, :total_pred_len].view(num_heads, valid_len, -1)
                    p_plus_chunk = chunk_probs[0, : len(chrs), 1].numpy()
                    p_minus_chunk = chunk_probs[1, : len(chrs), 1].numpy()
                    if len(p_plus_chunk) != len(chrs) or len(p_minus_chunk) != len(chrs):
                        raise RuntimeError(
                            f"GENERanno chunk length mismatch: got {len(p_plus_chunk)} vs {len(chrs)}"
                        )
                else:
                    raise RuntimeError(
                        f"Unexpected GENERanno-prok probs shape {tuple(probs.shape)} for "
                        f"valid_len={valid_len}, num_heads={num_heads}"
                    )
                end_pos = start_pos + len(chrs)
                sum_plus[start_pos:end_pos] += p_plus_chunk
                sum_minus[start_pos:end_pos] += p_minus_chunk
                counts[start_pos:end_pos] += 1.0

    counts = np.maximum(counts, 1.0)
    return (sum_plus / counts).astype(np.float32), (sum_minus / counts).astype(np.float32)


def run_generanno_prok_for_genome(
    *,
    seqs_by_contig: dict[str, str],
    positions: pl.DataFrame,
    model: Any,
    tokenizer: Any,
    batch_size: int = 8,
    device: str = "cuda",
) -> pl.DataFrame:
    """Run raw tiled GENERanno-prok-0.5b inference across one prokaryote's replicons."""
    out_pids: list[str] = []
    out_pp: list[float] = []
    out_pm: list[float] = []

    for seq_id, grp in positions.group_by("seq_id", maintain_order=False):
        cid = str(seq_id[0]) if isinstance(seq_id, tuple) else str(seq_id)
        p_plus_arr, p_minus_arr = tile_sequence_probabilities_generanno(
            model,
            tokenizer,
            seqs_by_contig[cid],
            batch_size=batch_size,
            device=device,
        )
        for pid, pos0 in zip(
            grp["position_id"].to_list(),
            grp["pos_0based"].to_list(),
            strict=True,
        ):
            out_pids.append(str(pid))
            out_pp.append(float(p_plus_arr[int(pos0)]))
            out_pm.append(float(p_minus_arr[int(pos0)]))

    return pl.DataFrame(
        {
            "position_id": pl.Series("position_id", out_pids, dtype=pl.String),
            "p_plus": pl.Series("p_plus", out_pp, dtype=pl.Float32),
            "p_minus": pl.Series("p_minus", out_pm, dtype=pl.Float32),
        }
    )
