"""Score paired alleles with native Evo 2 and write row-aligned strand scores.

Windowing, likelihoods and pooling follow the MarinDNA Evo 2 scorer at 75a66669.
The caller supplies a local variant table and checkpoint in its Evo 2 runtime.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from marin_dna.data.dna import complement_base, reverse_complement
from pyfaidx import Fasta
from tqdm import tqdm


def fwd_rc_average(
    strand_embs: list[np.ndarray], out_dtype: np.typing.DTypeLike = np.float32
) -> np.ndarray:
    """Average strands in float32 before casting the pooled embeddings."""
    assert strand_embs, "need at least one strand's embeddings to average"
    acc = np.zeros_like(strand_embs[0], dtype=np.float32)
    for e in strand_embs:
        acc += np.asarray(e, dtype=np.float32)
    acc /= len(strand_embs)
    out = acc.astype(out_dtype)
    assert np.isfinite(out).all(), (
        f"non-finite pooled embedding after {np.dtype(out_dtype).name} cast — the "
        f"fp32 mean exceeded the storage dtype's range or was non-finite upstream"
    )
    return out


def _get_variant_window(
    fa: Fasta,
    chrom: str,
    pos: int,
    ref: str,
    alt: str,
    window_size: int,
    strand: Literal["+", "-"],
) -> tuple[str, int, str]:
    """Convert the 1-based variant position to a centered, padded strand window."""
    if ref not in {"A", "C", "G", "T"} or alt not in {"A", "C", "G", "T"} or ref == alt:
        raise ValueError(f"Expected distinct A/C/G/T alleles at {chrom}:{pos}")
    if not 1 <= pos <= len(fa[chrom]):
        raise ValueError(f"Position outside the reference chromosome: {chrom}:{pos}")
    var_idx = pos - 1
    left = window_size // 2
    start = var_idx - left
    end = start + window_size
    if start < 0 or end > len(fa[chrom]):
        slc = str(fa[chrom][max(0, start) : min(end, len(fa[chrom]))]).upper()
        if start < 0:
            slc = "N" * (-start) + slc
        if end > len(fa[chrom]):
            slc = slc + "N" * (end - len(fa[chrom]))
        seq = slc
    else:
        seq = str(fa[chrom][start:end]).upper()
    assert len(seq) == window_size

    if seq[left] != ref:
        raise ValueError(
            f"Reference mismatch at {chrom}:{pos}: expected {ref}, found {seq[left]}"
        )
    if strand == "+":
        return seq, left, alt
    return reverse_complement(seq), window_size - 1 - left, complement_base(alt)


def _compute_evo2_kernel(
    evo2_model: Any,
    input_ids: torch.Tensor,  # [B, L]
    alt_token_id: torch.Tensor,  # [B]
    *,
    var_pos: int,
    nuc_token_ids: torch.Tensor,  # [4]
    return_embeddings: bool = False,
    emb_layer: str | None = None,
) -> torch.Tensor:
    """Score ref and alt in one forward pass and optionally pool their hidden states."""
    B, L = input_ids.shape
    p = var_pos
    assert 0 < p < L - 1, f"var_pos={p} outside (0, L={L}-1)"

    alt_seq = torch.cat(
        [input_ids[:, :p], alt_token_id.unsqueeze(-1), input_ids[:, p + 1 :]], dim=-1
    )
    combined = torch.cat([input_ids, alt_seq], dim=0)  # [2B, L]

    with torch.inference_mode():
        if return_embeddings:
            assert emb_layer is not None, "emb_layer required when return_embeddings"
            outputs, emb = evo2_model(
                combined, return_embeddings=True, layer_names=[emb_layer]
            )
            hidden = emb[emb_layer]  # [2B, L, D]
        else:
            outputs, _ = evo2_model(combined)
            hidden = None
    logits = outputs[0]  # [2B, L, V]

    log_p_nuc = F.log_softmax(logits[..., nuc_token_ids].float(), dim=-1)  # [2B, L, 4]
    log_p_nuc = log_p_nuc.view(2, B, L, 4)  # [ref/alt, B, L, 4]

    log_p_at_var = log_p_nuc[0, :, p - 1]  # [B, 4]
    ref_idx = (input_ids[:, p].unsqueeze(-1) == nuc_token_ids).int().argmax(-1)  # [B]
    alt_idx = (alt_token_id.unsqueeze(-1) == nuc_token_ids).int().argmax(-1)  # [B]
    llr_at_var = log_p_at_var.gather(-1, alt_idx.unsqueeze(-1)).squeeze(
        -1
    ) - log_p_at_var.gather(-1, ref_idx.unsqueeze(-1)).squeeze(-1)  # [B]

    log_p_ref_ds = log_p_nuc[0, :, p : L - 1]  # [B, L-1-p, 4]
    log_p_alt_ds = log_p_nuc[1, :, p : L - 1]  # [B, L-1-p, 4]
    targets = input_ids[:, p + 1 :]  # [B, L-1-p]
    target_idx = (targets.unsqueeze(-1) == nuc_token_ids).int().argmax(-1)  # [B, L-1-p]
    target_idx_e = target_idx.unsqueeze(-1)
    llr_downstream = (
        log_p_alt_ds.gather(-1, target_idx_e).squeeze(-1)
        - log_p_ref_ds.gather(-1, target_idx_e).squeeze(-1)
    ).sum(dim=-1)  # [B]
    llr = llr_at_var + llr_downstream

    log_m = torch.logaddexp(log_p_ref_ds, log_p_alt_ds) - math.log(2.0)
    p_ref = log_p_ref_ds.exp()
    p_alt = log_p_alt_ds.exp()
    kl_ref = (p_ref * (log_p_ref_ds - log_m)).sum(dim=-1)  # [B, L-1-p]
    kl_alt = (p_alt * (log_p_alt_ds - log_m)).sum(dim=-1)
    jsd_mean = (0.5 * (kl_ref + kl_alt)).mean(dim=-1)  # [B]

    scores = torch.stack([llr, jsd_mean], dim=1)  # [B, 2]
    if not return_embeddings:
        return scores

    assert hidden is not None
    assert hidden.shape[:2] == (2 * B, L), (
        f"hidden {tuple(hidden.shape)} != expected (2B={2 * B}, L={L}, D); "
        f"emb_layer={emb_layer!r} captured an unexpected shape"
    )
    d = hidden.shape[-1]
    pooled = hidden.reshape(2, B, L, d).sum(dim=2, dtype=torch.float32) / L  # [2, B, D]
    emb_ref = pooled[0]  # [B, D]
    emb_alt = pooled[1]  # [B, D]
    return torch.cat([scores.float(), emb_ref, emb_alt], dim=1)  # [B, 2 + 2D]


def _build_token_arrays(
    df: pd.DataFrame,
    fa: Fasta,
    tokenizer: Any,
    window_size: int,
    strand: Literal["+", "-"],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Tokenize aligned windows and return the alternate token and variant offset."""
    n = len(df)
    input_ids = np.empty((n, window_size), dtype=np.int64)
    alt_token_ids = np.empty(n, dtype=np.int64)
    var_pos_canonical: int | None = None
    nuc_id = {b: int(tokenizer.tokenize(b)[0]) for b in "ACGT"}
    chroms = df["chrom"].to_numpy()
    positions = df["pos"].to_numpy()
    refs = df["ref"].to_numpy()
    alts = df["alt"].to_numpy()
    for i in range(n):
        if not isinstance(positions[i], Integral) or isinstance(
            positions[i], (bool, np.bool_)
        ):
            raise TypeError(f"Expected an integer position, got {positions[i]!r}")
        seq, var_pos, alt_in_window = _get_variant_window(
            fa,
            str(chroms[i]),
            int(positions[i]),
            refs[i],
            alts[i],
            window_size,
            strand,
        )
        if var_pos_canonical is None:
            var_pos_canonical = var_pos
        else:
            assert var_pos == var_pos_canonical, "var_pos drifted across rows"
        tokens = list(map(int, tokenizer.tokenize(seq)))
        assert len(tokens) == window_size, (
            f"tokenizer emitted {len(tokens)} tokens for {window_size}-bp window"
        )
        input_ids[i] = tokens
        alt_token_ids[i] = nuc_id[alt_in_window]
    assert var_pos_canonical is not None
    return input_ids, alt_token_ids, var_pos_canonical


def compute_evo2_bundle(
    model_name: str,
    df: pd.DataFrame,  # cols: chrom, pos, ref, alt
    genome_path: str | Path,
    window_size: int = 8192,
    batch_size: int = 16,
    rc_avg: bool = True,
    return_embeddings: bool = False,
    emb_layer: str = "norm",
    emb_dtype: str = "float32",
    *,
    checkpoint: Path | None = None,
    timings: Path | None = None,
) -> pd.DataFrame:
    """Return strand-specific and averaged scores in input order, optionally with allele embeddings."""
    from evo2 import Evo2

    assert rc_avg or not return_embeddings, (
        "return_embeddings=True requires rc_avg=True — the stored embedding is the "
        "FWD+RC average; a forward-only embedding would be silently mislabeled"
    )
    assert emb_dtype in ("float16", "float32"), (
        f"emb_dtype must be 'float16' or 'float32', got {emb_dtype!r}"
    )

    if df.empty or batch_size <= 0 or window_size < 4:
        raise ValueError(
            "Expected variants, a positive batch size and a window of at least four bases"
        )
    if timings is not None:
        timings.mkdir(parents=True, exist_ok=True)
    fa = Fasta(str(genome_path))
    evo2 = (
        Evo2(model_name)
        if checkpoint is None
        else Evo2(model_name, local_path=str(checkpoint))
    )
    tokenizer = evo2.tokenizer
    try:
        device = next(evo2.model.parameters()).device
    except (StopIteration, AttributeError):
        device = torch.device("cuda:0")

    if return_embeddings:
        available = {name for name, _ in evo2.model.named_modules()}
        assert emb_layer in available, (
            f"emb_layer={emb_layer!r} is not a module in evo2.model; "
            f"final-stack candidates: "
            f"{sorted(n for n in available if 'norm' in n or n.endswith('unembed'))} "
            f"(blocks: {sum(1 for n in available if n.startswith('blocks.') and n.count('.') == 1)})"
        )
        print(f"[evo2] return_embeddings=True, emb_layer={emb_layer!r}", flush=True)

    nuc_token_ids = torch.tensor(
        [int(tokenizer.tokenize(b)[0]) for b in "ACGT"], dtype=torch.long, device=device
    )

    n = len(df)
    strands: tuple[Literal["+", "-"], ...] = ("+", "-") if rc_avg else ("+",)
    per_strand: dict[str, np.ndarray] = {}
    for strand in strands:
        print(f"[evo2] strand={strand}: tokenizing {n} variants...", flush=True)
        input_ids_np, alt_token_ids_np, var_pos = _build_token_arrays(
            df, fa, tokenizer, window_size, strand
        )
        input_ids = torch.from_numpy(input_ids_np).to(device)
        alt_token_ids = torch.from_numpy(alt_token_ids_np).to(device)
        print(
            f"[evo2] strand={strand}: var_pos={var_pos}, "
            f"running inference (bs={batch_size}, {n} variants)...",
            flush=True,
        )
        strand_out: np.ndarray | None = None  # allocated on the first batch (width W)
        batch_starts = list(range(0, n, batch_size))
        elapsed = []
        if timings is not None:
            batch_starts.insert(0, 0)  # One warmup batch before each timed strand.
        for step, i in enumerate(
            tqdm(batch_starts, desc=f"strand={strand}", unit="batch")
        ):
            if timings is not None:
                if step == 1:
                    torch.cuda.synchronize(device)
                    strand_start = time.perf_counter()
                batch_start = time.perf_counter()
            batch_ids = input_ids[i : i + batch_size]
            batch_alt = alt_token_ids[i : i + batch_size]
            bundle = _compute_evo2_kernel(
                evo2,
                batch_ids,
                batch_alt,
                var_pos=var_pos,
                nuc_token_ids=nuc_token_ids,
                return_embeddings=return_embeddings,
                emb_layer=emb_layer if return_embeddings else None,
            )
            bundle_np = bundle.detach().cpu().numpy()
            if strand_out is None:
                strand_out = np.zeros((n, bundle_np.shape[1]), dtype=np.float64)
            strand_out[i : i + batch_size] = bundle_np
            if timings is not None:
                elapsed.append((len(batch_ids), time.perf_counter() - batch_start))
        if timings is not None:
            torch.cuda.synchronize(device)
            record = {
                "seconds": time.perf_counter() - strand_start,
                "warmup_seconds": elapsed[0][1],
                "batches": elapsed[1:],
                "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            }
            (timings / f"strand-{strand}.json").write_text(json.dumps(record))
        assert strand_out is not None, "empty df — no batches ran"
        per_strand[strand] = strand_out

    def _expand(out_arr: np.ndarray, suffix: str) -> dict[str, np.ndarray]:
        llr_ = out_arr[:, 0]
        jsd_ = out_arr[:, 1]
        assert np.isfinite(llr_).all(), f"non-finite LLR{suffix}"
        assert np.isfinite(jsd_).all() and (jsd_ >= 0).all(), (
            f"non-finite or negative JSD{suffix}"
        )
        return {
            f"llr{suffix}": llr_,
            f"minus_llr{suffix}": -llr_,
            f"abs_llr{suffix}": np.abs(llr_),
            f"next_token_jsd_mean{suffix}": jsd_,
        }

    cols: dict[str, object] = {}
    if rc_avg:
        avg = (per_strand["+"] + per_strand["-"]) / 2
        cols.update(_expand(avg, suffix=""))
        cols.update(_expand(per_strand["+"], suffix="_fwd"))
        cols.update(_expand(per_strand["-"], suffix="_rev"))
    else:
        cols.update(_expand(per_strand["+"], suffix=""))

    if return_embeddings:
        width = per_strand["+"].shape[1]
        d = (width - 2) // 2
        assert width == 2 + 2 * d, (
            f"score-bundle width {width} != 2 + 2*D; embeddings mis-sized"
        )
        avg_emb = fwd_rc_average(
            [per_strand[s][:, 2:] for s in strands], out_dtype=np.dtype(emb_dtype)
        )  # [N, 2D]
        cols["emb_ref"] = list(avg_emb[:, :d])
        cols["emb_alt"] = list(avg_emb[:, d:])
    return pd.DataFrame(cols)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        type=Path,
        required=True,
        help="Parquet with chrom, pos (1-based), ref, alt",
    )
    parser.add_argument(
        "--reference", type=Path, required=True, help="Indexed reference FASTA"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--window-size", type=int, default=8192)
    parser.add_argument(
        "--embeddings",
        action="store_true",
        help="Include float32 pooled ref and alt embeddings",
    )
    parser.add_argument(
        "--timings",
        type=Path,
        help="Warm up each strand and save per-batch and strand timings",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = {
        path.resolve() for path in (args.variants, args.checkpoint, args.reference)
    }
    destinations = [args.output]
    if args.timings:
        destinations.extend(args.timings / f"strand-{strand}.json" for strand in "+-")
    if len({p.resolve() for p in destinations} - inputs) != len(destinations):
        parser.error("Use separate paths for inputs, scores and timings")
    variants = pd.read_parquet(args.variants)
    scores = compute_evo2_bundle(
        args.model,
        variants,
        args.reference,
        args.window_size,
        args.batch_size,
        return_embeddings=args.embeddings,
        checkpoint=args.checkpoint,
        timings=args.timings,
    )
    if not scores.columns.intersection(variants.columns).empty:
        raise ValueError("Input already contains output score columns")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "scores.parquet"
        pd.concat([variants.reset_index(drop=True), scores], axis=1).to_parquet(
            staged, index=False
        )
        staged.replace(args.output)


if __name__ == "__main__":
    main()
