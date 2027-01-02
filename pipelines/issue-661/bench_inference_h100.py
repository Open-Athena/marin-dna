"""Pure GPU forward-pass inference throughput microbenchmark for Bi-Mamba-2 MoE on 1x H100."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import replace

import torch

from marin_dna.backends.engine import BackendExecutionHooks
from marin_dna.backends.ops import (
    BackendConfig,
    ConvBackendKind,
    MoeBackendKind,
    SsdBackendKind,
    TritonGroupedBlockOps,
)
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.flops import compute_flops, count_parameters
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic

SEQ_LEN = 8192
WARMUP_ITERS = 4
TIMED_ITERS = 12

DEFAULT_WIDTHS = [256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1152, 1280]
DEEPER_POINTS = [(640, 8), (768, 10), (896, 11), (1024, 13), (1152, 14)]


def bench_model(d: int, L: int, rule_tag: str) -> dict:
    h = ScalingHeuristic()
    rec = h.recommend(hidden_size=d, tokens=100_000_000_000)
    spec = replace(rec.model_spec, num_hidden_layers=L)
    fb = compute_flops(spec)
    pc = count_parameters(spec)

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    hf_cfg = BiMamba2MoeConfig.from_spec(spec)
    model = BiMamba2MoeForMaskedLM(hf_cfg).to(device="cuda", dtype=torch.bfloat16).eval()

    backend_cfg = BackendConfig(
        ssd=SsdBackendKind.TRITON,
        moe=MoeBackendKind.GROUPED_MM,
        conv=ConvBackendKind.TRITON,
        activation_checkpointing=False,
    )
    exec_hooks = BackendExecutionHooks(TritonGroupedBlockOps(backend_cfg), parallel_mesh=None)

    # Cap B so B * SEQ_LEN * 4 * d < 2^31 (avoids int32 overflow in grouped_mm routing gather)
    batch_grid = [b for b in [8, 16, 32, 64] if b * SEQ_LEN * 4 * d < (1 << 31)]

    per_batch = []
    routing_check = None
    for bs in batch_grid:
        try:
            x = torch.randint(4, 8, (bs, SEQ_LEN), device="cuda", dtype=torch.long)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(WARMUP_ITERS):
                    out = model(x, exec_hooks=exec_hooks)
                if routing_check is None and hasattr(out, "moe_stats") and out.moe_stats:
                    st0 = out.moe_stats[0]
                    ec = st0.expert_counts.float()
                    mean_c = float(ec.mean().item())
                    routing_check = {
                        "active_experts_layer0": int((ec > 0).sum().item()),
                        "max_load_ratio_layer0": round(float(ec.max().item()) / max(mean_c, 1e-6), 3),
                    }
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                t0.record()
                for _ in range(TIMED_ITERS):
                    _ = model(x, exec_hooks=exec_hooks)
                t1.record()
                torch.cuda.synchronize()
                ms_per_iter = t0.elapsed_time(t1) / TIMED_ITERS
                tok_per_s = (bs * SEQ_LEN) / (ms_per_iter / 1000.0)
                hbm_gb = torch.cuda.max_memory_allocated() / (1024**3)
                per_batch.append({
                    "batch_size": bs,
                    "ms_per_iter": round(ms_per_iter, 3),
                    "tok_per_s": round(tok_per_s, 1),
                    "peak_hbm_gb": round(hbm_gb, 2),
                })
            del x, out
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            break

    best = max(per_batch, key=lambda r: r["tok_per_s"])
    bs_best = best["batch_size"]
    x = torch.randint(4, 8, (bs_best, SEQ_LEN), device="cuda", dtype=torch.long)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            _ = model.model(x, exec_hooks=exec_hooks)
        torch.cuda.synchronize()
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        for _ in range(TIMED_ITERS):
            _ = model.model(x, exec_hooks=exec_hooks)
        t1.record()
        torch.cuda.synchronize()
        ms_bb = t0.elapsed_time(t1) / TIMED_ITERS
        tok_s_bb = (bs_best * SEQ_LEN) / (ms_bb / 1000.0)
    del x, model, exec_hooks
    gc.collect()
    torch.cuda.empty_cache()

    row = {
        "rule": rule_tag,
        "hidden_size": d,
        "num_hidden_layers": L,
        "d_over_l": round(d / L, 3),
        "total_params": int(pc.total_params),
        "active_params": int(pc.active_params),
        "train_flops_per_token": float(fb.train_flops_per_token),
        "forward_flops_per_token": float(fb.train_flops_per_token / 3.0),
        "best_batch_size": bs_best,
        "peak_full_tok_per_s": best["tok_per_s"],
        "peak_backbone_tok_per_s": round(tok_s_bb, 1),
        "peak_hbm_gb": best["peak_hbm_gb"],
        "routing_check": routing_check,
        "per_batch": per_batch,
    }
    print(
        f"[{rule_tag:7s}] d={d:4d} L={L:2d} (d/L={d/L:5.1f}) | "
        f"tot={pc.total_params/1e9:5.2f}B act={pc.active_params/1e6:5.1f}M | "
        f"peak full={best['tok_per_s']/1e3:7.1f}k tok/s (bb={tok_s_bb/1e3:7.1f}k) @ B={bs_best:2d} ({best['peak_hbm_gb']:4.1f} GB) | "
        f"routing={routing_check}",
        flush=True,
    )
    return row


def main() -> None:
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Benchmarking pure GPU forward pass on {gpu_name} (seq_len={SEQ_LEN}, bf16+Triton+grouped_mm)", flush=True)
    h = ScalingHeuristic()
    results = []
    for d in DEFAULT_WIDTHS:
        L = h.recommend(hidden_size=d, tokens=100_000_000_000).model_spec.num_hidden_layers
        results.append(bench_model(d, L, "default"))
    for d, L in DEEPER_POINTS:
        results.append(bench_model(d, L, "dl80"))

    payload = {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "seq_len": SEQ_LEN,
        "dtype": "bfloat16_weights_fp32_lm_head",
        "backends": {"ssd": "triton", "moe": "grouped_mm", "conv": "triton"},
        "warmup_iters": WARMUP_ITERS,
        "timed_iters": TIMED_ITERS,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": results,
    }
    out_uri = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp661/inference_bench_h100_v2.json"
    from rigging.filesystem.storage_path import StoragePath
    StoragePath(out_uri).write_text(json.dumps(payload, indent=2) + "\n")
    print(f"UPLOADED_OK: {out_uri}", flush=True)


if __name__ == "__main__":
    main()
