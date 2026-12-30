"""Fast local unit tests for the Issue #657 benchmark, parity, analysis, and plotting suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from quarter_octave_bench.analysis import analyze_results
from quarter_octave_bench.parity import (
    PARITY_CASES,
    build_parity_model_spec,
    compare_tensor_maps_distributed,
    evaluate_parity_thresholds,
    make_deterministic_batch,
)
from quarter_octave_bench.plots import build_results_figure
from quarter_octave_bench.runner import (
    build_train_run_config,
    extract_compact_steps,
    summarize_steady_state,
    validate_benchmark_receipt,
)
from quarter_octave_bench.s3_bus import BusClient
from quarter_octave_bench.spec import (
    BENCH_SEED,
    BENCH_TOTAL_STEPS,
    PINNED_DATA_PREFIX,
    SEQ_LEN,
    STEADY_STATE_END_STEP,
    STEADY_STATE_START_STEP,
    build_benchmark_grid,
    build_d768_mb10_followup_spec,
    build_d960_fallback_baseline_spec,
    group_specs_by_width,
)
from quarter_octave_bench.submit import (
    build_gpu_bench_submit_argv,
    build_gpu_parity_submit_argv,
    resolve_gang_coordination,
    resolve_topology_for_world_size,
    spec_entries_for_width,
    stage_grid_to_bus,
)


def test_benchmark_grid_matches_exact_12_run_spec() -> None:
    specs = build_benchmark_grid()
    assert len(specs) == 12
    assert len({s.run_id for s in specs}) == 12

    by_width = group_specs_by_width(specs)
    assert list(by_width.keys()) == [640, 768, 960, 1024]

    expected_layout = {
        640: (1, 32, [(256, 8, 1), (448, 7, 2), (448, 2, 7)]),
        768: (1, 16, [(256, 8, 2), (320, 5, 4), (320, 4, 5)]),
        960: (8, 16, [(256, 8, 2), (192, 6, 2), (192, 4, 3)]),
        1024: (8, 16, [(128, 4, 2), (160, 5, 2), (160, 2, 5)]),
    }
    for width, (ep, gpus, layouts) in expected_layout.items():
        w_specs = by_width[width]
        assert len(w_specs) == 3
        for s, (gbs, mb, ga) in zip(w_specs, layouts, strict=True):
            assert s.ep == ep
            assert s.world_size == gpus
            assert s.global_batch_size == gbs
            assert s.microbatch_size == mb
            assert s.grad_accum_steps == ga
            assert s.total_steps == BENCH_TOTAL_STEPS == 50
            assert s.steady_state_start_step == STEADY_STATE_START_STEP == 15
            assert s.steady_state_end_step == STEADY_STATE_END_STEP == 50
            assert s.seq_len == SEQ_LEN == 8192
            assert s.seed == BENCH_SEED == 42
            assert s.activation_checkpointing is False
            assert s.data_prefix == PINNED_DATA_PREFIX
            ms = s.build_model_spec()
            assert ms.moe_intermediate_size % 32 == 0

    fb = build_d960_fallback_baseline_spec()
    assert fb.hidden_size == 960
    assert fb.ep == 8
    assert fb.world_size == 16
    assert (fb.global_batch_size, fb.microbatch_size, fb.grad_accum_steps) == (256, 4, 4)
    assert fb.is_fallback is True

    mb10 = build_d768_mb10_followup_spec()
    assert (mb10.hidden_size, mb10.ep, mb10.world_size) == (768, 1, 16)
    assert (mb10.global_batch_size, mb10.microbatch_size, mb10.grad_accum_steps) == (320, 10, 2)
    assert mb10.variant_kind == "odd_microbatch_large"


def test_build_train_run_config_uses_triton_grouped_mm_and_zero_checkpoints(tmp_path: Path) -> None:
    spec = build_benchmark_grid()[0]
    cfg = build_train_run_config(
        spec,
        metrics_path=tmp_path / "metrics.jsonl",
        git_sha="deadbeef",
        gpu_type="NVIDIA H100 80GB HBM3",
    )
    assert cfg.backend.ssd.value == "triton"
    assert cfg.backend.moe.value == "grouped_mm"
    assert cfg.backend.conv.value == "triton"
    assert cfg.backend.activation_checkpointing is False
    assert cfg.checkpoint.is_enabled is False
    assert cfg.checkpoint.temporary_root is None
    assert cfg.checkpoint.permanent_root is None
    assert cfg.checkpoint.save_final is False
    assert cfg.bf16 is True
    assert cfg.enable_wandb is False
    assert cfg.validation is None
    assert cfg.lr_diagnostic is None
    assert cfg.optimizer.kind.value == "muonh"


def test_steady_state_aggregation_and_compact_steps_sanitization() -> None:
    spec = build_benchmark_grid()[0]
    rows: list[dict[str, Any]] = []
    for step in range(50):
        is_warmup = (step + 1) < 15
        rows.append(
            {
                "step": step,
                "throughput/duration": 5.0 if is_warmup else 0.500,
                "throughput/tokens_per_second_per_gpu": 10_000.0 if is_warmup else 131_072.0,
                "throughput/tokens_per_second": 320_000.0 if is_warmup else 4_194_304.0,
                "throughput/mfu": 3.0 if is_warmup else 24.5,
                "system/peak_mem_gb": 58.2 if step == 4 else 55.4,
                "train/loss": 4.0 - 0.01 * step,
                "optim/grad_norm": 1.25,
            }
        )
    summary = summarize_steady_state(rows, steady_state_start_step=15, steady_state_end_step=50)
    assert summary["steady_state_step_count"] == 36
    assert summary["median_step_ms"] == pytest.approx(500.0)
    assert summary["median_tokens_per_sec_per_gpu"] == pytest.approx(131_072.0)
    assert summary["median_mfu_percent"] == pytest.approx(24.5)
    assert summary["steady_state_peak_mem_gb"] == pytest.approx(55.4)
    assert summary["overall_peak_mem_gb"] == pytest.approx(58.2)
    assert summary["all_losses_finite"] is True
    validate_benchmark_receipt(spec=spec, final_step=50, steady_state=summary)

    # Non-finite or missing loss/grad_norm serialize safely with allow_nan=False.
    dirty_rows = [
        {"step": 0, "train/loss": None, "optim/grad_norm": float("nan")},
        {"step": 1, "train/loss": float("inf")},
        {"step": 2, "train/loss": 3.5, "optim/grad_norm": 0.9},
    ]
    compact = extract_compact_steps(dirty_rows)
    assert compact[0]["train_loss"] is None and compact[0]["grad_norm"] is None
    assert compact[1]["train_loss"] is None and compact[1]["grad_norm"] is None
    assert compact[2]["train_loss"] == pytest.approx(3.5)
    assert compact[2]["grad_norm"] == pytest.approx(0.9)
    serialized = json.dumps(compact, allow_nan=False)
    assert "NaN" not in serialized and "Infinity" not in serialized


def _synthetic_receipt(
    spec: Any,
    *,
    mfu: float,
    tps: float,
    step_ms: float = 400.0,
    peak_mem_gb: float = 45.0,
    status: str = "completed",
) -> dict[str, Any]:
    if status != "completed":
        return {"run_id": spec.run_id, "status": status, "reason": "OOM", "spec": spec.to_dict()}
    return {
        "run_id": spec.run_id,
        "status": "completed",
        "spec": spec.to_dict(),
        "steady_state": {
            "median_step_ms": step_ms,
            "median_tokens_per_sec_per_gpu": tps,
            "median_mfu_percent": mfu,
            "peak_mem_gb": peak_mem_gb,
        },
    }


def _synthetic_parity(
    *,
    bf16_passed: bool = True,
    include_bf16: bool = True,
    include_fp32: bool = True,
    fp32_cos: float = 0.999999,
    qb_diff: float = 0.0,
    world_size: int = 16,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    if include_fp32:
        results.append(
            {
                "precision": "fp32_exact",
                "passed": False,
                "grad_parity": {"all": {"cos_sim": fp32_cos, "rel_l2_diff": 1e-5}},
            }
        )
    if include_bf16:
        results.append(
            {
                "precision": "bf16_triton",
                "passed": bf16_passed,
                "grad_parity": {"all": {"cos_sim": 0.99997, "rel_l2_diff": 0.007}},
                "step1_qb_bias_max_abs_diff": qb_diff,
            }
        )
    return {
        "status": "passed" if (bf16_passed and include_bf16 and include_fp32) else "failed",
        "all_passed": bf16_passed and include_bf16 and include_fp32,
        "world_size": world_size,
        "ep": 8,
        "dp_outer": world_size // 8,
        "results": results,
    }


def _build_passing_bench_receipts() -> list[dict[str, Any]]:
    specs = build_benchmark_grid()
    fb = build_d960_fallback_baseline_spec()
    mb10 = build_d768_mb10_followup_spec()

    receipts: list[dict[str, Any]] = []
    for s in specs:
        if s.hidden_size == 960 and s.variant_kind == "pow2_baseline":
            receipts.append(_synthetic_receipt(s, mfu=0.0, tps=0.0, status="oom"))
            receipts.append(_synthetic_receipt(fb, mfu=20.0, tps=80_000.0, peak_mem_gb=54.0))
        elif s.variant_kind == "pow2_baseline":
            receipts.append(_synthetic_receipt(s, mfu=22.0, tps=90_000.0, peak_mem_gb=48.0))
        elif s.variant_kind == "odd_microbatch":
            receipts.append(_synthetic_receipt(s, mfu=21.8, tps=89_200.0, peak_mem_gb=52.0))
        else:
            receipts.append(_synthetic_receipt(s, mfu=20.1, tps=82_200.0, peak_mem_gb=39.0))
    receipts.append(_synthetic_receipt(mb10, mfu=23.0, tps=94_000.0, peak_mem_gb=67.0))
    return receipts


def test_analysis_adoption_gate_and_d960_fallback_and_deterministic_svg(tmp_path: Path) -> None:
    receipts = _build_passing_bench_receipts()
    summary = analyze_results(bench_receipts=receipts, parity_receipt=_synthetic_parity())
    assert summary["adopt_quarter_octave"] is True
    assert summary["all_widths_pass"] is True
    assert summary["parity_passed"] is True
    assert summary["winner_counts"] == {"odd_microbatch": 4, "odd_grad_accum": 0}
    w960 = next(w for w in summary["widths"] if w["hidden_size"] == 960)
    assert w960["baseline"]["factorization"] == "4x4"
    assert w960["baseline"]["is_fallback"] is True
    assert w960["alternate_baseline"]["status"] == "oom"

    w768 = next(w for w in summary["widths"] if w["hidden_size"] == 768)
    assert w768["winner_kind"] == "odd_microbatch_large"
    assert w768["winner_factorization"] == "10x2"

    # Regression >5% on all variants for one width must fail adoption gate.
    specs = build_benchmark_grid()
    fb = build_d960_fallback_baseline_spec()
    mb10 = build_d768_mb10_followup_spec()
    spec_by_id = {s.run_id: s for s in [*specs, fb, mb10]}
    bad_receipts = [
        _synthetic_receipt(spec_by_id[r["run_id"]], mfu=18.0, tps=70_000.0, peak_mem_gb=44.0)
        if spec_by_id[r["run_id"]].hidden_size == 1024
        and spec_by_id[r["run_id"]].variant_kind != "pow2_baseline"
        else r
        for r in receipts
    ]
    bad_summary = analyze_results(bench_receipts=bad_receipts, parity_receipt=_synthetic_parity())
    assert bad_summary["all_widths_pass"] is False
    assert bad_summary["adopt_quarter_octave"] is False

    # Verify byte-identical deterministic SVG rendering.
    svg1 = tmp_path / "fig1.svg"
    svg2 = tmp_path / "fig2.svg"
    build_results_figure(summary, svg_path=svg1)
    build_results_figure(summary, svg_path=svg2)
    assert svg1.read_bytes() == svg2.read_bytes()
    assert svg1.stat().st_size > 20_000

    # Verify plotting handles odd_grad_accum winning and non-zero QB diff dynamically.
    ga_win_receipts = [
        _synthetic_receipt(spec_by_id[r["run_id"]], mfu=24.0, tps=98_000.0, peak_mem_gb=40.0)
        if spec_by_id[r["run_id"]].hidden_size == 960
        and spec_by_id[r["run_id"]].variant_kind == "odd_grad_accum"
        else r
        for r in receipts
    ]
    ga_win_summary = analyze_results(
        bench_receipts=ga_win_receipts,
        parity_receipt=_synthetic_parity(qb_diff=1.25e-4, world_size=8),
    )
    assert ga_win_summary["winner_counts"] == {"odd_microbatch": 3, "odd_grad_accum": 1}
    svg_alt = tmp_path / "fig_alt.svg"
    build_results_figure(ga_win_summary, svg_path=svg_alt)
    assert svg_alt.stat().st_size > 20_000


def test_analysis_fail_closed_parity_and_duplicate_receipt_rejection() -> None:
    receipts = _build_passing_bench_receipts()

    # 1. Failing bf16_triton must reject adoption.
    res_bf16_fail = analyze_results(
        bench_receipts=receipts,
        parity_receipt=_synthetic_parity(bf16_passed=False),
    )
    assert res_bf16_fail["parity_passed"] is False
    assert res_bf16_fail["adopt_quarter_octave"] is False

    # 2. Missing bf16_triton rows must fail closed.
    res_bf16_missing = analyze_results(
        bench_receipts=receipts,
        parity_receipt=_synthetic_parity(include_bf16=False),
    )
    assert res_bf16_missing["parity_passed"] is False
    assert res_bf16_missing["adopt_quarter_octave"] is False

    # 3. Missing fp32_exact rows must fail closed (never pass on None).
    res_fp32_missing = analyze_results(
        bench_receipts=receipts,
        parity_receipt=_synthetic_parity(include_fp32=False),
    )
    assert res_fp32_missing["parity_passed"] is False
    assert res_fp32_missing["adopt_quarter_octave"] is False

    # 4. fp32_exact grad_cos below 0.99999 must fail closed.
    res_fp32_low = analyze_results(
        bench_receipts=receipts,
        parity_receipt=_synthetic_parity(fp32_cos=0.99998),
    )
    assert res_fp32_low["parity_passed"] is False
    assert res_fp32_low["adopt_quarter_octave"] is False

    # 5. Duplicate completed (hidden_size, variant_kind) receipt must raise ValueError.
    dup_receipt = dict(receipts[1])
    with pytest.raises(ValueError, match="Duplicate completed receipt"):
        analyze_results(
            bench_receipts=[*receipts, dup_receipt],
            parity_receipt=_synthetic_parity(),
        )


def test_parity_helpers_and_thresholds_on_cpu() -> None:
    assert len(PARITY_CASES) == 6
    ms = build_parity_model_spec()
    assert ms.num_experts == 256
    assert ms.num_experts_per_token == 4
    assert ms.moe_intermediate_size % 32 == 0

    b1 = make_deterministic_batch(
        step=0, dp_rank=3, local_batch_size=5, seq_len=64, vocab_size=64, device=torch.device("cpu")
    )
    b2 = make_deterministic_batch(
        step=0, dp_rank=3, local_batch_size=5, seq_len=64, vocab_size=64, device=torch.device("cpu")
    )
    for t1, t2 in zip(b1, b2, strict=True):
        assert torch.equal(t1, t2)

    ref = {"w": torch.tensor([1.0, -2.0, 0.5, 4.0])}
    test = {"w": torch.tensor([1.0 + 1e-6, -2.0, 0.5 - 1e-6, 4.0])}
    cmp_res = compare_tensor_maps_distributed(ref, test, names=["w"], device=torch.device("cpu"))
    assert cmp_res["numel"] == 4
    assert cmp_res["cos_sim"] > 0.9999999
    assert cmp_res["rel_l2_diff"] < 1e-5

    perfect_group = {"cos_sim": 1.0, "rel_l2_diff": 0.0, "max_rel_diff": 0.0}
    good_metrics = {
        "step1_loss_abs_diff": 1e-7,
        "grad_parity": {
            g: perfect_group for g in ("all", "dense", "routed_experts", "muonh", "adamh")
        },
        "update_parity": {
            g: perfect_group for g in ("all", "dense", "routed_experts", "muonh", "adamh")
        },
        "step1_qb_bias_max_abs_diff": 0.0,
        "step3_loss_abs_diff": 1e-7,
        "step3_weight_parity": perfect_group,
    }
    passed, failures = evaluate_parity_thresholds(good_metrics, bf16=False)
    assert passed is True
    assert failures == []


def test_submit_argv_stage_grid_and_local_bus_roundtrip(tmp_path: Path) -> None:
    assert resolve_topology_for_world_size(32) == (4, 8)
    assert resolve_topology_for_world_size(16) == (2, 8)
    assert resolve_topology_for_world_size(8) == (1, 8)

    ws_768, entries_768 = spec_entries_for_width(768)
    assert ws_768 == 16
    assert len(entries_768) == 4
    assert "specs/d768-ep1-qo-b320-mb10-ga2.json" in entries_768

    ws_960, entries_960 = spec_entries_for_width(960)
    assert ws_960 == 16
    assert len(entries_960) == 3
    assert "|" in entries_960[0]
    assert "mb4-ga4" in entries_960[0]

    argv = build_gpu_bench_submit_argv(
        job_name="mdna-exp657-bench-d960",
        bus_root="s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp657/bus-v1",
        spec_entries=entries_960,
        target_cluster="cw-rno2a",
        nproc_per_node=8,
        replicas=2,
        priority="batch",
    )
    assert "--user" in argv and argv[argv.index("--user") + 1] == "eczech"
    assert "--gpu" in argv and argv[argv.index("--gpu") + 1] == "H100x8"
    assert "--replicas" in argv and argv[argv.index("--replicas") + 1] == "2"
    assert "exec uv run --locked --python-preference only-managed" in argv[-1]

    pargv = build_gpu_parity_submit_argv(
        job_name="mdna-exp657-parity-ep8",
        bus_root="s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp657/bus-v1",
        target_cluster="cw-us-west-01a",
        world_size=16,
        ep=8,
    )
    assert "--target-cluster" in pargv
    assert pargv[pargv.index("--target-cluster") + 1] == "cw-us-west-01a"
    assert "launch-parity" in pargv[-1]

    assert resolve_gang_coordination(expect_replicas=1, env={}) == (1, 0, "")
    with pytest.raises(RuntimeError, match="IRIS_NUM_TASKS"):
        resolve_gang_coordination(expect_replicas=2, env={})

    # Stage grid to local bus and verify all 14 specs (12 primary + d=960 fallback + d=768 10x2)
    bus = BusClient(str(tmp_path / "bus"))
    staged = stage_grid_to_bus(bus)
    assert len(staged) == 14
    assert "d768-ep1-qo-b320-mb10-ga2" in staged
    assert "d960-ep8-pow2-b256-mb4-ga4" in staged
    assert bus.exists(staged["d768-ep1-qo-b320-mb10-ga2"])
    assert len(bus.list_files("specs")) == 14
