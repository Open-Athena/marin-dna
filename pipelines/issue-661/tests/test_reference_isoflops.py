"""High-signal unit tests for the Issue #661 Reference IsoFLOPs pipeline."""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from marin_dna.backends.ops import ConvBackendKind, MoeBackendKind, SsdBackendKind
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic
from marin_dna.training.data import (
    ParquetShardInfo,
    PrefetchingParquetLoader,
    SequentialParquetSampler,
)

from reference_isoflops.analysis import (
    analyze_receipts,
    compute_odd64_parity_contrast,
    fit_isoflop_parabola,
    fit_log_linear_loss,
    fit_power_law_tokens,
    invert_flops_per_token_to_width,
    predict_log_linear_loss,
    predict_power_law_tokens,
    recommend_endpoint_extensions,
)
from reference_isoflops.runner import (
    build_train_run_config,
    classify_run_exception,
    load_validation_dataset_for_seed,
    merge_resumed_step_rows,
)
from reference_isoflops.s3_bus import BusClient
from reference_isoflops.scheduler import (
    ActiveJobRecord,
    PeerCapacity,
    fetch_active_user_jobs,
    plan_next_submissions,
)
from reference_isoflops.spec import (
    BRIDGE_EVAL_SEED,
    IsoFlopRunSpec,
    build_deeper_holdout_d640_l8_spec,
    build_endpoint_extension_spec,
    build_narrow_width_extension_specs,
    build_production_manifest,
    build_smoke_a_specs,
    build_smoke_b_spec,
    choose_microbatch_layout,
)
from reference_isoflops.submit import (
    DEFAULT_WANDB_SECRET_REF,
    build_cpu_verify_argv,
    build_gpu_submit_argv,
    resolve_topology_for_world_size,
)
from reference_isoflops.wandb_verify import REQUIRED_SUMMARY_KEYS, verify_and_optionally_backfill

# Pinned 28-run table from spec.md: (budget, d, tokens_B_rounded, B, steps, L, capped)
EXPECTED_SPEC_GRID: list[tuple[str, int, float, int, int, int, bool]] = [
    ("1e18", 256, 27.58, 224, 15028, 3, False),
    ("1e18", 320, 14.18, 112, 15451, 4, False),
    ("1e18", 384, 10.32, 80, 15746, 4, False),
    ("1e18", 448, 6.28, 48, 15973, 5, False),
    ("1e18", 512, 4.12, 32, 15699, 6, False),
    ("1e18", 576, 3.32, 32, 12667, 6, False),
    ("1e18", 640, 2.35, 32, 8946, 7, False),
    ("3e18", 320, 42.53, 320, 16224, 4, False),
    ("3e18", 384, 30.96, 256, 14762, 4, False),
    ("3e18", 448, 18.84, 160, 14375, 5, False),
    ("3e18", 512, 12.35, 96, 15699, 6, False),
    ("3e18", 576, 9.96, 80, 15200, 6, False),
    ("3e18", 640, 7.04, 56, 15336, 7, False),
    ("3e18", 704, 5.16, 40, 15747, 8, False),
    ("1e19", 384, 103.20, 512, 24604, 4, True),
    ("1e19", 448, 62.81, 384, 19966, 5, True),
    ("1e19", 512, 41.16, 320, 15699, 6, False),
    ("1e19", 576, 33.21, 256, 15834, 6, False),
    ("1e19", 640, 23.45, 192, 14910, 7, False),
    ("1e19", 704, 17.20, 160, 13122, 8, False),
    ("1e19", 768, 14.62, 112, 15939, 8, False),
    ("3e19", 448, 188.42, 640, 35939, 5, True),
    ("3e19", 512, 123.47, 512, 29436, 6, True),
    ("3e19", 576, 99.62, 512, 23751, 6, True),
    ("3e19", 640, 70.35, 448, 19170, 7, True),
    ("3e19", 704, 51.60, 384, 16403, 8, True),
    ("3e19", 768, 43.87, 320, 16736, 8, True),
    ("3e19", 832, 33.57, 256, 16006, 9, False),
]


def test_production_manifest_matches_spec_exactly() -> None:
    specs = build_production_manifest()
    assert len(specs) == 28
    assert sum(1 for s in specs if s.bcrit_capped) == 8

    for spec, (bud, d, tok_b, bsz, steps, layers, capped) in zip(
        specs, EXPECTED_SPEC_GRID, strict=True
    ):
        assert spec.budget_label == bud
        assert spec.hidden_size == d
        assert round(spec.target_tokens / 1e9, 2) == tok_b
        assert spec.global_batch_size == bsz
        assert spec.total_steps == steps
        assert spec.num_hidden_layers == layers
        assert spec.bcrit_capped is capped
        assert spec.moe_intermediate_size == d // 2
        assert (
            spec.build_model_spec()
            == ScalingHeuristic()
            .recommend(hidden_size=d, target_flops=spec.target_flops)
            .model_spec
        )
        assert spec.beta2 == pytest.approx(0.98)
        assert (
            spec.world_size * spec.microbatch_size * spec.grad_accum_steps == spec.global_batch_size
        )
        assert spec.grad_accum_steps in (1, 2)
        if d <= 768:
            assert spec.ep == 1
            assert spec.activation_checkpointing is False
        # Pre-cooldown eval fires strictly once at 0.8T and final eval once at 1.0T.
        val_cfg = spec.build_validation_config()
        assert val_cfg is not None
        assert val_cfg.eval_every == spec.decay_start_step
        assert val_cfg.eval_final is True
        assert 2 * val_cfg.eval_every > spec.total_steps
        assert spec.wandb_run_id.startswith("mdna-exp661-")
        assert spec.temporary_checkpoint_root is not None
        assert "/tmp/ttl=1d/" in spec.temporary_checkpoint_root
        assert spec.final_eval_checkpoint_root is not None
        assert "/tmp/ttl=1d/" in spec.final_eval_checkpoint_root


def test_quarter_octave_odd_factor_layout_puts_odd_factor_in_microbatch() -> None:
    assert choose_microbatch_layout(global_batch_size=448, world_size=32, max_microbatch=10) == (
        7,
        2,
    )
    assert choose_microbatch_layout(global_batch_size=320, world_size=32, max_microbatch=10) == (
        10,
        1,
    )
    assert choose_microbatch_layout(global_batch_size=56, world_size=8, max_microbatch=10) == (7, 1)
    assert choose_microbatch_layout(global_batch_size=40, world_size=8, max_microbatch=10) == (5, 1)
    assert choose_microbatch_layout(global_batch_size=224, world_size=8, max_microbatch=16) == (
        14,
        2,
    )


def test_conditional_endpoint_extensions_enforce_300b_and_3e19_floor() -> None:
    with pytest.raises(ValueError, match="below d=448"):
        build_endpoint_extension_spec(budget_label="3e19", side="low")

    ext_high = build_endpoint_extension_spec(budget_label="1e19", side="high")
    assert ext_high.hidden_size == 832
    assert ext_high.run_id == "ext-c1e19-d832"
    assert ext_high.realized_tokens <= 300_000_000_000

    ext_low = build_endpoint_extension_spec(budget_label="1e18", side="low")
    assert ext_low.hidden_size == 192
    assert ext_low.realized_tokens <= 300_000_000_000


def test_smoke_specs_are_valid_and_disposable() -> None:
    smoke_a = build_smoke_a_specs()
    assert len(smoke_a) == 2
    assert {s.ep for s in smoke_a} == {1, 8}
    assert all(s.world_size == 32 and s.hidden_size == 832 for s in smoke_a)
    assert all(s.temporary_checkpoint_root is None for s in smoke_a)
    assert all(s.wandb_run_id.startswith("mdna-exp661-smoke-") for s in smoke_a)

    smoke_b = build_smoke_b_spec()
    assert smoke_b.world_size == 8
    assert smoke_b.enable_pre_cooldown_eval is True
    assert smoke_b.enable_seed42_bridge is True
    assert smoke_b.verify_reload_parity is True
    assert smoke_b.enable_lr_diagnostic is True
    assert smoke_b.build_lr_diagnostic_config() is not None
    assert smoke_b.wandb_run_id.startswith("mdna-exp661-smoke-")


def test_seed42_bridge_dataset_differs_from_seed2026_on_local_shards(tmp_path: Path) -> None:
    shard_dir = tmp_path / "data" / "stratum=metagenomes"
    shard_dir.mkdir(parents=True)
    seq = "ACGTacgt" * 64  # 512 bp
    table = pa.table(
        {
            "window_id": [101, 202, 303],
            "stratum": ["metagenomes"] * 3,
            "text": [seq, seq, seq],
            "bp": [len(seq)] * 3,
            "homology_tier": ["novel", "homologous", "novel"],
        }
    )
    pq.write_table(table, shard_dir / "part-000.parquet")

    ds42, stats42 = load_validation_dataset_for_seed(
        str(tmp_path), eval_seed=BRIDGE_EVAL_SEED, mask_prob=0.15
    )
    ds2026, _ = load_validation_dataset_for_seed(str(tmp_path), eval_seed=2026, mask_prob=0.15)
    assert stats42["cache_misses"] == 0
    assert len(ds42.windows) == 3
    assert ds42.eval_seed == 42
    assert ds2026.eval_seed == 2026
    assert any(
        (w42.labels != w2026.labels).any()
        for w42, w2026 in zip(ds42.windows, ds2026.windows, strict=True)
    )


def test_submit_argv_enforces_openbao_exec_and_gang_flags() -> None:
    assert resolve_topology_for_world_size(8) == (1, 8)
    assert resolve_topology_for_world_size(16) == (2, 8)
    assert resolve_topology_for_world_size(32) == (4, 8)

    argv = build_gpu_submit_argv(
        job_name="mdna-exp661-c3e19-d832-a1",
        bus_root="s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp661/bus-prod",
        spec_rels=["specs/c3e19-d832.json"],
        target_cluster="cw-rno2a",
        nproc_per_node=8,
        replicas=4,
        priority="batch",
    )
    joined = " ".join(argv)
    assert "--secret-behavior isolate" in joined
    assert f"--secret-ref {DEFAULT_WANDB_SECRET_REF}" in joined
    assert "IRIS_ENABLE_INSECURE_SECRET" not in joined
    assert "--no-sync" in joined
    assert "--termination-grace 300" in joined
    assert (
        "exec uv run --locked --python-preference only-managed python -m reference_isoflops.submit launch-gang"
        in argv[-1]
    )

    cpu_argv = build_cpu_verify_argv(
        job_name="mdna-exp661-wb",
        bus_root="s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp661/bus-prod",
        target_cluster="cw-rno2a",
    )
    assert "--enable-extra-resources" in cpu_argv

    with pytest.raises(ValueError, match="CPU-capable peer"):
        build_cpu_verify_argv(
            job_name="mdna-exp661-wb",
            bus_root="s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp661/bus-prod",
            target_cluster="cw-us-west-01a",
        )


def test_scheduler_pagination_fail_closed_and_concurrency_caps() -> None:
    def _stalled_rpc(method: str, payload: dict[str, Any] | None) -> dict[str, Any]:
        assert method == "list-jobs"
        return {"jobs": [], "has_more": True, "total_count": 999}

    with pytest.raises(RuntimeError, match="truncated"):
        fetch_active_user_jobs(user="eczech", rpc_fn=_stalled_rpc)

    specs = build_production_manifest()
    peers = [
        PeerCapacity("cw-rno2a", True, 512, 64, 448, 0),
        PeerCapacity("cw-us-west-01a", True, 312, 32, 116, 164),
    ]
    active = [
        ActiveJobRecord(
            job_id="/eczech/mdna-exp661-c3e19-d448-a1",
            state="JOB_STATE_RUNNING",
            cluster="cw-rno2a",
            priority="interactive",
            gpu_count=32,
        )
    ]
    plans = plan_next_submissions(
        specs=specs,
        completed_run_ids=set(),
        active_jobs=active,
        peers=peers,
        attempt_counts={},
        interactive_max_gpus=64,
        batch_max_gpus=32,
        interactive_tiers=(1,),
    )
    inter_gpus = sum(p.spec.world_size for p in plans if p.priority == "interactive")
    batch_gpus = sum(p.spec.world_size for p in plans if p.priority == "batch")
    assert inter_gpus <= 32
    assert batch_gpus <= 32
    assert all(p.spec.run_id != "c3e19-d448" for p in plans)
    # Tier-1 32g runs must be prioritized first.
    assert plans[0].spec.budget_label == "3e19"


def test_runner_helpers_resume_merge_and_exception_classification() -> None:
    merged = merge_resumed_step_rows(
        [{"step": 0, "a": 1}, {"step": 1, "a": 2}, {"step": 2, "a": 99}],
        [{"step": 1, "a": 20}, {"step": 2, "a": 30}],
        resume_start_step=1,
    )
    assert merged == [{"step": 0, "a": 1}, {"step": 1, "a": 20}, {"step": 2, "a": 30}]
    assert classify_run_exception(RuntimeError("Loss became NaN at step 50")) == "diverged"
    assert classify_run_exception(OSError("Connection timed out")) == "failed"


def test_analysis_parabola_holdout_contrast_and_hero_inversion() -> None:
    # Exact synthetic power-law D*(C) = 10^(9.0 + 0.65 * (log10(C) - 18)) and log-linear L*(C).
    budgets = [1e18, 3e18, 1e19, 3e19]
    labels = ["1e18", "3e18", "1e19", "3e19"]
    fits_by_budget: dict[str, dict[str, Any]] = {}
    d_opts = []
    l_opts = []

    for lbl, C in zip(labels, budgets, strict=True):
        x_star = 9.0 + 0.65 * (math.log10(C) - 18.0)
        l_star = 1.18 - 0.045 * (math.log10(C) - 18.0)
        widths = [256 + 64 * i for i in range(7)]
        xs = [x_star + 0.15 * (3 - i) for i in range(7)]
        tokens = [10.0**x for x in xs]
        # Add tiny +0.2 mnat odd-64 / -0.2 mnat even-128 offset to test contrast detection.
        losses = [
            l_star + 0.05 * (x - x_star) ** 2 + (0.0002 if w % 128 == 64 else -0.0002)
            for w, x in zip(widths, xs, strict=True)
        ]
        fit = fit_isoflop_parabola(
            budget_label=lbl,
            target_flops=C,
            metric="val/loss",
            widths=widths,
            realized_tokens=tokens,
            losses=losses,
        )
        assert fit.vertex_interior is True
        assert fit.endpoint_trigger_side is None
        fits_by_budget[lbl] = {"val/loss": fit}
        d_opts.append(fit.d_opt_tokens)
        l_opts.append(fit.l_opt)

    pl = fit_power_law_tokens(budgets[:3], d_opts[:3])
    assert abs(pl["exponent"] - 0.65) < 1e-3
    pred_3e19 = predict_power_law_tokens(pl, 3e19)
    assert abs(pred_3e19 / d_opts[3] - 1.0) < 1e-3

    ll = fit_log_linear_loss(budgets[:3], l_opts[:3])
    assert abs(ll["slope_mnat_per_decade"] - 45.0) < 0.2
    assert abs((predict_log_linear_loss(ll, 3e19) - l_opts[3]) * 1e3) < 0.2

    contrast = compute_odd64_parity_contrast([fits_by_budget[lbl]["val/loss"] for lbl in labels])
    assert contrast["n_odd64"] == 12
    assert contrast["n_even128"] == 16
    assert contrast["odd_minus_even_mnat"] is not None
    assert contrast["odd_minus_even_mnat"] > 0.3

    assert recommend_endpoint_extensions(fits_by_budget) == []

    inv = invert_flops_per_token_to_width(target_flops=1e22, d_opt_tokens=2.5e12)
    assert 1024 <= inv["continuous_d_star"] <= 4096
    assert inv["nearest_stride64"]["width"] % 64 == 0
    assert inv["nearest_stride128"]["width"] % 128 == 0
    assert inv["nearest_stride64"]["n_eff_params"] == pytest.approx(
        math.sqrt(
            inv["nearest_stride64"]["n_total_params"] * inv["nearest_stride64"]["n_active_params"]
        )
    )


def test_build_train_run_config_succeeds_for_all_prod_and_smoke_specs(tmp_path: Path) -> None:
    all_specs = [
        *build_production_manifest(),
        *build_smoke_a_specs(),
        build_smoke_b_spec(),
    ]
    for spec in all_specs:
        cfg = build_train_run_config(
            spec,
            metrics_path=tmp_path / f"{spec.run_id}.jsonl",
            wandb_api_key=None,
            git_sha="deadbeef",
            gpu_type="NVIDIA H100 80GB HBM3",
        )
        assert cfg.optimizer.learning_rate == pytest.approx(spec.muonh_lr)
        assert cfg.optimizer.adam_lr == pytest.approx(spec.adam_lr)
        assert cfg.optimizer.momentum == pytest.approx(spec.muon_momentum)
        assert cfg.optimizer.beta2 == pytest.approx(0.98)


def test_parse_active_job_record_4_replica_real_iris_schema() -> None:
    from reference_isoflops.scheduler import _ACTIVE_STATE_FILTERS, parse_active_job_record

    assert "submitted" in _ACTIVE_STATE_FILTERS

    # Grounded directly in live Iris get-job-status for 4-replica 32-GPU smoke-a job.
    live_detail: dict[str, Any] = {
        "job": {
            "cluster": "cw-us-west-01a",
            "state": "JOB_STATE_RUNNING",
            "task_count": 4,
            "task_state_counts": {"building": 1, "running": 3},
            "resources": {
                "cpu_millicores": 32000,
                "device": {"gpu": {"variant": "H100", "count": 8}},
            },
        },
        "request": {
            "replicas": 4,
            "priority_band": "PRIORITY_BAND_INTERACTIVE",
            "resources": {
                "cpu_millicores": 32000,
                "device": {"gpu": {"variant": "H100", "count": 8}},
            },
        },
    }
    rec = parse_active_job_record(
        job_id="/eczech/mdna-exp661-smoke-a-d832-ep1-r2",
        state="JOB_STATE_RUNNING",
        detail=live_detail,
    )
    assert rec.gpu_count == 32
    assert rec.priority == "interactive"
    assert rec.building_tasks == 1

    # Fallback when job.task_count and job.resources are empty during early submission.
    early_detail: dict[str, Any] = {
        "job": {"cluster": "cw-us-west-01a", "state": "JOB_STATE_SUBMITTED", "task_count": 0},
        "request": {
            "replicas": 4,
            "priority_band": "PRIORITY_BAND_BATCH",
            "resources": {"device": {"gpu": {"variant": "H100", "count": 8}}},
        },
    }
    early = parse_active_job_record(
        job_id="/eczech/mdna-exp661-c3e19-d448-a1",
        state="JOB_STATE_SUBMITTED",
        detail=early_detail,
    )
    assert early.gpu_count == 32
    assert early.priority == "batch"


def test_scheduler_failure_retry_active_preemption_no_double_count(tmp_path: Path) -> None:
    from reference_isoflops.runner import write_receipt_to_bus
    from reference_isoflops.s3_bus import BusClient
    from reference_isoflops.scheduler import run_scheduler_once

    bus = BusClient(str(tmp_path))
    spec = build_production_manifest()[0]  # c1e18-d256 (8g)
    bus.write_json(f"specs/{spec.run_id}.json", spec.to_dict())

    peers_payload = {
        "peers": [
            {
                "peer_id": "cw-us-west-01a",
                "reachable": True,
                "backends": [
                    {
                        "availability": {
                            "total_amounts": {"h100": 312},
                            "amounts": {"h100": 64},
                            "held_by_band": [],
                        }
                    }
                ],
            }
        ]
    }
    active_job_id: list[str] = []

    def _rpc(method: str, payload: dict[str, Any] | None) -> dict[str, Any]:
        if method == "list-peers":
            return peers_payload
        if method == "list-jobs":
            sf = (payload or {}).get("query", {}).get("state_filter")
            if sf == "running" and active_job_id:
                return {
                    "jobs": [{"job_id": active_job_id[0], "state": "JOB_STATE_RUNNING"}],
                    "has_more": False,
                }
            return {"jobs": [], "has_more": False}
        if method == "get-job-status":
            return {
                "job": {
                    "cluster": "cw-us-west-01a",
                    "task_count": 1,
                    "task_state_counts": {"running": 1},
                    "resources": {"device": {"gpu": {"count": 8}}},
                },
                "request": {"replicas": 1, "priority_band": "PRIORITY_BAND_BATCH"},
            }
        raise AssertionError(f"Unexpected RPC {method}")

    # Attempt 1 fails -> stored under runs/<run_id>/errors/, NOT results/.
    dest = write_receipt_to_bus(
        bus,
        run_id=spec.run_id,
        receipt={"run_id": spec.run_id, "status": "failed", "failure_id": "fail-attempt-1"},
    )
    assert dest.startswith(f"runs/{spec.run_id}/errors/")
    assert not bus.exists(f"results/{spec.run_id}.json")

    # Poll 1: sees 1 distinct failure (< max_failed_attempts=2), submits Attempt 1->2.
    s1 = run_scheduler_once(
        bus=bus,
        batch_max_gpus=64,
        max_failed_attempts=2,
        rpc_fn=_rpc,
        submit_fn=lambda _argv: 0,
    )
    assert s1["failed_capped_count"] == 0
    assert len(s1["planned_or_submitted"]) == 1

    # Poll 2: Attempt 2 is active -> MUST NOT double-count Attempt 1 failure or resubmit.
    active_job_id.append(f"/eczech/{s1['planned_or_submitted'][0]['job_name']}")
    s2 = run_scheduler_once(
        bus=bus,
        batch_max_gpus=64,
        max_failed_attempts=2,
        rpc_fn=_rpc,
        submit_fn=lambda _argv: 0,
    )
    assert s2["failed_capped_count"] == 0
    assert s2["planned_or_submitted"] == []

    # Attempt 2 preempts cleanly (exit 75 -> no new error file), becomes inactive.
    active_job_id.clear()
    s3 = run_scheduler_once(
        bus=bus,
        batch_max_gpus=64,
        max_failed_attempts=2,
        rpc_fn=_rpc,
        submit_fn=lambda _argv: 0,
    )
    assert s3["failed_capped_count"] == 0
    assert len(s3["planned_or_submitted"]) == 1

    # A second DISTINCT failure caps the run cleanly.
    write_receipt_to_bus(
        bus,
        run_id=spec.run_id,
        receipt={"run_id": spec.run_id, "status": "failed", "failure_id": "fail-attempt-2"},
    )
    s4 = run_scheduler_once(
        bus=bus,
        batch_max_gpus=64,
        max_failed_attempts=2,
        rpc_fn=_rpc,
        submit_fn=lambda _argv: 0,
    )
    assert s4["failed_capped_count"] == 1
    assert s4["failed_capped_runs"] == [spec.run_id]
    assert s4["planned_or_submitted"] == []


def test_runner_crash_recovery_edge_cases() -> None:
    from reference_isoflops.runner import (
        classify_completion_status,
        resolve_resume_start_step,
        summarize_telemetry,
    )

    good_val = {
        "val/loss": 1.15,
        "val/domain_loss": 1.16,
        "val/novel_loss": 1.18,
        "val/homologous_loss": 1.14,
        "val/10to1/tier/novel/pooled_loss": 1.17,
    }

    # (a) Hard crash past decay_start_step with missing pre_cooldown_val still completes cleanly.
    status, pre_missing = classify_completion_status(
        completed_steps=100,
        total_steps=100,
        start_step=85,
        decay_start_step=80,
        non_finite_train_steps=0,
        enable_validation=True,
        enable_pre_cooldown_eval=True,
        enable_seed42_bridge=True,
        final_val=good_val,
        pre_cooldown_val=None,
        final_val_seed42=good_val,
    )
    assert status == "completed"
    assert pre_missing is True

    # Missing pre_cooldown_val when starting BEFORE decay_start_step is retryable failed.
    status_early, _ = classify_completion_status(
        completed_steps=100,
        total_steps=100,
        start_step=0,
        decay_start_step=80,
        non_finite_train_steps=0,
        enable_validation=True,
        enable_pre_cooldown_eval=True,
        enable_seed42_bridge=True,
        final_val=good_val,
        pre_cooldown_val=None,
        final_val_seed42=good_val,
    )
    assert status_early == "failed"

    # (b) Missing final_val (None) without NaN is retryable "failed", NEVER terminal "diverged".
    status_miss, _ = classify_completion_status(
        completed_steps=100,
        total_steps=100,
        start_step=0,
        decay_start_step=80,
        non_finite_train_steps=0,
        enable_validation=True,
        enable_pre_cooldown_eval=True,
        enable_seed42_bridge=False,
        final_val=None,
        pre_cooldown_val=good_val,
        final_val_seed42=None,
    )
    assert status_miss == "failed"

    # Actual NaN in final_val IS terminal "diverged".
    status_nan, _ = classify_completion_status(
        completed_steps=100,
        total_steps=100,
        start_step=0,
        decay_start_step=80,
        non_finite_train_steps=0,
        enable_validation=True,
        enable_pre_cooldown_eval=False,
        enable_seed42_bridge=False,
        final_val={**good_val, "val/loss": float("nan")},
        pre_cooldown_val=None,
        final_val_seed42=None,
    )
    assert status_nan == "diverged"

    # (c) Exception during resumed run_training (train_out=None) falls back to new_rows[0]["step"].
    r_start = resolve_resume_start_step(None, [{"step": 50, "train/loss": 1.3}])
    assert r_start == 50
    merged = merge_resumed_step_rows(
        [{"step": 49, "v": 1}, {"step": 50, "v": 999}, {"step": 51, "v": 999}],
        [{"step": 50, "v": 2}],
        resume_start_step=r_start,
    )
    assert merged == [{"step": 49, "v": 1}, {"step": 50, "v": 2}]

    # (d) PassiveLrDiagnosticResult exact keys and throughput/duration parsed cleanly.
    tel = summarize_telemetry(
        [
            {"step": 0, "throughput/duration": 0.5, "train/loss": 2.0},
            {"step": 1, "throughput/duration": 0.4, "train/loss": 1.8},
            {"step": 2, "throughput/duration": 0.25, "train/loss": 1.5},
        ],
        total_steps=3,
        warmup_steps=1,
        lr_diagnostics_out=[
            {
                "step": 2,
                "window_name": "lr_diag_wsd",
                "reproj_loss_penalty": 0.001,
                "norm_shrinkage": 0.002,
                "loss_noreproj": 1.41,
                "loss_reproj": 1.411,
                "num_probe_windows": 2048,
            }
        ],
    )
    assert tel["median_step_ms"] == pytest.approx(250.0)
    assert tel["lr_diagnostic"]["step"] == 2
    assert tel["lr_diagnostic"]["loss_noreproj"] == pytest.approx(1.41)
    assert tel["lr_diagnostic"]["loss_reproj"] == pytest.approx(1.411)
    assert tel["lr_diagnostic"]["num_probe_windows"] == 2048


def test_wandb_verify_handles_none_step_and_backfills_telemetry(tmp_path: Path) -> None:
    from reference_isoflops.s3_bus import BusClient
    from reference_isoflops.wandb_verify import verify_and_optionally_backfill

    bus = BusClient(str(tmp_path))
    run_id = "c1e18-d256"
    wb_id = f"mdna-exp661-{run_id}"
    bus.write_json(
        f"results/{run_id}.json",
        {
            "run_id": run_id,
            "status": "completed",
            "is_smoke": False,
            "wandb": {"run_id": wb_id},
            "final_val": {
                "val/loss": 1.15,
                "val/domain_loss": 1.16,
                "val/novel_loss": 1.18,
                "val/homologous_loss": 1.14,
                "val/10to1/tier/novel/pooled_loss": 1.17,
            },
            "telemetry": {
                "moe_bias_std": {"final": 1.2},
                "activations_residual_rms": {"final": 12.3},
                "logits_logsumexp_sq": {"final": 45.6},
            },
            "spec": {"total_steps": 10, "wandb_run_id": wb_id, "enable_validation": True},
        },
    )
    bus.write_text(
        f"runs/{run_id}/metrics.jsonl",
        '{"step": 9, "moe/bias_std": 1.25, "activations/residual_rms": 12.4, "logits/logsumexp_sq": 45.7}\n',
    )

    # First pass: _step is None (crashed/empty summary) -> must not crash int(None).
    # Second pass (after backfill): summary populated and verified.
    state_box: dict[str, Any] = {
        "summary": {"_step": None, "val/loss": 1.15},
        "state": "finished",
    }

    class _FakeRun:
        def __init__(self) -> None:
            self.url = f"https://forge.coreweave.com/wandb/eric-czech/marin-dna-2/runs/{wb_id}"

        @property
        def state(self) -> str:
            return str(state_box["state"])

        @property
        def summary(self) -> dict[str, Any]:
            return state_box["summary"]

        def history(self, **_kwargs: Any) -> list[dict[str, Any]]:
            return [{"_step": 9}]

    class _FakeActiveRun:
        def __init__(self) -> None:
            self.summary = state_box["summary"]

        def log(self, payload: dict[str, Any], step: int) -> None:
            self.summary["_step"] = step
            self.summary.update(payload)

        def finish(self, exit_code: int = 0) -> None:
            assert exit_code == 0

    class _FakeWandb:
        class Settings:
            def __init__(self, **_kwargs: Any) -> None:
                pass

        class Api:
            def __init__(self, **_kwargs: Any) -> None:
                pass

            def run(self, _path: str) -> _FakeRun:
                return _FakeRun()

        @staticmethod
        def init(**_kwargs: Any) -> _FakeActiveRun:
            return _FakeActiveRun()

    # Without backfill: _step=None handled cleanly, verified=False.
    res_no_bf = verify_and_optionally_backfill(
        bus=bus, api_key="dummy", backfill=False, wandb_module=_FakeWandb
    )
    assert res_no_bf["all_verified"] is False
    assert res_no_bf["runs"][0]["summary_step"] == -1

    # Now simulate _step == 9 already logged, but telemetry keys missing from summary!
    state_box["summary"] = {
        "_step": 9,
        "val/loss": 1.15,
        "val/domain_loss": 1.16,
        "val/novel_loss": 1.18,
        "val/homologous_loss": 1.14,
        "val/10to1/tier/novel/pooled_loss": 1.17,
    }
    res_bf = verify_and_optionally_backfill(
        bus=bus, api_key="dummy", backfill=True, wandb_module=_FakeWandb
    )
    assert res_bf["all_verified"] is True
    assert state_box["summary"]["moe/bias_std"] == pytest.approx(1.25)
    assert state_box["summary"]["activations/residual_rms"] == pytest.approx(12.4)
    assert state_box["summary"]["logits/logsumexp_sq"] == pytest.approx(45.7)


def test_expanded_analysis_covariates_cooldown_core_sensitivity_and_pilot_comparison() -> None:
    """Exercise structural covariates, cooldown/boundary diagnostics, core-only sensitivity, and pilot comparison."""
    from reference_isoflops.analysis import analyze_receipts
    from reference_isoflops.spec import build_endpoint_extension_spec, build_production_manifest

    specs = build_production_manifest() + [
        build_endpoint_extension_spec(budget_label="3e18", side="low")
    ]
    d_opt_true = {"1e18": 10e9, "3e18": 22e9, "1e19": 50e9, "3e19": 120e9}
    l_opt_true = {"1e18": 1.172, "3e18": 1.158, "1e19": 1.132, "3e19": 1.097}
    nov_opt_true = {"1e18": 1.184, "3e18": 1.172, "1e19": 1.159, "3e19": 1.147}

    receipts: list[dict[str, Any]] = []
    for sp in specs:
        bl = sp.budget_label
        toks = float(sp.realized_tokens)
        dx = math.log10(toks / d_opt_true[bl])
        dl = float(sp.hidden_size) / float(sp.num_hidden_layers)
        # Inject exact +0.12 mnat per unit (d/L - 89.0) sawtooth plus -0.50 mnat odd-64 offset.
        tooth = 0.00012 * (dl - 89.0) + (-0.00050 if sp.hidden_size % 128 == 64 else 0.0)
        vl = l_opt_true[bl] + 0.025 * (dx**2) + tooth
        vn = nov_opt_true[bl] + 0.020 * (dx**2) + 0.8 * tooth
        vp = vn + 0.001
        pre_dx = math.log10((0.8 * toks) / (0.8 * d_opt_true[bl]))
        pre_vl = l_opt_true[bl] + 0.015 + 0.025 * (pre_dx**2)
        pre_vn = nov_opt_true[bl] + 0.011 + 0.020 * (pre_dx**2)
        receipts.append(
            {
                "run_id": sp.run_id,
                "budget_label": bl,
                "hidden_size": sp.hidden_size,
                "status": "completed",
                "is_smoke": False,
                "spec": asdict(sp),
                "total_tokens": sp.realized_tokens,
                "wall_seconds": 600.0,
                "world_size": sp.world_size,
                "cumulative_gpu_hours": 10.0,
                "final_val": {
                    "val/loss": vl,
                    "val/domain_loss": vl - 0.015,
                    "val/novel_loss": vn,
                    "val/homologous_loss": vl - 0.017,
                    "val/10to1/tier/novel/pooled_loss": vp,
                    "per_domain_10to1": {
                        "prokaryotes": {"combined": vl - 0.04},
                        "eukaryotes": {"combined": vl + 0.03},
                        "viruses": {"combined": vl - 0.02},
                    },
                },
                "final_val_seed42": {
                    "val/loss": vl + 0.00004,
                    "val/10to1/tier/novel/pooled_loss": vp - 0.0006,
                },
                "bridge_meta": {
                    "seed42_minus_seed2026_val_loss_mnat": 0.04,
                    "seed42_minus_seed2026_novel_pooled_mnat": -0.60,
                },
                "pre_cooldown_val": {
                    "val/loss": pre_vl,
                    "val/novel_loss": pre_vn,
                },
                "telemetry": {
                    "lr_diagnostic": {
                        "reproj_loss_penalty": 0.005,
                        "norm_shrinkage": 0.05,
                    },
                    "moe_bias_std": {"final": 1.0},
                    "activations_residual_rms": {"final": 15.0},
                    "logits_logsumexp_sq": {"final": 5.0},
                    "peak_mem_gb": 50.0,
                    "median_mfu_percent": 10.0,
                },
            }
        )

    # Synthetic Pilot #643 evidence covering all 4 matched budgets + 1e20 anchor.
    pilot_summary: dict[str, Any] = {
        "parabolas": {
            "primary_10_1_all": {},
            "primary_10_1_d128": {},
            "tier_novel_all": {},
        }
    }
    pilot_runs: list[dict[str, Any]] = []
    for bl, c_val, l_off in (
        ("1e18", 1e18, 0.003),
        ("3e18", 3e18, 0.004),
        ("1e19", 1e19, 0.010),
        ("3e19", 3e19, 0.020),
    ):
        pilot_summary["parabolas"]["primary_10_1_all"][bl] = {
            "d_opt_tokens": d_opt_true[bl] * 0.85,
            "loss_opt": l_opt_true[bl] + l_off,
        }
        pilot_summary["parabolas"]["primary_10_1_d128"][bl] = {
            "d_opt_tokens": d_opt_true[bl] * 0.80,
            "loss_opt": l_opt_true[bl] + l_off,
        }
        pilot_summary["parabolas"]["tier_novel_all"][bl] = {
            "d_opt_tokens": d_opt_true[bl] * 0.85,
            "loss_opt": nov_opt_true[bl] + 0.005,
        }
        for w in (256, 384, 512, 640, 768):
            toks = c_val / (1.0e8 * ((w / 384.0) ** 3))
            dx = math.log10(toks / (d_opt_true[bl] * 0.85))
            pilot_runs.append(
                {
                    "spec": {"budget_flops": c_val, "hidden_size": w},
                    "total_tokens": toks,
                    "primary_loss": l_opt_true[bl] + l_off + 0.025 * (dx**2),
                    "final_step": 15000,
                }
            )
    pilot_summary["parabolas"]["primary_10_1_all"]["1e20"] = {
        "d_opt_tokens": 1.76e11,
        "loss_opt": 1.09,
    }
    pilot_summary["parabolas"]["primary_10_1_d128"]["1e20"] = {
        "d_opt_tokens": 1.65e11,
        "loss_opt": 1.09,
    }

    out = analyze_receipts(receipts, pilot_summary=pilot_summary, pilot_runs=pilot_runs)
    assert out["completed_runs"] == 29
    assert out["total_realized_gpu_hours"] == pytest.approx(290.0)
    assert out["per_budget_gpu_hours"]["3e18"]["n_runs"] == 8
    assert out["per_budget_gpu_hours"]["3e18"]["extension_gpu_hours"] == pytest.approx(10.0)

    # Structural covariates recover positive d/L slope, negative odd-64 offset, and parabola-adjusted eff_dof.
    cov_vl = out["structural_covariates"]["val/loss"]
    assert cov_vl["pooled_parabola_dof"] == 17
    assert cov_vl["d_over_l_univariate"]["eff_dof"] == 16
    assert cov_vl["d_over_l_univariate"]["pearson_r"] > 0.5
    assert cov_vl["d_over_l_univariate"]["se_slope_mnat"] > 0.0
    assert 0.0 <= cov_vl["d_over_l_univariate"]["p_value"] < 0.05
    assert cov_vl["joint_dl_plus_odd64"]["eff_dof"] == 15
    assert cov_vl["joint_dl_plus_odd64"]["beta_d_over_l_mnat"] > 0.05
    assert cov_vl["joint_dl_plus_odd64"]["beta_odd64_mnat"] < -0.2
    assert 0.0 <= cov_vl["joint_dl_plus_odd64"]["p_d_over_l"] < 0.05
    assert 0.0 <= cov_vl["joint_dl_plus_odd64"]["p_odd64"] < 0.05
    assert cov_vl["joint_dl_plus_odd64"]["r2"] > 0.7

    # Per-domain optima and seed-42 bridge offset populated cleanly from real receipt schema.
    for bl in ("1e18", "3e18", "1e19", "3e19"):
        for dom in ("prokaryotes", "eukaryotes", "viruses"):
            assert dom in out["per_domain_optima"][bl]
            assert out["per_domain_optima"][bl][dom]["d_opt_tokens"] > 0.0
            assert out["per_domain_optima"][bl][dom]["l_opt"] > 0.5
    seed_off = out["seed42_vs_seed2026_offset"]
    assert seed_off["n_runs"] == 29
    assert seed_off["val_loss_mean_mnat"] == pytest.approx(0.04)
    assert seed_off["novel_pooled_mean_mnat"] == pytest.approx(-0.60)

    # Cooldown and boundary summary populated with concrete non-null telemetry values.
    cbd = out["cooldown_and_boundary_diagnostics"]
    assert "tokens_val/novel_loss" in cbd["pre_cooldown_holdout_3e19"]
    in_box = cbd["calibration_box_summary"]["inside_660_box"]
    out_box = cbd["calibration_box_summary"]["outside_660_box"]
    assert in_box["count"] > 0 and out_box["count"] > 0
    assert in_box["reproj_count"] == in_box["count"]
    assert out_box["reproj_count"] == out_box["count"]
    assert in_box["reproj_loss_penalty_mnat_min_med_max"] == pytest.approx([5.0, 5.0, 5.0])
    assert in_box["residual_rms_min_med_max"] == pytest.approx([15.0, 15.0, 15.0])
    assert out_box["moe_bias_std_min_med_max"] == pytest.approx([1.0, 1.0, 1.0])

    # Core-only sensitivity excludes the single ext- run.
    core_sens = out["core_only_sensitivity"]
    assert core_sens is not None
    assert core_sens["completed_runs"] == 28
    assert core_sens["total_realized_gpu_hours"] == pytest.approx(280.0)

    # Pilot comparison yields negative seed-42 deltas across all 4 budgets.
    pc = out["pilot_comparison"]
    assert pc is not None
    for bl in ("1e18", "3e18", "1e19", "3e19"):
        assert pc["per_budget"][bl]["delta_val_loss_seed42_mnat"] < 0.0
        assert pc["per_budget"][bl]["delta_tier_novel_seed42_mnat"] < 0.0


def test_narrow_width_extension_specs_allowlist_and_roundtrip() -> None:
    specs = build_narrow_width_extension_specs()
    assert [s.run_id for s in specs] == [
        "ext-c1e19-d320",
        "ext-c1e19-d256",
        "ext-c3e19-d384",
        "ext-c3e19-d320",
    ]
    by_id = {s.run_id: s for s in specs}

    s1 = by_id["ext-c1e19-d320"]
    assert (s1.hidden_size, s1.num_hidden_layers, s1.moe_intermediate_size) == (320, 4, 160)
    assert (s1.global_batch_size, s1.total_steps) == (512, 33799)
    assert (s1.world_size, s1.microbatch_size, s1.grad_accum_steps, s1.ep) == (16, 16, 2, 1)
    assert s1.allow_multi_epoch is False
    assert s1.wandb_run_id == "mdna-exp661-ext-c1e19-d320"

    s1b = by_id["ext-c1e19-d256"]
    assert (s1b.hidden_size, s1b.num_hidden_layers, s1b.moe_intermediate_size) == (256, 3, 128)
    assert (s1b.global_batch_size, s1b.total_steps) == (768, 43833)
    assert (s1b.world_size, s1b.microbatch_size, s1b.grad_accum_steps, s1b.ep) == (32, 24, 1, 1)
    assert s1b.bcrit_capped is True
    assert s1b.allow_multi_epoch is False
    assert s1b.realized_tokens == 275_773_390_848
    assert s1b.realized_tokens <= 300_000_000_000
    assert s1b.muonh_lr == pytest.approx(0.007130583374125437)
    assert s1b.adam_lr == pytest.approx(0.00889468970088407)
    assert s1b.wandb_run_id == "mdna-exp661-ext-c1e19-d256"

    s2 = by_id["ext-c3e19-d384"]
    assert (s2.hidden_size, s2.num_hidden_layers, s2.moe_intermediate_size) == (384, 4, 192)
    assert (s2.global_batch_size, s2.total_steps) == (896, 42178)
    assert (s2.world_size, s2.microbatch_size, s2.grad_accum_steps, s2.ep) == (32, 14, 2, 1)
    assert s2.allow_multi_epoch is True
    assert s2.realized_tokens > 300_000_000_000
    assert s2.wandb_run_id == "mdna-exp661-ext-c3e19-d384"

    s3 = by_id["ext-c3e19-d320"]
    assert (s3.hidden_size, s3.num_hidden_layers, s3.moe_intermediate_size) == (320, 4, 160)
    assert (s3.global_batch_size, s3.total_steps) == (1024, 50699)
    assert (s3.world_size, s3.microbatch_size, s3.grad_accum_steps, s3.ep) == (32, 16, 2, 1)
    assert s3.allow_multi_epoch is True
    assert s3.realized_tokens > 400_000_000_000
    assert s3.wandb_run_id == "mdna-exp661-ext-c3e19-d320"

    # JSON roundtrip preserves multi-epoch opt-in, while legacy dicts omit it safely.
    for s in specs:
        assert IsoFlopRunSpec.from_dict(s.to_dict()) == s
    legacy_dict = s1.to_dict()
    legacy_dict.pop("allow_multi_epoch")
    assert IsoFlopRunSpec.from_dict(legacy_dict).allow_multi_epoch is False

    # Unapproved multi-epoch widths are rejected even with allow_multi_epoch=True.
    with pytest.raises(ValueError, match="below d=448"):
        build_endpoint_extension_spec(
            budget_label="3e19",
            side="low",
            width_override=256,
            allow_multi_epoch=True,
        )


def test_multi_epoch_wrap_and_resume_parity_across_boundary(tmp_path: Path) -> None:
    seq_len = 64
    bases = np.array(list("ACGTacgt"))
    rng = np.random.default_rng(123)
    shards: list[ParquetShardInfo] = []
    for sid, counts_list in {"stratum_a": [5, 7], "stratum_b": [4, 4], "stratum_c": [6]}.items():
        sdir = tmp_path / "data" / f"stratum={sid}"
        sdir.mkdir(parents=True)
        wid = 0
        for part_i, n_win in enumerate(counts_list):
            seqs = ["".join(rng.choice(bases, size=seq_len)) for _ in range(n_win)]
            tbl = pa.table(
                {
                    "stratum": pa.array([sid] * n_win, type=pa.string()),
                    "window_id": pa.array(list(range(wid, wid + n_win)), type=pa.int64()),
                    "text": pa.array(seqs, type=pa.string()),
                }
            )
            shard_path = sdir / f"part-{part_i:05d}.parquet"
            pq.write_table(tbl, shard_path, row_group_size=3)
            shards.append(
                ParquetShardInfo(
                    uri=str(shard_path),
                    stratum=sid,
                    windows=n_win,
                    tokens=n_win * seq_len,
                    size_bytes=shard_path.stat().st_size,
                    window_id_start=wid,
                    window_id_end=wid + n_win,
                    row_groups=pq.ParquetFile(shard_path).num_row_groups,
                )
            )
            wid += n_win

    gbs = 4
    total_steps = 15  # 60 slots across 26 windows (2.31 epochs; mid-step wrap at step 6)
    indices = [0, 1, 2, 3]
    sync = SequentialParquetSampler(
        shards, global_batch_size=gbs, seed=42, seq_len=seq_len, validate_schema=False
    )
    ref_batches = []
    ref_asgns = []
    try:
        for st in range(total_steps):
            batch, _sh, _st, asgns = sync.sample_batch_with_meta(st, indices)
            ref_batches.append(batch)
            ref_asgns.append(asgns)
    finally:
        sync.close()

    # Exact mid-step wrap at step 6 (slots 24..27) and epoch-2 at step 13 (slots 52..55).
    assert [a.epoch for a in ref_asgns[6]] == [0, 0, 1, 1]
    assert [a.epoch for a in ref_asgns[13]] == [2, 2, 2, 2]
    flat = [a for step_a in ref_asgns for a in step_a]
    assert [(a.stratum, a.window_id) for a in flat[:26]] == [
        (a.stratum, a.window_id) for a in flat[26:52]
    ]

    # Repeated epoch-1 windows receive fresh deterministic MLM masks and mixed RC draws.
    distinct_masks = sum(
        1
        for s0 in range(26)
        if not np.array_equal(
            ref_batches[s0 // gbs].labels[s0 % gbs],
            ref_batches[(s0 + 26) // gbs].labels[(s0 + 26) % gbs],
        )
    )
    assert distinct_masks == 26

    # Resuming right before, on, and after the epoch boundary matches continuous stream bitwise.
    cache_dir = tmp_path / "cache"
    for start_st in (0, 5, 6, 7):
        with PrefetchingParquetLoader(
            shards,
            start_step=start_st,
            end_step=total_steps,
            global_batch_size=gbs,
            sample_indices=indices,
            seed=42,
            seq_len=seq_len,
            validate_schema=False,
            num_workers=2,
            prefetch_steps=4,
            local_cache_dir=cache_dir,
            local_cache_max_bytes=1024,
            use_subprocess=False,
        ) as loader:
            for st in range(start_st, total_steps):
                got = loader.next_batch(st)
                exp = ref_batches[st]
                assert np.array_equal(got.input_ids, exp.input_ids)
                assert np.array_equal(got.labels, exp.labels)
                assert np.array_equal(got.is_rc, exp.is_rc)
                assert loader.last_assignments == ref_asgns[st]


def test_multi_epoch_sensitivity_compares_3e19_with_and_without_gt_300b() -> None:
    receipts_dir = Path(__file__).resolve().parents[1] / "evidence" / "run_receipts"
    receipts = [
        json.loads(rp.read_text(encoding="utf-8")) for rp in sorted(receipts_dir.glob("*.json"))
    ]
    out = analyze_receipts(receipts)
    assert out["completed_runs"] == 33
    ms = out["multi_epoch_sensitivity"]
    assert ms is not None
    assert ms["single_epoch_completed_runs"] == 31
    assert [r["run_id"] for r in ms["multi_epoch_runs"]] == [
        "ext-c3e19-d320",
        "ext-c3e19-d384",
    ]
    cmp_vl = ms["parabolas_3e19_comparison"]["val/loss"]
    assert cmp_vl["with_multi_epoch"]["n_points"] == 9
    assert cmp_vl["without_multi_epoch"]["n_points"] == 7
    cmp_vn = ms["parabolas_3e19_comparison"]["val/novel_loss"]
    assert cmp_vn["with_multi_epoch"]["n_points"] == 9
    assert cmp_vn["without_multi_epoch"]["n_points"] == 7
    assert abs(cmp_vn["delta_l_opt_mnat"]) < 1.0


def test_deeper_holdout_d640_l8_spec_model_instantiation_and_single_epoch_guard(
    tmp_path: Path,
) -> None:
    spec = build_deeper_holdout_d640_l8_spec()
    assert spec.run_id == "ext-c1p46e20-d640-l8"
    assert spec.wandb_run_id == "mdna-exp661-ext-c1p46e20-d640-l8"
    assert spec.hidden_size == 640
    assert spec.num_hidden_layers == 8
    assert spec.hidden_size / spec.num_hidden_layers == pytest.approx(80.0)
    assert spec.moe_intermediate_size == 320
    assert spec.shared_expert_intermediate_size == 640
    assert spec.total_params == 1_311_817_280
    assert spec.active_params == 73_186_880
    assert spec.train_flops_per_token == 487_292_928
    assert spec.global_batch_size == 896
    assert spec.world_size == 128
    assert spec.ep == 1
    assert spec.activation_checkpointing is False
    assert spec.microbatch_size == 7
    assert spec.grad_accum_steps == 1
    assert spec.total_steps == 40800
    assert spec.warmup_steps == 408
    assert spec.decay_steps == 8160
    assert spec.decay_start_step == 32640
    assert spec.realized_tokens == 40800 * 896 * 8192
    assert spec.realized_tokens < 300_000_000_000
    assert spec.allow_multi_epoch is False
    assert spec.bcrit_capped is True
    assert spec.temporary_checkpoint_every == 2500
    assert (
        spec.temporary_checkpoint_root
        == "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp661/tmp/ext-c1p46e20-d640-l8"
    )
    assert (
        spec.final_eval_checkpoint_root
        == "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp661/final_eval/ext-c1p46e20-d640-l8"
    )

    # Exact ScalingHeuristic HP parity for hidden_size=640, tokens=realized_tokens.
    rec = ScalingHeuristic().recommend(hidden_size=640, tokens=spec.realized_tokens)
    assert rec.model_spec.num_hidden_layers == 7
    assert spec.muonh_lr == pytest.approx(rec.train_config.muonh_lr)
    assert spec.adam_lr == pytest.approx(rec.train_config.adam_lr)
    assert spec.epsilon == pytest.approx(rec.train_config.epsilon)
    assert spec.beta1 == pytest.approx(0.9426)
    assert spec.beta2 == pytest.approx(0.98)
    assert spec.muon_momentum == pytest.approx(0.8887)

    # Checked-in spec JSON matches builder output round-trip.
    checked_in = (
        Path(__file__).resolve().parents[1] / "evidence" / "specs" / "ext-c1p46e20-d640-l8.json"
    )
    loaded = IsoFlopRunSpec.from_dict(json.loads(checked_in.read_text(encoding="utf-8")))
    assert loaded == spec

    # Verify TrainRunConfig and actual instantiated model use num_hidden_layers=8 (not default 7).
    cfg = build_train_run_config(
        loaded,
        metrics_path=tmp_path / "metrics.jsonl",
        wandb_api_key="test-key",
        git_sha="deadbeef",
        gpu_type="H100",
    )
    assert cfg.model_spec.num_hidden_layers == 8
    assert cfg.model_spec.num_heads == 20
    assert cfg.backend.ssd is SsdBackendKind.TRITON
    assert cfg.backend.moe is MoeBackendKind.GROUPED_MM
    assert cfg.backend.conv is ConvBackendKind.TRITON
    assert cfg.lr_diagnostic is not None
    assert cfg.validation is not None
    assert cfg.validation.eval_every == 32640
    assert cfg.checkpoint.save_final is True
    assert cfg.checkpoint.temporary_every == 2500

    hf_cfg = BiMamba2MoeConfig.from_spec(cfg.model_spec)
    with torch.device("meta"):
        model = BiMamba2MoeForMaskedLM(hf_cfg)
    assert len(model.model.layers) == 8
    assert sum(p.numel() for p in model.parameters()) == spec.total_params

    # Single-epoch guard rejects >300B realized tokens when allow_multi_epoch is False.
    with pytest.raises(ValueError, match="single-epoch 300B"):
        IsoFlopRunSpec(
            **{
                **dataclasses.asdict(spec),
                "realized_tokens": 300_000_000_001,
            }
        )


def test_deeper_holdout_128_h100_topology_submit_and_analysis_isolation(tmp_path: Path) -> None:
    spec = build_deeper_holdout_d640_l8_spec()
    replicas, nproc = resolve_topology_for_world_size(spec.world_size)
    assert (replicas, nproc) == (16, 8)

    argv = build_gpu_submit_argv(
        job_name="mdna-exp661-ext-c1p46e20-d640-l8",
        bus_root="s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp661/bus-prod",
        spec_rels=["specs/ext-c1p46e20-d640-l8.json"],
        target_cluster="cw-us-east-02a",
        nproc_per_node=nproc,
        replicas=replicas,
        user="eczech",
        priority="batch",
        timeout_seconds=spec.timeout_seconds,
        enable_wandb=spec.enable_wandb,
        git_sha="deadbeef",
        no_wait=True,
    )
    assert "--gpu" in argv and argv[argv.index("--gpu") + 1] == "H100x8"
    assert "--replicas" in argv and argv[argv.index("--replicas") + 1] == "16"
    assert "--priority" in argv and argv[argv.index("--priority") + 1] == "batch"
    assert "--user" in argv and argv[argv.index("--user") + 1] == "eczech"
    assert "--secret-behavior" in argv and argv[argv.index("--secret-behavior") + 1] == "isolate"
    assert (
        "--secret-ref" in argv and argv[argv.index("--secret-ref") + 1] == DEFAULT_WANDB_SECRET_REF
    )
    assert (
        "exec uv run --locked --python-preference only-managed python -m reference_isoflops.submit launch-gang --nproc-per-node 8 --expect-replicas 16"
        in argv[-1]
    )

    # Verify non-ladder holdout receipt does not perturb 33-run ladder analysis.
    receipts_dir = Path(__file__).resolve().parents[1] / "evidence" / "run_receipts"
    ladder_receipts = [
        json.loads(rp.read_text(encoding="utf-8")) for rp in sorted(receipts_dir.glob("*.json"))
    ]
    fake_holdout_receipt = {
        "run_id": spec.run_id,
        "budget_label": spec.budget_label,
        "run_kind": spec.run_kind,
        "is_smoke": False,
        "status": "completed",
        "total_tokens": spec.realized_tokens,
        "cumulative_gpu_hours": 450.0,
        "final_val": {k: 1.05 for k in REQUIRED_SUMMARY_KEYS[:5]},
        "wandb": {"run_id": spec.wandb_run_id},
        "spec": spec.to_dict(),
    }
    out_with_holdout = analyze_receipts([*ladder_receipts, fake_holdout_receipt])
    assert out_with_holdout["completed_runs"] == 33

    # Verify wandb_verify checks holdout receipt alongside ladder runs.
    bus = BusClient(str(tmp_path / "bus"))
    bus.write_json(f"results/{spec.run_id}.json", fake_holdout_receipt)

    class _FakeRun:
        def __init__(self) -> None:
            self.state = "finished"
            self.url = (
                f"https://forge.coreweave.com/wandb/eric-czech/marin-dna-2/runs/{spec.wandb_run_id}"
            )
            self.summary = {
                "_step": spec.total_steps - 1,
                **{k: 1.0 for k in REQUIRED_SUMMARY_KEYS},
            }

        def history(self, samples: int = 20, pandas: bool = False) -> list[dict[str, float]]:
            return [{"_step": 0, "train/loss": 1.1}]

    class _FakeApi:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def run(self, path: str) -> _FakeRun:
            assert path.endswith(spec.wandb_run_id)
            return _FakeRun()

    class _FakeWandb:
        Api = _FakeApi

    wb_summary = verify_and_optionally_backfill(bus=bus, api_key="dummy", wandb_module=_FakeWandb())
    assert wb_summary["all_verified"] is True
    assert wb_summary["verified_count"] == 1
    assert wb_summary["runs"][0]["run_id"] == spec.run_id
