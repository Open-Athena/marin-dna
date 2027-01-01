"""High-signal unit tests for the Issue #661 Reference IsoFLOPs pipeline."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic

from reference_isoflops.analysis import (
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
from reference_isoflops.scheduler import (
    ActiveJobRecord,
    PeerCapacity,
    fetch_active_user_jobs,
    plan_next_submissions,
)
from reference_isoflops.spec import (
    BRIDGE_EVAL_SEED,
    build_endpoint_extension_spec,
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
