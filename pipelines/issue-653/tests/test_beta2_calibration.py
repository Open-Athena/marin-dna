"""Behavioral unit tests for the Issue #653 calibration pipeline."""

from __future__ import annotations

import json
import math
import os
import signal
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from marin_dna.backends.ops import ConvBackendKind, MoeBackendKind, SsdBackendKind
from marin_dna.training.lr_schedule import LrScheduleKind

from beta2_calibration.analysis import analyze_calibration
from beta2_calibration.plots import render_calibration_figure
from beta2_calibration.runner import (
    build_train_run_config,
    deduplicate_step_rows,
    extract_final_validation,
    summarize_telemetry,
    validate_completed_receipt,
)
from beta2_calibration.s3_bus import BusClient
from beta2_calibration.spec import (
    PINNED_WANDB_PREFIX,
    SCALED_LR_COEFF,
    CalibrationRunSpec,
    build_production_grid,
    build_smoke_spec,
)
from beta2_calibration.submit import (
    build_cpu_verify_argv,
    build_gpu_submit_argv,
    resolve_gang_coordination,
    resolve_master_endpoint_url,
    resolve_topology_for_world_size,
    run_with_sigterm_forwarding,
    stage_specs_to_bus,
)
from beta2_calibration.wandb_verify import (
    select_rows_for_backfill,
    verify_and_optionally_backfill,
)


def _make_receipt(
    *,
    slice_id: str,
    slice_index: int,
    batch_size: int,
    beta2: float,
    val_loss: float,
    tail_bias_std: float,
) -> dict[str, Any]:
    run_id = f"{slice_id}-b{batch_size}-b2-{str(beta2).replace('.', 'p')}"
    return {
        "run_id": run_id,
        "slice_id": slice_id,
        "slice_index": slice_index,
        "is_smoke": False,
        "status": "completed",
        "wall_seconds": 3600.0,
        "spec": {
            "global_batch_size": batch_size,
            "tokens": float(batch_size * 8192 * 9823),
            "total_steps": 9823,
            "beta2": beta2,
            "wandb_run_id": f"{PINNED_WANDB_PREFIX}-{run_id}",
        },
        "final_val": {
            "val/loss": val_loss,
            "val/domain_loss": val_loss + 0.01,
            "val/novel_loss": val_loss + 0.02,
            "val/homologous_loss": val_loss - 0.01,
            "val/1to1/loss": val_loss + 0.03,
        },
        "telemetry": {
            "tail_moe_bias_std": tail_bias_std,
            "max_moe_bias_std": tail_bias_std + 0.05,
            "max_moe_bias_std_step": 5000,
            "midrun_bias_std_spike": False,
            "tail_activations_residual_rms": 1.2,
            "tail_logits_logsumexp_sq": 12.0,
            "lr_diagnostic": {
                "reproj_loss_penalty": 0.001,
                "norm_shrinkage": 0.02,
            },
        },
        "wandb": {"run_id": f"{PINNED_WANDB_PREFIX}-{run_id}"},
    }


def test_production_grid_matches_pinned_spec_table(tmp_path: Path) -> None:
    specs = build_production_grid()
    assert len(specs) == 13
    assert math.isclose(SCALED_LR_COEFF, 0.799332, abs_tol=1e-9)

    by_slice: dict[str, list[CalibrationRunSpec]] = {}
    for s in specs:
        by_slice.setdefault(s.slice_id, []).append(s)

    assert [len(by_slice["s1"]), len(by_slice["s2"]), len(by_slice["s3"])] == [5, 5, 3]

    s1 = by_slice["s1"][0]
    assert (s1.global_batch_size, s1.total_steps, s1.warmup_steps, s1.decay_steps) == (512, 9823, 98, 1965)
    assert math.isclose(s1.muonh_lr, 0.00807, abs_tol=5e-5)
    assert math.isclose(s1.adam_lr, 0.01006, abs_tol=5e-5)
    assert s1.world_size == 16 and s1.microbatch_size == 8

    s2 = by_slice["s2"][0]
    assert (s2.global_batch_size, s2.total_steps, s2.warmup_steps, s2.decay_steps) == (1024, 9823, 98, 1965)
    assert math.isclose(s2.muonh_lr, 0.00807, abs_tol=5e-5)
    assert math.isclose(s2.adam_lr, 0.01006, abs_tol=5e-5)
    assert s2.world_size == 32 and s2.grad_accum_steps == 4 and s2.microbatch_size == 8

    s3 = by_slice["s3"][0]
    assert (s3.global_batch_size, s3.total_steps, s3.warmup_steps, s3.decay_steps) == (2048, 7361, 74, 1472)
    assert math.isclose(s3.muonh_lr, 0.00932, abs_tol=5e-5)
    assert math.isclose(s3.adam_lr, 0.01162, abs_tol=5e-5)
    assert s3.world_size == 32 and s3.grad_accum_steps == 8 and s3.microbatch_size == 8

    s3_64 = next(s for s in build_production_grid(slice3_world_size=64) if s.slice_id == "s3")
    assert s3_64.world_size == 64 and s3_64.grad_accum_steps == 4 and s3_64.microbatch_size == 8

    seen_ids: set[str] = set()
    for s in specs:
        assert s.run_id not in seen_ids
        seen_ids.add(s.run_id)
        cfg = build_train_run_config(
            s,
            metrics_path=tmp_path / f"{s.run_id}.jsonl",
            wandb_api_key=None,
            git_sha="deadbeef",
            gpu_type="H100",
        )
        assert cfg.backend.ssd is SsdBackendKind.TRITON
        assert cfg.backend.moe is MoeBackendKind.GROUPED_MM
        assert cfg.backend.conv is ConvBackendKind.TRITON
        assert cfg.backend.activation_checkpointing is False
        assert cfg.parallel.ep == 1 and cfg.parallel.cp == 1
        assert cfg.lr_schedule.kind is LrScheduleKind.WSD
        assert cfg.lr_diagnostic is not None
        assert cfg.checkpoint.permanent_root is None
        assert cfg.checkpoint.save_final is False
        assert cfg.checkpoint.temporary_root is not None
        assert "/tmp/ttl=1d/" in cfg.checkpoint.temporary_root


def test_smoke_spec_is_distinct_from_production_and_builds_valid_train_config(tmp_path: Path) -> None:
    smoke = build_smoke_spec(run_suffix="t1", world_size=8, total_steps=20)
    prod_ids = {s.wandb_run_id for s in build_production_grid()}
    assert smoke.is_smoke is True
    assert smoke.wandb_run_id.startswith("mdna-exp653-smoke-")
    assert smoke.wandb_run_id not in prod_ids
    cfg = build_train_run_config(
        smoke,
        metrics_path=tmp_path / "smoke.jsonl",
        wandb_api_key=None,
        git_sha="deadbeef",
        gpu_type="H100",
    )
    assert cfg.lr_diagnostic is not None
    assert cfg.validation is not None and cfg.validation.eval_final is True


def test_telemetry_deduplication_warmup_exclusion_and_lr_diag_recovery() -> None:
    rows: list[dict[str, Any]] = []
    # Warmup spike at step 5 (should be ignored when warmup_steps=10); post-warmup spike at step 40.
    for step in range(100):
        if step == 5:
            bias = 4.0
        elif step == 40:
            bias = 2.2
        else:
            bias = 0.80 if step >= 90 else 0.90
        row: dict[str, Any] = {
            "step": step,
            "train/loss": 1.2 - 0.001 * step,
            "moe/bias_std": bias,
            "activations/residual_rms": 1.5,
            "logits/logsumexp_sq": 10.0,
            "throughput/duration": 0.5,
            "throughput/tokens_per_second_per_gpu": 100_000.0,
            "throughput/mfu": 40.0,
            "system/peak_mem_gb": 55.0,
        }
        if step == 79:
            row["optim/reproj_loss_penalty"] = 0.0012
            row["optim/norm_shrinkage"] = 0.031
        rows.append(row)

    # Duplicate steps 90..99 with resumed tail bias_std = 0.70.
    for step in range(90, 100):
        rows.append(
            {
                "step": step,
                "train/loss": 1.1,
                "moe/bias_std": 0.70,
                "activations/residual_rms": 1.4,
                "logits/logsumexp_sq": 9.5,
                "throughput/duration": 0.5,
                "throughput/tokens_per_second_per_gpu": 100_000.0,
                "throughput/mfu": 40.0,
                "system/peak_mem_gb": 56.0,
            }
        )

    assert len(deduplicate_step_rows(rows)) == 100
    summary = summarize_telemetry(rows, total_steps=100, warmup_steps=10, lr_diagnostics_out=None)
    assert summary["tail_start_step"] == 90
    assert summary["tail_step_count"] == 10
    assert math.isclose(summary["tail_moe_bias_std"], 0.70, abs_tol=1e-9)
    assert summary["max_moe_bias_std_step"] == 5
    assert summary["post_warmup_max_moe_bias_std_step"] == 40
    assert summary["midrun_bias_std_spike"] is True
    assert summary["lr_diagnostic"] is not None
    assert math.isclose(summary["lr_diagnostic"]["reproj_loss_penalty"], 0.0012, abs_tol=1e-9)

    # Warmup-only spike without post-warmup spike should NOT set midrun_bias_std_spike.
    no_pw_spike = [dict(r, **{"moe/bias_std": 0.85 if r["step"] == 40 else r["moe/bias_std"]}) for r in rows]
    summary2 = summarize_telemetry(no_pw_spike, total_steps=100, warmup_steps=10)
    assert summary2["midrun_bias_std_spike"] is False


def test_validate_completed_receipt_rejects_incomplete_or_nan() -> None:
    spec = build_smoke_spec(run_suffix="v1", world_size=8, total_steps=20)
    valid_val = {
        "step": 20,
        "val/loss": 1.2,
        "val/domain_loss": 1.21,
        "val/novel_loss": 1.25,
        "val/homologous_loss": 1.18,
    }
    valid_tel = {"tail_moe_bias_std": 0.75}
    validate_completed_receipt(spec=spec, final_step=20, final_val=valid_val, telemetry=valid_tel)

    with pytest.raises(RuntimeError, match="missing final validation"):
        validate_completed_receipt(spec=spec, final_step=20, final_val={}, telemetry=valid_tel)

    with pytest.raises(RuntimeError, match="non-finite"):
        validate_completed_receipt(
            spec=spec,
            final_step=20,
            final_val={**valid_val, "val/novel_loss": float("nan")},
            telemetry=valid_tel,
        )

    with pytest.raises(RuntimeError, match="expected 20"):
        validate_completed_receipt(spec=spec, final_step=19, final_val=valid_val, telemetry=valid_tel)


def test_bus_stage_roundtrip_and_rejects_nan(tmp_path: Path) -> None:
    bus = BusClient(str(tmp_path))
    specs = build_production_grid()[:2]
    rels = stage_specs_to_bus(bus, specs)
    assert len(rels) == 2
    loaded = CalibrationRunSpec.from_dict(bus.read_json(rels[0]) or {})
    assert loaded == specs[0]
    assert bus.list_files("specs") == sorted(rels)

    with pytest.raises(ValueError):
        bus.write_json("bad.json", {"x": float("nan")})


def test_submit_argv_exec_openbao_topology_and_cpu_peer_bounds() -> None:
    argv = build_gpu_submit_argv(
        job_name="mdna-exp653-s1-b512-b2-0p95",
        bus_root="s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp653/bus-prod",
        spec_rels=["specs/s1-b512-b2-0p95.json"],
        target_cluster="cw-rno2a",
        nproc_per_node=8,
        replicas=2,
        enable_wandb=True,
    )
    assert "--user" in argv and argv[argv.index("--user") + 1] == "eczech"
    assert "--priority" in argv and argv[argv.index("--priority") + 1] == "batch"
    assert "--secret-behavior" in argv and argv[argv.index("--secret-behavior") + 1] == "isolate"
    assert "--secret-ref" in argv and argv[argv.index("--secret-ref") + 1] == "secret/tasks/users/me/wandb"
    assert "api.forge.coreweave.com" in argv
    assert "IRIS_ENABLE_INSECURE_SECRET" not in " ".join(argv)
    # Final bash -c command must use exec so SIGTERM reaches the child directly.
    bash_cmd = argv[-1]
    assert "; exec uv run " in bash_cmd

    assert resolve_topology_for_world_size(16) == (2, 8)
    assert resolve_topology_for_world_size(32) == (4, 8)
    with pytest.raises(ValueError, match="Unsupported world_size"):
        resolve_topology_for_world_size(12)

    with pytest.raises(ValueError, match="CPU-capable peer"):
        build_cpu_verify_argv(
            job_name="mdna-exp653-verify",
            bus_root="s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp653/bus-prod",
            target_cluster="cw-us-west-01a",
        )


def test_run_with_sigterm_forwarding_delivers_signal_and_waits(tmp_path: Path) -> None:
    marker = tmp_path / "sigterm_handled.txt"
    ready = tmp_path / "ready.txt"
    child_code = (
        "import pathlib, signal, sys, time\n"
        f"ready = pathlib.Path({str(ready)!r})\n"
        f"marker = pathlib.Path({str(marker)!r})\n"
        "def _on_term(_sig, _frame):\n"
        "    marker.write_text('graceful', encoding='utf-8')\n"
        "    sys.exit(75)\n"
        "signal.signal(signal.SIGTERM, _on_term)\n"
        "ready.write_text('up', encoding='utf-8')\n"
        "for _ in range(200):\n"
        "    time.sleep(0.05)\n"
    )

    def _send_term_once_ready() -> None:
        while not ready.is_file():
            pass
        os.kill(os.getpid(), signal.SIGTERM)

    trigger = threading.Thread(target=_send_term_once_ready, daemon=True)
    trigger.start()
    rc = run_with_sigterm_forwarding([sys.executable, "-c", child_code])
    trigger.join(timeout=5.0)
    assert rc == 75
    assert marker.read_text(encoding="utf-8") == "graceful"


def test_gang_coordination_and_endpoint_resolution() -> None:
    env = {
        "IRIS_NUM_TASKS": "4",
        "IRIS_ADVERTISE_HOST": "10.0.0.15",
        "IRIS_TASK_ID": "/eczech/mdna-exp653-s2/2",
    }
    num_tasks, task_index, host = resolve_gang_coordination(expect_replicas=4, env=env)
    assert (num_tasks, task_index, host) == (4, 2, "10.0.0.15")

    with pytest.raises(RuntimeError, match="task_index is None"):
        resolve_gang_coordination(
            expect_replicas=4,
            env={
                "IRIS_NUM_TASKS": "4",
                "IRIS_ADVERTISE_HOST": "10.0.0.15",
                "IRIS_TASK_ID": "/eczech/mdna-exp653-s2",
            },
        )

    fake_resolver = SimpleNamespace(
        resolve=lambda _name: SimpleNamespace(
            endpoints=[SimpleNamespace(url="tcp://10.0.0.15:29501")]
        )
    )
    assert resolve_master_endpoint_url(fake_resolver, timeout_seconds=1.0) == ("10.0.0.15", "29501")


def test_wandb_verify_handles_none_step_and_monotonic_backfill(tmp_path: Path) -> None:
    bus = BusClient(str(tmp_path))
    receipt = _make_receipt(
        slice_id="s1", slice_index=1, batch_size=512, beta2=0.95, val_loss=1.0, tail_bias_std=0.75
    )
    receipt["spec"]["total_steps"] = 60
    bus.write_json("results/s1-b512-b2-0p95.json", receipt)
    metrics_lines = [
        json.dumps({"step": s, "train/loss": 1.5 - 0.005 * s, "moe/bias_std": 0.8})
        for s in range(60)
    ]
    bus.write_text("runs/s1-b512-b2-0p95/metrics.jsonl", "\n".join(metrics_lines) + "\n")

    # Verify select_rows_for_backfill strictly filters > after_step.
    filtered = select_rows_for_backfill([json.loads(line) for line in metrics_lines], after_step=40)
    assert all(int(r["step"]) > 40 for r in filtered)
    assert filtered[-1]["step"] == 59

    # Boundary-faked W&B client: initial run has _step=None and running state; after backfill, finishes.
    logged_steps: list[int] = []
    state_box = {"state": "running", "summary": {"_step": None}, "hist": []}

    class _FakeRun:
        def __init__(self) -> None:
            self.url = "https://forge.coreweave.com/wandb/eric-czech/marin-dna-2/runs/fake"

        @property
        def state(self) -> str:
            return str(state_box["state"])

        @property
        def summary(self) -> dict[str, Any]:
            return dict(state_box["summary"])

        def history(self, **_kwargs: Any) -> list[dict[str, Any]]:
            return list(state_box["hist"])

    class _FakeActiveRun:
        def log(self, payload: dict[str, Any], step: int) -> None:
            logged_steps.append(step)
            state_box["hist"].append({"_step": step, **payload})
            state_box["summary"]["_step"] = step

        def finish(self, exit_code: int = 0) -> None:
            assert exit_code == 0
            state_box["state"] = "finished"

    fake_wandb = SimpleNamespace(
        Api=lambda **_kw: SimpleNamespace(run=lambda _path: _FakeRun()),
        init=lambda **_kw: _FakeActiveRun(),
        Settings=lambda **_kw: None,
    )

    t_now = [0.0]

    def _now() -> float:
        t_now[0] += 1.0
        return t_now[0]

    summary = verify_and_optionally_backfill(
        bus=bus,
        api_key="fake-key",
        backfill=True,
        wandb_mod=fake_wandb,
        now_fn=_now,
        sleep_fn=lambda _dt: None,
    )
    assert summary["all_verified"] is True
    assert summary["verified_count"] == 1
    assert logged_steps[-1] == 59
    assert logged_steps == sorted(logged_steps)


def test_analysis_duplicate_guard_joint_selection_and_figure_render(tmp_path: Path) -> None:
    # 0.95 and 0.98 sit within 0.25 mnat on val/loss across all slices, while 0.95 has
    # decisively lower tail_moe_bias_std -> joint evaluation must select 0.95.
    receipts = [
        _make_receipt(slice_id="s1", slice_index=1, batch_size=512, beta2=0.85, val_loss=1.0020, tail_bias_std=1.10),
        _make_receipt(slice_id="s1", slice_index=1, batch_size=512, beta2=0.90, val_loss=1.0008, tail_bias_std=0.88),
        _make_receipt(slice_id="s1", slice_index=1, batch_size=512, beta2=0.95, val_loss=1.0002, tail_bias_std=0.72),
        _make_receipt(slice_id="s1", slice_index=1, batch_size=512, beta2=0.98, val_loss=1.0000, tail_bias_std=0.92),
        _make_receipt(slice_id="s1", slice_index=1, batch_size=512, beta2=0.99, val_loss=1.0018, tail_bias_std=0.98),
        _make_receipt(slice_id="s2", slice_index=2, batch_size=1024, beta2=0.85, val_loss=0.9822, tail_bias_std=1.05),
        _make_receipt(slice_id="s2", slice_index=2, batch_size=1024, beta2=0.90, val_loss=0.9810, tail_bias_std=0.85),
        _make_receipt(slice_id="s2", slice_index=2, batch_size=1024, beta2=0.95, val_loss=0.9802, tail_bias_std=0.70),
        _make_receipt(slice_id="s2", slice_index=2, batch_size=1024, beta2=0.98, val_loss=0.9800, tail_bias_std=0.90),
        _make_receipt(slice_id="s2", slice_index=2, batch_size=1024, beta2=0.99, val_loss=0.9819, tail_bias_std=0.96),
        _make_receipt(slice_id="s3", slice_index=3, batch_size=2048, beta2=0.90, val_loss=0.9612, tail_bias_std=0.84),
        _make_receipt(slice_id="s3", slice_index=3, batch_size=2048, beta2=0.95, val_loss=0.9602, tail_bias_std=0.68),
        _make_receipt(slice_id="s3", slice_index=3, batch_size=2048, beta2=0.98, val_loss=0.9600, tail_bias_std=0.88),
    ]
    analysis = analyze_calibration(receipts)
    assert analysis["recommended_min_beta2"] == 0.95
    assert analysis["boundary_extensions_needed"] == {}
    assert analysis["consistent_batch_shift"] is False
    assert analysis["needs_beta2_base_review"] is False

    # Duplicate (slice_id, beta2) receipt must raise ValueError.
    with pytest.raises(ValueError, match="Duplicate receipt"):
        analyze_calibration([*receipts, receipts[0]])

    for sid in ("s1", "s2", "s3"):
        row95 = next(r for r in analysis["slices"][sid]["runs"] if r["beta2"] == 0.95)
        assert math.isclose(row95["delta_val/loss_mnats"], 0.0, abs_tol=1e-9)

    svg_path = tmp_path / "fig1.svg"
    png_path = tmp_path / "fig1.png"
    render_calibration_figure(
        analysis,
        calibrated_min_beta2=0.95,
        output_svg=svg_path,
        output_png=png_path,
    )
    assert svg_path.is_file() and "<svg" in svg_path.read_text(encoding="utf-8")
    assert png_path.is_file() and png_path.stat().st_size > 10_000

    ext_receipts = [
        _make_receipt(slice_id="s3", slice_index=3, batch_size=2048, beta2=0.90, val_loss=0.9630, tail_bias_std=0.95),
        _make_receipt(slice_id="s3", slice_index=3, batch_size=2048, beta2=0.95, val_loss=0.9615, tail_bias_std=0.82),
        _make_receipt(slice_id="s3", slice_index=3, batch_size=2048, beta2=0.98, val_loss=0.9600, tail_bias_std=0.70),
    ]
    ext_analysis = analyze_calibration(ext_receipts)
    assert ext_analysis["boundary_extensions_needed"] == {"s3": "upper"}


def test_extract_final_validation_parses_real_validation_report_schema() -> None:
    from marin_dna.training.validation import ValidationLossBreakdown, ValidationReport

    m10 = ValidationLossBreakdown(
        phase1_loss=1.3814,
        tier_domain_loss={"combined": 1.3800, "novel": 1.3875, "homologous": 1.3798},
        tier_pooled_loss={"combined": 1.3814, "novel": 1.3880, "homologous": 1.3801},
        domain_tier_loss={},
        per_stratum_loss={},
    )
    m1 = ValidationLossBreakdown(
        phase1_loss=1.3801,
        tier_domain_loss={"combined": 1.3790, "novel": 1.3860, "homologous": 1.3788},
        tier_pooled_loss={"combined": 1.3801, "novel": 1.3865, "homologous": 1.3790},
        domain_tier_loss={},
        per_stratum_loss={},
    )
    report = ValidationReport(
        metrics_10to1=m10,
        metrics_1to1=m1,
        num_windows=35399,
        num_masked_tokens=18_690_545,
        duration=9.57,
        repeat_weight=0.1,
    )
    extracted = extract_final_validation([{"step": 20, "report": asdict(report)}])
    assert extracted["total_windows"] == 35399
    assert math.isclose(extracted["val/loss"], 1.3814, abs_tol=1e-9)
    assert math.isclose(extracted["val/domain_loss"], 1.3800, abs_tol=1e-9)
    assert math.isclose(extracted["val/novel_loss"], 1.3875, abs_tol=1e-9)
    assert math.isclose(extracted["val/homologous_loss"], 1.3798, abs_tol=1e-9)
    assert math.isclose(extracted["val/1to1/loss"], 1.3801, abs_tol=1e-9)
