"""Unit tests for Issue #655 critical batch size measurement pipeline."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import iris.client.client as iris_client_mod
import pytest
from marin_dna.backends.ops import ConvBackendKind, MoeBackendKind, SsdBackendKind
from marin_dna.training.lr_schedule import LrScheduleKind, plan_wsd_diagnostic_window
from marin_dna.training.validation_config import PINNED_VALIDATION_EVAL_SEED

from critical_batch_size import submit as submit_mod
from critical_batch_size.analysis import (
    REF_TOKENS_T0,
    analyze_receipts,
    bcrit_power_law,
    interpolate_direct_threshold_batch,
)
from critical_batch_size.plots import render_results_figure
from critical_batch_size.runner import (
    PREEMPT_EXIT_CODE,
    build_train_run_config,
    merge_resumed_step_rows,
    summarize_telemetry,
    validate_completed_receipt,
)
from critical_batch_size.s3_bus import BusClient
from critical_batch_size.spec import (
    PINNED_WANDB_PREFIX,
    CriticalBatchRunSpec,
    build_batch_extension_spec,
    build_lr_guard_spec,
    build_production_grid,
    build_smoke_spec,
)
from critical_batch_size.submit import (
    build_cpu_verify_argv,
    build_gpu_submit_argv,
    resolve_gang_coordination,
    resolve_master_endpoint_url,
    resolve_topology_for_world_size,
)
from critical_batch_size.wandb_verify import (
    REQUIRED_SUMMARY_KEYS,
    select_rows_for_backfill,
    verify_and_optionally_backfill,
)


def _make_synthetic_receipt(
    spec: CriticalBatchRunSpec,
    *,
    novel_loss: float,
    val_loss: float | None = None,
    reproj_penalty: float = 0.002,
    norm_shrinkage: float = 0.01,
) -> dict[str, Any]:
    v_loss = novel_loss - 0.006 if val_loss is None else val_loss
    return {
        "run_id": spec.run_id,
        "slice_id": spec.slice_id,
        "slice_index": spec.slice_index,
        "slice_label": spec.slice_label,
        "is_smoke": spec.is_smoke,
        "is_lr_guard": spec.is_lr_guard,
        "is_batch_extension": spec.is_batch_extension,
        "lr_guard_multiplier": spec.lr_guard_multiplier,
        "status": "completed",
        "wall_seconds": 3600.0,
        "final_step": spec.total_steps,
        "telemetry": {
            "num_steps_logged": spec.total_steps,
            "tail_moe_bias_std": 0.42,
            "tail_activations_residual_rms": 25.0,
            "tail_logits_logsumexp_sq": 110.0,
            "lr_diagnostic": {
                "step": spec.total_steps - spec.decay_steps,
                "window_name": "lr_diag_wsd",
                "reproj_loss_penalty": reproj_penalty,
                "norm_shrinkage": norm_shrinkage,
            },
        },
        "final_val": {
            "step": spec.total_steps,
            "total_windows": 35399,
            "val/loss": v_loss,
            "val/domain_loss": v_loss + 0.001,
            "val/novel_loss": novel_loss,
            "val/homologous_loss": v_loss - 0.002,
        },
        "wandb": {
            "run_id": spec.wandb_run_id,
            "url": f"https://forge.coreweave.com/wandb/eric-czech/marin-dna-2/runs/{spec.wandb_run_id}",
        },
        "spec": spec.to_dict(),
    }


def test_production_grid_matches_pinned_spec_numbers() -> None:
    specs = build_production_grid()
    assert len(specs) == 12

    by_slice: dict[str, list[CriticalBatchRunSpec]] = {}
    for sp in specs:
        by_slice.setdefault(sp.slice_id, []).append(sp)

    # Exact step counts pinned in spec.md.
    assert [s.total_steps for s in by_slice["s1"]] == [39291, 19646, 9823, 4911]
    assert [s.total_steps for s in by_slice["s2"]] == [39291, 19646, 9823, 4911]
    assert [s.total_steps for s in by_slice["s3"]] == [58889, 29445, 14722, 7361]

    # Exact batch sizes and GPU/microbatch/grad_accum layout.
    assert [(s.global_batch_size, s.world_size, s.microbatch_size, s.grad_accum_steps) for s in by_slice["s1"]] == [
        (32, 8, 4, 1),
        (64, 8, 8, 1),
        (128, 8, 8, 2),
        (256, 8, 8, 4),
    ]
    assert [(s.global_batch_size, s.world_size, s.microbatch_size, s.grad_accum_steps) for s in by_slice["s2"]] == [
        (128, 16, 8, 1),
        (256, 16, 8, 2),
        (512, 16, 8, 4),
        (1024, 32, 8, 4),
    ]
    assert [(s.global_batch_size, s.world_size, s.microbatch_size, s.grad_accum_steps) for s in by_slice["s3"]] == [
        (256, 32, 8, 1),
        (512, 32, 8, 2),
        (1024, 32, 8, 4),
        (2048, 32, 8, 8),
    ]

    # Exact LR coeff, muonh_lr endpoints, adam_lr ratio, beta2=0.98, and pinned optimizer constants.
    assert math.isclose(by_slice["s1"][0].lr_coeff, 0.666110, abs_tol=1e-9)
    assert math.isclose(by_slice["s2"][0].lr_coeff, 0.799332, abs_tol=1e-9)
    assert math.isclose(by_slice["s3"][0].lr_coeff, 0.799332, abs_tol=1e-9)

    assert round(by_slice["s1"][0].muonh_lr, 5) == 0.00336
    assert round(by_slice["s1"][-1].muonh_lr, 5) == 0.00950
    assert round(by_slice["s2"][0].muonh_lr, 5) == 0.00403
    assert round(by_slice["s2"][-1].muonh_lr, 5) == 0.01141
    assert round(by_slice["s3"][0].muonh_lr, 5) == 0.00329
    assert round(by_slice["s3"][-1].muonh_lr, 5) == 0.00932

    for sp in specs:
        assert sp.hidden_size == 512
        assert sp.seq_len == 8192
        assert sp.ep == 1 and sp.cp == 1
        assert sp.activation_checkpointing is False
        assert sp.microbatch_size <= 8
        assert math.isclose(sp.adam_lr / sp.muonh_lr, 1.2474, rel_tol=1e-6)
        assert math.isclose(sp.beta1, 0.9426, abs_tol=1e-9)
        assert math.isclose(sp.beta2, 0.98, abs_tol=1e-9)
        assert math.isclose(sp.muon_momentum, 0.8887, abs_tol=1e-9)
        assert math.isclose(sp.init_scale_mult, 3.2170, abs_tol=1e-9)
        assert math.isclose(sp.max_grad_norm, 1.0, abs_tol=1e-9)
        assert sp.wandb_run_id.startswith(f"{PINNED_WANDB_PREFIX}-")
        assert "/tmp/ttl=1d/" in sp.temporary_checkpoint_root
        assert sp.build_lr_schedule().kind is LrScheduleKind.WSD

        # Verify ValidationConfig works post-#663 (no eval_seed attribute) and LrDiagnosticConfig plans cleanly.
        vcfg = sp.build_validation_config()
        assert "eval_seed" not in {f.name for f in dataclasses.fields(vcfg)}
        assert vcfg.eval_seed == PINNED_VALIDATION_EVAL_SEED
        assert PINNED_VALIDATION_EVAL_SEED == 2026
        win = plan_wsd_diagnostic_window(
            sp.build_lr_schedule(),
            total_steps=sp.total_steps,
            config=sp.build_lr_diagnostic_config(),
        )
        assert win.target_step == sp.total_steps - sp.decay_steps
        assert win.window_steps == sp.decay_steps


def test_slice3_64gpu_override_guard_and_extension_specs() -> None:
    specs_64 = build_production_grid(slice3_large_batch_world_size=64)
    s3_1024 = next(s for s in specs_64 if s.slice_id == "s3" and s.global_batch_size == 1024)
    s3_2048 = next(s for s in specs_64 if s.slice_id == "s3" and s.global_batch_size == 2048)
    assert (s3_1024.world_size, s3_1024.microbatch_size, s3_1024.grad_accum_steps) == (64, 8, 2)
    assert (s3_2048.world_size, s3_2048.microbatch_size, s3_2048.grad_accum_steps) == (64, 8, 4)

    base = next(s for s in build_production_grid() if s.slice_id == "s3" and s.global_batch_size == 2048)
    guard = build_lr_guard_spec("s3")
    assert guard.is_lr_guard is True
    assert guard.global_batch_size == 2048
    assert guard.total_steps == base.total_steps
    assert math.isclose(guard.muonh_lr, base.muonh_lr * 0.7, rel_tol=1e-9)
    assert math.isclose(guard.adam_lr, base.adam_lr * 0.7, rel_tol=1e-9)
    assert math.isclose(guard.beta2, base.beta2, abs_tol=1e-9)
    assert math.isclose(guard.epsilon, base.epsilon, rel_tol=1e-9)

    ext = build_batch_extension_spec("s3", batch_size=4096, world_size=64)
    assert ext.is_batch_extension is True
    assert (ext.world_size, ext.microbatch_size, ext.grad_accum_steps) == (64, 8, 8)
    assert ext.total_steps == round(123.5e9 / (4096 * 8192))


def test_spec_invariants_reject_invalid_configurations() -> None:
    smoke = build_smoke_spec()
    raw = smoke.to_dict()

    with pytest.raises(ValueError, match="ep=1, cp=1"):
        CriticalBatchRunSpec.from_dict({**raw, "ep": 2})

    with pytest.raises(ValueError, match="activation_checkpointing=False"):
        CriticalBatchRunSpec.from_dict({**raw, "activation_checkpointing": True})

    with pytest.raises(ValueError, match="microbatch <= 8"):
        CriticalBatchRunSpec.from_dict({**raw, "global_batch_size": 128, "world_size": 8, "grad_accum_steps": 1})

    with pytest.raises(ValueError, match="tmp/ttl=1d/"):
        CriticalBatchRunSpec.from_dict({**raw, "temporary_checkpoint_root": "s3://marin-us-east-08a/permanent/ckpts"})

    with pytest.raises(ValueError, match="mdna-exp655"):
        CriticalBatchRunSpec.from_dict({**raw, "wandb_run_id": "bad-prefix-run"})


def test_train_run_config_uses_triton_and_grouped_mm(tmp_path: Path) -> None:
    smoke = build_smoke_spec()
    cfg = build_train_run_config(
        smoke,
        metrics_path=tmp_path / "metrics.jsonl",
        wandb_api_key="dummy-key",
        git_sha="deadbeef",
        gpu_type="H100",
    )
    assert cfg.backend.ssd is SsdBackendKind.TRITON
    assert cfg.backend.moe is MoeBackendKind.GROUPED_MM
    assert cfg.backend.conv is ConvBackendKind.TRITON
    assert cfg.backend.activation_checkpointing is False
    assert cfg.parallel.dp == smoke.world_size and cfg.parallel.ep == 1 and cfg.parallel.cp == 1
    assert cfg.lr_diagnostic is not None
    assert cfg.checkpoint.permanent_root is None
    assert "/tmp/ttl=1d/" in str(cfg.checkpoint.temporary_root)


def test_iris_submit_hygiene_and_sigterm_forwarding(tmp_path: Path) -> None:
    argv_single = build_gpu_submit_argv(
        job_name="mdna-exp655-s1-b32",
        bus_root="s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp655/bus-prod",
        spec_rels=["specs/s1-b32.json"],
        target_cluster="cw-rno2a",
        nproc_per_node=8,
        replicas=1,
    )
    joined = " ".join(argv_single)
    assert "--user eczech" in joined
    assert "--priority batch" in joined
    assert "--secret-behavior isolate" in joined
    assert "--secret-ref secret/tasks/users/me/wandb" in joined
    assert "--egress-allow api.forge.coreweave.com" in joined
    assert "--egress-allow forge.coreweave.com" in joined
    assert "IRIS_ENABLE_INSECURE_SECRET" not in joined
    assert "exec uv run --locked --python-preference only-managed" in argv_single[-1]

    argv_gang = build_gpu_submit_argv(
        job_name="mdna-exp655-s3-b2048",
        bus_root="s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp655/bus-prod",
        spec_rels=["specs/s3-b2048.json"],
        target_cluster="cw-us-west-01a",
        nproc_per_node=8,
        replicas=4,
    )
    assert "critical_batch_size.submit launch-gang" in argv_gang[-1]
    assert resolve_topology_for_world_size(32) == (4, 8)
    assert resolve_topology_for_world_size(64) == (8, 8)

    with pytest.raises(ValueError, match="CPU-capable peer"):
        build_cpu_verify_argv(
            job_name="mdna-exp655-verify",
            bus_root="s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp655/bus-prod",
            target_cluster="cw-us-west-01a",
        )

    # Gang coordination rejects loopback host and missing IRIS_NUM_TASKS.
    with pytest.raises(RuntimeError, match="IRIS_NUM_TASKS"):
        resolve_gang_coordination(expect_replicas=2, env={})
    with pytest.raises(RuntimeError, match="non-loopback"):
        resolve_gang_coordination(
            expect_replicas=2,
            env={"IRIS_NUM_TASKS": "2", "IRIS_ADVERTISE_HOST": "127.0.0.1", "IRIS_TASK_ID": "t/0"},
        )

    class _FakeEndpoint:
        def __init__(self, url: str) -> None:
            self.url = url

    class _FakeResolved:
        def __init__(self, url: str) -> None:
            self.endpoints = [_FakeEndpoint(url)]

    class _FakeResolver:
        def resolve(self, _name: str) -> _FakeResolved:
            return _FakeResolved("tcp://10.0.0.5:29500")

    assert resolve_master_endpoint_url(_FakeResolver()) == ("10.0.0.5", "29500")

    # Verify real SIGTERM forwarding to child process in an isolated wrapper subprocess.
    child_script = tmp_path / "sigterm_child.py"
    child_script.write_text(
        "import signal, sys, time\n"
        f"signal.signal(signal.SIGTERM, lambda _s, _f: sys.exit({PREEMPT_EXIT_CODE}))\n"
        "print(\"READY\", flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    wrapper_script = tmp_path / "sigterm_wrapper.py"
    wrapper_script.write_text(
        "import sys\n"
        "from critical_batch_size.submit import run_with_sigterm_forwarding\n"
        "sys.exit(run_with_sigterm_forwarding([sys.executable, sys.argv[1]]))\n",
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [sys.executable, str(wrapper_script), str(child_script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        assert ready_line == "READY"
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=10.0)
        assert rc == PREEMPT_EXIT_CODE
    finally:
        if proc.poll() is None:
            proc.kill()


def test_telemetry_summary_and_receipt_validation() -> None:
    smoke = build_smoke_spec(total_steps=20)
    rows = [
        {
            "step": s,
            "train/loss": 2.0 - 0.01 * s,
            "moe/bias_std": 0.40 + 0.001 * s,
            "activations/residual_rms": 24.0,
            "logits/logsumexp_sq": 100.0,
            "throughput/duration": 0.5,
            "throughput/tokens_per_second_per_gpu": 130000.0,
            "throughput/mfu": 35.0,
            "system/peak_mem_gb": 30.0,
        }
        for s in range(20)
    ]
    rows[15]["optim/reproj_loss_penalty"] = 0.0012
    rows[15]["optim/norm_shrinkage"] = 0.0045
    tel = summarize_telemetry(rows, total_steps=20, warmup_steps=2)
    assert tel["num_steps_logged"] == 20
    assert tel["lr_diagnostic"]["reproj_loss_penalty"] == pytest.approx(0.0012)
    assert tel["lr_diagnostic"]["norm_shrinkage"] == pytest.approx(0.0045)

    final_val = {
        "step": 20,
        "val/loss": 1.38,
        "val/domain_loss": 1.37,
        "val/novel_loss": 1.39,
        "val/homologous_loss": 1.36,
    }
    validate_completed_receipt(spec=smoke, final_step=20, final_val=final_val, telemetry=tel)

    bad_tel = {**tel, "lr_diagnostic": None}
    with pytest.raises(RuntimeError, match="lr_diagnostic"):
        validate_completed_receipt(spec=smoke, final_step=20, final_val=final_val, telemetry=bad_tel)

    bad_val = {**final_val, "val/novel_loss": float("nan")}
    with pytest.raises(RuntimeError, match="val/novel_loss"):
        validate_completed_receipt(spec=smoke, final_step=20, final_val=bad_val, telemetry=tel)


def test_joint_mccandlish_fit_guard_outcomes_and_plots(tmp_path: Path) -> None:
    grid = build_production_grid()
    true_a = 1.240
    true_b = 0.0165
    true_c = 0.0006
    true_b0 = 1800.0
    true_gamma = 0.48

    def _true_novel(t_val: float, batch: int) -> float:
        u = math.log(t_val / REF_TOKENS_T0)
        l0 = true_a - true_b * u + true_c * (u**2)
        slope = true_b - 2.0 * true_c * u
        bc = float(bcrit_power_law(t_val, true_b0, true_gamma, t0=REF_TOKENS_T0))
        return l0 + slope * math.log1p(batch / bc)

    # Case 1: Outcome 1 (excess LR at s3 B=2048 recovered by 0.7x guard).
    receipts_ex: list[dict[str, Any]] = []
    for sp in grid:
        nl = _true_novel(sp.tokens, sp.global_batch_size)
        reproj = 0.0015
        if sp.slice_id == "s3" and sp.global_batch_size == 2048:
            nl += 0.0035  # +3.5 mnat excess-LR bump
            reproj = 0.0095
        receipts_ex.append(_make_synthetic_receipt(sp, novel_loss=nl, reproj_penalty=reproj))

    guard_s3 = build_lr_guard_spec("s3")
    receipts_ex.append(
        _make_synthetic_receipt(
            guard_s3,
            novel_loss=_true_novel(guard_s3.tokens, guard_s3.global_batch_size),
            reproj_penalty=0.0018,
        )
    )

    analysis_ex = analyze_receipts(receipts_ex, n_bootstrap=20)
    assert analysis_ex["guard_summary"]["s3"]["guard_triggered"] is True
    tr_s3 = analysis_ex["guard_summary"]["s3"]["transitions"][0]
    assert tr_s3["outcome"] == "outcome_1_lr_excess"
    assert tr_s3["selected_lr_multiplier"] == pytest.approx(0.7)

    fit_5p = analysis_ex["primary_mccandlish_fits"]["5p_quad"]
    assert fit_5p["params"]["B0"] == pytest.approx(true_b0, rel=0.015)
    assert fit_5p["params"]["gamma"] == pytest.approx(true_gamma, abs=0.01)
    assert fit_5p["rmse_mnat"] < 0.05

    # Verify results overlay figure renders cleanly with guard transitions.
    svg_ex = tmp_path / "results_with_guard.svg"
    png_ex = tmp_path / "results_with_guard.png"
    render_results_figure(analysis_ex, out_svg=svg_ex, out_png=png_ex)
    assert svg_ex.is_file() and svg_ex.stat().st_size > 10_000
    assert png_ex.is_file() and png_ex.stat().st_size > 10_000

    # Case 2: Outcome 2 (true B_crit saturation: 0.7x LR is slightly worse, keep 1.0x).
    receipts_sat = [r for r in receipts_ex if not r["is_lr_guard"]]
    s3_top_1x = next(r for r in receipts_sat if r["slice_id"] == "s3" and r["spec"]["global_batch_size"] == 2048)
    receipts_sat.append(
        _make_synthetic_receipt(
            guard_s3,
            novel_loss=s3_top_1x["final_val"]["val/novel_loss"] + 0.0008,
            reproj_penalty=0.0012,
        )
    )
    analysis_sat = analyze_receipts(receipts_sat, n_bootstrap=10)
    tr_sat = analysis_sat["guard_summary"]["s3"]["transitions"][0]
    assert tr_sat["outcome"] == "outcome_2_true_bcrit_saturation"
    assert tr_sat["selected_lr_multiplier"] == pytest.approx(1.0)

    # Case 3: Flat-curve regime (no guard triggered, flat through B=2048).
    receipts_flat = [
        _make_synthetic_receipt(
            sp,
            novel_loss=1.25 - 0.016 * math.log(sp.tokens / REF_TOKENS_T0) + 0.0001 * math.log2(sp.global_batch_size / 32),
        )
        for sp in grid
    ]
    analysis_flat = analyze_receipts(receipts_flat, n_bootstrap=10)
    assert analysis_flat["flat_123b_through_2048"] is True
    assert analysis_flat["guard_summary"]["s3"]["guard_triggered"] is False
    svg_flat = tmp_path / "results_flat.svg"
    render_results_figure(analysis_flat, out_svg=svg_flat)
    assert svg_flat.is_file() and svg_flat.stat().st_size > 10_000


def test_direct_threshold_interpolation() -> None:
    cross = interpolate_direct_threshold_batch([128, 256, 512, 1024], [0.0, 0.5, 2.5, 5.0], threshold_mnat=1.5)
    assert cross is not None
    # Halfway in delta between 0.5 and 2.5 -> geometric midpoint of 256 and 512 = 256*sqrt(2).
    assert cross == pytest.approx(256.0 * math.sqrt(2.0), rel=1e-9)
    assert interpolate_direct_threshold_batch([128, 256], [0.0, 1.0], threshold_mnat=1.5) is None


def test_wandb_verify_checks_required_metrics_and_backfills(tmp_path: Path) -> None:
    bus = BusClient(str(tmp_path / "bus"))
    smoke = build_smoke_spec(total_steps=20)
    receipt = _make_synthetic_receipt(smoke, novel_loss=1.35)
    bus.write_json(f"results/{smoke.run_id}.json", receipt)

    rows = [
        {
            "step": s,
            "train/loss": 1.5,
            "moe/bias_std": 0.4,
            "activations/residual_rms": 20.0,
            "logits/logsumexp_sq": 100.0,
        }
        for s in range(20)
    ]
    rows[15]["optim/reproj_loss_penalty"] = 0.002
    rows[15]["optim/norm_shrinkage"] = 0.01
    rows[19].update(
        {
            "val/loss": 1.34,
            "val/domain_loss": 1.35,
            "val/novel_loss": 1.35,
            "val/homologous_loss": 1.33,
        }
    )
    metrics_file = tmp_path / "metrics.jsonl"
    metrics_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    bus.upload_file(metrics_file, f"runs/{smoke.run_id}/metrics.jsonl")

    selected = select_rows_for_backfill(rows, after_step=10)
    assert [r["step"] for r in selected] == [15, 19]

    # Fake W&B module starting missing and transitioning to verified after backfill.
    store: dict[str, dict[str, Any]] = {}

    class _FakeRun:
        def __init__(self, path: str) -> None:
            self.path = path
            self.state = "finished"
            self.url = f"https://forge.coreweave.com/wandb/{path}"
            self.summary = store[path]["summary"]

        def history(self, samples: int = 100, pandas: bool = False) -> list[dict[str, Any]]:
            return store[self.path]["history"][:samples]

    class _FakeActiveRun:
        def __init__(self, path: str) -> None:
            self._path = path
            store[path] = {"summary": {}, "history": []}

        def log(self, payload: dict[str, Any], step: int) -> None:
            store[self._path]["summary"]["_step"] = step
            store[self._path]["summary"].update(payload)
            store[self._path]["history"].append({"_step": step, **payload})

        def finish(self, exit_code: int = 0) -> None:
            _ = exit_code

    class _FakeApi:
        def __init__(self, api_key: str) -> None:
            _ = api_key

        def run(self, path: str) -> _FakeRun:
            if path not in store:
                raise KeyError(path)
            return _FakeRun(path)

    class _FakeWandb:
        Api = _FakeApi

        class Settings:
            def __init__(self, console: str = "off") -> None:
                _ = console

        @staticmethod
        def init(entity: str, project: str, id: str, **_kwargs: Any) -> _FakeActiveRun:
            return _FakeActiveRun(f"{entity}/{project}/{id}")

    summary = verify_and_optionally_backfill(
        bus=bus,
        api_key="fake-key",
        backfill=True,
        include_smoke=True,
        wandb_mod=_FakeWandb,
    )
    assert summary["all_verified"] is True
    assert summary["verified_count"] == 1
    assert summary["runs"][0]["missing_summary_keys"] == []
    for key in REQUIRED_SUMMARY_KEYS:
        assert key in summary["runs"][0]["summary_metrics"]


def test_multinode_gang_coordination_and_launch_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    # Happy path via real TaskAttempt.from_wire when iris_ctx is unset.
    monkeypatch.setattr(iris_client_mod, "get_iris_ctx", lambda: None)
    num_tasks, task_index, adv = resolve_gang_coordination(
        expect_replicas=2,
        env={
            "IRIS_NUM_TASKS": "2",
            "IRIS_ADVERTISE_HOST": "10.0.0.10",
            "IRIS_TASK_ID": "/eczech/mdna-exp655-smoke/1:0",
        },
    )
    assert (num_tasks, task_index, adv) == (2, 1, "10.0.0.10")

    # Test launch_inside_iris for both task_index=0 (registers endpoint) and task_index=1 (resolves).
    registered_calls: list[tuple[str, str]] = []
    launched_cmds: list[list[str]] = []

    class _FakeRegistry:
        @contextlib.contextmanager
        def registered(self, name: str, address: str):
            registered_calls.append((name, address))
            yield

    class _FakeEndpoint:
        def __init__(self, url: str) -> None:
            self.url = url

    class _FakeResolved:
        def __init__(self, url: str) -> None:
            self.endpoints = [_FakeEndpoint(url)]

    class _FakeResolver:
        def resolve(self, name: str) -> _FakeResolved:
            assert name == "torch-master"
            return _FakeResolved("10.0.0.10:29512")

    class _FakeCtx:
        registry = _FakeRegistry()
        resolver = _FakeResolver()
        task_attempt = None

    monkeypatch.setattr(iris_client_mod, "iris_ctx", lambda: _FakeCtx())
    monkeypatch.setattr(
        submit_mod,
        "run_with_sigterm_forwarding",
        lambda cmd: (launched_cmds.append(list(cmd)), 0)[1],
    )

    monkeypatch.setenv("IRIS_NUM_TASKS", "2")
    monkeypatch.setenv("IRIS_ADVERTISE_HOST", "10.0.0.10")
    monkeypatch.setenv("IRIS_TASK_ID", "/eczech/mdna-exp655-smoke/0:0")
    rc0 = submit_mod.launch_inside_iris(
        ["--bus-root", "s3://bus", "--spec-rel", "specs/s2-b128.json"],
        nproc_per_node=8,
        expect_replicas=2,
    )
    assert rc0 == 0
    assert len(registered_calls) == 1
    assert registered_calls[0][0] == "torch-master"
    assert registered_calls[0][1].startswith("10.0.0.10:")
    assert "--nnodes=2" in launched_cmds[0]
    assert "--node_rank=0" in launched_cmds[0]
    assert "--nproc_per_node=8" in launched_cmds[0]
    assert "--master_addr=10.0.0.10" in launched_cmds[0]

    monkeypatch.setenv("IRIS_TASK_ID", "/eczech/mdna-exp655-smoke/1:0")
    rc1 = submit_mod.launch_inside_iris(
        ["--bus-root", "s3://bus", "--spec-rel", "specs/s2-b128.json"],
        nproc_per_node=8,
        expect_replicas=2,
    )
    assert rc1 == 0
    assert "--nnodes=2" in launched_cmds[1]
    assert "--node_rank=1" in launched_cmds[1]
    assert "--master_addr=10.0.0.10" in launched_cmds[1]
    assert "--master_port=29512" in launched_cmds[1]

    # Exercise submit.main(["launch-gang", ...]) CLI argument stripping and forwarding.
    captured_gang: list[tuple[list[str], int, int]] = []
    monkeypatch.setattr(
        submit_mod,
        "launch_inside_iris",
        lambda rargs, *, nproc_per_node, expect_replicas: (
            captured_gang.append((list(rargs), nproc_per_node, expect_replicas)),
            0,
        )[1],
    )
    assert (
        submit_mod.main(
            [
                "launch-gang",
                "--nproc-per-node",
                "8",
                "--expect-replicas",
                "2",
                "--",
                "--bus-root",
                "s3://bus",
                "--spec-rel",
                "specs/s2-b128.json",
            ]
        )
        == 0
    )
    assert captured_gang == [
        (["--bus-root", "s3://bus", "--spec-rel", "specs/s2-b128.json"], 8, 2)
    ]

    # Verify submit-verify --job-suffix builds a unique Iris job name.
    captured_sub_cmd: list[list[str]] = []
    monkeypatch.setattr(
        submit_mod.subprocess,
        "call",
        lambda cmd, **_kw: (captured_sub_cmd.append(list(cmd)), 0)[1],
    )
    assert (
        submit_mod.main(
            [
                "submit-verify",
                "--bus-root",
                "s3://bus",
                "--target-cluster",
                "cw-rno2a",
                "--include-smoke",
                "--job-suffix",
                "smoke-w16",
            ]
        )
        == 0
    )
    assert "--job-name" in captured_sub_cmd[0]
    jidx = captured_sub_cmd[0].index("--job-name")
    assert captured_sub_cmd[0][jidx + 1] == "mdna-exp655-wandb-verify-smoke-w16"


def test_preemption_resume_metrics_merge_early_and_double_preemption() -> None:
    # Case 1: Early preemption (preempted at 15 after checkpoint at 10; resumed to 50).
    pre_early = [{"step": s, "attempt": 1} for s in range(15)]
    new_early = [{"step": s, "attempt": 2} for s in range(10, 50)]
    merged_early = merge_resumed_step_rows(pre_early, new_early, resume_start_step=10)
    assert [r["step"] for r in merged_early] == list(range(50))
    assert all(r["attempt"] == 1 for r in merged_early[:10])
    assert all(r["attempt"] == 2 for r in merged_early[10:])

    # Case 2: Double preemption (preempted at 23 after checkpoint at 20; resumed at 20, preempted at 21).
    pre_double = [{"step": s, "attempt": 1} for s in range(23)]
    new_double = [{"step": 20, "attempt": 2}]
    merged_double = merge_resumed_step_rows(pre_double, new_double, resume_start_step=20)
    assert [r["step"] for r in merged_double] == list(range(21))
    assert merged_double[19]["attempt"] == 1
    assert merged_double[20]["attempt"] == 2

    # Case 3: Resume start inferred when train_out was unavailable due to crash.
    merged_inferred = merge_resumed_step_rows(pre_double, new_double, resume_start_step=None)
    assert [r["step"] for r in merged_inferred] == list(range(21))

    # Case 4: Fresh attempt from step 0 discards stale prior rows.
    fresh_rows = [{"step": s, "attempt": 3} for s in range(5)]
    merged_fresh = merge_resumed_step_rows(pre_early, fresh_rows, resume_start_step=0)
    assert [r["step"] for r in merged_fresh] == list(range(5))
    assert all(r["attempt"] == 3 for r in merged_fresh)


def test_wandb_backfill_patches_missing_summary_at_final_step_and_filters_nan(
    tmp_path: Path,
) -> None:
    bus = BusClient(str(tmp_path / "bus"))
    smoke = build_smoke_spec(total_steps=20)
    receipt = _make_synthetic_receipt(smoke, novel_loss=1.35, reproj_penalty=0.0021)
    bus.write_json(f"results/{smoke.run_id}.json", receipt)

    rows = [
        {
            "step": s,
            "train/loss": 1.5,
            "moe/bias_std": 0.4,
            "activations/residual_rms": 20.0,
            "logits/logsumexp_sq": 100.0,
            "bad/nan_val": float("nan") if s == 19 else 0.0,
        }
        for s in range(20)
    ]
    rows[15]["optim/reproj_loss_penalty"] = 0.0021
    rows[15]["optim/norm_shrinkage"] = 0.01
    rows[19].update(
        {
            "val/loss": 1.344,
            "val/domain_loss": 1.345,
            "val/novel_loss": 1.35,
            "val/homologous_loss": 1.342,
        }
    )
    metrics_file = tmp_path / "metrics.jsonl"
    metrics_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    bus.upload_file(metrics_file, f"runs/{smoke.run_id}/metrics.jsonl")

    # Pre-populate existing finished W&B run at step 19 missing optim/reproj_loss_penalty and val/novel_loss.
    run_path = f"eric-czech/marin-dna-2/{smoke.wandb_run_id}"
    store: dict[str, dict[str, Any]] = {
        run_path: {
            "summary": {
                "_step": 19,
                "val/loss": 1.344,
                "val/domain_loss": 1.345,
                "val/homologous_loss": 1.342,
                "moe/bias_std": 0.4,
                "activations/residual_rms": 20.0,
                "logits/logsumexp_sq": 100.0,
                "optim/norm_shrinkage": 0.01,
            },
            "history": [{"_step": 19, "train/loss": 1.5}],
        }
    }
    logged_payloads: list[dict[str, Any]] = []

    class _FakeRun:
        def __init__(self, path: str) -> None:
            self.path = path
            self.state = "finished"
            self.url = f"https://forge.coreweave.com/wandb/{path}"
            self.summary = store[path]["summary"]

        def history(self, samples: int = 100, pandas: bool = False) -> list[dict[str, Any]]:
            return store[self.path]["history"][:samples]

    class _FakeActiveRun:
        def __init__(self, path: str) -> None:
            self._path = path
            if path not in store:
                store[path] = {"summary": {}, "history": []}
            self.summary = store[path]["summary"]

        def log(self, payload: dict[str, Any], step: int) -> None:
            logged_payloads.append(dict(payload))
            for val in payload.values():
                assert math.isfinite(val)
            self.summary["_step"] = step
            self.summary.update(payload)
            store[self._path]["history"].append({"_step": step, **payload})

        def finish(self, exit_code: int = 0) -> None:
            _ = exit_code

    class _FakeApi:
        def __init__(self, api_key: str) -> None:
            _ = api_key

        def run(self, path: str) -> _FakeRun:
            if path not in store:
                raise KeyError(path)
            return _FakeRun(path)

    class _FakeWandb:
        Api = _FakeApi

        class Settings:
            def __init__(self, console: str = "off") -> None:
                _ = console

        @staticmethod
        def init(entity: str, project: str, id: str, **_kwargs: Any) -> _FakeActiveRun:
            return _FakeActiveRun(f"{entity}/{project}/{id}")

    summary = verify_and_optionally_backfill(
        bus=bus,
        api_key="fake-key",
        backfill=True,
        include_smoke=True,
        wandb_mod=_FakeWandb,
    )
    assert summary["all_verified"] is True
    assert summary["runs"][0]["missing_summary_keys"] == []
    assert summary["runs"][0]["summary_metrics"]["optim/reproj_loss_penalty"] == pytest.approx(0.0021)
    assert summary["runs"][0]["summary_metrics"]["val/novel_loss"] == pytest.approx(1.35)

    # Also verify non-finite metrics in metrics.jsonl are filtered when logging rows via backfill.
    store.clear()
    logged_payloads.clear()
    summary2 = verify_and_optionally_backfill(
        bus=bus,
        api_key="fake-key",
        backfill=True,
        include_smoke=True,
        wandb_mod=_FakeWandb,
    )
    assert summary2["all_verified"] is True
    assert len(logged_payloads) > 0
    assert all("bad/nan_val" not in p or math.isfinite(p["bad/nan_val"]) for p in logged_payloads)


def test_analysis_duplicate_guard_4p_val_loss_crosscheck_and_pending_plot(tmp_path: Path) -> None:
    grid = build_production_grid()
    receipts = [
        _make_synthetic_receipt(
            sp,
            novel_loss=1.25
            - 0.016 * math.log(sp.tokens / REF_TOKENS_T0)
            + (0.004 if sp.slice_id == "s3" and sp.global_batch_size == 2048 else 0.0002 * math.log2(sp.global_batch_size / 32)),
        )
        for sp in grid
    ]

    # Duplicate 1.0x receipt must raise ValueError.
    with pytest.raises(ValueError, match="Duplicate 1.0x receipt"):
        analyze_receipts([*receipts, receipts[0]], n_bootstrap=5)

    # Duplicate guard receipt must raise ValueError.
    g_s3 = build_lr_guard_spec("s3")
    g_rec = _make_synthetic_receipt(g_s3, novel_loss=1.23)
    with pytest.raises(ValueError, match="Duplicate LR-guard receipt"):
        analyze_receipts([*receipts, g_rec, g_rec], n_bootstrap=5)

    # Pending guard (guard_triggered=True, zero guard runs yet) + B=4096 extension plots cleanly.
    ext_4096 = build_batch_extension_spec("s3", batch_size=4096, world_size=64)
    receipts_ext = [*receipts, _make_synthetic_receipt(ext_4096, novel_loss=1.242)]
    analysis = analyze_receipts(receipts_ext, n_bootstrap=10)
    assert "val/loss" in analysis["cross_check_mccandlish_fits_4p_tied"]
    assert analysis["cross_check_mccandlish_fits_4p_tied"]["val/loss"]["variant"] == "4p_tied"
    assert analysis["guard_summary"]["s3"]["guard_triggered"] is True
    assert analysis["guard_summary"]["s3"]["transitions"] == []

    svg_pending = tmp_path / "results_pending_4096.svg"
    render_results_figure(analysis, out_svg=svg_pending)
    assert svg_pending.is_file() and svg_pending.stat().st_size > 10_000
