"""Behavioral unit tests for the Issue #659 learning-rate scaling refit pipeline."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from marin_dna.training.lr_schedule import lr_schedule_multiplier

from lr_scaling_refit.analysis import (
    VAL_METRICS,
    BowlPoint,
    analyze_sweep,
    fit_quadratic_bowl,
)
from lr_scaling_refit.plots import build_results_figure
from lr_scaling_refit.runner import build_train_run_config, merge_resumed_step_rows
from lr_scaling_refit.scheduler import (
    ActiveJobRecord,
    PeerCapacity,
    plan_next_submissions,
)
from lr_scaling_refit.spec import (
    ADAM_RATIO_CELL_ID,
    BOUNDARY_HIGH_MULTIPLIER,
    BOUNDARY_LOW_MULTIPLIER,
    PRODUCTION_CELLS,
    WSM_MERGE_WINDOW_NAME,
    LrSweepRunSpec,
    RunKind,
    build_adam_ratio_specs,
    build_boundary_extension_spec,
    build_production_manifest,
    build_smoke_specs,
)
from lr_scaling_refit.submit import build_gpu_submit_argv

EXPECTED_SPEC_GRID: dict[str, tuple[int, int, float, float]] = {
    "d384_t8b": (64, 15259, 0.00229, 0.01070),
    "d384_t24b": (192, 15259, 0.00276, 0.01290),
    "d384_t64b": (384, 20345, 0.00283, 0.01320),
    "d384_t64b_ob": (128, 61035, 0.00163, 0.00762),
    "d512_t16b": (128, 15259, 0.00246, 0.01147),
    "d512_t64b": (384, 20345, 0.00269, 0.01257),
    "d512_t256b": (768, 40690, 0.00241, 0.01125),
    "d512_t64b_ob": (128, 61035, 0.00156, 0.00726),
    "d768_t16b": (128, 15259, 0.00229, 0.01070),
    "d768_t48b": (320, 18311, 0.00252, 0.01178),
    "d768_t128b": (512, 30518, 0.00231, 0.01078),
    "d1024_t32b": (256, 15259, 0.00246, 0.01147),
    "d1024_t64b": (384, 20345, 0.00239, 0.01117),
}


def test_production_manifest_matches_pinned_60_job_spec() -> None:
    specs = build_production_manifest()
    assert len(specs) == 60
    assert len({s.run_id for s in specs}) == 60
    assert len({s.wandb_run_id for s in specs}) == 60

    wsd = [s for s in specs if s.run_kind in (RunKind.CORE_WSD.value, RunKind.ORTHO_B_WSD.value)]
    wsm = [s for s in specs if s.run_kind == RunKind.WSM_BRANCH.value]
    adam = [s for s in specs if s.run_kind == RunKind.ADAM_RATIO.value]
    assert len(wsd) == 52
    assert len(wsm) == 6
    assert len(adam) == 2

    by_cell: dict[str, list[LrSweepRunSpec]] = {}
    for s in wsd:
        by_cell.setdefault(s.cell_id, []).append(s)
        assert s.adam_lr <= 0.017
        assert math.isclose(s.beta2, 0.98, abs_tol=1e-9)
        assert math.isclose(s.beta1, 0.9426, abs_tol=1e-9)
        assert math.isclose(s.muon_momentum, 0.8887, abs_tol=1e-9)
        assert math.isclose(s.init_scale_mult, 3.2170, abs_tol=1e-9)
        assert s.ep == (8 if s.hidden_size == 1024 else 1)

    for cell_id, (exp_b, exp_steps, exp_lo, exp_hi) in EXPECTED_SPEC_GRID.items():
        group = sorted(by_cell[cell_id], key=lambda x: x.lr_multiplier)
        assert len(group) == 4
        assert group[0].global_batch_size == exp_b
        assert group[0].total_steps == exp_steps
        assert math.isclose(group[0].muonh_lr, exp_lo, abs_tol=1.5e-5)
        assert math.isclose(group[-1].muonh_lr, exp_hi, abs_tol=1.5e-5)


def test_wsm_branch_checkpoint_config_and_merge_window_alignment() -> None:
    specs = build_production_manifest()
    by_id = {s.run_id: s for s in specs}
    wsm_specs = [s for s in specs if s.run_kind == RunKind.WSM_BRANCH.value]
    assert len(wsm_specs) == 6

    for wsm in wsm_specs:
        assert wsm.parent_run_id is not None
        parent = by_id[wsm.parent_run_id]
        assert parent.branch80_checkpoint_root == wsm.init_from_checkpoint
        assert parent.decay_start_step == wsm.decay_start_step
        assert parent.decay_start_step is not None
        assert parent.branch80_checkpoint_step == parent.decay_start_step

        # Parent checkpoint config triggers branch80 exactly once at decay_start (not at final step)
        p_ckpt = parent.build_checkpoint_config()
        assert p_ckpt.permanent_every == parent.decay_start_step
        assert p_ckpt.save_final is False
        assert 2 * p_ckpt.permanent_every > parent.total_steps

        # WSM tail merge window starts strictly after decay_start and ends at total_steps
        windows = wsm.build_merge_windows()
        assert len(windows) == 1
        snap_steps = windows[0].snapshot_steps(wsm.total_steps)
        assert snap_steps[0] > parent.decay_start_step
        assert snap_steps[-1] == wsm.total_steps
        assert 19 <= len(snap_steps) <= 22

        # WSM LR multiplier stays constant 1.0 across entire 0.8T -> 1.0T tail
        sched = wsm.build_lr_schedule()
        for step in (parent.decay_start_step, parent.decay_start_step + 1, wsm.total_steps - 1):
            assert lr_schedule_multiplier(step, total_steps=wsm.total_steps, config=sched) == 1.0


def test_boundary_extension_adam_ratio_and_submit_argv_hygiene() -> None:
    ext_lo = build_boundary_extension_spec("d512_t64b", direction="low")
    ext_hi = build_boundary_extension_spec("d512_t64b", direction="high")
    assert math.isclose(ext_lo.lr_multiplier, BOUNDARY_LOW_MULTIPLIER)
    assert math.isclose(ext_hi.lr_multiplier, BOUNDARY_HIGH_MULTIPLIER)

    adam_specs = build_adam_ratio_specs(measured_muonh_lr=0.0055)
    assert [s.adam_ratio_multiplier for s in adam_specs] == [0.5, 2.0]
    assert all(s.cell_id == ADAM_RATIO_CELL_ID for s in adam_specs)
    assert math.isclose(adam_specs[1].adam_lr / adam_specs[0].adam_lr, 4.0, rel_tol=1e-9)

    argv = build_gpu_submit_argv(
        job_name="mdna-exp659-test",
        bus_root="s3://marin-us-east-08a/tmp/ttl=7d/mdna-exp659/bus-prod",
        spec_rels=["specs/d512_t64b-wsd-m0p75.json"],
        target_cluster="cw-us-west-01a",
        nproc_per_node=8,
        replicas=2,
        enable_wandb=True,
    )
    assert "--priority" in argv and argv[argv.index("--priority") + 1] == "batch"
    assert "--secret-behavior" in argv and argv[argv.index("--secret-behavior") + 1] == "isolate"
    assert "IRIS_ENABLE_INSECURE_SECRET" not in " ".join(argv)
    assert "exec uv run --locked" in argv[-1]


def test_scheduler_respects_external_active_jobs_band_caps_and_wsm_dependencies() -> None:
    specs = [s for s in build_production_manifest() if s.run_kind != RunKind.ADAM_RATIO.value]
    peers = [
        PeerCapacity("cw-rno2a", True, 512, 32, 400, 80),
        PeerCapacity("cw-us-west-01a", True, 312, 0, 120, 192),
        PeerCapacity("cw-us-east-02a", True, 256, 0, 240, 0),
    ]
    # Simulate an external interactive 64-GPU job already active under eczech
    active = [
        ActiveJobRecord(
            job_id="/eczech/other-experiment-job",
            state="JOB_STATE_RUNNING",
            cluster="cw-rno2a",
            priority="interactive",
            gpu_count=64,
        )
    ]

    # Without ready_branch80_parent_ids, no WSM branch may be scheduled
    plans = plan_next_submissions(
        specs=specs,
        completed_run_ids=set(),
        ready_branch80_parent_ids=set(),
        active_jobs=active,
        peers=peers,
        attempt_counts={},
        user="eczech",
        interactive_max_gpus=128,
        batch_max_gpus=64,
        interactive_tiers=(1,),
    )
    assert all(p.spec.run_kind != RunKind.WSM_BRANCH.value for p in plans)
    inter_planned = sum(p.spec.world_size for p in plans if p.priority == "interactive")
    batch_planned = sum(p.spec.world_size for p in plans if p.priority == "batch")
    assert 64 + inter_planned <= 128
    assert batch_planned <= 64
    assert all(p.spec.schedule_tier == 1 for p in plans if p.priority == "interactive")

    # Unlock one WSM parent and verify WSM tail is prioritized first and increments attempt on retry
    parent_id = "d768_t128b-wsd-m0p75"
    plans_wsm = plan_next_submissions(
        specs=specs,
        completed_run_ids={parent_id},
        ready_branch80_parent_ids={parent_id},
        active_jobs=[],
        peers=peers,
        attempt_counts={"d768_t128b-wsm-m0p75": 1},
        user="eczech",
        interactive_max_gpus=64,
        batch_max_gpus=0,
        interactive_tiers=(1,),
        max_submissions=2,
    )
    assert plans_wsm[0].spec.run_id == "d768_t128b-wsm-m0p75"
    assert plans_wsm[0].job_name == "mdna-exp659-d768_t128b-wsm-m0p75-a2"
    assert plans_wsm[0].attempt == 2


def _make_synthetic_sweep_receipts(
    *,
    c0: float,
    alpha_b: float,
    p: float,
    q: float,
    curvature_mnat: float = 11.0,
    wsm_lr_shift: float = 0.80,
    wsm_gap_mnat: float = 2.0,
    noise_mnat: float = 0.0,
) -> list[dict[str, Any]]:
    specs = build_production_manifest()
    # Replace Adam-ratio specs with true optimum of d768_t48b
    cell_48 = next(c for c in PRODUCTION_CELLS if c.cell_id == ADAM_RATIO_CELL_ID)
    rec_48_spec = next(s for s in specs if s.cell_id == ADAM_RATIO_CELL_ID)
    opt_48 = math.exp(
        c0
        + alpha_b * math.log(rec_48_spec.tokens_per_batch)
        + p * math.log(cell_48.tokens)
        + q * math.log(cell_48.hidden_size)
    )
    specs = [s for s in specs if s.run_kind != RunKind.ADAM_RATIO.value] + build_adam_ratio_specs(
        measured_muonh_lr=opt_48
    )

    receipts: list[dict[str, Any]] = []
    for idx, sp in enumerate(specs):
        lr_opt = math.exp(
            c0
            + alpha_b * math.log(sp.tokens_per_batch)
            + p * math.log(sp.tokens)
            + q * math.log(sp.hidden_size)
        )
        base_min = 1.60 - 0.03 * math.log(sp.tokens / 8e9) - 0.04 * math.log(sp.hidden_size / 384.0)
        curv = curvature_mnat / 1000.0
        jitter = (noise_mnat / 1000.0) * math.sin(idx * 1.7 + 0.3)

        if sp.run_kind == RunKind.WSM_BRANCH.value:
            wsm_opt = lr_opt * wsm_lr_shift
            loss_wsm = (
                base_min + (wsm_gap_mnat / 1000.0) + curv * (math.log(sp.muonh_lr / wsm_opt) ** 2)
            )
            loss_live = loss_wsm + 0.008
            final_val = {m: loss_live for m in VAL_METRICS}
            final_wsm_val = {
                f"val_wsm/{WSM_MERGE_WINDOW_NAME}/{m.split('/', 1)[1]}": loss_wsm
                for m in VAL_METRICS
            }
        else:
            adam_pen = 0.0015 if sp.adam_ratio_multiplier != 1.0 else 0.0
            loss = base_min + adam_pen + curv * (math.log(sp.muonh_lr / lr_opt) ** 2) + jitter
            final_val = {
                "val/novel_loss": loss + 0.05,
                "val/loss": loss,
                "val/domain_loss": loss + 0.02,
                "val/homologous_loss": loss - 0.01,
            }
            final_wsm_val = {}

        ln_rel = math.log(sp.muonh_lr / lr_opt)
        receipts.append(
            {
                "run_id": sp.run_id,
                "cell_id": sp.cell_id,
                "run_kind": sp.run_kind,
                "status": "completed",
                "is_smoke": False,
                "gpu_hours": sp.estimated_gpu_hours,
                "final_val": final_val,
                "final_wsm_val": final_wsm_val,
                "telemetry": {
                    "tail_activations_residual_rms": 120.0 + 30.0 * sp.lr_multiplier,
                    "max_activations_residual_rms": 180.0 + 40.0 * sp.lr_multiplier,
                    "tail_moe_bias_std": 0.42,
                    "lr_diagnostic": {
                        "reproj_loss_penalty": max(0.0005, 0.005 * math.exp(0.9 * ln_rel)),
                        "norm_shrinkage": max(0.005, 0.045 * math.exp(0.7 * ln_rel)),
                    },
                },
                "spec": sp.to_dict(),
            }
        )
    return receipts


def test_analyze_sweep_recovers_exact_synthetic_4p_power_law_and_decisions(tmp_path: Path) -> None:
    true_ab = 0.48
    true_p = -0.33
    true_q = -0.25
    true_c0 = math.log(0.00598) - (
        true_ab * math.log(384 * 8192) + true_p * math.log(64.0e9) + true_q * math.log(512.0)
    )
    receipts = _make_synthetic_sweep_receipts(
        c0=true_c0,
        alpha_b=true_ab,
        p=true_p,
        q=true_q,
        curvature_mnat=11.0,
        wsm_lr_shift=0.78,
        wsm_gap_mnat=2.2,
    )
    report = analyze_sweep(receipts)
    assert report["n_receipts"] == 60
    assert report["boundary_extensions_needed"] == []

    sf = report["scaling_fits"]["val/novel_loss"]
    assert sf["ok"] is True
    f4 = sf["benchmarks"]["free_4p"]["params"]
    assert math.isclose(f4["alpha_B"]["value"], true_ab, abs_tol=1e-4)
    assert math.isclose(f4["p"]["value"], true_p, abs_tol=1e-4)
    assert math.isclose(f4["q"]["value"], true_q, abs_tol=1e-4)

    # Nonzero q=-0.25 with clean signal must pass all 3 width-term bars
    wd = sf["width_decision"]
    assert wd["ci95_excludes_zero"] is True
    assert wd["hero_shift_exceeds_20pct"] is True
    assert wd["improves_held_out_1024"] is True
    assert wd["keep_nonzero_q"] is True

    # Sensitivities and WSM/Adam checks
    assert sf["sensitivities"]["drop_dn_lt_10"]["dropped_cells"] == ["d768_t16b", "d1024_t32b"]
    assert (
        abs(sf["sensitivities"]["lnT_lnd_interaction_4p"]["params"]["gamma_lnT_lnd"]["value"])
        < 1e-4
    )

    wsm_512 = report["wsm_vs_wsd"]["by_cell"]["d512_t64b"]["val/novel_loss"]
    assert math.isclose(wsm_512["wsm_to_wsd_lr_ratio"], 0.78, rel_tol=1e-3)
    assert len(report["adam_ratio"]["runs"]) == 2
    assert report["diagnostics_and_stability"]["reproj_vs_ln_lr_rel_opt"]["spearman_r"] > 0.99

    # Deterministic SVG generation check
    svg1 = tmp_path / "res1.svg"
    svg2 = tmp_path / "res2.svg"
    build_results_figure(report, out_svg=svg1)
    build_results_figure(report, out_svg=svg2)
    assert svg1.read_bytes() == svg2.read_bytes()
    assert b"<svg" in svg1.read_bytes()


def test_analyze_sweep_rejects_q_when_true_q_is_zero_and_flags_boundary_minimum() -> None:
    c0_q0 = math.log(0.00598) - (0.50 * math.log(384 * 8192) - 0.30 * math.log(64.0e9))
    receipts_q0 = _make_synthetic_sweep_receipts(
        c0=c0_q0,
        alpha_b=0.50,
        p=-0.30,
        q=0.0,
        noise_mnat=0.25,
    )
    report_q0 = analyze_sweep(receipts_q0)
    assert report_q0["scaling_fits"]["val/novel_loss"]["width_decision"]["keep_nonzero_q"] is False

    # Boundary-extension detection when minimum lands at lowest LR
    pts = [
        BowlPoint("r1", 0.45, 0.0020, 1.500),
        BowlPoint("r2", 0.75, 0.0033, 1.505),
        BowlPoint("r3", 1.25, 0.0055, 1.515),
        BowlPoint("r4", 2.10, 0.0092, 1.535),
    ]
    bowl = fit_quadratic_bowl(pts)
    assert bowl["ok"] is True
    assert bowl["discrete_at_boundary"] is True
    assert bowl["needs_boundary_extension"] == "low"


def test_smoke_specs_and_resumed_step_row_merging() -> None:
    smokes = build_smoke_specs(run_suffix="t1")
    assert smokes["smoke_b"].init_from_checkpoint == smokes["smoke_a"].branch80_checkpoint_root
    assert smokes["smoke_c"].hidden_size == 1024 and smokes["smoke_c"].ep == 8
    for smoke_spec in smokes.values():
        train_cfg = build_train_run_config(
            smoke_spec,
            metrics_path=Path("/tmp/smoke_metrics.jsonl"),
            wandb_api_key=None,
            git_sha="deadbeef",
            gpu_type="H100",
        )
        assert train_cfg.optimizer.learning_rate == pytest.approx(smoke_spec.muonh_lr)
        assert train_cfg.optimizer.adam_lr == pytest.approx(smoke_spec.adam_lr)
        assert train_cfg.validation is not None and train_cfg.validation.eval_seed == 2026
        assert train_cfg.lr_diagnostic is not None

    pre = [{"step": 0, "loss": 5.0}, {"step": 1, "loss": 4.5}, {"step": 2, "loss": 4.0}]
    new = [{"step": 2, "loss": 4.01}, {"step": 3, "loss": 3.8}]
    merged = merge_resumed_step_rows(pre, new, resume_start_step=2)
    assert [r["step"] for r in merged] == [0, 1, 2, 3]
    assert merged[2]["loss"] == pytest.approx(4.01)


def test_run_scheduler_once_branch80_diverged_retry_cap_and_state_persistence(
    tmp_path: Path,
) -> None:
    from lr_scaling_refit.s3_bus import BusClient
    from lr_scaling_refit.scheduler import (
        fetch_active_user_jobs,
        parse_peer_capacities,
        run_scheduler_once,
    )
    from lr_scaling_refit.submit import stage_specs_to_bus

    # parse_peer_capacities skips zero-H100 CPU backends and sums positive-GPU backends
    parsed = parse_peer_capacities(
        {
            "peers": [
                {
                    "peer_id": "cw-rno2a",
                    "reachable": True,
                    "backends": [
                        {"availability": {"total_amounts": {"cpu": "100"}, "amounts": {}}},
                        {
                            "availability": {
                                "total_amounts": {"h100": "64"},
                                "amounts": {"h100": "16"},
                                "held_by_band": [
                                    {"band": "PRIORITY_BAND_BATCH", "amounts": {"h100": "48"}}
                                ],
                            }
                        },
                    ],
                }
            ]
        }
    )
    assert len(parsed) == 1
    assert (
        parsed[0].total_h100 == 64 and parsed[0].free_h100 == 16 and parsed[0].batch_held_h100 == 48
    )

    # fetch_active_user_jobs paginates cleanly and fails closed on truncation
    def _fake_rpc_paginated(endpoint: str, payload: dict[str, Any] | None) -> dict[str, Any]:
        if endpoint == "list-jobs":
            q = (payload or {})["query"]
            if q["state_filter"] != "running":
                return {"jobs": [], "has_more": False, "total_count": 0}
            if q["offset"] == 0:
                return {
                    "jobs": [{"job_id": "/eczech/j1", "state": "JOB_STATE_RUNNING"}],
                    "has_more": True,
                    "total_count": 2,
                }
            return {
                "jobs": [{"job_id": "/eczech/j2", "state": "JOB_STATE_RUNNING"}],
                "has_more": False,
                "total_count": 2,
            }
        jid = (payload or {})["job_id"]
        return {
            "job": {
                "job_id": jid,
                "cluster": "cw-rno2a",
                "task_count": 2,
                "resources": {"device": {"gpu": {"count": 8}}},
            },
            "request": {"priority_band": "PRIORITY_BAND_INTERACTIVE"},
        }

    active_paginated = fetch_active_user_jobs(
        user="eczech", page_size=1, rpc_fn=_fake_rpc_paginated
    )
    assert {j.job_id for j in active_paginated} == {"/eczech/j1", "/eczech/j2"}
    assert sum(j.gpu_count for j in active_paginated) == 32

    def _fake_rpc_truncated(endpoint: str, _payload: dict[str, Any] | None) -> dict[str, Any]:
        assert endpoint == "list-jobs"
        return {
            "jobs": [{"job_id": "/eczech/j1", "state": "JOB_STATE_RUNNING"}],
            "has_more": True,
            "total_count": 999,
        }

    with pytest.raises(RuntimeError, match="truncated"):
        fetch_active_user_jobs(user="eczech", page_size=1, max_pages=2, rpc_fn=_fake_rpc_truncated)

    # Full run_scheduler_once behavior: diverged parent, missing branch80, failed retry cap, mid-pass crash persist
    bus = BusClient(str(tmp_path / "bus"))
    all_specs = build_production_manifest()
    p_div = next(s for s in all_specs if s.run_id == "d512_t64b-wsd-m0p45")
    c_div = next(s for s in all_specs if s.run_id == "d512_t64b-wsm-m0p45")
    p_miss = next(s for s in all_specs if s.run_id == "d512_t64b-wsd-m0p75")
    c_miss = next(s for s in all_specs if s.run_id == "d512_t64b-wsm-m0p75")
    flaky = next(s for s in all_specs if s.run_id == "d384_t8b-wsd-m0p45")
    extra = next(s for s in all_specs if s.run_id == "d384_t8b-wsd-m0p75")
    stage_specs_to_bus(bus, [p_div, c_div, p_miss, c_miss, flaky, extra])

    bus.write_json(f"results/{p_div.run_id}.json", {"run_id": p_div.run_id, "status": "diverged"})
    bus.write_json(
        f"results/{p_miss.run_id}.json", {"run_id": p_miss.run_id, "status": "completed"}
    )
    # Failed twice already; max_failed_attempts=2 must cap flaky
    bus.write_json(f"results/{flaky.run_id}.json", {"run_id": flaky.run_id, "status": "failed"})
    bus.write_json(
        "scheduler_state.json",
        {
            "attempt_counts": {flaky.run_id: 2},
            "failed_attempts": {flaky.run_id: 1},
            "last_failed_attempt_seen": {flaky.run_id: 1},
        },
    )

    peers = [PeerCapacity("cw-rno2a", True, 128, 128, 0, 0)]
    submitted_jobs: list[str] = []

    def _submit_ok(argv: list[str]) -> int:
        submitted_jobs.append(argv[argv.index("--job-name") + 1])
        return 0

    summary = run_scheduler_once(
        bus=bus,
        s3_session=None,
        user="eczech",
        interactive_max_gpus=0,
        batch_max_gpus=128,
        interactive_tiers=(1,),
        allowed_peers=("cw-rno2a",),
        max_submissions=None,
        dry_run=False,
        max_failed_attempts=2,
        branch80_ready_fn=lambda _sp: False,
        fetch_active_fn=list,
        fetch_peers_fn=lambda: peers,
        submit_fn=_submit_ok,
    )
    # Both WSM children skipped (one diverged parent, one completed parent missing branch80), flaky capped, only extra submitted
    assert set(summary["skipped_wsm_runs"]) == {c_div.run_id, c_miss.run_id}
    assert summary["failed_capped_runs"] == [flaky.run_id]
    assert submitted_jobs == [f"mdna-exp659-{extra.run_id}"]
    persisted = bus.read_json("scheduler_state.json")
    assert persisted is not None
    assert persisted["attempt_counts"][extra.run_id] == 1
    assert persisted["failed_attempts"][flaky.run_id] == 2

    # Mid-pass submit failure still preserves attempt_counts of earlier successful submissions
    extra2 = next(s for s in all_specs if s.run_id == "d384_t8b-wsd-m1p25")
    extra3 = next(s for s in all_specs if s.run_id == "d384_t8b-wsd-m2p10")
    stage_specs_to_bus(bus, [extra2, extra3])
    calls = 0

    def _submit_fail_second(_argv: list[str]) -> int:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("transient Iris error mid-pass")
        return 0

    with pytest.raises(OSError, match="transient Iris error"):
        run_scheduler_once(
            bus=bus,
            s3_session=None,
            user="eczech",
            interactive_max_gpus=0,
            batch_max_gpus=128,
            interactive_tiers=(1,),
            allowed_peers=("cw-rno2a",),
            max_submissions=None,
            dry_run=False,
            max_failed_attempts=2,
            branch80_ready_fn=lambda _sp: False,
            fetch_active_fn=lambda: [
                ActiveJobRecord(
                    job_id=f"/eczech/mdna-exp659-{extra.run_id}",
                    state="JOB_STATE_RUNNING",
                    cluster="cw-rno2a",
                    priority="batch",
                    gpu_count=8,
                )
            ],
            fetch_peers_fn=lambda: peers,
            submit_fn=_submit_fail_second,
        )
    persisted_after = bus.read_json("scheduler_state.json")
    assert persisted_after is not None
    assert persisted_after["attempt_counts"][extra2.run_id] == 1
    assert extra3.run_id not in persisted_after["attempt_counts"]


def test_runner_error_classification_and_wandb_comm_error_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wandb.errors

    from lr_scaling_refit import runner as runner_mod
    from lr_scaling_refit.s3_bus import BusClient
    from lr_scaling_refit.wandb_verify import _read_run_status

    # Substring false positives must NEVER be classified as diverged
    assert runner_mod.classify_run_exception(RuntimeError("socket getaddrinfo failed")) == "failed"
    assert (
        runner_mod.classify_run_exception(RuntimeError("infiniband HCAs unreachable")) == "failed"
    )
    assert runner_mod.classify_run_exception(RuntimeError("cluster maintenance window")) == "failed"
    assert (
        runner_mod.classify_run_exception(RuntimeError("peer_info timeout on tenant")) == "failed"
    )
    assert runner_mod.classify_run_exception(OSError("NaN file read error")) == "failed"
    assert runner_mod.classify_run_exception(TimeoutError("inf wait exceeded")) == "failed"
    # True numerical divergence still classifies as diverged
    assert (
        runner_mod.classify_run_exception(RuntimeError("Training loss became NaN at step 42"))
        == "diverged"
    )
    assert (
        runner_mod.classify_run_exception(RuntimeError("Grad norm is inf (non-finite)"))
        == "diverged"
    )

    # wandb_verify._read_run_status treats wandb.errors.CommError as 'missing' cleanly
    class _BrokenApi:
        def run(self, _path: str) -> Any:
            raise wandb.errors.CommError("Could not find run")

    st, step, rows_n, _url, metrics = _read_run_status(
        _BrokenApi(), "eric-czech/marin-dna-2/missing", "https://example.invalid", ("val/loss",)
    )
    assert st == "missing" and step == -1 and rows_n == 0 and metrics == {}

    # Post-training wandb.errors.CommError in run_one_spec must NOT discard completed receipt
    smoke = build_smoke_specs(run_suffix="commerr")["smoke_a"]
    # Override world_size=1 for in-process test
    smoke_1g = LrSweepRunSpec(
        **{
            **smoke.to_dict(),
            "world_size": 1,
            "global_batch_size": 12,
            "tokens_per_batch": 12 * smoke.seq_len,
            "microbatch_size": 12,
            "grad_accum_steps": 1,
            "total_steps": 3,
            "warmup_steps": 1,
            "decay_steps": 1,
            "decay_start_step": 2,
            "branch80_checkpoint_root": None,
            "branch80_checkpoint_step": None,
        }
    )

    def _fake_run_training(cfg: Any) -> dict[str, Any]:
        Path(cfg.metrics_path).write_text(
            '{"step": 0, "train/loss": 2.0}\n{"step": 1, "train/loss": 1.8}\n',
            encoding="utf-8",
        )
        return {
            "start_step": 0,
            "final_step": 3,
            "total_tokens": 24 * smoke.seq_len,
            "total_flops": 1e12,
            "preempted": False,
            "wandb_url": "https://forge.coreweave.com/wandb/eric-czech/marin-dna-2/runs/x",
            "wandb_run_path": "eric-czech/marin-dna-2/x",
            "live_evals": [
                {
                    "step": 2,
                    "report": {
                        "num_windows": 35399,
                        "num_masked_tokens": 1000,
                        "duration": 1.0,
                        "metrics_10to1": {
                            "phase1_loss": 1.30,
                            "tier_domain_loss": {
                                "combined": 1.30,
                                "novel": 1.31,
                                "homologous": 1.29,
                            },
                        },
                        "metrics_1to1": {"phase1_loss": 1.32},
                    },
                }
            ],
            "merged_evals": [],
            "lr_diagnostics": [],
        }

    def _raise_comm_error(**_kwargs: Any) -> dict[str, Any]:
        raise wandb.errors.CommError("502 Bad Gateway")

    monkeypatch.setattr(runner_mod, "resolve_wandb_api_key_openbao", lambda: "fake-key")
    monkeypatch.setattr(runner_mod, "run_training", _fake_run_training)
    monkeypatch.setattr(runner_mod, "verify_wandb_online_history", _raise_comm_error)
    monkeypatch.setattr(runner_mod.torch.cuda, "is_available", lambda: False)

    bus = BusClient(str(tmp_path / "bus_comm"))
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    rc, receipt = runner_mod.run_one_spec(smoke_1g, bus=bus, work_dir=work_dir)
    assert rc == 0
    assert receipt is not None
    assert receipt["status"] == "completed"
    assert receipt["final_val"]["val/novel_loss"] == pytest.approx(1.31)
    assert receipt["wandb"]["verified_online"] is False
    assert "CommError" in receipt["wandb"]["verify_error"]


def test_analysis_uniform_r2_on_prior_rules_and_flat_bowl_overflow_guard() -> None:
    # 1. Exact Delphi data (p=-0.30, q=0): intercept-only 'delphi' must have R^2 == 1.0 (not 0.0)
    c0_delphi = math.log(0.00598) - (0.50 * math.log(384 * 8192) - 0.30 * math.log(64.0e9))
    receipts = _make_synthetic_sweep_receipts(
        c0=c0_delphi,
        alpha_b=0.50,
        p=-0.30,
        q=0.0,
        noise_mnat=0.0,
    )
    report = analyze_sweep(receipts)
    sf = report["scaling_fits"]["val/novel_loss"]
    assert sf["benchmarks"]["delphi"]["r2"] > 0.9999
    assert sf["benchmarks"]["free_3p"]["r2"] > 0.9999
    assert sf["benchmarks"]["complete_d_q0"]["r2"] > 0.9999
    wd = sf["width_decision"]
    assert math.isclose(wd["d_midpoint_unique_widths_geom"], (384 * 512 * 768 * 1024) ** 0.25)
    assert wd["d_midpoint_cells_geom"] < wd["d_midpoint_unique_widths_geom"]

    # 2. Nearly linear bowl with tiny positive curvature whose raw vertex would overflow exp(x_star)
    pts_flat = [
        BowlPoint("r1", 0.45, 0.0020, 1.5000000),
        BowlPoint("r2", 0.75, 0.0033, 1.5050000),
        BowlPoint("r3", 1.25, 0.0055, 1.5100000),
        BowlPoint("r4", 2.10, 0.0092, 1.5150001),
    ]
    bowl = fit_quadratic_bowl(pts_flat)
    assert bowl["ok"] is True
    assert bowl["interior_fit"] is False
    assert bowl["needs_boundary_extension"] == "low"
    assert bowl["lr_star"] == pytest.approx(0.0020)
