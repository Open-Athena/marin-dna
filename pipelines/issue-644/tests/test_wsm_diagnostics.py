"""Behavioral and numerical parity tests for Issue #644 WSM overshoot diagnostics."""

from __future__ import annotations

import json
import math
import os
import shutil
import socket
import stat
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from marin_dna.backends.distributed import ParallelConfig, build_parallel_mesh
from marin_dna.backends.engine import BiMamba2MoeRuntime, apply_fsdp2
from marin_dna.backends.ops import ReferenceBlockOps
from marin_dna.models.bimamba_moe.configuration_bimamba_moe import BiMamba2MoeConfig
from marin_dna.models.bimamba_moe.modeling_bimamba_moe import BiMamba2MoeForMaskedLM
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.data import PHASE1_STRATA_IDS
from marin_dna.training.optimizers import is_hyperball_constrained
from marin_dna.training.validation import (
    DecontamValidationDataset,
    mask_validation_window,
)
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

import wsm_diagnostics.runner as runner_mod
import wsm_diagnostics.s3_bus as s3_bus_mod
from wsm_diagnostics.analysis import (
    analyze_stage1_receipts,
    check_stage1_boundary_extension,
    verify_stage2_frozen_thresholds,
)
from wsm_diagnostics.diagnostics import (
    WsmGeometryTracker,
    collect_router_assignments,
    compute_router_churn,
    extract_baseline_telemetry,
    select_stratified_validation_subset,
    token_topk_jaccard_sum,
)
from wsm_diagnostics.plots import (
    plot_fig1_stage1_bowls,
    plot_fig2_stage1_diagnostics,
    plot_fig3_stage2_cross_scale,
)
from wsm_diagnostics.runner import (
    PREEMPT_EXIT_CODE,
    execute_bus_specs,
    run_paired_spec,
)
from wsm_diagnostics.s3_bus import BusClient, CoreWeaveS3Session
from wsm_diagnostics.spec import (
    STAGE1_LR_GRID,
    PairedRunSpec,
    build_stage1_specs,
)
from wsm_diagnostics.submit import (
    build_gpu_submit_argv,
    build_uploader_submit_argv,
    resolve_gang_coordination,
    resolve_master_endpoint_url,
)


def _tiny_model_spec() -> BiMamba2MoeSpec:
    return BiMamba2MoeSpec(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_heads=4,
        head_dim=16,
        expand=2,
        d_state=8,
        ngroups=1,
        d_conv=4,
        chunk_size=16,
        num_experts=8,
        num_experts_per_token=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        initializer_range=0.05,
        conv_initializer_range=0.02,
    )


def _project_sphere_like(w: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if w.ndim == 2:
        r = ref.double().square().sum().sqrt()
        cur = w.double().square().sum().sqrt().clamp(min=1e-12)
        return (w.double() * (r / cur)).float()
    dims = tuple(range(1, w.ndim))
    r = ref.double().square().sum(dim=dims, keepdim=True).sqrt()
    cur = w.double().square().sum(dim=dims, keepdim=True).sqrt().clamp(min=1e-12)
    return (w.double() * (r / cur)).float()


def _naive_oracle_tensor(snaps: list[torch.Tensor], *, is_hb: bool) -> dict[str, float | None]:
    k = len(snaps)
    w1 = snaps[0].double()
    if w1.ndim == 2:
        r_ref = float(w1.square().sum().sqrt().item())
        w_bar = sum(s.double() for s in snaps) / float(k)
        r_shrink = (1.0 - float(w_bar.square().sum().sqrt().item()) / r_ref) if is_hb else None
        disp = (
            math.sqrt(
                sum(float((s.double() - w_bar).square().sum().item()) for s in snaps) / float(k)
            )
            / r_ref
        )
        deltas = [snaps[i].double() - snaps[i - 1].double() for i in range(1, k)]
        path_len = sum(float(d.square().sum().sqrt().item()) for d in deltas)
        net_disp = float((snaps[-1].double() - w1).square().sum().sqrt().item())
        tau = net_disp / path_len if path_len > 1e-12 else 0.0
        cos_vals = []
        for i in range(1, len(deltas)):
            n1 = float(deltas[i].square().sum().sqrt().item())
            n0 = float(deltas[i - 1].square().sum().sqrt().item())
            if n1 > 1e-12 and n0 > 1e-12:
                cos_vals.append(float((deltas[i] * deltas[i - 1]).sum().item()) / (n1 * n0))
        c_delta = float(np.mean(cos_vals)) if cos_vals else None
        return {"r_shrink": r_shrink, "delta_disp": disp, "tau": tau, "c_delta": c_delta}

    num_e = int(w1.shape[0])
    rs_list, dd_list, tau_list, cd_list = [], [], [], []
    for e in range(num_e):
        sub = _naive_oracle_tensor([s[e] for s in snaps], is_hb=is_hb)
        if sub["r_shrink"] is not None:
            rs_list.append(sub["r_shrink"])
        assert sub["delta_disp"] is not None and sub["tau"] is not None
        dd_list.append(sub["delta_disp"])
        tau_list.append(sub["tau"])
        if sub["c_delta"] is not None:
            cd_list.append(sub["c_delta"])
    return {
        "r_shrink": float(np.mean(rs_list)) if is_hb else None,
        "delta_disp": float(np.mean(dd_list)),
        "tau": float(np.mean(tau_list)),
        "c_delta": float(np.mean(cd_list)) if cd_list else None,
    }


def test_wsm_geometry_tracker_matches_independent_oracle_and_sphere_identity() -> None:
    torch.manual_seed(7)
    cfg = BiMamba2MoeConfig.from_spec(_tiny_model_spec())
    model = BiMamba2MoeForMaskedLM(cfg)
    base_sd = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    param_hb = {name: is_hyperball_constrained(name, p) for name, p in model.named_parameters()}

    steps = tuple(range(10, 18))
    tracker = WsmGeometryTracker(model=model, snapshot_steps=steps, global_num_experts=8)

    snaps_by_key: dict[str, list[torch.Tensor]] = {k: [] for k in base_sd}
    cur = {k: v.clone() for k, v in base_sd.items()}
    gen = torch.Generator().manual_seed(123)
    reached_all: list[str] = []

    for idx, step in enumerate(steps):
        if idx > 0:
            for k, val in cur.items():
                if not val.is_floating_point():
                    continue
                noise = torch.randn(val.shape, generator=gen, dtype=torch.float32) * 0.015
                updated = val + noise
                if param_hb.get(k, False):
                    updated = _project_sphere_like(updated, base_sd[k])
                cur[k] = updated
        for k, val in cur.items():
            snaps_by_key[k].append(val.clone())
        reached_all.extend(tracker.observe_snapshot(step, cur))

    assert set(reached_all) == {"25pct", "50pct", "75pct", "100pct"}
    summary = tracker.summarize(milestone="100pct")
    assert set(summary["summary"].keys()) >= {
        "global",
        "mamba_proj",
        "moe_experts",
        "lm_head",
        "embed_tokens",
        "router",
    }
    assert "r_shrink" not in summary["summary"]["embed_tokens"]
    assert "r_shrink" not in summary["summary"]["router"]

    for row in summary["per_tensor"]:
        name = row["name"]
        oracle = _naive_oracle_tensor(snaps_by_key[name], is_hb=bool(row["is_hyperball"]))
        if row["is_hyperball"]:
            assert row["r_shrink"] is not None and oracle["r_shrink"] is not None
            assert abs(row["r_shrink"] - oracle["r_shrink"]) < 1e-6
            if row["ndim"] == 2:
                rs = float(row["r_shrink"])
                dd = float(row["delta_disp"])
                assert abs(dd * dd - (2.0 * rs - rs * rs)) < 1e-6
        else:
            assert row["r_shrink"] is None
        assert abs(float(row["delta_disp"]) - float(oracle["delta_disp"])) < 1e-6
        assert abs(float(row["tau"]) - float(oracle["tau"])) < 1e-6
        assert row["c_delta"] is not None and oracle["c_delta"] is not None
        assert abs(float(row["c_delta"]) - float(oracle["c_delta"])) < 1e-6


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _fsdp2_worker(rank: int, world_size: int, port: int, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(11)
        spec = _tiny_model_spec()
        model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        mesh = build_parallel_mesh(ParallelConfig(dp=world_size, cp=1, ep=1), device_type="cpu")
        apply_fsdp2(model, mesh, param_dtype=torch.float32, reduce_dtype=torch.float32)

        steps = (1, 2, 3, 4, 5, 6)
        tracker = WsmGeometryTracker(
            model=model, snapshot_steps=steps, parallel_mesh=mesh, global_num_experts=8
        )

        # Build identical global synthetic trajectory across all ranks, then slice to local shard.
        torch.manual_seed(11)
        ref_model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
        ref_base = {k: v.detach().clone().float() for k, v in ref_model.state_dict().items()}
        param_hb = {
            name: is_hyperball_constrained(name, p) for name, p in ref_model.named_parameters()
        }
        cur_full = {k: v.clone() for k, v in ref_base.items()}
        gen = torch.Generator().manual_seed(99)

        local_template = get_model_state_dict(
            model, options=StateDictOptions(full_state_dict=False, cpu_offload=True)
        )

        for idx, step in enumerate(steps):
            if idx > 0:
                for k, v in cur_full.items():
                    if not v.is_floating_point():
                        continue
                    upd = v + torch.randn(v.shape, generator=gen, dtype=torch.float32) * 0.02
                    if param_hb.get(k, False):
                        upd = _project_sphere_like(upd, ref_base[k])
                    cur_full[k] = upd

            local_snap: dict[str, torch.Tensor] = {}
            for k, tmpl in local_template.items():
                full_t = cur_full[k]
                if hasattr(tmpl, "to_local"):
                    local_shape = tuple(tmpl.to_local().shape)
                    shard_len = local_shape[0]
                    local_snap[k] = full_t[rank * shard_len : (rank + 1) * shard_len].clone()
                else:
                    local_snap[k] = full_t.clone()
            tracker.observe_snapshot(step, local_snap)

        summary = tracker.summarize(milestone="100pct")
        if rank == 0:
            Path(out_path).write_text(json.dumps(summary), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_wsm_geometry_tracker_fsdp2_dtensor_sharded_matches_unsharded(tmp_path: Path) -> None:
    torch.manual_seed(11)
    spec = _tiny_model_spec()
    ref_model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(spec))
    ref_base = {k: v.detach().clone().float() for k, v in ref_model.state_dict().items()}
    param_hb = {name: is_hyperball_constrained(name, p) for name, p in ref_model.named_parameters()}
    steps = (1, 2, 3, 4, 5, 6)
    ref_tracker = WsmGeometryTracker(model=ref_model, snapshot_steps=steps, global_num_experts=8)
    cur_full = {k: v.clone() for k, v in ref_base.items()}
    gen = torch.Generator().manual_seed(99)
    for idx, step in enumerate(steps):
        if idx > 0:
            for k, v in cur_full.items():
                if not v.is_floating_point():
                    continue
                upd = v + torch.randn(v.shape, generator=gen, dtype=torch.float32) * 0.02
                if param_hb.get(k, False):
                    upd = _project_sphere_like(upd, ref_base[k])
                cur_full[k] = upd
        ref_tracker.observe_snapshot(step, cur_full)
    ref_summary = ref_tracker.summarize(milestone="100pct")

    out_path = tmp_path / "fsdp2_summary.json"
    port = _free_port()
    mp.spawn(_fsdp2_worker, args=(2, port, str(out_path)), nprocs=2, join=True)
    sharded_summary = json.loads(out_path.read_text(encoding="utf-8"))

    ref_by_name = {r["name"]: r for r in ref_summary["per_tensor"]}
    sh_by_name = {r["name"]: r for r in sharded_summary["per_tensor"]}
    assert set(ref_by_name.keys()) == set(sh_by_name.keys())
    for name, ref_r in ref_by_name.items():
        sh_r = sh_by_name[name]
        for field in ("r_shrink", "delta_disp", "tau", "c_delta"):
            if ref_r[field] is None:
                assert sh_r[field] is None
            else:
                assert abs(float(ref_r[field]) - float(sh_r[field])) < 1e-5, (name, field)


def test_router_churn_probe_exact_jaccard_and_perturbation() -> None:
    a = np.array([[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]])
    b = np.array([[3, 2, 1, 0], [0, 1, 2, 4], [0, 1, 4, 5], [0, 4, 5, 6], [4, 5, 6, 7]])
    j_sum, n = token_topk_jaccard_sum(a, b)
    expected = 1.0 + 3.0 / 5.0 + 2.0 / 6.0 + 1.0 / 7.0 + 0.0
    assert n == 5
    assert abs(j_sum - expected) < 1e-12

    torch.manual_seed(5)
    model = BiMamba2MoeForMaskedLM(BiMamba2MoeConfig.from_spec(_tiny_model_spec()))
    model.train()
    runtime = BiMamba2MoeRuntime(model, block_ops=ReferenceBlockOps())
    windows = tuple(
        mask_validation_window(
            window_id=i,
            stratum="metagenomes",
            homology_tier="novel",
            text=("ACGTacgt" * 8)[:64],
            eval_seed=2026,
        )
        for i in range(4)
    )
    probe = DecontamValidationDataset(
        windows=windows, strata=("metagenomes",), eval_seed=2026, mask_prob=0.15
    )

    rng_before = torch.random.get_rng_state()
    asgn_a = collect_router_assignments(runtime, probe, batch_size=2, bf16=False)
    assert model.training is True
    assert torch.equal(rng_before, torch.random.get_rng_state())

    same = compute_router_churn(asgn_a, asgn_a, num_layers=2)
    assert abs(same["mean_jaccard"] - 1.0) < 1e-12
    assert abs(same["worst_layer_jaccard"] - 1.0) < 1e-12

    # Perturb only layer 1 router weights so layer 1 becomes worst_layer.
    with torch.no_grad():
        model.model.layers[1].moe.router.weight.add_(
            torch.randn_like(model.model.layers[1].moe.router.weight) * 2.0
        )
    asgn_b = collect_router_assignments(runtime, probe, batch_size=2, bf16=False)
    diff = compute_router_churn(asgn_a, asgn_b, num_layers=2)
    assert abs(diff["per_layer_jaccard"][0] - 1.0) < 1e-12
    assert diff["per_layer_jaccard"][1] < 0.95
    assert diff["worst_layer_index"] == 1


def test_stratified_subset_exact_count_determinism_and_stratum_coverage() -> None:
    strata = sorted(PHASE1_STRATA_IDS)
    counts = {s: (17 if s == "organelle" else 23 if s == "promoters" else 500) for s in strata}
    windows = []
    wid = 1
    for s in strata:
        for _ in range(counts[s]):
            windows.append(
                mask_validation_window(
                    window_id=wid,
                    stratum=s,
                    homology_tier="novel",
                    text="ACGTacgt" * 8,
                    eval_seed=2026,
                )
            )
            wid += 1
    full_ds = DecontamValidationDataset(
        windows=tuple(windows), strata=tuple(strata), eval_seed=2026, mask_prob=0.15
    )
    sub1 = select_stratified_validation_subset(full_ds, target_windows=2048, min_per_stratum=16)
    sub2 = select_stratified_validation_subset(full_ds, target_windows=2048, min_per_stratum=16)
    assert len(sub1.windows) == 2048
    assert [w.window_id for w in sub1.windows] == [w.window_id for w in sub2.windows]
    per_s: dict[str, int] = {}
    for w in sub1.windows:
        per_s[w.stratum] = per_s.get(w.stratum, 0) + 1
    assert set(per_s.keys()) == set(strata)
    for s, c in per_s.items():
        assert c >= min(16, counts[s])


def _write_synthetic_phase1_datasets(root: Path, *, seq_len: int = 64) -> tuple[str, str]:
    train_root = root / "train"
    val_root = root / "val"
    strata = sorted(PHASE1_STRATA_IDS)
    rng = np.random.default_rng(42)
    alphabet = np.array(list("ACGTacgt"))

    train_shards = []
    val_shards = []
    wid = 1
    for s in strata:
        t_dir = train_root / "data" / f"stratum={s}"
        t_dir.mkdir(parents=True, exist_ok=True)
        texts = ["".join(rng.choice(alphabet, size=seq_len)) for _ in range(32)]
        t_path = t_dir / "part-00000.parquet"
        pq.write_table(
            pa.table(
                {
                    "window_id": pa.array(list(range(32)), type=pa.uint64()),
                    "text": pa.array(texts, type=pa.string()),
                }
            ),
            t_path,
        )
        rel_t = f"data/stratum={s}/part-00000.parquet"
        train_shards.append(
            {
                "stratum": s,
                "path": rel_t,
                "uri": f"{train_root}/{rel_t}",
                "windows": 32,
                "tokens": 32 * seq_len,
                "window_id_start": 0,
                "window_id_end": 32,
                "file_size_bytes": t_path.stat().st_size,
            }
        )
        wid += 32

        v_dir = val_root / "data" / f"stratum={s}"
        v_dir.mkdir(parents=True, exist_ok=True)
        v_texts = ["".join(rng.choice(alphabet, size=seq_len)) for _ in range(4)]
        v_path = v_dir / "part-00000.parquet"
        pq.write_table(
            pa.table(
                {
                    "window_id": pa.array(list(range(wid, wid + 4)), type=pa.uint64()),
                    "stratum": pa.array([s] * 4, type=pa.string()),
                    "text": pa.array(v_texts, type=pa.string()),
                    "bp": pa.array([seq_len] * 4, type=pa.uint64()),
                    "homology_tier": pa.array(
                        ["novel", "homologous", "novel", "homologous"], type=pa.string()
                    ),
                }
            ),
            v_path,
        )
        val_shards.append(
            {
                "stratum": s,
                "path": f"data/stratum={s}/part-00000.parquet",
                "windows": 4,
            }
        )
        wid += 4

    strata_summary = [
        {
            "stratum": sh["stratum"],
            "windows": sh["windows"],
            "output_shards": 1,
            "parquet_bytes": sh["file_size_bytes"],
            "exported_tokens": sh["tokens"],
        }
        for sh in train_shards
    ]
    (train_root / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_revision": "synthetic-test",
                "weighting_method": "strata_windows",
                "window_size": seq_len,
                "output_prefix": str(train_root),
                "strata": strata_summary,
                "totals": {
                    "output_shards": len(train_shards),
                    "windows": sum(int(sh["windows"]) for sh in train_shards),
                    "exported_tokens": sum(int(sh["tokens"]) for sh in train_shards),
                    "parquet_bytes": sum(int(sh["file_size_bytes"]) for sh in train_shards),
                },
                "output_shards": train_shards,
            }
        ),
        encoding="utf-8",
    )
    (val_root / "manifest.json").write_text(
        json.dumps({"output_shards": val_shards}), encoding="utf-8"
    )
    return str(train_root), str(val_root)


def test_paired_runner_end_to_end_replay_invariance_and_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify Stage 1 pinned recipe constants first.
    s1_specs = build_stage1_specs(enable_wandb=False)
    assert len(s1_specs) == 7
    assert tuple(s.muonh_lr for s in s1_specs) == STAGE1_LR_GRID
    assert all(s.beta2 == 0.95 for s in s1_specs)
    assert all(s.total_steps == 9842 and s.branch_step == 7874 for s in s1_specs)
    assert all(s.global_batch_size == 128 and s.hidden_size == 384 for s in s1_specs)

    train_prefix, val_prefix = _write_synthetic_phase1_datasets(tmp_path, seq_len=128)
    bus = BusClient(str(tmp_path / "bus"))
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    # Build a tiny fast CPU PairedRunSpec exercising all 3 phases, all 5 diagnostics, and checks.
    mini_spec = PairedRunSpec(
        run_id="unit-mini",
        stage="smoke",
        scale_label="unit",
        budget_flops=1e12,
        hidden_size=128,
        global_batch_size=4,
        grad_accum_steps=1,
        seq_len=128,
        total_steps=12,
        branch_step=8,
        warmup_steps=2,
        wsm_long_window_steps=4,
        wsm_long_snapshot_every=1,
        wsm_short_window_steps=2,
        wsm_short_snapshot_every=1,
        muonh_lr=0.01,
        adam_lr=0.012474,
        beta1=0.9426,
        beta2=0.95,
        epsilon=1e-6,
        muon_momentum=0.8887,
        init_scale_mult=3.2170,
        nproc_per_node=1,
        replicas=1,
        ep=1,
        val_batch_size=4,
        subset_windows=18,
        router_probe_windows=9,
        eval_early_subset_reproj=True,
        record_replay_fingerprints=True,
        verify_reshard_invariance=True,
        enable_wandb=False,
        data_prefix=train_prefix,
        val_prefix=val_prefix,
        data_cache_dir=str(tmp_path / "rg_cache"),
    )
    # Override tiny model width/depth for fast CPU test via spec subclass or tiny hidden_size=128.
    rc, receipt = run_paired_spec(mini_spec, bus=bus, work_dir=work_dir, bf16=False)
    assert rc == 0
    assert receipt is not None
    assert receipt["status"] == "completed"
    assert receipt["verification"]["tail_replay_match"]["bit_identical"] is True
    assert receipt["verification"]["tail_replay_match"]["exact_matches"] == 16
    assert receipt["verification"]["fsdp2_reshard_invariance"]["passed"] is True
    assert receipt["verification"]["sphere_identity_max_err"] < 1e-4
    assert set(receipt["geometry_milestones"].keys()) == {"25pct", "50pct", "75pct", "100pct"}
    assert receipt["eval_counts"]["subset_windows"] == 18
    assert receipt["eval_counts"]["router_probe_windows"] == 9
    assert 0.0 <= receipt["router_churn"]["j_drift"]["mean_jaccard"] <= 1.0
    assert 0.0 <= receipt["router_churn"]["j_merge"]["mean_jaccard"] <= 1.0
    assert receipt["baselines"]["router_rms_ratio"] is not None
    assert receipt["baselines"]["embed_rms_ratio"] is not None
    assert receipt["baselines"]["train_loss_detrended_std"] is not None

    # Verify wsd_final checkpoint is persisted under shared bus.root/checkpoints/<run_id>/wsd_final.
    wsd_final_dir = tmp_path / "bus" / "checkpoints" / mini_spec.run_id / "wsd_final"
    assert (wsd_final_dir / "latest.json").is_file()
    assert (wsd_final_dir / f"step_{mini_spec.total_steps:08d}" / ".metadata").is_file()

    # Verify resuming from existing branch80 checkpoint skips Phase 1 and reproduces WSD eval.
    shutil.rmtree(wsd_final_dir)
    real_run_training = runner_mod.run_training
    called_cfgs: list[Any] = []

    def _spy_run_training(cfg: Any) -> dict[str, Any]:
        called_cfgs.append(cfg)
        return real_run_training(cfg)

    monkeypatch.setattr(runner_mod, "run_training", _spy_run_training)
    work_dir_resume = tmp_path / "work_resume"
    work_dir_resume.mkdir()
    resume_spec = replace(mini_spec, verify_reshard_invariance=False)
    rc2, receipt2 = run_paired_spec(resume_spec, bus=bus, work_dir=work_dir_resume, bf16=False)
    assert rc2 == 0
    assert receipt2 is not None
    assert receipt2["status"] == "completed"
    # Phase 1 must be skipped when branch80 already exists; only Phase 3 WSD invokes run_training.
    assert len(called_cfgs) == 1
    assert called_cfgs[0].checkpoint.init_from.endswith(
        f"/checkpoints/{mini_spec.run_id}/branch80/step_{mini_spec.branch_step:08d}"
    )
    assert called_cfgs[0].checkpoint.permanent_root.endswith(
        f"/checkpoints/{mini_spec.run_id}/wsd_final"
    )
    assert (wsd_final_dir / f"step_{mini_spec.total_steps:08d}" / ".metadata").is_file()
    assert receipt2["verification"]["tail_replay_match"]["bit_identical"] is True
    assert (
        abs(
            float(receipt2["loss_diagnostics"]["full"]["loss_10_1"]["wsd_1p0t"])
            - float(receipt["loss_diagnostics"]["full"]["loss_10_1"]["wsd_1p0t"])
        )
        < 1e-6
    )


def _make_synthetic_receipt(
    *,
    run_id: str,
    scale_label: str,
    budget_flops: float,
    hidden_size: int,
    lr: float,
    l_wsd: float,
    overshoot_mnats: float,
    r_shrink: float,
    reproj_mnats: float,
    win_mnats: float,
    g_norm: float,
    tau: float,
    c_delta: float,
    j_drift: float,
    j_merge: float,
) -> dict[str, Any]:
    l_wsm = l_wsd + overshoot_mnats / 1000.0
    l_live_10 = l_wsm + 0.015
    l_live_08 = l_wsm + 0.015 / max(g_norm, 0.05)

    def _geom_block(scale: float) -> dict[str, Any]:
        return {
            "summary": {
                "global": {
                    "r_shrink": {"rms_weighted_mean": r_shrink * scale},
                    "delta_disp": {"rms_weighted_mean": math.sqrt(2.0 * r_shrink * scale)},
                    "tau": {"rms_weighted_mean": tau},
                    "c_delta": {"rms_weighted_mean": c_delta},
                },
                "mamba_proj": {"r_shrink": {"rms_weighted_mean": r_shrink * scale}},
                "moe_experts": {"r_shrink": {"rms_weighted_mean": r_shrink * scale}},
                "lm_head": {"r_shrink": {"rms_weighted_mean": r_shrink * scale}},
                "router": {"delta_disp": {"rms_weighted_mean": 0.1 * r_shrink}},
                "embed_tokens": {"delta_disp": {"rms_weighted_mean": 0.1 * r_shrink}},
            }
        }

    def _loss_block(jitter: float) -> dict[str, Any]:
        return {
            "live_0p8t": l_live_08,
            "live_1p0t": l_live_10,
            "wsm_20_noreproj": l_wsm,
            "wsm_20_reproj": l_wsm + (reproj_mnats + jitter) / 1000.0,
            "wsm_05_noreproj": l_wsm - (win_mnats + jitter) / 1000.0,
            "wsd_1p0t": l_wsd,
            "l_wsm_minus_l_wsd": (overshoot_mnats + jitter) / 1000.0,
            "l_wsm_minus_l_wsd_mnats": overshoot_mnats + jitter,
            "delta_l_reproj": (reproj_mnats + jitter) / 1000.0,
            "delta_l_reproj_mnats": reproj_mnats + jitter,
            "delta_l_win": (win_mnats + jitter) / 1000.0,
            "delta_l_win_mnats": win_mnats + jitter,
            "g_norm": g_norm,
            "wsm_recovery_from_live_1p0t": l_live_10 - l_wsm,
            "wsd_recovery_from_live_0p8t": l_live_08 - l_wsd,
            "wsd_recovery_from_live_1p0t": l_live_10 - l_wsd,
        }

    return {
        "run_id": run_id,
        "stage": "stage1" if scale_label == "c1e18_d384" else "stage2",
        "scale_label": scale_label,
        "status": "completed",
        "spec": {
            "stage": "stage1" if scale_label == "c1e18_d384" else "stage2",
            "scale_label": scale_label,
            "budget_flops": budget_flops,
            "hidden_size": hidden_size,
            "muonh_lr": lr,
        },
        "loss_diagnostics": {
            "full": {"loss_10_1": _loss_block(0.0), "loss_1_1": _loss_block(0.0)},
            "subset": {"loss_10_1": _loss_block(0.05), "loss_1_1": _loss_block(0.05)},
        },
        "geometry_milestones": {
            "25pct": _geom_block(0.3),
            "50pct": _geom_block(0.6),
            "75pct": _geom_block(0.85),
            "100pct": _geom_block(1.0),
        },
        "router_churn": {
            "j_drift": {"mean_jaccard": j_drift, "worst_layer_jaccard": j_drift - 0.05},
            "j_merge": {"mean_jaccard": j_merge, "worst_layer_jaccard": j_merge - 0.04},
        },
        "baselines": {
            "router_rms_ratio": 1.0 + 0.1 * overshoot_mnats,
            "embed_rms_ratio": 1.0 + 0.05 * overshoot_mnats,
            "mamba_decay_rate_max_final": 15.0 + overshoot_mnats,
            "moe_dead_experts_win_mean": 0.0,
            "moe_max_load_ratio_worst_win_mean": 1.2 + 0.05 * overshoot_mnats,
            "train_loss_detrended_std": 0.01 + 0.001 * overshoot_mnats,
        },
    }


def test_analysis_separation_boundary_stage2_and_deterministic_svgs(tmp_path: Path) -> None:
    stage1_receipts = [
        _make_synthetic_receipt(
            run_id=f"s1-lr{i}",
            scale_label="c1e18_d384",
            budget_flops=1e18,
            hidden_size=384,
            lr=lr,
            l_wsd=l_wsd,
            overshoot_mnats=ov,
            r_shrink=rs,
            reproj_mnats=rp,
            win_mnats=wn,
            g_norm=gn,
            tau=tau,
            c_delta=cd,
            j_drift=jd,
            j_merge=jm,
        )
        for i, (lr, l_wsd, ov, rs, rp, wn, gn, tau, cd, jd, jm) in enumerate(
            [
                (0.0020, 1.182, 0.1, 0.002, 0.2, -2.0, 0.90, 0.55, 0.35, 0.88, 0.94),
                (0.0030, 1.178, 0.3, 0.004, 0.5, -1.5, 0.85, 0.50, 0.28, 0.85, 0.92),
                (0.0045, 1.176, 0.6, 0.008, 0.9, -1.0, 0.80, 0.42, 0.20, 0.82, 0.89),
                (0.0066, 1.175, 1.0, 0.015, 1.4, -0.3, 0.72, 0.34, 0.10, 0.78, 0.84),
                (0.0099, 1.176, 2.2, 0.032, 4.5, 0.4, 0.55, 0.22, -0.02, 0.70, 0.75),
                (0.0148, 1.178, 5.5, 0.070, 18.0, 2.1, 0.30, 0.12, -0.15, 0.58, 0.60),
                (0.0220, 1.181, 12.0, 0.140, 62.0, 6.0, 0.12, 0.05, -0.30, 0.42, 0.40),
            ]
        )
    ]

    report = analyze_stage1_receipts(stage1_receipts)
    assert report["boundary_check"]["needs_extension"] is False
    assert "r_shrink_global" in report["passing_primary_diagnostics"]
    assert "delta_l_reproj_full_mnats" in report["passing_primary_diagnostics"]
    assert report["subset_parity"]["delta_l_reproj_10_1"]["threshold_agreement_rate"] == 1.0

    # Verify boundary extension triggers when top overshoot <= 5 mnats.
    low_top = [dict(r) for r in report["rows_10_1"]]
    low_top[-1] = {**low_top[-1], "overshoot_mnats": 4.2}
    ext = check_stage1_boundary_extension(low_top)
    assert ext["needs_extension"] is True
    assert ext["suggested_lrs"]

    # Verify frozen Stage 1 threshold transfer to Stage 2.
    rs_score = next(s for s in report["diagnostic_scores_10_1"] if s["key"] == "r_shrink_global")
    frozen = [
        {
            "key": "r_shrink_global",
            "label": "r_shrink (global)",
            "direction": "higher_is_worse",
            "threshold": rs_score["threshold"],
        }
    ]
    stage2_receipts = [
        _make_synthetic_receipt(
            run_id="s2-ok",
            scale_label="c3e18_d512",
            budget_flops=3e18,
            hidden_size=512,
            lr=0.0063,
            l_wsd=1.162,
            overshoot_mnats=0.8,
            r_shrink=0.012,
            reproj_mnats=1.0,
            win_mnats=-0.8,
            g_norm=0.78,
            tau=0.38,
            c_delta=0.14,
            j_drift=0.80,
            j_merge=0.86,
        ),
        _make_synthetic_receipt(
            run_id="s2-bad",
            scale_label="c3e18_d512",
            budget_flops=3e18,
            hidden_size=512,
            lr=0.015,
            l_wsd=1.166,
            overshoot_mnats=7.5,
            r_shrink=0.090,
            reproj_mnats=30.0,
            win_mnats=3.2,
            g_norm=0.22,
            tau=0.09,
            c_delta=-0.20,
            j_drift=0.52,
            j_merge=0.50,
        ),
    ]
    s2_check = verify_stage2_frozen_thresholds(stage2_receipts, frozen_rules=frozen)
    assert s2_check["rules"][0]["passed_zero_errors"] is True

    # Verify byte-identical deterministic SVG generation.
    a1 = tmp_path / "a1"
    a2 = tmp_path / "a2"
    for out_dir in (a1, a2):
        plot_fig1_stage1_bowls(report, svg_path=out_dir / "fig1.svg")
        plot_fig2_stage1_diagnostics(report, svg_path=out_dir / "fig2.svg")
        plot_fig3_stage2_cross_scale(
            report["rows_10_1"],
            [r for r in analyze_stage1_receipts(stage2_receipts)["rows_10_1"]],
            frozen_rules=frozen,
            svg_path=out_dir / "fig3.svg",
        )
    for fname in ("fig1.svg", "fig2.svg", "fig3.svg"):
        assert (a1 / fname).read_bytes() == (a2 / fname).read_bytes()


def test_submit_argv_enforces_batch_user_openbao_and_cpu_peer_guard() -> None:
    argv = build_gpu_submit_argv(
        job_name="mdna-exp644-test",
        bus_root="s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp644/test",
        spec_rels=["specs/run.json"],
        target_cluster="cw-rno2a",
        nproc_per_node=8,
        enable_wandb=True,
    )
    joined = " ".join(argv)
    assert "--user eczech" in joined
    assert "--priority batch" in joined
    assert "--secret-behavior isolate" in joined
    assert "--secret-ref secret/tasks/users/me/wandb" in joined
    assert "--egress-allow api.forge.coreweave.com" in joined
    assert "IRIS_ENABLE_INSECURE_SECRET" not in joined

    with pytest.raises(ValueError, match="CPU-capable peer"):
        build_uploader_submit_argv(
            job_name="mdna-exp644-up",
            bus_root="s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp644/test",
            target_cluster="cw-us-west-01a",
        )


def test_extract_baseline_telemetry_detrended_volatility() -> None:
    # Pure linear ramp should have zero detrended residual std.
    rows = [
        {
            "step": s,
            "norms/router_rms": 1.0 + 0.01 * s,
            "norms/embed_rms": 2.0 + 0.02 * s,
            "mamba/decay_rate_max": 12.0,
            "moe/dead_experts": 0,
            "moe/max_load_ratio_worst_layer": 1.5,
            "train/loss": 2.0 - 0.01 * s,
        }
        for s in range(20)
    ]
    bl = extract_baseline_telemetry(rows, branch_step=10)
    assert bl["train_loss_detrended_std"] is not None
    assert bl["train_loss_detrended_std"] < 1e-12
    assert abs(float(bl["router_rms_ratio"]) - 1.19) < 1e-9
    assert abs(float(bl["embed_rms_ratio"]) - (2.38 / 2.0)) < 1e-9


def _router_churn_worker(rank: int, world_size: int, port: int, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        mesh = build_parallel_mesh(ParallelConfig(dp=world_size, cp=1, ep=1), device_type="cpu")
        if rank == 0:
            asgn_a = {(0, 10): np.array([[0, 1, 2, 3]]), (1, 10): np.array([[0, 1, 2, 3]])}
            asgn_b = {(0, 10): np.array([[0, 1, 2, 3]]), (1, 10): np.array([[0, 1, 4, 5]])}
        else:
            asgn_a = {(0, 11): np.array([[0, 1, 2, 3]]), (1, 11): np.array([[0, 1, 2, 3]])}
            asgn_b = {(0, 11): np.array([[0, 1, 2, 4]]), (1, 11): np.array([[4, 5, 6, 7]])}
        res = compute_router_churn(asgn_a, asgn_b, num_layers=2, parallel_mesh=mesh)
        if rank == 0:
            Path(out_path).write_text(json.dumps(res), encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_compute_router_churn_distributed_parallel_mesh(tmp_path: Path) -> None:
    out_path = tmp_path / "churn_dist.json"
    mp.spawn(_router_churn_worker, args=(2, _free_port(), str(out_path)), nprocs=2, join=True)
    res = json.loads(out_path.read_text(encoding="utf-8"))
    assert res["num_windows"] == 2
    assert res["total_valid_tokens"] == 2
    assert abs(res["per_layer_jaccard"][0] - 0.5 * (1.0 + 3.0 / 5.0)) < 1e-12
    assert abs(res["per_layer_jaccard"][1] - 0.5 * (2.0 / 6.0 + 0.0)) < 1e-12
    assert res["worst_layer_index"] == 1


def test_execute_bus_specs_preempt_breaks_and_write_error_does_not_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bus_root = str(tmp_path / "bus")
    bus = BusClient(bus_root)
    base_specs = build_stage1_specs(enable_wandb=False)[:2]
    spec_a = replace(base_specs[0], run_id="spec-a")
    spec_b = replace(base_specs[1], run_id="spec-b")
    bus.write_json("specs/a.json", spec_a.to_dict())
    bus.write_json("specs/b.json", spec_b.to_dict())

    seen_run_ids: list[str] = []

    def _fake_preempt(spec: PairedRunSpec, **_kwargs: Any) -> tuple[int, None]:
        seen_run_ids.append(spec.run_id)
        return PREEMPT_EXIT_CODE, None

    monkeypatch.setattr(runner_mod, "run_paired_spec", _fake_preempt)
    rc = execute_bus_specs(bus_root=bus_root, spec_rel_paths=["specs/a.json", "specs/b.json"])
    assert rc == PREEMPT_EXIT_CODE
    assert seen_run_ids == ["spec-a"]

    def _fake_fail(spec: PairedRunSpec, **_kwargs: Any) -> tuple[int, None]:
        raise RuntimeError(f"primary-boom-{spec.run_id}")

    def _failing_write_json(self: BusClient, rel_path: str, payload: dict[str, Any]) -> str:
        raise OSError(f"s3-unavailable-{rel_path}")

    monkeypatch.setattr(runner_mod, "run_paired_spec", _fake_fail)
    monkeypatch.setattr(BusClient, "write_json", _failing_write_json)
    with pytest.raises(RuntimeError, match="primary-boom-spec-a"):
        execute_bus_specs(bus_root=bus_root, spec_rel_paths=["specs/a.json"])


def test_coreweave_s3_session_credentials_mode_0600(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_creds = {
        "AccessKeyId": "AKIA_UNIT_TEST",
        "SecretAccessKey": "SECRET_UNIT_TEST",
        "SessionToken": "TOKEN_UNIT_TEST",
        "Expiration": "2099-01-01T00:00:00+00:00",
    }

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if any("cloudflared" in str(part) for part in cmd):
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout="eyJfake.jwt.token\n", stderr=""
            )
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps(fake_creds), stderr=""
        )

    observed_tmp_modes: list[int] = []
    real_replace = os.replace

    def _spy_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        observed_tmp_modes.append(stat.S_IMODE(Path(src).stat().st_mode))
        real_replace(src, dst)

    monkeypatch.setattr(s3_bus_mod.subprocess, "run", _fake_run)
    monkeypatch.setattr(s3_bus_mod.os, "replace", _spy_replace)
    monkeypatch.delenv("AWS_SHARED_CREDENTIALS_FILE", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)

    session = CoreWeaveS3Session(iris_cmd=["iris"])
    try:
        session.ensure_credentials()
        assert observed_tmp_modes == [0o600]
        creds_path = Path(os.environ["AWS_SHARED_CREDENTIALS_FILE"])
        assert creds_path.is_file()
        assert stat.S_IMODE(creds_path.stat().st_mode) == 0o600
        assert os.environ["AWS_PROFILE"] == "coreweave"
    finally:
        creds_file = session._creds_path
        session.close()
        if creds_file is not None:
            assert not creds_file.exists()


def test_resolve_gang_coordination_and_master_endpoint() -> None:
    assert resolve_gang_coordination(expect_replicas=1, env={}) == (1, 0, "")

    with pytest.raises(RuntimeError, match="IRIS_NUM_TASKS"):
        resolve_gang_coordination(expect_replicas=2, env={})

    with pytest.raises(RuntimeError, match="Expected 2"):
        resolve_gang_coordination(expect_replicas=2, env={"IRIS_NUM_TASKS": "1"})

    with pytest.raises(RuntimeError, match="non-loopback"):
        resolve_gang_coordination(
            expect_replicas=2,
            env={
                "IRIS_NUM_TASKS": "2",
                "IRIS_ADVERTISE_HOST": "127.0.0.1",
                "IRIS_TASK_ID": "/eczech/test-job/1:0",
            },
        )

    with pytest.raises(RuntimeError, match="IRIS_TASK_ID"):
        resolve_gang_coordination(
            expect_replicas=2,
            env={"IRIS_NUM_TASKS": "2", "IRIS_ADVERTISE_HOST": "10.0.0.5"},
        )

    num_tasks, task_index, advertise_host = resolve_gang_coordination(
        expect_replicas=2,
        env={
            "IRIS_NUM_TASKS": "2",
            "IRIS_ADVERTISE_HOST": "10.0.0.5",
            "IRIS_TASK_ID": "/eczech/test-job/1:0",
        },
    )
    assert (num_tasks, task_index, advertise_host) == (2, 1, "10.0.0.5")

    class _FakeResolver:
        def __init__(self, responses: list[list[Any]]) -> None:
            self._responses = list(responses)
            self.calls: list[str] = []

        def resolve(self, name: str) -> Any:
            self.calls.append(name)
            eps = self._responses.pop(0) if self._responses else []
            return SimpleNamespace(endpoints=eps)

    resolver = _FakeResolver(
        [
            [],
            [SimpleNamespace(url="tcp://10.0.0.1:29500")],
        ]
    )
    assert resolve_master_endpoint_url(
        resolver, endpoint_name="torch-master", timeout_seconds=1.0, poll_interval=0.01
    ) == ("10.0.0.1", "29500")
    assert resolver.calls == ["torch-master", "torch-master"]

    empty_resolver = _FakeResolver([])
    with pytest.raises(TimeoutError, match="torch-master"):
        resolve_master_endpoint_url(
            empty_resolver, endpoint_name="torch-master", timeout_seconds=0.05, poll_interval=0.01
        )
