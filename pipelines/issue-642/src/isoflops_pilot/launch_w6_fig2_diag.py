"""Launch Wave 6: 6 targeted diagnostic runs to complete Figure 2 (Issue #642).

1. Panel A (1 run): 1e19 d=512 at Delphi T^-0.3 LR with baseline beta2=0.80
   (closes the 2x2 LR x beta2 grid at GBS=512, 9,812 steps).
2. Panel B (5 runs): Fixed width d=512 1D LR sweeps at 1e18 (0.5x, 1.5x; beta2=0.9738)
   and 3e18 (0.5x, 1.0x, 1.5x; beta2=0.95) to pair with existing 1e18/3e18/1e19 runs.
"""

from __future__ import annotations

import argparse
import subprocess

from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic

from isoflops_pilot.launch_w5_t03_b95 import DELPHI_T03_LR_COEFF
from isoflops_pilot.s3_bus import BusClient, CoreWeaveS3Session
from isoflops_pilot.spec import (
    IsoFlopRunSpec,
    build_isoflop_run_spec,
    choose_execution_policy,
)
from isoflops_pilot.submit import build_gpu_submit_argv, resolve_git_sha, resolve_repo_root

BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp642/w6_fig2_diag"

# (run_id, budget_flops, d, replicas, lr_mult, b2_override, use_delphi_t03, cluster, label)
W6_RUNS: list[tuple[str, float, int, int, float, float | None, bool, str, str]] = [
    # Panel A: LR-only corner (Delphi T^-0.3 LR, baseline beta2=0.80)
    ("w6-a-c1e19-d512-t03-b280", 1e19, 512, 2, 1.0, 0.80, True, "cw-us-west-01a", "diag_fig2_panel_a"),
    # Panel B: 1e18 d=512 1D LR sweep (beta2=0.9738 unchanged, matching w1 & w5)
    ("w6-b-c1e18-d512-x05", 1e18, 512, 1, 0.5, None, False, "cw-rno2a", "diag_fig2_panel_b"),
    ("w6-b-c1e18-d512-x15", 1e18, 512, 1, 1.5, None, False, "cw-us-west-01a", "diag_fig2_panel_b"),
    # Panel B: 3e18 d=512 1D LR sweep (beta2=0.95 held fixed, matching w5)
    ("w6-b-c3e18-d512-x05-b95", 3e18, 512, 1, 0.5, 0.95, False, "cw-rno2a", "diag_fig2_panel_b"),
    ("w6-b-c3e18-d512-x10-b95", 3e18, 512, 1, 1.0, 0.95, False, "cw-us-west-01a", "diag_fig2_panel_b"),
    ("w6-b-c3e18-d512-x15-b95", 3e18, 512, 1, 1.5, 0.95, False, "cw-rno2a", "diag_fig2_panel_b"),
]


def build_specs(selected: set[str] | None = None) -> list[tuple[IsoFlopRunSpec, str, int]]:
    out: list[tuple[IsoFlopRunSpec, str, int]] = []
    for rid, C, d, rep, lr_m, b2_ov, use_delphi, cluster, lbl in W6_RUNS:
        if selected is not None and rid not in selected:
            continue
        if use_delphi:
            h = ScalingHeuristic(
                target_steps=16384,
                lr_coeff=DELPHI_T03_LR_COEFF,
                lr_tokens_exp=-0.3,
                lr_tpb_exp=0.5,
                beta2_base=0.9738,
                min_beta2=0.80,
            )
        else:
            h = ScalingHeuristic(target_steps=16384)
        rec = h.recommend(hidden_size=d, target_flops=C)
        ep, ga, ac = choose_execution_policy(
            hidden_size=d,
            global_batch_size=rec.train_config.batch_size,
            nproc_per_node=8,
            replicas=rep,
        )
        ckpt_every = 3000 if C >= 1e19 else 0
        ckpt_root = f"{BUS_ROOT}/ckpts/{rid}" if ckpt_every > 0 else None
        spec = build_isoflop_run_spec(
            run_id=rid,
            stage="w6_fig2_diag",
            hidden_size=d,
            budget_flops=C,
            nproc_per_node=8,
            replicas=rep,
            ep=ep,
            grad_accum_steps=ga,
            target_steps=16384,
            heuristic=h,
            lr_mult=lr_m,
            beta2_override=b2_ov,
            activation_checkpointing=ac,
            temporary_ckpt_root=ckpt_root,
            temporary_every=ckpt_every,
            label=lbl,
        )
        timeout_s = 21600 if C >= 1e19 else 14400
        out.append((spec, cluster, timeout_s))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch Wave 6 Figure 2 diagnostic runs")
    parser.add_argument("--runs", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)
    sel = set(args.runs) if args.runs else None
    specs = build_specs(sel)

    bus: BusClient | None = None
    if not args.dry_run:
        s3_sess = CoreWeaveS3Session(iris_bin="iris")
        s3_sess.ensure_credentials()
        bus = BusClient(BUS_ROOT, s3_session=s3_sess)

    for spec, cluster, timeout_s in specs:
        print(
            f"{'[DRY]' if args.dry_run else 'Submitting'} {spec.run_id:26s}: "
            f"C={spec.budget_flops:.0e} d={spec.hidden_size:4d} {spec.replicas}x8g "
            f"gbs={spec.global_batch_size:4d} ga={spec.grad_accum_steps} steps={spec.total_steps:5d} "
            f"lr={spec.muonh_lr:.6f} b2={spec.beta2:.4f} ({cluster})",
            flush=True,
        )
        if args.dry_run:
            continue
        assert bus is not None
        rel = f"specs/{spec.run_id}.json"
        bus.write_json(rel, spec.to_dict())
        argv_cmd = build_gpu_submit_argv(
            job_name=f"mdna-exp642-{spec.run_id}",
            bus_root=BUS_ROOT,
            spec_rels=[rel],
            target_cluster=cluster,
            nproc_per_node=spec.nproc_per_node,
            replicas=spec.replicas,
            priority="interactive",
            timeout_seconds=timeout_s,
            git_sha=git_sha,
            no_wait=True,
        )
        subprocess.run(argv_cmd, cwd=repo_root, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
