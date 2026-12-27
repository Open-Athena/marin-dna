"""Launch Wave 2: Controlled root-cause diagnostics for #629 ScalingHeuristic (Issue #642)."""

from __future__ import annotations

import argparse
import subprocess

from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic

from isoflops_pilot.s3_bus import BusClient, CoreWeaveS3Session
from isoflops_pilot.spec import (
    IsoFlopRunSpec,
    build_isoflop_run_spec,
    choose_execution_policy,
)
from isoflops_pilot.submit import build_gpu_submit_argv, resolve_git_sha, resolve_repo_root

BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp642/w2_diagnostics"

# (run_id, budget_flops, d, replicas, gbs_ov, lr_mult, b2_ov, target_steps, cluster, label)
W2_RUNS: list[tuple[str, float, int, int, int | None, float, float | None, int, str, str]] = [
    # 1. Isolate beta2 clamping at 0.80 vs GBS=512/1024 (identical GBS, steps, LR to w1-c1e19-d512 & d384)
    ("w2-b2-c1e19-d512-b295", 1e19, 512, 2, None, 1.0, 0.95, 16384, "cw-us-west-01a", "diag_beta2"),
    ("w2-b2-c1e19-d512-b2998", 1e19, 512, 2, None, 1.0, 0.9984, 16384, "cw-rno2a", "diag_beta2"),
    ("w2-b2-c1e19-d384-b295", 1e19, 384, 2, None, 1.0, 0.95, 16384, "cw-us-west-01a", "diag_beta2"),
    # 2. Isolate LR(B, T) scaling at high GBS (same GBS=512, steps=9812, b2=0.95 healthy so beta2 is unconfounded)
    ("w2-lr-c1e19-d512-x05", 1e19, 512, 2, None, 0.5, 0.95, 16384, "cw-rno2a", "diag_lr"),
    ("w2-lr-c1e19-d512-x15", 1e19, 512, 2, None, 1.5, 0.95, 16384, "cw-us-west-01a", "diag_lr"),
    # 3. Isolate LR vs low step count on high-width RMS/loss spikes (3e19 d=1024 GBS=256 8.8k steps, & 1e18 d=768 5.6k steps)
    ("w2-lr-c1e18-d768-x05", 1e18, 768, 1, None, 0.5, None, 16384, "cw-us-west-01a", "diag_lr_lowstep"),
    ("w2-lr-c3e19-d1024-x05", 3e19, 1024, 2, None, 0.5, None, 16384, "cw-rno2a", "diag_lr_lowstep"),
    # 4. Direct comparison: Delphi target_steps=2^16 at 1e19 d=512 (GBS=128, 39.2k steps) & d=384 (GBS=256, 49.2k steps)
    ("w2-t16-c1e19-d512", 1e19, 512, 2, None, 1.0, None, 65536, "cw-us-west-01a", "diag_t16"),
    ("w2-t16-c1e19-d384", 1e19, 384, 2, None, 1.0, None, 65536, "cw-rno2a", "diag_t16"),
]


def build_specs(selected: set[str] | None = None) -> list[tuple[IsoFlopRunSpec, str, int]]:
    out: list[tuple[IsoFlopRunSpec, str, int]] = []
    for rid, C, d, rep, gbs_ov, lr_m, b2_ov, tsteps, cluster, lbl in W2_RUNS:
        if selected is not None and rid not in selected:
            continue
        h = ScalingHeuristic(target_steps=tsteps)
        rec = h.recommend(hidden_size=d, target_flops=C, batch_size=gbs_ov)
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
            stage="w2_diagnostics",
            hidden_size=d,
            budget_flops=C,
            nproc_per_node=8,
            replicas=rep,
            ep=ep,
            grad_accum_steps=ga,
            batch_size_override=gbs_ov,
            target_steps=tsteps,
            lr_mult=lr_m,
            beta2_override=b2_ov,
            activation_checkpointing=ac,
            temporary_ckpt_root=ckpt_root,
            temporary_every=ckpt_every,
            label=lbl,
        )
        timeout_s = 28800 if C >= 3e19 else 21600
        out.append((spec, cluster, timeout_s))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch Wave 2 controlled diagnostics")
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
            f"{'[DRY]' if args.dry_run else 'Submitting'} {spec.run_id:24s}: "
            f"C={spec.budget_flops:.0e} d={spec.hidden_size:4d} {spec.replicas}x8g "
            f"gbs={spec.global_batch_size:4d} steps={spec.total_steps:5d} "
            f"lr={spec.muonh_lr:.5f} b2={spec.beta2:.4f} ({cluster})",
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
