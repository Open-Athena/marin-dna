"""Launch Wave 1: 100% unmodified #629 ScalingHeuristic IsoFLOP ladder (1e18..3e19, Issue #642)."""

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

BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp642/w1_unmodified"

# (batch_tag, run_id, budget_flops, hidden_size, replicas, cluster, timeout_s)
WAVE1_RUNS: list[tuple[str, str, float, int, int, str, int]] = [
    # Batch 1A: 128 GPUs total (1e18 5w=40g, 3e18 5w=40g, 1e19 left 3w=48g)
    ("1a", "w1-c1e18-d256", 1e18, 256, 1, "cw-us-west-01a", 10800),
    ("1a", "w1-c1e18-d384", 1e18, 384, 1, "cw-us-west-01a", 10800),
    ("1a", "w1-c1e18-d512", 1e18, 512, 1, "cw-us-west-01a", 10800),
    ("1a", "w1-c1e18-d640", 1e18, 640, 1, "cw-rno2a", 10800),
    ("1a", "w1-c1e18-d768", 1e18, 768, 1, "cw-us-west-01a", 10800),
    ("1a", "w1-c3e18-d384", 3e18, 384, 1, "cw-us-west-01a", 14400),
    ("1a", "w1-c3e18-d512", 3e18, 512, 1, "cw-us-west-01a", 14400),
    ("1a", "w1-c3e18-d640", 3e18, 640, 1, "cw-rno2a", 14400),
    ("1a", "w1-c3e18-d768", 3e18, 768, 1, "cw-us-west-01a", 14400),
    ("1a", "w1-c3e18-d896", 3e18, 896, 1, "cw-rno2a", 14400),
    ("1a", "w1-c1e19-d384", 1e19, 384, 2, "cw-us-west-01a", 21600),
    ("1a", "w1-c1e19-d512", 1e19, 512, 2, "cw-rno2a", 21600),
    ("1a", "w1-c1e19-d640", 1e19, 640, 2, "cw-rno2a", 21600),
    # Batch 1B: 3e17 4w (32 GPUs, ~15m) + 1e19 right 3w (24 GPUs) + 3e19 d=1152 (16 GPUs)
    ("1b", "w1-c3e17-d256", 3e17, 256, 1, "cw-us-west-01a", 7200),
    ("1b", "w1-c3e17-d384", 3e17, 384, 1, "cw-us-west-01a", 7200),
    ("1b", "w1-c3e17-d512", 3e17, 512, 1, "cw-us-west-01a", 7200),
    ("1b", "w1-c3e17-d640", 3e17, 640, 1, "cw-rno2a", 7200),
    ("1b", "w1-c1e19-d768", 1e19, 768, 1, "cw-us-west-01a", 21600),
    ("1b", "w1-c1e19-d896", 1e19, 896, 1, "cw-us-west-01a", 21600),
    ("1b", "w1-c1e19-d1024", 1e19, 1024, 1, "cw-rno2a", 21600),
    ("1b", "w1-c3e19-d1152", 3e19, 1152, 2, "cw-us-west-01a", 28800),
    # Batch 1C: 112 GPUs (launch as 3e18 and 1e19 left finish)
    ("1c", "w1-c3e19-d512", 3e19, 512, 4, "cw-us-west-01a", 28800),
    ("1c", "w1-c3e19-d640", 3e19, 640, 4, "cw-rno2a", 28800),
    ("1c", "w1-c3e19-d768", 3e19, 768, 2, "cw-us-west-01a", 28800),
    ("1c", "w1-c3e19-d896", 3e19, 896, 2, "cw-us-west-01a", 28800),
    ("1c", "w1-c3e19-d1024", 3e19, 1024, 2, "cw-rno2a", 28800),
    # Batch 1D: High-token grid-centering widths (unmodified #629 ScalingHeuristic)
    ("1d", "w1-c3e17-d128", 3e17, 128, 1, "cw-us-west-01a", 7200),
    ("1d", "w1-c1e18-d128", 1e18, 128, 1, "cw-us-west-01a", 14400),
    ("1d", "w1-c3e18-d256", 3e18, 256, 2, "cw-rno2a", 14400),
    ("1d", "w1-c1e19-d256", 1e19, 256, 4, "cw-us-west-01a", 21600),
]


def build_specs(batch: str) -> list[tuple[IsoFlopRunSpec, str, int]]:
    h = ScalingHeuristic()
    out: list[tuple[IsoFlopRunSpec, str, int]] = []
    for btag, run_id, budget_flops, d, replicas, cluster, timeout_s in WAVE1_RUNS:
        if batch != "all" and btag != batch:
            continue
        rec = h.recommend(hidden_size=d, target_flops=budget_flops)
        ep, ga, ac = choose_execution_policy(
            hidden_size=d,
            global_batch_size=rec.train_config.batch_size,
            nproc_per_node=8,
            replicas=replicas,
        )
        ckpt_every = 3000 if budget_flops >= 1e19 else 0
        ckpt_root = f"{BUS_ROOT}/ckpts/{run_id}" if ckpt_every > 0 else None
        spec = build_isoflop_run_spec(
            run_id=run_id,
            stage="w1_unmodified",
            hidden_size=d,
            budget_flops=budget_flops,
            nproc_per_node=8,
            replicas=replicas,
            ep=ep,
            grad_accum_steps=ga,
            activation_checkpointing=ac,
            temporary_ckpt_root=ckpt_root,
            temporary_every=ckpt_every,
            label="unmodified_629",
        )
        out.append((spec, cluster, timeout_s))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch Wave 1 unmodified ScalingHeuristic runs")
    parser.add_argument("--batch", choices=["1a", "1b", "1c", "1d", "all"], required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)
    specs = build_specs(args.batch)

    bus: BusClient | None = None
    if not args.dry_run:
        s3_sess = CoreWeaveS3Session(iris_bin="iris")
        s3_sess.ensure_credentials()
        bus = BusClient(BUS_ROOT, s3_session=s3_sess)

    tot_gpus = 0
    for spec, cluster, timeout_s in specs:
        tot_gpus += spec.world_size
        mb = spec.global_batch_size // (spec.world_size * spec.grad_accum_steps)
        print(
            f"{'[DRY]' if args.dry_run else 'Submitting'} {spec.run_id}: "
            f"C={spec.budget_flops:.0e} d={spec.hidden_size} {spec.replicas}x8g "
            f"ep={spec.ep} gbs={spec.global_batch_size} mb={mb} ga={spec.grad_accum_steps} "
            f"steps={spec.total_steps} lr={spec.muonh_lr:.5f} b2={spec.beta2:.4f} ({cluster})",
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
    print(f"Total batch {args.batch} GPUs: {tot_gpus} across {len(specs)} jobs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
