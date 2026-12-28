"""Launch Wave 1 1e20 FLOPs IsoFLOP runs under unmodified #629 ScalingHeuristic (Issue #642)."""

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

BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp642/w1_1e20"

# (batch_tag, run_id, budget_flops, hidden_size, replicas, cluster, timeout_s)
RUNS_1E20: list[tuple[str, str, float, int, int, str, int]] = [
    # Batch 1G: Core 4 widths across center + both sides (128 H100s total: 64 cw-rno2a, 64 cw-us-west-01a)
    ("1g", "w1-c1e20-d512", 1e20, 512, 4, "cw-rno2a", 43200),
    ("1g", "w1-c1e20-d768", 1e20, 768, 4, "cw-rno2a", 43200),
    ("1g", "w1-c1e20-d640", 1e20, 640, 4, "cw-us-west-01a", 43200),
    ("1g", "w1-c1e20-d1024", 1e20, 1024, 4, "cw-us-west-01a", 43200),
    # Batch 1H: Remaining bracketing widths (fill 128 H100s as Batch 1G slots free up)
    ("1h", "w1-c1e20-d896", 1e20, 896, 4, "cw-rno2a", 43200),
    ("1h", "w1-c1e20-d1280", 1e20, 1280, 4, "cw-us-west-01a", 43200),
    ("1h", "w1-c1e20-d1152", 1e20, 1152, 4, "cw-rno2a", 43200),
    ("1h", "w1-c1e20-d448", 1e20, 448, 8, "cw-us-west-01a", 43200),
    # Batch 1I: Far-right pure d%128==0 bracket if needed to center minimum cleanly
    ("1i", "w1-c1e20-d384", 1e20, 384, 8, "cw-rno2a", 43200),
]


def build_specs(batch: str, only: set[str] | None = None) -> list[tuple[IsoFlopRunSpec, str, int]]:
    h = ScalingHeuristic()
    out: list[tuple[IsoFlopRunSpec, str, int]] = []
    for btag, run_id, budget_flops, d, replicas, cluster, timeout_s in RUNS_1E20:
        if batch != "all" and btag != batch:
            continue
        if only and run_id not in only:
            continue
        rec = h.recommend(hidden_size=d, target_flops=budget_flops)
        ep, ga, ac = choose_execution_policy(
            hidden_size=d,
            global_batch_size=rec.train_config.batch_size,
            nproc_per_node=8,
            replicas=replicas,
        )
        ckpt_root = f"{BUS_ROOT}/ckpts/{run_id}"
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
            temporary_every=1500,
            label="unmodified_629",
        )
        out.append((spec, cluster, timeout_s))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch Wave 1 1e20 FLOPs IsoFLOP runs")
    parser.add_argument("--batch", choices=["1g", "1h", "1i", "all"], required=True)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)
    only_set = set(args.only) if args.only else None
    specs = build_specs(args.batch, only=only_set)

    bus: BusClient | None = None
    if not args.dry_run:
        s3_sess = CoreWeaveS3Session(iris_bin="iris")
        s3_sess.ensure_credentials()
        bus = BusClient(BUS_ROOT, s3_session=s3_sess)

    tot_gpus = 0
    for spec, cluster, timeout_s in specs:
        tot_gpus += spec.world_size
        mb = spec.global_batch_size // (spec.world_size * spec.grad_accum_steps)
        prefix = "[DRY]" if args.dry_run else "Submitting"
        print(
            f"{prefix} {spec.run_id}: "
            f"C={spec.budget_flops:.0e} d={spec.hidden_size} {spec.replicas}x8g "
            f"ep={spec.ep} gbs={spec.global_batch_size} mb={mb} ga={spec.grad_accum_steps} "
            f"steps={spec.total_steps} tok={spec.realized_tokens()/1e9:.1f}B "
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
    print(f"Total batch {args.batch} GPUs: {tot_gpus} across {len(specs)} jobs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
