"""Launch Wave 3: Alternative Marin-compatible ScalingHeuristic (target_steps=2^16, Issue #642)."""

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

BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp642/w3_t16"

# Only runs that differ from W1 (where GBS==32 in both 2^14 and 2^16, W1 is bit-for-bit identical!)
W3_RUNS: list[tuple[str, float, int, int, str, int]] = [
    # 1e18 (d=512, 640, 768 identical to W1 at GBS=32)
    ("w3-t16-c1e18-d256", 1e18, 256, 1, "cw-us-west-01a", 10800),
    ("w3-t16-c1e18-d384", 1e18, 384, 1, "cw-rno2a", 10800),
    # 3e18 (d=896 identical to W1 at GBS=32)
    ("w3-t16-c3e18-d384", 3e18, 384, 1, "cw-us-west-01a", 14400),
    ("w3-t16-c3e18-d512", 3e18, 512, 1, "cw-rno2a", 14400),
    ("w3-t16-c3e18-d640", 3e18, 640, 1, "cw-us-west-01a", 14400),
    ("w3-t16-c3e18-d768", 3e18, 768, 1, "cw-rno2a", 14400),
    # 1e19 (all 6 widths differ from W1)
    ("w3-t16-c1e19-d384", 1e19, 384, 2, "cw-us-west-01a", 21600),
    ("w3-t16-c1e19-d512", 1e19, 512, 2, "cw-rno2a", 21600),
    ("w3-t16-c1e19-d640", 1e19, 640, 2, "cw-us-west-01a", 21600),
    ("w3-t16-c1e19-d768", 1e19, 768, 1, "cw-rno2a", 21600),
    ("w3-t16-c1e19-d896", 1e19, 896, 1, "cw-us-west-01a", 21600),
    ("w3-t16-c1e19-d1024", 1e19, 1024, 1, "cw-rno2a", 21600),
    # 3e19 (all 6 widths differ from W1)
    ("w3-t16-c3e19-d512", 3e19, 512, 4, "cw-us-west-01a", 28800),
    ("w3-t16-c3e19-d640", 3e19, 640, 2, "cw-rno2a", 28800),
    ("w3-t16-c3e19-d768", 3e19, 768, 2, "cw-us-west-01a", 28800),
    ("w3-t16-c3e19-d896", 3e19, 896, 2, "cw-rno2a", 28800),
    ("w3-t16-c3e19-d1024", 3e19, 1024, 2, "cw-us-west-01a", 28800),
    ("w3-t16-c3e19-d1152", 3e19, 1152, 2, "cw-rno2a", 28800),
]


def build_specs(selected: set[str] | None = None) -> list[tuple[IsoFlopRunSpec, str, int]]:
    h = ScalingHeuristic(target_steps=65536)
    out: list[tuple[IsoFlopRunSpec, str, int]] = []
    for rid, C, d, rep, cluster, timeout_s in W3_RUNS:
        if selected is not None and rid not in selected:
            continue
        rec = h.recommend(hidden_size=d, target_flops=C)
        ep, ga, ac = choose_execution_policy(
            hidden_size=d,
            global_batch_size=rec.train_config.batch_size,
            nproc_per_node=8,
            replicas=rep,
        )
        ckpt_every = 5000 if C >= 1e19 else 0
        ckpt_root = f"{BUS_ROOT}/ckpts/{rid}" if ckpt_every > 0 else None
        spec = build_isoflop_run_spec(
            run_id=rid,
            stage="w3_t16",
            hidden_size=d,
            budget_flops=C,
            nproc_per_node=8,
            replicas=rep,
            ep=ep,
            grad_accum_steps=ga,
            target_steps=65536,
            activation_checkpointing=ac,
            temporary_ckpt_root=ckpt_root,
            temporary_every=ckpt_every,
            label="delphi_t16",
        )
        out.append((spec, cluster, timeout_s))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch Wave 3 target_steps=2^16 heuristic runs")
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
            f"{'[DRY]' if args.dry_run else 'Submitting'} {spec.run_id:20s}: "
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
