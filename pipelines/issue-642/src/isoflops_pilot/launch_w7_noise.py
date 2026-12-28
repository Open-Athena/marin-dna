"""Launch Wave 7: Symmetric 3x3 crossed seed grids at 3e17, 1e18, 3e18 minima (Issue #642)."""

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

BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp642/w7_noise"
SEEDS = (42, 101, 202)
CLUSTERS = ("cw-us-west-01a", "cw-rno2a")

# Exact discrete parabola minima at each budget, all 1x8g matching w1 hardware identically
BUDGET_MINIMA: list[tuple[str, float, int]] = [
    ("3e17", 3e17, 256),
    ("1e18", 1e18, 384),
    ("3e18", 3e18, 512),
]


def build_specs(
    selected_budgets: set[str] | None = None,
) -> list[tuple[IsoFlopRunSpec, str, int]]:
    h = ScalingHeuristic(target_steps=16384)
    out: list[tuple[IsoFlopRunSpec, str, int]] = []
    idx = 0
    for b_lbl, budget_flops, d in BUDGET_MINIMA:
        if selected_budgets is not None and b_lbl not in selected_budgets:
            continue
        rec = h.recommend(hidden_size=d, target_flops=budget_flops)
        ep, ga, ac = choose_execution_policy(
            hidden_size=d,
            global_batch_size=rec.train_config.batch_size,
            nproc_per_node=8,
            replicas=1,
        )
        pairs: list[tuple[str, int, int]] = []
        for ms in SEEDS:
            for ds in SEEDS:
                if ms == 42 and ds == 42:
                    if b_lbl == "3e17":
                        # 1 extra same-seed repeat at 3e17 so all 3 budgets have measured GPU non-det.
                        pairs.append((f"w7-n-c{b_lbl}-d{d}-m42-d42-r2", 42, 42))
                    continue
                pairs.append((f"w7-n-c{b_lbl}-d{d}-m{ms}-d{ds}", ms, ds))

        for rid, ms, ds in pairs:
            cluster = CLUSTERS[idx % len(CLUSTERS)]
            idx += 1
            spec = build_isoflop_run_spec(
                run_id=rid,
                stage="w7_noise",
                hidden_size=d,
                budget_flops=budget_flops,
                nproc_per_node=8,
                replicas=1,
                ep=ep,
                grad_accum_steps=ga,
                target_steps=16384,
                heuristic=h,
                activation_checkpointing=ac,
                seed=ms,
                data_seed=ds,
                label="noise_crossed_seeds",
            )
            timeout_s = 14400 if budget_flops >= 3e18 else 7200
            out.append((spec, cluster, timeout_s))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch Wave 7 crossed-seed noise runs")
    parser.add_argument("--budgets", nargs="*", default=None, help="Filter budgets e.g. 1e18 3e18")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    repo_root = resolve_repo_root()
    git_sha = resolve_git_sha(repo_root)
    sel = set(args.budgets) if args.budgets else None
    specs = build_specs(sel)

    bus: BusClient | None = None
    if not args.dry_run:
        s3_sess = CoreWeaveS3Session(iris_bin="iris")
        s3_sess.ensure_credentials()
        bus = BusClient(BUS_ROOT, s3_session=s3_sess)

    for spec, cluster, timeout_s in specs:
        ds = spec.data_seed if spec.data_seed is not None else spec.seed
        print(
            f"{'[DRY]' if args.dry_run else 'Submitting'} {spec.run_id:28s}: "
            f"C={spec.budget_flops:.0e} d={spec.hidden_size:3d} 1x8g gbs={spec.global_batch_size:3d} "
            f"steps={spec.total_steps:5d} mseed={spec.seed:3d} dseed={ds:3d} ({cluster})",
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
