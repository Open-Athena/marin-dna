"""Launch Wave 4: Marin/Delphi Attempt 2 LR (T^-0.3 * B^0.5) + beta2 heuristic across 1e18..1e19 (Issue #642)."""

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

BUS_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp642/w4_delphi_lr"

# Anchored identically to #629 Stage 1 reference optimum: d_ref=384, B0=32 (tpb=262144), T0=3.5B, eta0=0.0046121
_ETA0_REF = 0.532888 / ((3.5e9 / 262_144) ** 0.5)
DELPHI_T03_LR_COEFF = _ETA0_REF / ((3.5e9 ** -0.3) * (262_144 ** 0.5))


def make_delphi_t03_heuristic(target_steps: int = 65536) -> ScalingHeuristic:
    return ScalingHeuristic(
        target_steps=target_steps,
        lr_coeff=DELPHI_T03_LR_COEFF,
        lr_tokens_exp=-0.3,
        lr_tpb_exp=0.5,
        beta2_base=0.9999,
        min_beta2=0.90,
    )


# (run_id, budget_flops, hidden_size, replicas, target_steps, cluster)
W4_RUNS: list[tuple[str, float, int, int, int, str]] = [
    # 1e18 centered (5 widths: 256..768)
    ("w4-d03-c1e18-d256", 1e18, 256, 1, 65536, "cw-us-west-01a"),
    ("w4-d03-c1e18-d384", 1e18, 384, 1, 65536, "cw-rno2a"),
    ("w4-d03-c1e18-d512", 1e18, 512, 1, 65536, "cw-us-west-01a"),
    ("w4-d03-c1e18-d640", 1e18, 640, 1, 65536, "cw-rno2a"),
    ("w4-d03-c1e18-d768", 1e18, 768, 1, 65536, "cw-us-west-01a"),
    # 3e18 centered (6 widths: 256..896)
    ("w4-d03-c3e18-d256", 3e18, 256, 2, 65536, "cw-us-west-01a"),
    ("w4-d03-c3e18-d384", 3e18, 384, 1, 65536, "cw-rno2a"),
    ("w4-d03-c3e18-d512", 3e18, 512, 1, 65536, "cw-us-west-01a"),
    ("w4-d03-c3e18-d640", 3e18, 640, 1, 65536, "cw-rno2a"),
    ("w4-d03-c3e18-d768", 3e18, 768, 1, 65536, "cw-us-west-01a"),
    ("w4-d03-c3e18-d896", 3e18, 896, 1, 65536, "cw-rno2a"),
    # 1e19 (6 widths: 384..1024)
    ("w4-d03-c1e19-d384", 1e19, 384, 2, 65536, "cw-us-west-01a"),
    ("w4-d03-c1e19-d512", 1e19, 512, 2, 65536, "cw-rno2a"),
    ("w4-d03-c1e19-d640", 1e19, 640, 2, 65536, "cw-us-west-01a"),
    ("w4-d03-c1e19-d768", 1e19, 768, 1, 65536, "cw-rno2a"),
    ("w4-d03-c1e19-d896", 1e19, 896, 1, 65536, "cw-us-west-01a"),
    ("w4-d03-c1e19-d1024", 1e19, 1024, 1, 65536, "cw-rno2a"),
    # Direct 2^14 comparison with Delphi T^-0.3 LR + beta2 at 1e19 d=512
    ("w4-d03-t14-c1e19-d512", 1e19, 512, 2, 16384, "cw-rno2a"),
]


def build_specs(selected: set[str] | None = None) -> list[tuple[IsoFlopRunSpec, str, int]]:
    out: list[tuple[IsoFlopRunSpec, str, int]] = []
    for rid, C, d, rep, tsteps, cluster in W4_RUNS:
        if selected is not None and rid not in selected:
            continue
        h = make_delphi_t03_heuristic(target_steps=tsteps)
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
            stage="w4_delphi_lr",
            hidden_size=d,
            budget_flops=C,
            nproc_per_node=8,
            replicas=rep,
            ep=ep,
            grad_accum_steps=ga,
            target_steps=tsteps,
            heuristic=h,
            activation_checkpointing=ac,
            temporary_ckpt_root=ckpt_root,
            temporary_every=ckpt_every,
            label="delphi_t03_t16" if tsteps == 65536 else "delphi_t03_t14",
        )
        timeout_s = 21600 if C >= 1e19 else 14400
        out.append((spec, cluster, timeout_s))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch Wave 4 Delphi T^-0.3 LR heuristic runs")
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
            f"{'[DRY]' if args.dry_run else 'Submitting'} {spec.run_id:22s}: "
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
