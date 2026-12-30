"""Aggregate H100 benchmark and EP=8 parity receipts and check the adoption bar."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from quarter_octave_bench.parity import FP32_DIAGNOSTIC_MIN_GRAD_COS
from quarter_octave_bench.s3_bus import BusClient, CoreWeaveS3Session
from quarter_octave_bench.spec import (
    ADOPTION_MAX_REGRESSION_FRACTION,
    MAX_HBM_BUDGET_GB,
    PINNED_BUS_ROOT,
    WIDTH_ORDER,
)

VARIANT_KINDS: tuple[str, ...] = (
    "odd_microbatch",
    "odd_grad_accum",
    "odd_microbatch_large",
)


def _select_baseline_for_width(
    width: int,
    baselines: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Select active pow2 baseline for a width, honoring d=960 mb=8 -> mb=4 fallback."""
    completed = [r for r in baselines if r.get("status") == "completed"]
    oom_or_failed = [r for r in baselines if r.get("status") != "completed"]
    if not completed:
        raise ValueError(f"Width {width} has no completed pow2 baseline receipt")

    if len(completed) == 1:
        note = oom_or_failed[0] if oom_or_failed else None
        return completed[0], note

    primary = [r for r in completed if not r["spec"].get("is_fallback", False)]
    fallback = [r for r in completed if r["spec"].get("is_fallback", False)]
    if primary and primary[0]["steady_state"]["peak_mem_gb"] <= MAX_HBM_BUDGET_GB:
        return primary[0], (fallback[0] if fallback else None)
    if fallback:
        return fallback[0], (primary[0] if primary else None)
    return completed[0], None


def summarize_parity_receipt(parity_receipt: dict[str, Any]) -> dict[str, Any]:
    """Summarize both production bf16_triton and diagnostic fp32_exact EP=8 parity suites."""
    rows = list(parity_receipt.get("results", []))
    bf16_rows = [r for r in rows if r.get("precision") in ("bf16", "bf16_triton")]
    fp32_rows = [r for r in rows if r.get("precision") in ("fp32", "fp32_exact")]

    bf16_passed = bool(bf16_rows) and all(bool(r.get("passed")) for r in bf16_rows)
    fp32_min_grad_cos = min(
        (float(r["grad_parity"]["all"]["cos_sim"]) for r in fp32_rows),
        default=None,
    )
    fp32_max_grad_l2 = max(
        (float(r["grad_parity"]["all"]["rel_l2_diff"]) for r in fp32_rows),
        default=None,
    )
    bf16_min_grad_cos = min(
        (float(r["grad_parity"]["all"]["cos_sim"]) for r in bf16_rows),
        default=None,
    )
    bf16_max_grad_l2 = max(
        (float(r["grad_parity"]["all"]["rel_l2_diff"]) for r in bf16_rows),
        default=None,
    )
    bf16_max_qb_diff = max(
        (float(r.get("step1_qb_bias_max_abs_diff", 0.0)) for r in bf16_rows),
        default=None,
    )
    # Fail-closed parity contract shared with parity.py: production bf16_triton must be
    # non-empty with all checks passing, and diagnostic fp32_exact must be non-empty with
    # grad_cos >= FP32_DIAGNOSTIC_MIN_GRAD_COS across all cases.
    fp32_cos_ok = (
        bool(fp32_rows)
        and fp32_min_grad_cos is not None
        and fp32_min_grad_cos >= FP32_DIAGNOSTIC_MIN_GRAD_COS
    )
    parity_verified = bf16_passed and fp32_cos_ok

    return {
        "raw_status": parity_receipt.get("status"),
        "parity_verified": parity_verified,
        "world_size": parity_receipt.get("world_size"),
        "ep": parity_receipt.get("ep"),
        "dp_outer": parity_receipt.get("dp_outer"),
        "bf16_triton_num_checks": len(bf16_rows),
        "bf16_triton_num_passed": sum(1 for r in bf16_rows if r.get("passed")),
        "bf16_triton_all_passed": bf16_passed,
        "bf16_min_grad_cos_sim": bf16_min_grad_cos,
        "bf16_max_grad_rel_l2": bf16_max_grad_l2,
        "bf16_max_qb_bias_abs_diff": bf16_max_qb_diff,
        "fp32_exact_num_checks": len(fp32_rows),
        "fp32_min_grad_cos_sim": fp32_min_grad_cos,
        "fp32_max_grad_rel_l2": fp32_max_grad_l2,
        "fp32_cos_ok": fp32_cos_ok,
    }


def analyze_results(
    *,
    bench_receipts: list[dict[str, Any]],
    parity_receipt: dict[str, Any],
    max_regression_fraction: float = ADOPTION_MAX_REGRESSION_FRACTION,
    max_hbm_gb: float = MAX_HBM_BUDGET_GB,
) -> dict[str, Any]:
    """Compute per-width relative MFU/throughput, winning factorizations, and adoption gate."""
    by_width: dict[int, list[dict[str, Any]]] = {w: [] for w in WIDTH_ORDER}
    for rec in bench_receipts:
        d = int(rec["spec"]["hidden_size"])
        by_width.setdefault(d, []).append(rec)

    min_rel_ratio = 1.0 - max_regression_fraction
    width_summaries: list[dict[str, Any]] = []
    all_widths_pass = True

    for width in WIDTH_ORDER:
        recs = by_width.get(width, [])
        baselines = [r for r in recs if r["spec"]["variant_kind"] == "pow2_baseline"]
        variants = [
            r
            for r in recs
            if r["spec"]["variant_kind"] in VARIANT_KINDS and r.get("status") == "completed"
        ]
        if not baselines:
            raise ValueError(f"Missing pow2 baseline receipt for width {width}")
        base, alt_base = _select_baseline_for_width(width, baselines)
        base_ss = base["steady_state"]
        base_spec = base["spec"]
        base_mfu = float(base_ss["median_mfu_percent"])
        base_tps = float(base_ss["median_tokens_per_sec_per_gpu"])
        base_step_ms = float(base_ss["median_step_ms"])
        base_mem = float(base_ss["peak_mem_gb"])

        variant_rows: dict[str, dict[str, Any]] = {}
        for v in variants:
            vspec = v["spec"]
            vk = str(vspec["variant_kind"])
            if vk in variant_rows:
                raise ValueError(
                    f"Duplicate completed receipt for width={width}, variant_kind={vk!r}: "
                    f"{variant_rows[vk]['run_id']} and {v['run_id']}"
                )
            vss = v["steady_state"]
            v_mfu = float(vss["median_mfu_percent"])
            v_tps = float(vss["median_tokens_per_sec_per_gpu"])
            v_step_ms = float(vss["median_step_ms"])
            v_mem = float(vss["peak_mem_gb"])
            rel_mfu = v_mfu / base_mfu
            rel_tps = v_tps / base_tps
            hbm_ok = v_mem <= max_hbm_gb
            perf_ok = (rel_mfu >= min_rel_ratio) and (rel_tps >= min_rel_ratio)
            v_mb = int(vspec["microbatch_size"])
            v_ga = int(vspec["grad_accum_steps"])
            variant_rows[vk] = {
                "run_id": v["run_id"],
                "variant_kind": vk,
                "global_batch_size": int(vspec["global_batch_size"]),
                "microbatch_size": v_mb,
                "grad_accum_steps": v_ga,
                "factorization": f"{v_mb}x{v_ga}",
                "odd_factor": str(vspec["odd_factor"]),
                "median_step_ms": v_step_ms,
                "median_tokens_per_sec_per_gpu": v_tps,
                "median_mfu_percent": v_mfu,
                "peak_mem_gb": v_mem,
                "rel_mfu": rel_mfu,
                "rel_tps": rel_tps,
                "mfu_delta_pct_rel": (rel_mfu - 1.0) * 100.0,
                "tps_delta_pct_rel": (rel_tps - 1.0) * 100.0,
                "mfu_delta_pp": v_mfu - base_mfu,
                "hbm_bounded": hbm_ok,
                "passes_perf_bar": perf_ok,
                "passes_all": hbm_ok and perf_ok,
            }

        for req_vk in ("odd_microbatch", "odd_grad_accum"):
            if req_vk not in variant_rows:
                raise ValueError(f"Missing completed {req_vk} receipt for width {width}")

        bounded = [row for row in variant_rows.values() if row["hbm_bounded"]]
        candidates = bounded if bounded else list(variant_rows.values())
        winner = max(candidates, key=lambda r: (r["median_mfu_percent"], r["rel_tps"]))
        width_passed = bool(winner["passes_all"])
        if not width_passed:
            all_widths_pass = False

        base_mb = int(base_spec["microbatch_size"])
        base_ga = int(base_spec["grad_accum_steps"])
        entry: dict[str, Any] = {
            "hidden_size": width,
            "ep": int(base_spec["ep"]),
            "world_size": int(base_spec["world_size"]),
            "regime": str(base_spec["regime"]),
            "odd_factor": str(variant_rows["odd_microbatch"]["odd_factor"]),
            "baseline": {
                "run_id": base["run_id"],
                "global_batch_size": int(base_spec["global_batch_size"]),
                "microbatch_size": base_mb,
                "grad_accum_steps": base_ga,
                "factorization": f"{base_mb}x{base_ga}",
                "is_fallback": bool(base_spec.get("is_fallback", False)),
                "median_step_ms": base_step_ms,
                "median_tokens_per_sec_per_gpu": base_tps,
                "median_mfu_percent": base_mfu,
                "peak_mem_gb": base_mem,
            },
            "alternate_baseline": (
                {
                    "run_id": alt_base["run_id"],
                    "status": alt_base.get("status"),
                    "reason": alt_base.get("reason"),
                    "peak_mem_gb": (
                        alt_base.get("steady_state", {}).get("peak_mem_gb")
                        if isinstance(alt_base.get("steady_state"), dict)
                        else None
                    ),
                }
                if alt_base is not None
                else None
            ),
            "odd_microbatch": variant_rows["odd_microbatch"],
            "odd_grad_accum": variant_rows["odd_grad_accum"],
            "odd_microbatch_large": variant_rows.get("odd_microbatch_large"),
            "winner_kind": winner["variant_kind"],
            "winner_factorization": winner["factorization"],
            "winner_rel_mfu": winner["rel_mfu"],
            "winner_rel_tps": winner["rel_tps"],
            "winner_mfu_delta_pct_rel": winner["mfu_delta_pct_rel"],
            "winner_peak_mem_gb": winner["peak_mem_gb"],
            "width_passed": width_passed,
        }
        width_summaries.append(entry)

    parity_summary = summarize_parity_receipt(parity_receipt)
    parity_passed = bool(parity_summary["parity_verified"])
    odd_mb_wins = sum(
        1 for w in width_summaries if w["winner_kind"] in ("odd_microbatch", "odd_microbatch_large")
    )
    odd_ga_wins = sum(1 for w in width_summaries if w["winner_kind"] == "odd_grad_accum")

    return {
        "adoption_bar": {
            "max_regression_fraction": max_regression_fraction,
            "min_relative_ratio": min_rel_ratio,
            "max_hbm_gb": max_hbm_gb,
        },
        "all_widths_pass": all_widths_pass,
        "parity_passed": parity_passed,
        "adopt_quarter_octave": all_widths_pass and parity_passed,
        "winner_counts": {
            "odd_microbatch": odd_mb_wins,
            "odd_grad_accum": odd_ga_wins,
        },
        "widths": width_summaries,
        "parity_summary": parity_summary,
    }


def sync_evidence_from_bus(*, bus_root: str, evidence_dir: Path) -> list[Path]:
    """Download all results/*.json receipts from S3 bus into local evidence/."""
    s3_session = CoreWeaveS3Session()
    downloaded: list[Path] = []
    try:
        bus = BusClient(bus_root, s3_session=s3_session)
        files = bus.list_files("results")
        bench_dir = evidence_dir / "bench_receipts"
        bench_dir.mkdir(parents=True, exist_ok=True)
        for rel in files:
            if not rel.endswith(".json"):
                continue
            fname = Path(rel).name
            dst = evidence_dir / fname if fname == "parity_ep8.json" else bench_dir / fname
            if bus.download_file(rel, dst):
                downloaded.append(dst)
    finally:
        s3_session.close()
    return sorted(downloaded)


def analyze_evidence_dir(evidence_dir: Path) -> dict[str, Any]:
    """Load saved receipts in evidence_dir, run adoption analysis, and write analysis JSON."""
    bench_dir = evidence_dir / "bench_receipts"
    bench_receipts = [
        dict(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(bench_dir.glob("*.json"))
    ]
    parity_path = evidence_dir / "parity_ep8.json"
    if not parity_path.is_file():
        raise FileNotFoundError(f"Missing parity receipt at {parity_path}")
    parity_receipt = dict(json.loads(parity_path.read_text(encoding="utf-8")))
    summary = analyze_results(bench_receipts=bench_receipts, parity_receipt=parity_receipt)
    out_path = evidence_dir / "quarter_octave_analysis.json"
    out_path.write_text(
        json.dumps(summary, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync and analyze Issue #657 evidence receipts")
    parser.add_argument("--evidence-dir", type=Path, default=Path("evidence"))
    parser.add_argument("--bus-root", default=PINNED_BUS_ROOT)
    parser.add_argument("--sync", action="store_true", help="Download receipts from S3 bus first")
    args = parser.parse_args(argv)

    if args.sync:
        files = sync_evidence_from_bus(bus_root=args.bus_root, evidence_dir=args.evidence_dir)
        print(f"Downloaded {len(files)} receipt(s) into {args.evidence_dir}")

    summary = analyze_evidence_dir(args.evidence_dir)
    print(
        f"adopt_quarter_octave={summary['adopt_quarter_octave']} "
        f"all_widths_pass={summary['all_widths_pass']} "
        f"parity_passed={summary['parity_passed']} "
        f"winners={summary['winner_counts']}"
    )
    for w in summary["widths"]:
        b = w["baseline"]
        om = w["odd_microbatch"]
        og = w["odd_grad_accum"]
        oml = w.get("odd_microbatch_large")
        extra = (
            f" | odd_mb_hi={oml['factorization']} {oml['median_mfu_percent']:.2f}% "
            f"({oml['mfu_delta_pct_rel']:+.2f}%, {oml['peak_mem_gb']:.1f}GB)"
            if oml is not None
            else ""
        )
        print(
            f"  d={w['hidden_size']:4d} (EP={w['ep']}, {w['world_size']}g) "
            f"pow2={b['factorization']} {b['median_mfu_percent']:.2f}% ({b['peak_mem_gb']:.1f}GB) | "
            f"odd_mb={om['factorization']} {om['median_mfu_percent']:.2f}% ({om['mfu_delta_pct_rel']:+.2f}%, {om['peak_mem_gb']:.1f}GB) | "
            f"odd_ga={og['factorization']} {og['median_mfu_percent']:.2f}% ({og['mfu_delta_pct_rel']:+.2f}%, {og['peak_mem_gb']:.1f}GB)"
            f"{extra} | win={w['winner_kind']} ({w['winner_factorization']}) pass={w['width_passed']}"
        )
    return 0 if summary["adopt_quarter_octave"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
