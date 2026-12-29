"""Statistical analysis and ScalingHeuristic decision rules for Issue #653."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from beta2_calibration.spec import (
    PILOT_PAIRED_NOISE_FLOOR_MNATS,
    beta2_half_life_steps,
)

HEADLINE_VAL_METRICS: tuple[str, ...] = (
    "val/loss",
    "val/domain_loss",
    "val/novel_loss",
    "val/homologous_loss",
)


def load_completed_receipts(results_dir: Path) -> list[dict[str, Any]]:
    """Load all completed non-smoke calibration receipt JSON files."""
    receipts: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob("*.json")):
        payload = dict(json.loads(path.read_text(encoding="utf-8")))
        if payload.get("is_smoke"):
            continue
        if payload.get("status") != "completed":
            continue
        receipts.append(payload)
    return receipts


def _extract_run_row(receipt: dict[str, Any]) -> dict[str, Any]:
    spec = receipt["spec"]
    fv = receipt["final_val"]
    tel = receipt["telemetry"]
    lr_diag = tel.get("lr_diagnostic") or {}
    beta2 = float(spec["beta2"])
    return {
        "run_id": str(receipt["run_id"]),
        "slice_id": str(receipt["slice_id"]),
        "slice_index": int(receipt["slice_index"]),
        "batch_size": int(spec["global_batch_size"]),
        "tokens": float(spec["tokens"]),
        "total_steps": int(spec["total_steps"]),
        "beta2": beta2,
        "half_life_steps": beta2_half_life_steps(beta2),
        "val/loss": float(fv["val/loss"]),
        "val/domain_loss": float(fv["val/domain_loss"]),
        "val/novel_loss": float(fv["val/novel_loss"]),
        "val/homologous_loss": float(fv["val/homologous_loss"]),
        "val/1to1/loss": float(fv["val/1to1/loss"]) if fv.get("val/1to1/loss") is not None else None,
        "tail_moe_bias_std": float(tel["tail_moe_bias_std"]),
        "max_moe_bias_std": float(tel["max_moe_bias_std"]),
        "max_moe_bias_std_step": tel.get("max_moe_bias_std_step"),
        "post_warmup_max_moe_bias_std": tel.get("post_warmup_max_moe_bias_std"),
        "post_warmup_max_moe_bias_std_step": tel.get("post_warmup_max_moe_bias_std_step"),
        "midrun_bias_std_spike": bool(tel.get("midrun_bias_std_spike", False)),
        "tail_activations_residual_rms": tel.get("tail_activations_residual_rms"),
        "tail_logits_logsumexp_sq": tel.get("tail_logits_logsumexp_sq"),
        "optim/reproj_loss_penalty": lr_diag.get("reproj_loss_penalty"),
        "optim/norm_shrinkage": lr_diag.get("norm_shrinkage"),
        "wall_seconds": float(receipt.get("wall_seconds", 0.0)),
        "wandb_run_id": str(receipt.get("wandb", {}).get("run_id") or spec["wandb_run_id"]),
        "wandb_url": receipt.get("wandb", {}).get("url"),
    }


def analyze_calibration(
    receipts: list[dict[str, Any]],
    *,
    noise_floor_mnats: float = PILOT_PAIRED_NOISE_FLOOR_MNATS,
) -> dict[str, Any]:
    """Analyze all completed slices jointly on headline validation losses and router stability."""
    rows = [_extract_run_row(r) for r in receipts]
    seen_pairs: dict[tuple[str, float], str] = {}
    for row in rows:
        key = (row["slice_id"], round(row["beta2"], 6))
        if key in seen_pairs:
            raise ValueError(
                f"Duplicate receipt for slice={key[0]!r}, beta2={key[1]}: "
                f"{seen_pairs[key]!r} vs {row['run_id']!r}"
            )
        seen_pairs[key] = row["run_id"]

    by_slice: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_slice.setdefault(row["slice_id"], []).append(row)

    slices_out: dict[str, dict[str, Any]] = {}
    for slice_id in sorted(by_slice, key=lambda sid: by_slice[sid][0]["slice_index"]):
        s_rows = sorted(by_slice[slice_id], key=lambda r: r["beta2"])
        ref_candidates = [r for r in s_rows if math.isclose(r["beta2"], 0.95, abs_tol=1e-9)]
        if not ref_candidates:
            raise ValueError(f"Slice {slice_id!r} missing required beta2=0.95 anchor run")
        ref_row = ref_candidates[0]

        min_by_metric = {m: min(r[m] for r in s_rows) for m in HEADLINE_VAL_METRICS}
        min_bias = min(r["tail_moe_bias_std"] for r in s_rows)

        enriched: list[dict[str, Any]] = []
        for r in s_rows:
            item = dict(r)
            for metric in HEADLINE_VAL_METRICS:
                item[f"delta_{metric}_mnats"] = (r[metric] - ref_row[metric]) * 1000.0
                item[f"excess_{metric}_mnats"] = (r[metric] - min_by_metric[metric]) * 1000.0
            item["delta_tail_moe_bias_std"] = r["tail_moe_bias_std"] - ref_row["tail_moe_bias_std"]
            item["excess_tail_moe_bias_std"] = r["tail_moe_bias_std"] - min_bias
            enriched.append(item)

        best_by_metric: dict[str, float] = {}
        within_noise_by_metric: dict[str, list[float]] = {}
        for metric in HEADLINE_VAL_METRICS:
            best_row = min(enriched, key=lambda r: r[metric])
            best_by_metric[metric] = float(best_row["beta2"])
            within_noise_by_metric[metric] = [
                float(r["beta2"])
                for r in enriched
                if r[f"excess_{metric}_mnats"] <= noise_floor_mnats
            ]

        best_bias_row = min(enriched, key=lambda r: r["tail_moe_bias_std"])
        best_bias_b2 = float(best_bias_row["beta2"])
        within_noise_b2 = within_noise_by_metric["val/loss"]

        # Check whether both val/loss and tail moe/bias_std are still falling cleanly at an endpoint.
        boundary_ext_needed: str | None = None
        if len(enriched) >= 2:
            low_val_drop_mnats = (enriched[1]["val/loss"] - enriched[0]["val/loss"]) * 1000.0
            low_bias_drop = enriched[1]["tail_moe_bias_std"] - enriched[0]["tail_moe_bias_std"]
            if (
                best_by_metric["val/loss"] == enriched[0]["beta2"]
                and best_bias_b2 == enriched[0]["beta2"]
                and low_val_drop_mnats > noise_floor_mnats
                and low_bias_drop > 0.0
            ):
                boundary_ext_needed = "lower"

            high_val_drop_mnats = (enriched[-2]["val/loss"] - enriched[-1]["val/loss"]) * 1000.0
            high_bias_drop = enriched[-2]["tail_moe_bias_std"] - enriched[-1]["tail_moe_bias_std"]
            if (
                best_by_metric["val/loss"] == enriched[-1]["beta2"]
                and best_bias_b2 == enriched[-1]["beta2"]
                and high_val_drop_mnats > noise_floor_mnats
                and high_bias_drop > 0.0
            ):
                boundary_ext_needed = "upper"

        slices_out[slice_id] = {
            "slice_id": slice_id,
            "slice_index": enriched[0]["slice_index"],
            "batch_size": enriched[0]["batch_size"],
            "tokens": enriched[0]["tokens"],
            "total_steps": enriched[0]["total_steps"],
            "runs": enriched,
            "best_beta2_by_metric": best_by_metric,
            "within_noise_by_metric": within_noise_by_metric,
            "best_beta2_bias_std": best_bias_b2,
            "within_noise_beta2": within_noise_b2,
            "boundary_extension_needed": boundary_ext_needed,
        }

    ordered_slices = [slices_out[sid] for sid in slices_out]
    shared_candidates: set[float] | None = None
    for s in ordered_slices:
        cand = set(s["within_noise_beta2"])
        shared_candidates = cand if shared_candidates is None else (shared_candidates & cand)
    shared_floor_candidates = sorted(shared_candidates) if shared_candidates else []

    # Check if both val/loss optimum and bias_std optimum shift monotonically with batch size.
    val_bests = [s["best_beta2_by_metric"]["val/loss"] for s in ordered_slices]
    bias_bests = [s["best_beta2_bias_std"] for s in ordered_slices]
    val_monotone_inc = len(val_bests) >= 3 and val_bests[0] < val_bests[1] < val_bests[2]
    val_monotone_dec = len(val_bests) >= 3 and val_bests[0] > val_bests[1] > val_bests[2]
    bias_monotone_inc = len(bias_bests) >= 3 and bias_bests[0] < bias_bests[1] < bias_bests[2]
    bias_monotone_dec = len(bias_bests) >= 3 and bias_bests[0] > bias_bests[1] > bias_bests[2]
    consistent_batch_shift = (val_monotone_inc and bias_monotone_inc) or (
        val_monotone_dec and bias_monotone_dec
    )

    # Jointly evaluate every shared floor candidate across all 4 headline losses + tail moe/bias_std.
    candidate_summaries: list[dict[str, Any]] = []
    for b2 in shared_floor_candidates:
        val_excess: list[float] = []
        headline_all_within_noise = True
        metric_mean_excess: dict[str, float] = {}
        bias_vals: list[float] = []
        bias_excess: list[float] = []
        for metric in HEADLINE_VAL_METRICS:
            m_ex: list[float] = []
            for s in ordered_slices:
                row = next(r for r in s["runs"] if math.isclose(r["beta2"], b2, abs_tol=1e-9))
                ex = float(row[f"excess_{metric}_mnats"])
                m_ex.append(ex)
                if ex > noise_floor_mnats:
                    headline_all_within_noise = False
                if metric == "val/loss":
                    val_excess.append(ex)
                    bias_vals.append(float(row["tail_moe_bias_std"]))
                    bias_excess.append(float(row["excess_tail_moe_bias_std"]))
            metric_mean_excess[metric] = sum(m_ex) / max(1, len(m_ex))

        candidate_summaries.append(
            {
                "beta2": b2,
                "mean_excess_val_loss_mnats": sum(val_excess) / max(1, len(val_excess)),
                "max_excess_val_loss_mnats": max(val_excess) if val_excess else 0.0,
                "mean_excess_by_metric_mnats": metric_mean_excess,
                "all_headline_metrics_within_noise": headline_all_within_noise,
                "mean_tail_moe_bias_std": sum(bias_vals) / max(1, len(bias_vals)),
                "mean_excess_tail_moe_bias_std": sum(bias_excess) / max(1, len(bias_excess)),
            }
        )

    # Among candidates within the val/loss noise floor, prefer full 4-metric agreement and
    # lowest router bias_std (when val/loss differences are within half a noise floor).
    recommended_min_beta2: float | None = None
    if candidate_summaries:
        min_mean_val_ex = min(c["mean_excess_val_loss_mnats"] for c in candidate_summaries)
        val_near_tied = [
            c
            for c in candidate_summaries
            if (c["mean_excess_val_loss_mnats"] - min_mean_val_ex) <= 0.5 * noise_floor_mnats
        ]
        chosen = min(
            val_near_tied,
            key=lambda c: (
                not c["all_headline_metrics_within_noise"],
                c["mean_excess_tail_moe_bias_std"],
                c["mean_excess_val_loss_mnats"],
            ),
        )
        recommended_min_beta2 = float(chosen["beta2"])

    return {
        "noise_floor_mnats": noise_floor_mnats,
        "num_completed_runs": len(rows),
        "slices": slices_out,
        "shared_floor_candidates": shared_floor_candidates,
        "candidate_summaries": candidate_summaries,
        "recommended_min_beta2": recommended_min_beta2,
        "consistent_batch_shift": consistent_batch_shift,
        "boundary_extensions_needed": {
            sid: s["boundary_extension_needed"]
            for sid, s in slices_out.items()
            if s["boundary_extension_needed"] is not None
        },
        "needs_beta2_base_review": bool(consistent_batch_shift or not shared_floor_candidates),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Issue #653 completed receipts")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)
    receipts = load_completed_receipts(args.results_dir)
    analysis = analyze_calibration(receipts)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(analysis, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Analyzed {analysis['num_completed_runs']} runs -> "
        f"recommended_min_beta2={analysis['recommended_min_beta2']} "
        f"shared_candidates={analysis['shared_floor_candidates']} "
        f"boundary_ext={analysis['boundary_extensions_needed']} "
        f"needs_beta2_base_review={analysis['needs_beta2_base_review']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
