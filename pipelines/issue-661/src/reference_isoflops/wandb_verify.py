"""OpenBao-backed W&B verification and optional backfill for Issue #661 runs."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from reference_isoflops.runner import WANDB_FORGE_BASE_URL, read_jsonl_rows
from reference_isoflops.s3_bus import BusClient
from reference_isoflops.spec import WANDB_ENTITY, WANDB_PROJECT

REQUIRED_SUMMARY_KEYS: tuple[str, ...] = (
    "val/loss",
    "val/domain_loss",
    "val/novel_loss",
    "val/homologous_loss",
    "val/10to1/tier/novel/pooled_loss",
    "moe/bias_std",
    "activations/residual_rms",
    "logits/logsumexp_sq",
)

_TELEMETRY_FALLBACK_MAP: dict[str, tuple[str, str]] = {
    "moe/bias_std": ("moe_bias_std", "final"),
    "activations/residual_rms": ("activations_residual_rms", "final"),
    "logits/logsumexp_sq": ("logits_logsumexp_sq", "final"),
}


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _resolve_wandb_api_key() -> str:
    from rigging.secrets import require_secret

    return str(require_secret("WANDB_API_KEY")).strip()


def _read_run_status(
    api: Any,
    run_path: str,
    default_url: str,
    required_keys: tuple[str, ...],
) -> tuple[str, int, int, str, dict[str, float]]:
    try:
        run = api.run(run_path)
    except Exception as exc:  # noqa: BLE001 (wandb.errors.Error inherits Exception)
        return (f"missing:{type(exc).__name__}", -1, 0, default_url, {})
    state = str(run.state)
    summary = dict(run.summary)
    raw_step = summary.get("_step")
    summary_step = int(raw_step) if raw_step is not None else -1
    try:
        sampled_rows = len(list(run.history(samples=20, pandas=False)))
    except Exception:  # noqa: BLE001 (wandb.errors.Error inherits Exception)
        sampled_rows = 0
    metrics = {
        k: float(summary[k])
        for k in required_keys
        if k in summary and _is_finite_number(summary[k])
    }
    return state, summary_step, sampled_rows, str(run.url), metrics


def _resolve_backfill_summary_value(
    key: str,
    *,
    val_src: dict[str, Any],
    telemetry_src: dict[str, Any],
    jsonl_rows: list[dict[str, Any]],
) -> float | None:
    if _is_finite_number(val_src.get(key)):
        return float(val_src[key])
    for row in reversed(jsonl_rows):
        if _is_finite_number(row.get(key)):
            return float(row[key])
    if key in _TELEMETRY_FALLBACK_MAP:
        sec, subkey = _TELEMETRY_FALLBACK_MAP[key]
        block = telemetry_src.get(sec)
        if isinstance(block, dict) and _is_finite_number(block.get(subkey)):
            return float(block[subkey])
    return None


def verify_and_optionally_backfill(
    *,
    bus: BusClient,
    api_key: str,
    entity: str = WANDB_ENTITY,
    project: str = WANDB_PROJECT,
    backfill: bool = False,
    include_smoke: bool = False,
    wandb_module: Any = None,
) -> dict[str, Any]:
    """Verify every completed Issue #661 run on CoreWeave W&B; optionally backfill missing keys."""
    os.environ["WANDB_BASE_URL"] = WANDB_FORGE_BASE_URL
    os.environ["WANDB_API_KEY"] = api_key
    if wandb_module is None:
        import wandb as wandb_mod
    else:
        wandb_mod = wandb_module

    api = wandb_mod.Api(api_key=api_key, overrides={"base_url": WANDB_FORGE_BASE_URL})
    records: list[dict[str, Any]] = []

    for rel in bus.list_json("results"):
        res = bus.read_json(rel)
        if res is None or res.get("status") != "completed":
            continue
        if res.get("is_smoke") and not include_smoke:
            continue
        spec = res.get("spec", {})
        run_id = str(res["run_id"])
        wb_id = str(res.get("wandb", {}).get("run_id") or spec["wandb_run_id"])
        run_path = f"{entity}/{project}/{wb_id}"
        expected_steps = int(spec["total_steps"])
        required_keys = (
            REQUIRED_SUMMARY_KEYS
            if bool(spec.get("enable_validation", True))
            else ("moe/bias_std", "activations/residual_rms", "logits/logsumexp_sq")
        )
        default_url = f"https://forge.coreweave.com/wandb/{entity}/{project}/runs/{wb_id}"

        state, summary_step, sampled_rows, url, metrics = _read_run_status(
            api, run_path, default_url, required_keys
        )
        missing_keys = [k for k in required_keys if k not in metrics]
        verified = (
            state == "finished"
            and summary_step >= expected_steps - 2
            and sampled_rows > 0
            and not missing_keys
        )
        if not verified and backfill:
            metrics_rel = f"runs/{run_id}/metrics.jsonl"
            with tempfile.TemporaryDirectory(prefix=f"wb661_{run_id}_") as tmp:
                local_m = Path(tmp) / "metrics.jsonl"
                jsonl_rows = (
                    read_jsonl_rows(local_m) if bus.download_file(metrics_rel, local_m) else []
                )
                wb_run = wandb_mod.init(
                    entity=entity,
                    project=project,
                    id=wb_id,
                    name=wb_id,
                    resume="allow",
                    config={"spec": spec},
                    settings=wandb_mod.Settings(console="off"),
                )
                try:
                    for row in jsonl_rows:
                        step = int(row["step"])
                        if step <= summary_step:
                            continue
                        payload = {
                            k: float(v)
                            for k, v in row.items()
                            if k != "step" and _is_finite_number(v)
                        }
                        if payload:
                            wb_run.log(payload, step=step)
                    val_src = res.get("final_val") or {}
                    tel_src = res.get("telemetry") or {}
                    for key in missing_keys:
                        val_fill = _resolve_backfill_summary_value(
                            key,
                            val_src=val_src,
                            telemetry_src=tel_src,
                            jsonl_rows=jsonl_rows,
                        )
                        if val_fill is not None:
                            wb_run.summary[key] = val_fill
                finally:
                    wb_run.finish(exit_code=0)
                if wandb_module is None:
                    time.sleep(5.0)
                state, summary_step, sampled_rows, url, metrics = _read_run_status(
                    api, run_path, default_url, required_keys
                )
                missing_keys = [k for k in required_keys if k not in metrics]
                verified = (
                    state == "finished"
                    and summary_step >= expected_steps - 2
                    and sampled_rows > 0
                    and not missing_keys
                )

        records.append(
            {
                "run_id": run_id,
                "wandb_run_id": wb_id,
                "url": url,
                "state": state,
                "summary_step": summary_step,
                "expected_steps": expected_steps,
                "sampled_history_rows": sampled_rows,
                "missing_summary_keys": missing_keys,
                "summary_metrics": metrics,
                "verified": verified,
            }
        )

    summary = {
        "entity": entity,
        "project": project,
        "verified_count": sum(1 for r in records if r["verified"]),
        "total_count": len(records),
        "all_verified": bool(records) and all(r["verified"] for r in records),
        "runs": records,
    }
    bus.write_json("wandb_verification.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Issue #661 W&B runs via OpenBao")
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--backfill", action="store_true")
    parser.add_argument("--include-smoke", action="store_true")
    args = parser.parse_args(argv)
    bus = BusClient(args.bus_root)
    api_key = _resolve_wandb_api_key()
    summary = verify_and_optionally_backfill(
        bus=bus,
        api_key=api_key,
        backfill=args.backfill,
        include_smoke=args.include_smoke,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
