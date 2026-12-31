"""OpenBao-only W&B verification and optional backfill for Issue #659."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from lr_scaling_refit.runner import read_jsonl_rows
from lr_scaling_refit.s3_bus import BusClient
from lr_scaling_refit.spec import WANDB_ENTITY, WANDB_PROJECT, WSM_MERGE_WINDOW_NAME

WANDB_FORGE_BASE_URL = "https://api.forge.coreweave.com"
REQUIRED_WSD_KEYS: tuple[str, ...] = (
    "val/loss",
    "val/domain_loss",
    "val/novel_loss",
    "val/homologous_loss",
)
REQUIRED_WSM_KEYS: tuple[str, ...] = (
    f"val_wsm/{WSM_MERGE_WINDOW_NAME}/loss",
    f"val_wsm/{WSM_MERGE_WINDOW_NAME}/domain_loss",
    f"val_wsm/{WSM_MERGE_WINDOW_NAME}/novel_loss",
    f"val_wsm/{WSM_MERGE_WINDOW_NAME}/homologous_loss",
)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _resolve_wandb_api_key() -> str:
    from rigging.secrets import require_secret

    return str(require_secret("WANDB_API_KEY")).strip()


def _wandb_error_types() -> tuple[type[BaseException], ...]:
    base: list[type[BaseException]] = [OSError, RuntimeError, ValueError, KeyError]
    try:
        import wandb.errors as wandb_errors

        err_cls = getattr(wandb_errors, "Error", None)
        if isinstance(err_cls, type) and issubclass(err_cls, BaseException):
            base.append(err_cls)
    except ImportError:
        pass
    return tuple(base)


def _read_run_status(
    api: Any,
    run_path: str,
    default_url: str,
    required_keys: tuple[str, ...],
) -> tuple[str, int, int, str, dict[str, float]]:
    catch_types = _wandb_error_types()
    try:
        run = api.run(run_path)
    except catch_types:
        return "missing", -1, 0, default_url, {}
    state = str(getattr(run, "state", "unknown"))
    summary = dict(getattr(run, "summary", {}) or {})
    raw_step = summary.get("_step", -1)
    summary_step = int(raw_step) if _is_finite_number(raw_step) else -1
    url = str(getattr(run, "url", "") or default_url)
    metrics: dict[str, float] = {}
    for k in required_keys:
        if _is_finite_number(summary.get(k)):
            metrics[k] = float(summary[k])
    try:
        hist = run.history(samples=20, pandas=False)
        sampled_rows = len(hist) if hist is not None else 0
    except catch_types:
        sampled_rows = 0
    return state, summary_step, sampled_rows, url, metrics


def verify_and_optionally_backfill(
    *,
    bus: BusClient,
    api_key: str,
    entity: str = WANDB_ENTITY,
    project: str = WANDB_PROJECT,
    backfill: bool = False,
    include_smoke: bool = False,
) -> dict[str, Any]:
    """Verify completed bus runs on CoreWeave W&B and optionally backfill missing summaries."""
    os.environ["WANDB_BASE_URL"] = WANDB_FORGE_BASE_URL
    os.environ["WANDB_API_KEY"] = api_key
    import wandb as wandb_mod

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
        is_wsm = str(spec.get("lr_schedule", "wsd")) == "wsm"
        required_keys = REQUIRED_WSM_KEYS if is_wsm else REQUIRED_WSD_KEYS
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
            with tempfile.TemporaryDirectory(prefix=f"wb659_{run_id}_") as tmp:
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
                    val_src = res.get("final_wsm_val", {}) if is_wsm else res.get("final_val", {})
                    for key in missing_keys:
                        if _is_finite_number(val_src.get(key)):
                            wb_run.summary[key] = float(val_src[key])
                finally:
                    wb_run.finish(exit_code=0)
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
    parser = argparse.ArgumentParser(description="Verify Issue #659 W&B runs via OpenBao")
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
