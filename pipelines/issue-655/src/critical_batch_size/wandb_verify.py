"""OpenBao-authenticated W&B verification and fallback uploader for Issue #655."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeGuard

from critical_batch_size.runner import deduplicate_step_rows, read_jsonl_rows
from critical_batch_size.s3_bus import BusClient
from critical_batch_size.spec import PINNED_WANDB_ENTITY, PINNED_WANDB_PROJECT

REQUIRED_SUMMARY_KEYS: tuple[str, ...] = (
    "val/loss",
    "val/domain_loss",
    "val/novel_loss",
    "val/homologous_loss",
    "moe/bias_std",
    "activations/residual_rms",
    "logits/logsumexp_sq",
    "optim/reproj_loss_penalty",
    "optim/norm_shrinkage",
)


def _resolve_wandb_api_key() -> str:
    from rigging.secrets import require_secret

    return str(require_secret("WANDB_API_KEY")).strip()


def select_rows_for_backfill(
    rows: list[dict[str, Any]],
    *,
    after_step: int = -1,
) -> list[dict[str, Any]]:
    """Select key steps strictly above ``after_step`` for monotonic W&B backfill."""
    ordered = deduplicate_step_rows(rows)
    if not ordered:
        return []
    last_idx = len(ordered) - 1
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(ordered):
        step = int(row["step"])
        if step <= after_step:
            continue
        has_special = any(
            k.startswith(("val/", "optim/reproj", "optim/norm_shrinkage")) for k in row
        )
        if step < 10 or (step % 50 == 0) or has_special or idx == last_idx:
            out.append(row)
    return out


def _extract_finite_summary(run: Any) -> dict[str, float]:
    summary = getattr(run, "summary", None)
    if summary is None:
        return {}
    out: dict[str, float] = {}
    for key in REQUIRED_SUMMARY_KEYS:
        val = summary.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            out[key] = float(val)
    return out


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def extract_receipt_summary_metrics(
    receipt: dict[str, Any],
    *,
    jsonl_rows: list[dict[str, Any]] | None = None,
) -> dict[str, float]:
    """Collect finite REQUIRED_SUMMARY_KEYS values from receipt final_val/telemetry and metrics.jsonl."""
    out: dict[str, float] = {}
    fv = receipt.get("final_val") or {}
    tel = receipt.get("telemetry") or {}
    lr_diag = tel.get("lr_diagnostic") or {}

    receipt_candidates: dict[str, Any] = {
        "val/loss": fv.get("val/loss"),
        "val/domain_loss": fv.get("val/domain_loss"),
        "val/novel_loss": fv.get("val/novel_loss"),
        "val/homologous_loss": fv.get("val/homologous_loss"),
        "moe/bias_std": tel.get("tail_moe_bias_std"),
        "activations/residual_rms": tel.get("tail_activations_residual_rms"),
        "logits/logsumexp_sq": tel.get("tail_logits_logsumexp_sq"),
        "optim/reproj_loss_penalty": lr_diag.get("reproj_loss_penalty"),
        "optim/norm_shrinkage": lr_diag.get("norm_shrinkage"),
    }
    for key, val in receipt_candidates.items():
        if _is_finite_number(val):
            out[key] = float(val)

    if jsonl_rows:
        for row in deduplicate_step_rows(jsonl_rows):
            for key in REQUIRED_SUMMARY_KEYS:
                val = row.get(key)
                if _is_finite_number(val):
                    out[key] = float(val)
    return out


def _read_run_status(
    api: Any, run_path: str, default_url: str
) -> tuple[str, int, int, str, dict[str, float]]:
    """Query W&B run state, summary _step, sampled history row count, URL, and key metrics."""
    try:
        run = api.run(run_path)
        state = str(getattr(run, "state", "missing"))
        raw_step = run.summary.get("_step") if hasattr(run, "summary") else None
        summary_step = (
            int(raw_step)
            if isinstance(raw_step, (int, float)) and not isinstance(raw_step, bool)
            else -1
        )
        hist = run.history(samples=100, pandas=False)
        sampled_rows = len(hist)
        url = str(getattr(run, "url", default_url) or default_url)
        metrics = _extract_finite_summary(run)
        return state, summary_step, sampled_rows, url, metrics
    except (KeyError, TypeError, ValueError, RuntimeError):
        return "missing", -1, 0, default_url, {}
    except Exception as exc:
        if type(exc).__name__ == "CommError":
            return "missing", -1, 0, default_url, {}
        raise


def _poll_run_verified(
    api: Any,
    *,
    run_path: str,
    default_url: str,
    expected_steps: int,
    timeout_seconds: float = 30.0,
    poll_interval: float = 2.0,
    now_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, int, int, str, dict[str, float], bool]:
    """Poll W&B until the backfilled run reflects finished state and required metrics."""
    deadline = now_fn() + timeout_seconds
    while True:
        state, summary_step, sampled_rows, url, metrics = _read_run_status(
            api, run_path, default_url
        )
        missing_keys = [k for k in REQUIRED_SUMMARY_KEYS if k not in metrics]
        verified = (
            state == "finished"
            and summary_step >= expected_steps - 2
            and sampled_rows > 0
            and not missing_keys
        )
        if verified or now_fn() >= deadline:
            return state, summary_step, sampled_rows, url, metrics, verified
        sleep_fn(poll_interval)


def verify_and_optionally_backfill(
    *,
    bus: BusClient,
    api_key: str,
    entity: str = PINNED_WANDB_ENTITY,
    project: str = PINNED_WANDB_PROJECT,
    backfill: bool = False,
    include_smoke: bool = False,
    wandb_mod: Any | None = None,
    now_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Check completed receipts on W&B, verify required metrics, and write verification summary."""
    if wandb_mod is None:
        import wandb as _wandb

        wandb_mod = _wandb

    os.environ["WANDB_API_KEY"] = api_key
    os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
    api = wandb_mod.Api(api_key=api_key)

    rels = [r for r in bus.list_files("results") if r.endswith(".json")]
    records: list[dict[str, Any]] = []
    for rel in sorted(rels):
        res = bus.read_json(rel)
        if not res or res.get("status") != "completed":
            continue
        if res.get("is_smoke") and not include_smoke:
            continue
        run_id = str(res["run_id"])
        wb_id = str(res.get("wandb", {}).get("run_id") or res["spec"]["wandb_run_id"])
        run_path = f"{entity}/{project}/{wb_id}"
        expected_steps = int(res["spec"]["total_steps"])
        default_url = f"https://forge.coreweave.com/wandb/{entity}/{project}/runs/{wb_id}"

        state, summary_step, sampled_rows, url, metrics = _read_run_status(
            api, run_path, default_url
        )
        missing_keys = [k for k in REQUIRED_SUMMARY_KEYS if k not in metrics]
        verified = (
            state == "finished"
            and summary_step >= expected_steps - 2
            and sampled_rows > 0
            and not missing_keys
        )
        if not verified and backfill:
            metrics_rel = f"runs/{run_id}/metrics.jsonl"
            with tempfile.TemporaryDirectory(prefix=f"wb655_{run_id}_") as tmp:
                local_m = Path(tmp) / "metrics.jsonl"
                jsonl_rows = (
                    read_jsonl_rows(local_m) if bus.download_file(metrics_rel, local_m) else []
                )
                after_step = summary_step if state != "missing" and summary_step >= 0 else -1
                selected = select_rows_for_backfill(jsonl_rows, after_step=after_step)
                fallback_summary = extract_receipt_summary_metrics(res, jsonl_rows=jsonl_rows)
                if selected or missing_keys:
                    wb_run = wandb_mod.init(
                        entity=entity,
                        project=project,
                        id=wb_id,
                        name=wb_id,
                        resume="allow",
                        config={"spec": res.get("spec", {})},
                        settings=wandb_mod.Settings(console="off"),
                    )
                    try:
                        logged_keys: set[str] = set()
                        for row in selected:
                            step = int(row["step"])
                            payload = {
                                k: float(v)
                                for k, v in row.items()
                                if k != "step" and _is_finite_number(v)
                            }
                            if payload:
                                wb_run.log(payload, step=step)
                                logged_keys.update(payload)
                        for key in missing_keys:
                            if key not in logged_keys and key in fallback_summary:
                                wb_run.summary[key] = fallback_summary[key]
                    finally:
                        wb_run.finish(exit_code=0)
                    state, summary_step, sampled_rows, url, metrics, verified = _poll_run_verified(
                        api,
                        run_path=run_path,
                        default_url=default_url,
                        expected_steps=expected_steps,
                        now_fn=now_fn,
                        sleep_fn=sleep_fn,
                    )
                    missing_keys = [k for k in REQUIRED_SUMMARY_KEYS if k not in metrics]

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
    parser = argparse.ArgumentParser(description="Verify Issue #655 W&B runs via OpenBao")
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
