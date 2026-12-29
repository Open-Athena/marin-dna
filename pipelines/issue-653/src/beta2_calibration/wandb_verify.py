"""OpenBao-authenticated W&B verification and fallback uploader for Issue #653."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from beta2_calibration.runner import deduplicate_step_rows, read_jsonl_rows
from beta2_calibration.s3_bus import BusClient
from beta2_calibration.spec import PINNED_WANDB_ENTITY, PINNED_WANDB_PROJECT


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


def _read_run_status(api: Any, run_path: str, default_url: str) -> tuple[str, int, int, str]:
    """Query W&B run state, summary _step, sampled history row count, and URL."""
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
        return state, summary_step, sampled_rows, url
    except (KeyError, TypeError, ValueError, RuntimeError):
        return "missing", -1, 0, default_url
    except Exception as exc:
        # Handle wandb.errors.CommError without requiring top-level wandb import.
        if type(exc).__name__ == "CommError":
            return "missing", -1, 0, default_url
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
) -> tuple[str, int, int, str, bool]:
    """Poll W&B until the backfilled run reflects finished state or deadline expires."""
    deadline = now_fn() + timeout_seconds
    while True:
        state, summary_step, sampled_rows, url = _read_run_status(api, run_path, default_url)
        verified = state == "finished" and summary_step >= expected_steps - 2 and sampled_rows > 0
        if verified or now_fn() >= deadline:
            return state, summary_step, sampled_rows, url, verified
        sleep_fn(poll_interval)


def verify_and_optionally_backfill(
    *,
    bus: BusClient,
    api_key: str,
    entity: str = PINNED_WANDB_ENTITY,
    project: str = PINNED_WANDB_PROJECT,
    backfill: bool = False,
    wandb_mod: Any | None = None,
    now_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Check every completed production receipt on W&B and write verification summary."""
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
        if not res or res.get("is_smoke") or res.get("status") != "completed":
            continue
        run_id = str(res["run_id"])
        wb_id = str(res.get("wandb", {}).get("run_id") or res["spec"]["wandb_run_id"])
        run_path = f"{entity}/{project}/{wb_id}"
        expected_steps = int(res["spec"]["total_steps"])
        default_url = f"https://forge.coreweave.com/wandb/{entity}/{project}/runs/{wb_id}"

        state, summary_step, sampled_rows, url = _read_run_status(api, run_path, default_url)
        verified = state == "finished" and summary_step >= expected_steps - 2 and sampled_rows > 0
        if not verified and backfill:
            metrics_rel = f"runs/{run_id}/metrics.jsonl"
            with tempfile.TemporaryDirectory(prefix=f"wb653_{run_id}_") as tmp:
                local_m = Path(tmp) / "metrics.jsonl"
                if bus.download_file(metrics_rel, local_m):
                    # Filter strictly above summary_step so resuming a partial run stays monotonic.
                    after_step = summary_step if state != "missing" and summary_step >= 0 else -1
                    selected = select_rows_for_backfill(
                        read_jsonl_rows(local_m), after_step=after_step
                    )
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
                        for row in selected:
                            step = int(row["step"])
                            payload = {
                                k: v
                                for k, v in row.items()
                                if k != "step" and isinstance(v, (int, float))
                            }
                            if payload:
                                wb_run.log(payload, step=step)
                    finally:
                        wb_run.finish(exit_code=0)
                    state, summary_step, sampled_rows, url, verified = _poll_run_verified(
                        api,
                        run_path=run_path,
                        default_url=default_url,
                        expected_steps=expected_steps,
                        now_fn=now_fn,
                        sleep_fn=sleep_fn,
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
    parser = argparse.ArgumentParser(description="Verify Issue #653 W&B runs via OpenBao")
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--backfill", action="store_true")
    args = parser.parse_args(argv)
    bus = BusClient(args.bus_root)
    api_key = _resolve_wandb_api_key()
    summary = verify_and_optionally_backfill(bus=bus, api_key=api_key, backfill=args.backfill)
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
