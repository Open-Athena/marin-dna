"""Idempotent CPU Iris W&B uploader fallback for Issue #644 (OpenBao-only)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from wsm_diagnostics.s3_bus import BusClient
from wsm_diagnostics.spec import PINNED_WANDB_ENTITY, PINNED_WANDB_PREFIX, PINNED_WANDB_PROJECT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("wsm_diagnostics.wandb_uploader")


def select_rows_for_wandb(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    ordered = sorted(rows, key=lambda r: int(r.get("step", 0)))
    last_idx = len(ordered) - 1
    selected: list[dict[str, Any]] = []
    for idx, row in enumerate(ordered):
        step = int(row.get("step", idx))
        has_special = any(k.startswith(("val_wsm/", "val/", "diag/")) for k in row)
        if step < 10 or (step % 50 == 0) or has_special or idx == last_idx:
            selected.append(row)
    return selected


def _resolve_wandb_api_key() -> str:
    from rigging.secrets import require_secret

    return str(require_secret("WANDB_API_KEY")).strip()


def upload_one_branch(
    *,
    bus: BusClient,
    run_id: str,
    branch: str,
    wandb_run_id: str,
    metrics_rel: str,
    result: dict[str, Any],
    api_key: str,
    entity: str = PINNED_WANDB_ENTITY,
    project: str = PINNED_WANDB_PROJECT,
) -> dict[str, Any]:
    if bus.has_wandb_uploaded(wandb_run_id):
        return {"skipped": True, "reason": "already_uploaded", "wandb_run_id": wandb_run_id}

    import wandb

    os.environ["WANDB_API_KEY"] = api_key
    os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")

    with tempfile.TemporaryDirectory(prefix=f"wb644_{run_id}_{branch}_") as tmp:
        metrics_local = Path(tmp) / "metrics.jsonl"
        bus.download_file(metrics_rel, metrics_local)
        raw_rows: list[dict[str, Any]] = []
        if metrics_local.is_file():
            for line in metrics_local.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s:
                    raw_rows.append(json.loads(s))
        selected = select_rows_for_wandb(raw_rows)

        run = wandb.init(
            entity=entity,
            project=project,
            id=wandb_run_id,
            name=wandb_run_id,
            resume="allow",
            config={"spec": result.get("spec", {}), "branch": branch},
            tags=["mdna2", "exp644", str(result.get("stage", "unknown")), branch],
            settings=wandb.Settings(console="off"),
        )
        try:
            for row in selected:
                step = int(row.get("step", 0))
                payload = {
                    k: v for k, v in row.items() if k != "step" and isinstance(v, (int, float))
                }
                if payload:
                    run.log(payload, step=step)
            ld = result.get("loss_diagnostics", {}).get("full", {}).get("loss_10_1", {})
            if ld:
                for k, v in ld.items():
                    if isinstance(v, (int, float)):
                        run.summary[f"exp644/{k}"] = v
        finally:
            run.finish(exit_code=0 if result.get("status") == "completed" else 1)

    marker = {
        "wandb_run_id": wandb_run_id,
        "run_id": run_id,
        "branch": branch,
        "uploaded_rows": len(selected),
        "ts": time.time(),
    }
    bus.mark_wandb_uploaded(wandb_run_id, marker)
    return marker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Upload Issue #644 results to CoreWeave W&B")
    parser.add_argument("--bus-root", required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    args = parser.parse_args(argv)

    bus = BusClient(args.bus_root)
    api_key = _resolve_wandb_api_key()

    while True:
        rels = [r for r in bus.list_files("results") if r.endswith(".json")]
        uploaded = 0
        for rel in sorted(rels):
            res = bus.read_json(rel)
            if not res or res.get("status") not in ("completed", "diverged", "failed"):
                continue
            run_id = str(res["run_id"])
            wb = res.get("wandb", {})
            wsm_id = str(wb.get("wsm_run_id") or f"{PINNED_WANDB_PREFIX}-{run_id}-wsm")
            wsd_id = str(wb.get("wsd_run_id") or f"{PINNED_WANDB_PREFIX}-{run_id}-wsd")
            for branch, wid, mrel in (
                ("wsm", wsm_id, f"runs/{run_id}/metrics_wsm.jsonl"),
                ("wsd", wsd_id, f"runs/{run_id}/metrics_wsd.jsonl"),
            ):
                if bus.exists(mrel):
                    out = upload_one_branch(
                        bus=bus,
                        run_id=run_id,
                        branch=branch,
                        wandb_run_id=wid,
                        metrics_rel=mrel,
                        result=res,
                        api_key=api_key,
                    )
                    if not out.get("skipped"):
                        uploaded += 1
        log.info("Scan complete: %d results, %d branches uploaded", len(rels), uploaded)
        if args.once:
            break
        time.sleep(args.poll_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
