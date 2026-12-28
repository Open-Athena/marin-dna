"""Focused CPU simulation verifying Theorem 3.1 WSM/WSD limit equivalence.

Exercises ``marin_dna.training.lr_schedule`` directly (``LrScheduleConfig``,
``lr_schedule_multiplier``, ``compute_wsm_merge_weights``) across two limits:
1. Small-LR limit (peak LR -> 0 at fixed tail window and dense snapshots).
2. Snapshot-density limit (snapshot count N -> tail_steps at small fixed LR).

Runs both unconstrained Euclidean updates and norm-preserving Hyperball-sphere
updates to verify which WSM/WSD pairings converge to identical parameters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from marin_dna.training.lr_schedule import (
    DecayCurve,
    LrScheduleConfig,
    LrScheduleKind,
    MergeCurve,
    compute_wsm_merge_weights,
    lr_schedule_multiplier,
)

WSD_SPECS_TEMPLATE = {
    "linear_0": (DecayCurve.LINEAR, 0.0),
    "linear_005": (DecayCurve.LINEAR, 0.05),
    "1sqrt_0": (DecayCurve.ONE_MINUS_SQRT, 0.0),
    "1sqrt_005": (DecayCurve.ONE_MINUS_SQRT, 0.05),
}


def _make_problem(
    *, dim: int = 256, alpha: float = 1.0, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    eigs = np.arange(1, dim + 1, dtype=np.float64) ** (-alpha)
    rng = np.random.default_rng(seed)
    theta_star = rng.normal(0.0, 1.0 / np.sqrt(dim), size=dim)
    theta_0 = theta_star + rng.normal(0.0, 0.25 / np.sqrt(dim), size=dim)
    theta_0 = theta_0 / np.linalg.norm(theta_0)
    theta_star_sphere = theta_star / np.linalg.norm(theta_star)
    return eigs, theta_0, theta_star, theta_star_sphere


def _step(
    theta: np.ndarray,
    grad: np.ndarray,
    lr: float,
    *,
    use_sphere: bool,
) -> np.ndarray:
    if not use_sphere:
        return theta - lr * grad
    p_norm = float(np.linalg.norm(theta))
    u_norm = max(float(np.linalg.norm(grad)), 1e-10)
    theta_mid = theta - lr * grad * (p_norm / u_norm)
    return theta_mid * (p_norm / max(float(np.linalg.norm(theta_mid)), 1e-10))


def _rel_dist(a: np.ndarray, b: np.ndarray, origin: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(b - origin)), 1e-15)
    return float(np.linalg.norm(a - b) / denom)


def _run_tail_wsd(
    *,
    theta_0: np.ndarray,
    target: np.ndarray,
    eigs: np.ndarray,
    noises: np.ndarray,
    lr: float,
    tail_steps: int,
    use_sphere: bool,
) -> dict[str, np.ndarray]:
    total_steps = tail_steps * 5
    tail_start = total_steps - tail_steps
    out: dict[str, np.ndarray] = {}
    for name, (curve, min_ratio) in WSD_SPECS_TEMPLATE.items():
        cfg = LrScheduleConfig(
            kind=LrScheduleKind.WSD,
            warmup_steps=0,
            decay_steps=tail_steps,
            decay_curve=curve,
            min_lr_ratio=min_ratio,
        )
        th = theta_0.copy()
        for k in range(tail_steps):
            mult = lr_schedule_multiplier(
                tail_start + k, total_steps=total_steps, config=cfg
            )
            g = eigs * (th - target) + noises[k]
            th = _step(th, g, lr * mult, use_sphere=use_sphere)
        out[name] = th
    return out


def _run_tail_wsm_trajectory(
    *,
    theta_0: np.ndarray,
    target: np.ndarray,
    eigs: np.ndarray,
    noises: np.ndarray,
    lr: float,
    tail_steps: int,
    use_sphere: bool,
) -> np.ndarray:
    traj = np.empty((tail_steps, theta_0.shape[0]), dtype=np.float64)
    th = theta_0.copy()
    for k in range(tail_steps):
        g = eigs * (th - target) + noises[k]
        th = _step(th, g, lr, use_sphere=use_sphere)
        traj[k] = th
    return traj


def _merge_distances(
    *,
    traj: np.ndarray,
    wsd_thetas: dict[str, np.ndarray],
    theta_0: np.ndarray,
    snapshot_every: int,
) -> dict[str, Any]:
    tail_steps = traj.shape[0]
    # Matches MergeWindowConfig.snapshot_steps: step backward from final step, reversed
    indices = list(range(tail_steps - 1, -1, -snapshot_every))[::-1]
    snaps = traj[indices]
    n_snaps = len(indices)

    w_mean = np.asarray(compute_wsm_merge_weights(n_snaps, MergeCurve.MEAN))
    w_1sqrt = np.asarray(compute_wsm_merge_weights(n_snaps, MergeCurve.ONE_MINUS_SQRT))
    th_mean = np.sum(w_mean[:, None] * snaps, axis=0)
    th_1sqrt = np.sum(w_1sqrt[:, None] * snaps, axis=0)

    r0 = float(np.linalg.norm(theta_0))
    th_mean_reproj = th_mean * (r0 / max(float(np.linalg.norm(th_mean)), 1e-10))
    r_shrink = float(1.0 - float(np.linalg.norm(th_mean)) / r0)

    return {
        "n_snaps": n_snaps,
        "snapshot_every": snapshot_every,
        "r_shrink": r_shrink,
        "rel_dist": {
            "mean_vs_linear_0": _rel_dist(th_mean, wsd_thetas["linear_0"], theta_0),
            "1sqrt_vs_1sqrt_0": _rel_dist(th_1sqrt, wsd_thetas["1sqrt_0"], theta_0),
            "mean_vs_linear_005": _rel_dist(th_mean, wsd_thetas["linear_005"], theta_0),
            "mean_vs_1sqrt_005": _rel_dist(th_mean, wsd_thetas["1sqrt_005"], theta_0),
            "mean_vs_1sqrt_0": _rel_dist(th_mean, wsd_thetas["1sqrt_0"], theta_0),
            "mean_reproj_vs_linear_0": _rel_dist(
                th_mean_reproj, wsd_thetas["linear_0"], theta_0
            ),
        },
    }


def run_equivalence_simulation() -> dict[str, Any]:
    dim = 256
    sigma = 0.08
    eigs, theta_0, theta_star, theta_star_sphere = _make_problem(dim=dim)

    # Sweep 1: Small-LR limit (fixed tail_steps=500, snapshot_every=1 => N=500)
    lr_tail_steps = 500
    lrs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    noises_lr = np.random.default_rng(12345).normal(
        0.0, sigma / np.sqrt(dim), size=(lr_tail_steps, dim)
    )

    lr_sweep: dict[str, list[dict[str, Any]]] = {}
    for mode_name, use_sphere in [("euclidean", False), ("hyperball_sphere", True)]:
        target = theta_star_sphere if use_sphere else theta_star
        recs: list[dict[str, Any]] = []
        for lr in lrs:
            traj = _run_tail_wsm_trajectory(
                theta_0=theta_0,
                target=target,
                eigs=eigs,
                noises=noises_lr,
                lr=lr,
                tail_steps=lr_tail_steps,
                use_sphere=use_sphere,
            )
            wsd_thetas = _run_tail_wsd(
                theta_0=theta_0,
                target=target,
                eigs=eigs,
                noises=noises_lr,
                lr=lr,
                tail_steps=lr_tail_steps,
                use_sphere=use_sphere,
            )
            rec = _merge_distances(
                traj=traj,
                wsd_thetas=wsd_thetas,
                theta_0=theta_0,
                snapshot_every=1,
            )
            rec["lr"] = lr
            recs.append(rec)
        lr_sweep[mode_name] = recs

    # Sweep 2: Snapshot-density limit (fixed tail_steps=2000 at small LR=1e-6)
    snap_tail_steps = 2000
    snap_lr = 1e-6
    snapshot_everys = [200, 100, 40, 20, 10, 4, 2, 1]  # N = 10 .. 2000
    noises_snap = np.random.default_rng(54321).normal(
        0.0, sigma / np.sqrt(dim), size=(snap_tail_steps, dim)
    )

    snapshot_sweep: dict[str, list[dict[str, Any]]] = {}
    for mode_name, use_sphere in [("euclidean", False), ("hyperball_sphere", True)]:
        target = theta_star_sphere if use_sphere else theta_star
        traj = _run_tail_wsm_trajectory(
            theta_0=theta_0,
            target=target,
            eigs=eigs,
            noises=noises_snap,
            lr=snap_lr,
            tail_steps=snap_tail_steps,
            use_sphere=use_sphere,
        )
        wsd_thetas = _run_tail_wsd(
            theta_0=theta_0,
            target=target,
            eigs=eigs,
            noises=noises_snap,
            lr=snap_lr,
            tail_steps=snap_tail_steps,
            use_sphere=use_sphere,
        )
        recs = [
            _merge_distances(
                traj=traj,
                wsd_thetas=wsd_thetas,
                theta_0=theta_0,
                snapshot_every=se,
            )
            for se in snapshot_everys
        ]
        snapshot_sweep[mode_name] = recs

    return {
        "config": {
            "dim": dim,
            "alpha": 1.0,
            "sigma": sigma,
            "lr_sweep_tail_steps": lr_tail_steps,
            "lr_sweep_lrs": lrs,
            "snapshot_sweep_tail_steps": snap_tail_steps,
            "snapshot_sweep_lr": snap_lr,
            "snapshot_sweep_everys": snapshot_everys,
        },
        "lr_sweep": lr_sweep,
        "snapshot_sweep": snapshot_sweep,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Path to write JSON simulation results.",
    )
    args = parser.parse_args()
    payload = run_equivalence_simulation()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
