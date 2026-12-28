"""Typed run specifications and pinned experiment grids for Issue #644."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from marin_dna.models.bimamba_moe.flops import compute_flops
from marin_dna.models.bimamba_moe.scaling import ScalingHeuristic
from marin_dna.models.bimamba_moe.spec import BiMamba2MoeSpec
from marin_dna.training.lr_schedule import (
    DecayCurve,
    LrScheduleConfig,
    LrScheduleKind,
    MergeCurve,
    MergeWindowConfig,
)
from marin_dna.training.optimizer_config import HyperballOptimizerConfig, OptimizerKind

PINNED_DATA_PREFIX = "s3://marin-us-east-02a/MarinDNA/data/opengenome2/phase1-300b-8k-v1"
PINNED_VAL_PREFIX = "s3://marin-us-east-02a/MarinDNA/data/validation/opengenome2-phase1-decontam-v1"
PINNED_NODE_RG_CACHE_DIR = "/tmp/mdna_exp644_rg_cache"
PINNED_S3_SCRATCH_ROOT = "s3://marin-us-east-08a/tmp/ttl=1d/mdna-exp644"

PINNED_SEQ_LEN = 8192
PINNED_REPEAT_WEIGHT = 0.1
PINNED_SEED = 42
PINNED_EVAL_SEED = 2026
PINNED_BETA2 = 0.95
PINNED_MAX_GRAD_NORM = 1.0
PINNED_WSD_MIN_LR_RATIO = 0.05
PINNED_WSM_LONG_FRACTION = 0.20
PINNED_WSM_SHORT_FRACTION = 0.05
PINNED_SNAPSHOTS_PER_WINDOW = 20
PINNED_SUBSET_WINDOWS = 2048
PINNED_ROUTER_PROBE_WINDOWS = 64

PINNED_WANDB_ENTITY = "eric-czech"
PINNED_WANDB_PROJECT = "marin-dna-2"
PINNED_WANDB_PREFIX = "mdna-exp644"

# Confirmed Stage 1 LR grid at 1e18 FLOPs (d=384, L=4, 10.3B tokens, GBS=128, 9,842 steps).
STAGE1_LR_GRID: tuple[float, ...] = (
    0.0020,
    0.00298,
    0.00445,
    0.00663,
    0.00989,
    0.01475,
    0.0220,
)

# Near-optimal LR centers from #643 for Stage 2 cross-scale validation.
STAGE2_SCALES: dict[str, dict[str, Any]] = {
    "c3e18_d512": {
        "budget_flops": 3e18,
        "hidden_size": 512,
        "center_lr": 0.0063,
        "num_runs": 4,
        "nproc_per_node": 8,
        "replicas": 1,
    },
    "c1e19_d512": {
        "budget_flops": 1e19,
        "hidden_size": 512,
        "center_lr": 0.0081,
        "num_runs": 4,
        "nproc_per_node": 8,
        "replicas": 2,
    },
    "c3e19_d640": {
        "budget_flops": 3e19,
        "hidden_size": 640,
        "center_lr": 0.0095,
        "num_runs": 3,
        "nproc_per_node": 8,
        "replicas": 4,
    },
}


def format_lr_tag(lr: float) -> str:
    """Format a learning rate into a compact ASCII identifier such as lr0p00663."""
    text = f"{lr:.5f}".rstrip("0").rstrip(".")
    return "lr" + text.replace(".", "p")


def max_safe_micro_batch(hidden_size: int) -> int:
    """Empirical 80GB H100 micro-batch ceiling without activation checkpointing."""
    if hidden_size <= 512:
        return 16
    if hidden_size <= 768:
        return 8
    if hidden_size <= 1152:
        return 4
    return 2


def choose_execution_policy(
    *,
    hidden_size: int,
    global_batch_size: int,
    nproc_per_node: int = 8,
    replicas: int = 1,
) -> tuple[int, int, bool]:
    """Return (ep, grad_accum_steps, activation_checkpointing) for H100 runs."""
    world_size = nproc_per_node * replicas
    if global_batch_size % world_size != 0:
        raise ValueError(
            f"global_batch_size ({global_batch_size}) must be divisible by "
            f"world_size ({world_size})"
        )
    ep = 1 if hidden_size <= 768 else min(8, nproc_per_node)
    local_bs = global_batch_size // world_size
    mb_cap = max_safe_micro_batch(hidden_size)
    mb = 1
    for cand in range(min(local_bs, mb_cap), 0, -1):
        if local_bs % cand == 0:
            mb = cand
            break
    return ep, local_bs // mb, False


@dataclass(frozen=True)
class PairedRunSpec:
    """Complete self-contained specification for one paired WSM + WSD diagnostic run."""

    run_id: str
    stage: str
    scale_label: str
    budget_flops: float
    hidden_size: int
    global_batch_size: int
    grad_accum_steps: int
    seq_len: int
    total_steps: int
    branch_step: int
    warmup_steps: int
    wsm_long_window_steps: int
    wsm_long_snapshot_every: int
    wsm_short_window_steps: int
    wsm_short_snapshot_every: int
    muonh_lr: float
    adam_lr: float
    beta1: float
    beta2: float
    epsilon: float
    muon_momentum: float
    init_scale_mult: float
    max_grad_norm: float = PINNED_MAX_GRAD_NORM
    wsd_min_lr_ratio: float = PINNED_WSD_MIN_LR_RATIO
    nproc_per_node: int = 8
    replicas: int = 1
    ep: int = 1
    activation_checkpointing: bool = False
    val_batch_size: int = 32
    subset_windows: int = PINNED_SUBSET_WINDOWS
    router_probe_windows: int = PINNED_ROUTER_PROBE_WINDOWS
    max_val_windows_per_stratum: int | None = None
    eval_early_subset_reproj: bool = True
    record_replay_fingerprints: bool = False
    verify_reshard_invariance: bool = False
    verify_wandb_history: bool = False
    enable_wandb: bool = True
    data_prefix: str = PINNED_DATA_PREFIX
    val_prefix: str = PINNED_VAL_PREFIX
    data_cache_dir: str = PINNED_NODE_RG_CACHE_DIR
    data_cache_max_bytes: int = 48 * 1024 * 1024 * 1024
    repeat_weight: float = PINNED_REPEAT_WEIGHT
    seed: int = PINNED_SEED
    eval_seed: int = PINNED_EVAL_SEED
    attempt: int = 1
    tags: dict[str, Any] = field(default_factory=dict)

    @property
    def world_size(self) -> int:
        return self.nproc_per_node * self.replicas

    @property
    def tokens_per_step(self) -> int:
        return self.global_batch_size * self.seq_len

    @property
    def total_tokens(self) -> int:
        return self.total_steps * self.tokens_per_step

    @property
    def wsd_decay_steps(self) -> int:
        return self.total_steps - self.branch_step

    @property
    def wandb_wsm_run_id(self) -> str:
        suffix = "" if self.attempt == 1 else f"-a{self.attempt}"
        return f"{PINNED_WANDB_PREFIX}-{self.run_id}-wsm{suffix}"

    @property
    def wandb_wsd_run_id(self) -> str:
        suffix = "" if self.attempt == 1 else f"-a{self.attempt}"
        return f"{PINNED_WANDB_PREFIX}-{self.run_id}-wsd{suffix}"

    def build_model_spec(self) -> BiMamba2MoeSpec:
        heuristic = ScalingHeuristic(init_scale_mult=self.init_scale_mult)
        return heuristic.build_model_spec(self.hidden_size)

    def build_optimizer_config(self) -> HyperballOptimizerConfig:
        return HyperballOptimizerConfig(
            kind=OptimizerKind.MUONH,
            learning_rate=self.muonh_lr,
            adam_lr=self.adam_lr,
            beta1=self.beta1,
            beta2=self.beta2,
            epsilon=self.epsilon,
            momentum=self.muon_momentum,
            max_grad_norm=self.max_grad_norm,
        )

    def build_wsm_schedule(self) -> LrScheduleConfig:
        return LrScheduleConfig(
            kind=LrScheduleKind.WSM,
            warmup_steps=self.warmup_steps,
        )

    def build_wsd_schedule(self) -> LrScheduleConfig:
        return LrScheduleConfig(
            kind=LrScheduleKind.WSD,
            warmup_steps=self.warmup_steps,
            decay_steps=self.wsd_decay_steps,
            decay_curve=DecayCurve.ONE_MINUS_SQRT,
            min_lr_ratio=self.wsd_min_lr_ratio,
        )

    def build_merge_windows(self) -> tuple[MergeWindowConfig, ...]:
        """Build the three concurrent end-of-run WSM windows (20% noreproj/reproj, 5%)."""
        return (
            MergeWindowConfig(
                name="wsm_20_noreproj",
                curve=MergeCurve.MEAN,
                window_steps=self.wsm_long_window_steps,
                snapshot_every=self.wsm_long_snapshot_every,
                target_step=self.total_steps,
                reproject_hyperball=False,
            ),
            MergeWindowConfig(
                name="wsm_20_reproj",
                curve=MergeCurve.MEAN,
                window_steps=self.wsm_long_window_steps,
                snapshot_every=self.wsm_long_snapshot_every,
                target_step=self.total_steps,
                reproject_hyperball=True,
            ),
            MergeWindowConfig(
                name="wsm_05_noreproj",
                curve=MergeCurve.MEAN,
                window_steps=self.wsm_short_window_steps,
                snapshot_every=self.wsm_short_snapshot_every,
                target_step=self.total_steps,
                reproject_hyperball=False,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PairedRunSpec:
        data = dict(payload)
        data["tags"] = dict(data.get("tags", {}))
        return cls(**data)


def build_paired_run_spec(
    *,
    run_id: str,
    stage: str,
    scale_label: str,
    budget_flops: float,
    hidden_size: int,
    muonh_lr: float,
    nproc_per_node: int = 8,
    replicas: int = 1,
    global_batch_size_override: int | None = None,
    total_steps_override: int | None = None,
    snapshots_per_window: int = PINNED_SNAPSHOTS_PER_WINDOW,
    val_batch_size: int = 32,
    subset_windows: int = PINNED_SUBSET_WINDOWS,
    router_probe_windows: int = PINNED_ROUTER_PROBE_WINDOWS,
    max_val_windows_per_stratum: int | None = None,
    eval_early_subset_reproj: bool = True,
    record_replay_fingerprints: bool = False,
    verify_reshard_invariance: bool = False,
    verify_wandb_history: bool = False,
    enable_wandb: bool = True,
    attempt: int = 1,
    extra_tags: dict[str, Any] | None = None,
) -> PairedRunSpec:
    """Construct a PairedRunSpec pinned to the #629 recipe with beta2=0.95."""
    heuristic = ScalingHeuristic()
    rec = heuristic.recommend(
        hidden_size=hidden_size,
        target_flops=budget_flops,
        batch_size=global_batch_size_override,
        seq_len=PINNED_SEQ_LEN,
    )
    tc = rec.train_config
    fb = compute_flops(rec.model_spec)

    if total_steps_override is not None:
        total_steps = int(total_steps_override)
        warmup_steps = max(1, round(total_steps * heuristic.warmup_fraction))
        epsilon = heuristic.epsilon_coeff * math.sqrt(float(total_steps))
        wsm_long_win = max(4, round(PINNED_WSM_LONG_FRACTION * total_steps))
        wsm_short_win = max(2, round(PINNED_WSM_SHORT_FRACTION * total_steps))
    else:
        total_steps = int(tc.num_steps)
        warmup_steps = int(tc.warmup_steps)
        epsilon = float(tc.epsilon)
        wsm_long_win = int(
            tc.wsm_window_steps or max(1, round(PINNED_WSM_LONG_FRACTION * total_steps))
        )
        wsm_short_win = max(1, round(PINNED_WSM_SHORT_FRACTION * total_steps))

    branch_step = total_steps - wsm_long_win
    if branch_step <= warmup_steps:
        raise ValueError(f"branch_step ({branch_step}) must exceed warmup_steps ({warmup_steps})")

    long_snap_every = max(1, wsm_long_win // snapshots_per_window)
    short_snap_every = max(1, wsm_short_win // snapshots_per_window)

    gbs = int(tc.batch_size)
    ep, grad_accum_steps, ac = choose_execution_policy(
        hidden_size=hidden_size,
        global_batch_size=gbs,
        nproc_per_node=nproc_per_node,
        replicas=replicas,
    )
    adam_lr = min(heuristic.max_learning_rate, heuristic.adam_to_muon_ratio * muonh_lr)

    realized_tokens = total_steps * gbs * PINNED_SEQ_LEN
    realized_flops = float(fb.train_flops_per_token * realized_tokens)
    tags: dict[str, Any] = {
        "stage": stage,
        "scale_label": scale_label,
        "budget_flops": float(budget_flops),
        "realized_flops": realized_flops,
        "hidden_size": hidden_size,
        "num_layers": rec.model_spec.num_hidden_layers,
        "active_params": fb.census.active_params,
        "total_params": fb.census.total_params,
        "recommended_muonh_lr": float(tc.muonh_lr),
        "lr_ratio_vs_heuristic": float(muonh_lr / tc.muonh_lr),
    }
    if extra_tags:
        tags.update(extra_tags)

    return PairedRunSpec(
        run_id=run_id,
        stage=stage,
        scale_label=scale_label,
        budget_flops=float(budget_flops),
        hidden_size=hidden_size,
        global_batch_size=gbs,
        grad_accum_steps=grad_accum_steps,
        seq_len=PINNED_SEQ_LEN,
        total_steps=total_steps,
        branch_step=branch_step,
        warmup_steps=warmup_steps,
        wsm_long_window_steps=wsm_long_win,
        wsm_long_snapshot_every=long_snap_every,
        wsm_short_window_steps=wsm_short_win,
        wsm_short_snapshot_every=short_snap_every,
        muonh_lr=float(muonh_lr),
        adam_lr=float(adam_lr),
        beta1=float(heuristic.beta1),
        beta2=PINNED_BETA2,
        epsilon=float(epsilon),
        muon_momentum=float(heuristic.muon_momentum),
        init_scale_mult=float(heuristic.init_scale_mult),
        max_grad_norm=PINNED_MAX_GRAD_NORM,
        wsd_min_lr_ratio=PINNED_WSD_MIN_LR_RATIO,
        nproc_per_node=nproc_per_node,
        replicas=replicas,
        ep=ep,
        activation_checkpointing=ac,
        val_batch_size=val_batch_size,
        subset_windows=subset_windows,
        router_probe_windows=router_probe_windows,
        max_val_windows_per_stratum=max_val_windows_per_stratum,
        eval_early_subset_reproj=eval_early_subset_reproj,
        record_replay_fingerprints=record_replay_fingerprints,
        verify_reshard_invariance=verify_reshard_invariance,
        verify_wandb_history=verify_wandb_history,
        enable_wandb=enable_wandb,
        attempt=attempt,
        tags=tags,
    )


def build_stage1_specs(
    *,
    lr_grid: tuple[float, ...] = STAGE1_LR_GRID,
    attempt: int = 1,
    enable_wandb: bool = True,
) -> list[PairedRunSpec]:
    """Build the 7 paired Stage 1 runs at 1e18 FLOPs (d=384, L=4, GBS=128)."""
    specs: list[PairedRunSpec] = []
    for idx, lr in enumerate(lr_grid):
        run_id = f"s1-c1e18-d384-lr{idx:02d}-{format_lr_tag(lr)}"
        specs.append(
            build_paired_run_spec(
                run_id=run_id,
                stage="stage1",
                scale_label="c1e18_d384",
                budget_flops=1e18,
                hidden_size=384,
                muonh_lr=lr,
                nproc_per_node=8,
                replicas=1,
                enable_wandb=enable_wandb,
                attempt=attempt,
                extra_tags={"grid_index": idx},
            )
        )
    return specs
