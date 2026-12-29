"""Pure-Python WSM/WSD learning rate schedules and WSM merge window planning."""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

_WINDOW_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class LrScheduleKind(StrEnum):
    """Supported learning rate schedule families."""

    WSM = "wsm"
    WSD = "wsd"


def _is_non_bool_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class LrScheduleConfig:
    """Configuration for WSM (default) or WSD learning rate schedules.

    WSM applies linear warmup for ``warmup_steps`` followed by constant peak LR
    indefinitely, independent of total run length.

    WSD applies linear warmup for ``warmup_steps``, a flat peak plateau, and
    linear tail decay (``1 - progress``) over ``decay_steps`` down to zero.
    """

    kind: LrScheduleKind = LrScheduleKind.WSM
    warmup_steps: int = 0
    decay_steps: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, LrScheduleKind):
            raise TypeError(
                f"kind must be an LrScheduleKind (wsm or wsd), got {self.kind!r}"
            )
        if not _is_non_bool_int(self.warmup_steps) or self.warmup_steps < 0:
            raise ValueError(
                f"warmup_steps must be a non-negative integer, got {self.warmup_steps!r}"
            )

        if self.kind is LrScheduleKind.WSM:
            if self.decay_steps is not None:
                raise ValueError("WSM schedule does not accept decay_steps")
            return

        if (
            self.decay_steps is None
            or not _is_non_bool_int(self.decay_steps)
            or self.decay_steps <= 0
        ):
            raise ValueError(
                f"WSD schedule requires decay_steps > 0, got {self.decay_steps!r}"
            )

    def validate_for_total_steps(self, total_steps: int) -> None:
        """Validate phase lengths against a concrete ``total_steps`` run horizon."""
        if not _is_non_bool_int(total_steps) or total_steps <= 0:
            raise ValueError(
                f"total_steps must be a positive integer, got {total_steps!r}"
            )
        if self.kind is LrScheduleKind.WSD:
            assert self.decay_steps is not None
            if self.warmup_steps + self.decay_steps > total_steps:
                raise ValueError(
                    f"WSD warmup_steps ({self.warmup_steps}) + decay_steps "
                    f"({self.decay_steps}) exceeds total_steps ({total_steps})"
                )


def lr_schedule_multiplier(
    step: int,
    *,
    total_steps: int,
    config: LrScheduleConfig,
) -> float:
    """Compute the WSM or WSD learning rate multiplier for 0-indexed ``step``."""
    if not _is_non_bool_int(step) or step < 0:
        raise ValueError(f"step must be a non-negative integer, got {step!r}")
    config.validate_for_total_steps(total_steps)

    if config.warmup_steps > 0 and step < config.warmup_steps:
        return float(step + 1) / float(config.warmup_steps)

    if config.kind is LrScheduleKind.WSM:
        return 1.0

    assert config.decay_steps is not None

    decay_start = total_steps - config.decay_steps
    if step < decay_start:
        return 1.0

    progress = min(
        1.0, max(0.0, float(step - decay_start + 1) / float(config.decay_steps))
    )
    return 1.0 - progress


def compute_wsm_merge_weights(num_snapshots: int) -> tuple[float, ...]:
    """Return uniform WSM merge weights ``c_j = 1 / N`` per Theorem 3.1 of arXiv:2507.17634.

    Corresponds to linear WSD decay ``w_j = 1 - j / N`` down to zero.
    """
    if not _is_non_bool_int(num_snapshots) or num_snapshots < 1:
        raise ValueError(
            f"num_snapshots must be a positive integer, got {num_snapshots!r}"
        )

    if num_snapshots == 1:
        return (1.0,)

    return (1.0 / float(num_snapshots),) * num_snapshots


@dataclass(frozen=True)
class MergeWindowConfig:
    """Configuration for one CPU-memory WSM checkpoint merge accumulator."""

    name: str
    window_steps: int
    snapshot_every: int
    target_step: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _WINDOW_NAME_RE.fullmatch(self.name):
            raise ValueError(
                "MergeWindowConfig.name must match ^[A-Za-z0-9][A-Za-z0-9_-]*$, "
                f"got {self.name!r}"
            )
        if not _is_non_bool_int(self.window_steps) or self.window_steps < 1:
            raise ValueError(f"window_steps must be >= 1, got {self.window_steps!r}")
        if not _is_non_bool_int(self.snapshot_every) or self.snapshot_every < 1:
            raise ValueError(
                f"snapshot_every must be >= 1, got {self.snapshot_every!r}"
            )
        if self.snapshot_every > self.window_steps:
            raise ValueError(
                f"snapshot_every ({self.snapshot_every}) cannot exceed "
                f"window_steps ({self.window_steps})"
            )
        if self.target_step is not None:
            if not _is_non_bool_int(self.target_step) or self.target_step < 1:
                raise ValueError(
                    f"target_step must be >= 1 when set, got {self.target_step!r}"
                )
            if self.window_steps > self.target_step:
                raise ValueError(
                    f"window_steps ({self.window_steps}) cannot exceed "
                    f"target_step ({self.target_step})"
                )

    def resolve_target_step(self, total_steps: int) -> int:
        """Resolve completion step (defaulting to end-of-run ``total_steps``)."""
        if not _is_non_bool_int(total_steps) or total_steps <= 0:
            raise ValueError(
                f"total_steps must be a positive integer, got {total_steps!r}"
            )
        target = total_steps if self.target_step is None else self.target_step
        if target > total_steps:
            raise ValueError(
                f"merge window {self.name!r} target_step ({target}) exceeds "
                f"total_steps ({total_steps})"
            )
        if self.window_steps > target:
            raise ValueError(
                f"merge window {self.name!r} window_steps ({self.window_steps}) "
                f"exceeds target_step ({target})"
            )
        return target

    def snapshot_steps(self, total_steps: int) -> tuple[int, ...]:
        """Return chronological 1-indexed completed steps at which snapshots are taken."""
        target = self.resolve_target_step(total_steps)
        window_start = target - self.window_steps + 1
        return tuple(range(target, window_start - 1, -self.snapshot_every))[::-1]

    def merge_weights(self, total_steps: int) -> tuple[float, ...]:
        """Return uniform Theorem 3.1 weights aligned with ``snapshot_steps(total_steps)``."""
        return compute_wsm_merge_weights(len(self.snapshot_steps(total_steps)))


def validate_schedule_and_merges(
    lr_schedule: LrScheduleConfig,
    merge_windows: Sequence[MergeWindowConfig],
    *,
    total_steps: int,
    permanent_root: str | None,
    allow_in_memory_eval: bool = False,
) -> None:
    """Reject contradictory schedule, merge window, and checkpoint root combinations."""
    lr_schedule.validate_for_total_steps(total_steps)
    if not merge_windows:
        return
    if lr_schedule.kind is not LrScheduleKind.WSM:
        raise ValueError("merge_windows are only supported with the WSM schedule")
    if permanent_root is None and not allow_in_memory_eval:
        raise ValueError(
            "merge_windows require checkpoint.permanent_root or in-memory evaluation "
            "to be configured"
        )
    seen_names: set[str] = set()
    for window in merge_windows:
        if window.name in seen_names:
            raise ValueError(f"Duplicate merge window name {window.name!r}")
        seen_names.add(window.name)
        window.resolve_target_step(total_steps)


DEFAULT_LR_DIAGNOSTIC_PROBE_WINDOWS = 2048
DEFAULT_LR_DIAGNOSTIC_MIN_PER_STRATUM = 16
DEFAULT_LR_DIAGNOSTIC_WSD_NUM_SNAPSHOTS = 20
WSD_DIAGNOSTIC_WINDOW_NAME = "lr_diag_wsd"


@dataclass(frozen=True)
class LrDiagnosticConfig:
    """Opt-in, in-memory passive excessive-LR diagnostic configuration."""

    probe_windows: int = DEFAULT_LR_DIAGNOSTIC_PROBE_WINDOWS
    min_per_stratum: int = DEFAULT_LR_DIAGNOSTIC_MIN_PER_STRATUM
    wsd_window_steps: int | None = None
    wsd_num_snapshots: int = DEFAULT_LR_DIAGNOSTIC_WSD_NUM_SNAPSHOTS

    def __post_init__(self) -> None:
        if not _is_non_bool_int(self.probe_windows) or self.probe_windows < 1:
            raise ValueError(
                f"probe_windows must be a positive integer, got {self.probe_windows!r}"
            )
        if not _is_non_bool_int(self.min_per_stratum) or self.min_per_stratum < 1:
            raise ValueError(
                "min_per_stratum must be a positive integer, got "
                f"{self.min_per_stratum!r}"
            )
        if self.wsd_window_steps is not None and (
            not _is_non_bool_int(self.wsd_window_steps) or self.wsd_window_steps < 1
        ):
            raise ValueError(
                "wsd_window_steps must be a positive integer when set, got "
                f"{self.wsd_window_steps!r}"
            )
        if not _is_non_bool_int(self.wsd_num_snapshots) or self.wsd_num_snapshots < 1:
            raise ValueError(
                "wsd_num_snapshots must be a positive integer, got "
                f"{self.wsd_num_snapshots!r}"
            )


def plan_wsd_diagnostic_window(
    lr_schedule: LrScheduleConfig,
    *,
    total_steps: int,
    config: LrDiagnosticConfig,
) -> MergeWindowConfig:
    """Plan the internal in-memory constant-LR merge window ending at WSD ``decay_start``."""
    lr_schedule.validate_for_total_steps(total_steps)
    if lr_schedule.kind is not LrScheduleKind.WSD:
        raise ValueError(
            "plan_wsd_diagnostic_window requires a WSD LrScheduleConfig, got "
            f"{lr_schedule.kind.value!r}"
        )
    assert lr_schedule.decay_steps is not None
    decay_start = total_steps - lr_schedule.decay_steps
    plateau_steps = decay_start - lr_schedule.warmup_steps
    if plateau_steps < 1:
        raise ValueError(
            "WSD passive LR diagnostic requires a non-empty post-warmup plateau "
            f"(warmup_steps={lr_schedule.warmup_steps} + decay_steps="
            f"{lr_schedule.decay_steps} must be < total_steps={total_steps})"
        )
    requested_window = (
        lr_schedule.decay_steps
        if config.wsd_window_steps is None
        else config.wsd_window_steps
    )
    window_steps = min(requested_window, plateau_steps)
    snapshot_every = max(1, math.ceil(window_steps / config.wsd_num_snapshots))
    return MergeWindowConfig(
        name=WSD_DIAGNOSTIC_WINDOW_NAME,
        window_steps=window_steps,
        snapshot_every=snapshot_every,
        target_step=decay_start,
    )
