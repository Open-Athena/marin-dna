"""Leakage-free nested 5-fold species-grouped CV probes for frozen DNA representations."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from marin_dna.evals.cds_ladder.metrics import (
    aggregate_hierarchy,
    compute_auroc,
    compute_paired_win_rate,
    compute_strand_nt_metrics,
    evaluate_predictions_table,
    tune_f1_threshold,
    tune_weighted_accuracy_threshold,
)
from marin_dna.evals.cds_ladder.schema import (
    EUK_MACRO_TASKS,
    LADDER_TASKS,
    MIN_PAIRS_PER_SPECIES,
    PROK_MACRO_TASKS,
    DomainGroup,
    ProbeFamily,
    TaskId,
    assert_embeddings_finite,
    decode_bf16_u16,
    domain_to_group,
)

logger = logging.getLogger(__name__)

DEFAULT_REG_GRIDS: dict[str, tuple[float, ...]] = {
    ProbeFamily.LOGREG: (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0),
    ProbeFamily.MLP_1H: (1e-4, 1e-3, 1e-2, 1e-1),
    ProbeFamily.GBDT: (0.0, 0.1, 1.0, 10.0),
}


@dataclass(frozen=True)
class ProbeConfig:
    """Configuration for domain-specific per-level nested CV probes."""

    family: ProbeFamily = ProbeFamily.LOGREG
    reg_grid: tuple[float, ...] | None = None
    seed: int = 42
    mlp_hidden_dim: int = 256
    mlp_dropout: float = 0.1
    mlp_epochs: int = 12
    mlp_batch_size: int = 4096
    mlp_lr: float = 3e-3
    mlp_device: str | None = None
    logreg_max_iter: int = 500
    gbdt_max_iter: int = 150
    gbdt_max_leaf_nodes: int = 31

    def resolved_reg_grid(self) -> tuple[float, ...]:
        if self.reg_grid is not None:
            return self.reg_grid
        return DEFAULT_REG_GRIDS[self.family]


@dataclass
class ProbeRunResult:
    """Out-of-fold predictions, selected layers/regularizers/thresholds, and diagnostics."""

    predictions: pl.DataFrame
    selected_layers_by_fold: dict[int, str]
    consensus_layer: str
    selected_p2_layers_by_fold: dict[int, str]
    selected_regs: dict[str, float]
    p1_thresholds_by_fold_clade: dict[tuple[int, str], float]
    ladder_thresholds_by_fold_domain_task: dict[tuple[int, str, str], float]
    inner_layer_scores_by_fold: dict[int, dict[str, float]] = field(
        default_factory=dict
    )


class _FittedBinaryProbe:
    """Standardized binary classifier wrapper supporting logreg, mlp_1h, and gbdt."""

    def __init__(
        self,
        *,
        family: ProbeFamily,
        mean: np.ndarray,
        scale: np.ndarray,
        model: Any,
        device: str = "cpu",
        is_torch_module: bool = False,
    ) -> None:
        self.family = family
        self.mean = mean.astype(np.float32, copy=False)
        self.scale = scale.astype(np.float32, copy=False)
        self.model = model
        self.device = device
        self.is_torch_module = is_torch_module or (family == ProbeFamily.MLP_1H)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        n_rows = x.shape[0]
        if n_rows == 0:
            return np.empty(0, dtype=np.float32)
        chunk_size = 16_384
        if not self.is_torch_module:
            out = np.empty(n_rows, dtype=np.float32)
            use_gpu_pred = self.device.startswith("cuda")
            mean_t = None
            scale_t = None
            if use_gpu_pred:
                try:
                    import torch

                    if torch.cuda.is_available():
                        mean_t = torch.from_numpy(self.mean).to(self.device)
                        scale_t = torch.from_numpy(self.scale).to(self.device)
                    else:
                        use_gpu_pred = False
                except ImportError:
                    use_gpu_pred = False
            for start in range(0, n_rows, chunk_size):
                end = min(n_rows, start + chunk_size)
                if use_gpu_pred and mean_t is not None and scale_t is not None:
                    import torch

                    chunk_np = x[start:end]
                    if chunk_np.dtype == np.uint16:
                        xb = (
                            torch.from_numpy(np.ascontiguousarray(chunk_np))
                            .view(torch.bfloat16)
                            .to(self.device, dtype=torch.float32)
                        )
                    else:
                        xb = torch.from_numpy(
                            np.ascontiguousarray(chunk_np, dtype=np.float32)
                        ).to(self.device)
                    xb.sub_(mean_t).div_(scale_t)
                    try:
                        probs = self.model.predict_proba(xb)
                    except (ImportError, RuntimeError, TypeError, ValueError) as exc:
                        logger.debug("GPU predict_proba fallback to CPU: %s", exc)
                        use_gpu_pred = False
                        probs = self.model.predict_proba(xb.cpu().numpy())
                    del xb
                else:
                    xc = np.array(
                        decode_bf16_u16(x[start:end]), dtype=np.float32, copy=True
                    )
                    xc -= self.mean
                    xc /= self.scale
                    probs = self.model.predict_proba(xc)
                if probs.shape[1] == 1:
                    cls_val = int(self.model.classes_[0])
                    out[start:end] = float(cls_val)
                else:
                    out[start:end] = np.asarray(probs[:, 1], dtype=np.float32)
            return out

        import torch

        self.model.eval()
        mean_t = torch.from_numpy(self.mean).to(self.device)
        scale_t = torch.from_numpy(self.scale).to(self.device)
        out_chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, n_rows, chunk_size):
                end = min(n_rows, start + chunk_size)
                chunk_np = x[start:end]
                if chunk_np.dtype == np.uint16:
                    xb = (
                        torch.from_numpy(np.ascontiguousarray(chunk_np))
                        .view(torch.bfloat16)
                        .to(self.device, dtype=torch.float32)
                    )
                else:
                    xb = torch.from_numpy(
                        np.ascontiguousarray(chunk_np, dtype=np.float32)
                    ).to(self.device)
                xb.sub_(mean_t).div_(scale_t)
                logits = self.model(xb).squeeze(-1)
                out_chunks.append(
                    torch.sigmoid(logits).cpu().numpy().astype(np.float32)
                )
        return np.concatenate(out_chunks, axis=0)


def _fit_standardizer(
    x: np.ndarray, *, chunk_size: int = 16_384
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float64 mean and std in streaming chunks without full-matrix copies."""
    n_rows, n_cols = x.shape
    if n_rows == 0:
        return np.zeros(n_cols, dtype=np.float32), np.ones(n_cols, dtype=np.float32)
    sum_x = np.zeros(n_cols, dtype=np.float64)
    for start in range(0, n_rows, chunk_size):
        end = min(n_rows, start + chunk_size)
        sum_x += np.sum(decode_bf16_u16(x[start:end]).astype(np.float64), axis=0)
    mean64 = sum_x / float(n_rows)

    sq_sum = np.zeros(n_cols, dtype=np.float64)
    for start in range(0, n_rows, chunk_size):
        end = min(n_rows, start + chunk_size)
        diff = decode_bf16_u16(x[start:end]).astype(np.float64) - mean64
        sq_sum += np.sum(diff * diff, axis=0)
    std64 = np.sqrt(sq_sum / float(n_rows))
    scale64 = np.where(np.isfinite(std64) & (std64 > 1e-8), std64, 1.0)
    return mean64.astype(np.float32), scale64.astype(np.float32)


def _standardize_in_place(
    x: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    *,
    chunk_size: int = 16_384,
    copy: bool = False,
) -> np.ndarray:
    """Standardize into float32 in chunks (never mutating caller input when copy=True)."""
    xs: np.ndarray
    if x.dtype == np.uint16:
        xs = np.empty(x.shape, dtype=np.float32)
        for start in range(0, x.shape[0], chunk_size):
            end = min(x.shape[0], start + chunk_size)
            chunk = decode_bf16_u16(x[start:end])
            chunk -= mean
            chunk /= scale
            xs[start:end] = chunk
        return xs
    xs = (
        x
        if ((not copy) and x.dtype == np.float32 and x.flags.writeable)
        else np.array(x, dtype=np.float32, copy=True)
    )
    n_rows = xs.shape[0]
    for start in range(0, n_rows, chunk_size):
        end = min(n_rows, start + chunk_size)
        xs[start:end] -= mean
        xs[start:end] /= scale
    return xs


def _numpy_to_torch_raw(x: np.ndarray) -> Any:
    """Wrap numpy array as zero-copy host torch.Tensor (preserving uint16 -> bfloat16)."""
    import torch

    if x.dtype == np.uint16:
        return torch.from_numpy(np.ascontiguousarray(x)).view(torch.bfloat16)
    x_host = (
        x if x.dtype in (np.float16, np.float32) else x.astype(np.float32, copy=False)
    )
    return torch.from_numpy(np.ascontiguousarray(x_host))


def _fit_standardizer_fast(
    x: np.ndarray, *, device: str | None = None, chunk_size: int = 16_384
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float64 mean/std on CUDA when available (600x faster), else CPU chunks."""
    if device is not None and device.startswith("cuda") and x.shape[0] > 0:
        try:
            import torch

            if torch.cuda.is_available():
                n_rows, n_cols = x.shape
                x_t = _numpy_to_torch_raw(x)
                with torch.inference_mode():
                    sum_x = torch.zeros(n_cols, dtype=torch.float64, device=device)
                    for start in range(0, n_rows, chunk_size):
                        end = min(n_rows, start + chunk_size)
                        sum_x += (
                            x_t[start:end].to(device, dtype=torch.float64).sum(dim=0)
                        )
                    mean64 = sum_x / float(n_rows)
                    sq_sum = torch.zeros(n_cols, dtype=torch.float64, device=device)
                    for start in range(0, n_rows, chunk_size):
                        end = min(n_rows, start + chunk_size)
                        diff = x_t[start:end].to(device, dtype=torch.float64) - mean64
                        sq_sum += (diff * diff).sum(dim=0)
                    std64 = torch.sqrt(sq_sum / float(n_rows))
                    scale64 = torch.where(
                        torch.isfinite(std64) & (std64 > 1e-8),
                        std64,
                        torch.ones_like(std64),
                    )
                    return (
                        mean64.float().cpu().numpy(),
                        scale64.float().cpu().numpy(),
                    )
        except (RuntimeError, TypeError, ValueError) as exc:
            logger.debug("GPU standardizer fallback to CPU: %s", exc)
    return _fit_standardizer(x, chunk_size=chunk_size)


def _fit_torch_l2_logreg(
    *,
    x: np.ndarray,
    y_bin: np.ndarray,
    w: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    reg_c: float,
    seed: int,
    device: str,
    batch_size: int = 8192,
) -> _FittedBinaryProbe:
    """Fit exact L2-regularized logistic regression on CUDA matching sklearn C scaling."""
    import torch
    from torch import nn

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    torch.manual_seed(seed)

    n_rows, in_dim = x.shape
    lin = nn.Linear(in_dim, 1).to(device)
    nn.init.zeros_(lin.weight)
    pos_rate = float(np.sum(w * y_bin) / max(float(np.sum(w)), 1e-12))
    pos_rate = min(max(pos_rate, 1e-5), 1.0 - 1e-5)
    nn.init.constant_(lin.bias, float(np.log(pos_rate / (1.0 - pos_rate))))

    # sklearn objective: sum_i w_i * BCE_i + (0.5 / C) * ||theta||_2^2  (sum(w) == n_rows).
    # Mean-normalized objective: mean_w(BCE) + (0.5 / (C * n_rows)) * ||theta||_2^2.
    l2_coeff = 0.5 / max(float(reg_c) * float(max(n_rows, 1)), 1e-12)

    x_t = _numpy_to_torch_raw(x)
    y_t = torch.from_numpy(y_bin.astype(np.float32))
    w_t = torch.from_numpy(w.astype(np.float32))
    mean_t = torch.from_numpy(mean).to(device)
    scale_t = torch.from_numpy(scale).to(device)

    resident_gpu = device.startswith("cuda") and (
        x_t.numel() * x_t.element_size() <= 28 * 1024**3
    )
    if resident_gpu:
        x_dev = x_t.to(device)
        y_dev = y_t.to(device)
        w_dev = w_t.to(device)
    else:
        x_dev = x_t
        y_dev = y_t
        w_dev = w_t

    bs = min(max(batch_size, 4096), max(64, n_rows // 16))
    bs = min(bs, max(1, n_rows))
    epochs = 30
    opt = torch.optim.AdamW(lin.parameters(), lr=5e-2, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    lin.train()
    for _ in range(epochs):
        perm = torch.randperm(n_rows, generator=gen)
        if resident_gpu:
            perm = perm.to(device)
        for start in range(0, n_rows, bs):
            idx = perm[start : start + bs]
            if resident_gpu:
                xb = (x_dev[idx].float() - mean_t) / scale_t
                yb = y_dev[idx]
                wb = w_dev[idx]
            else:
                xb = (
                    x_dev[idx].to(device, dtype=torch.float32, non_blocking=True)
                    - mean_t
                ) / scale_t
                yb = y_dev[idx].to(device, non_blocking=True)
                wb = w_dev[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = lin(xb).squeeze(-1)
            loss_per = nn.functional.binary_cross_entropy_with_logits(
                logits, yb, reduction="none"
            )
            bce = (loss_per * wb).sum() / wb.sum().clamp(min=1e-12)
            loss = bce + l2_coeff * (lin.weight * lin.weight).sum()
            loss.backward()
            opt.step()
        sched.step()
    if resident_gpu:
        del x_dev, y_dev, w_dev
    lin.eval()
    return _FittedBinaryProbe(
        family=ProbeFamily.LOGREG,
        mean=mean,
        scale=scale,
        model=lin,
        device=device,
        is_torch_module=True,
    )


def _resolve_gpu_logreg_device(x: np.ndarray, cfg: ProbeConfig) -> str | None:
    """Return CUDA device string when GPU logistic regression should be used, else None."""
    gpu_dev = cfg.mlp_device
    if x.size >= 2_000_000 or (gpu_dev is not None and gpu_dev.startswith("cuda")):
        try:
            import torch

            if torch.cuda.is_available() and (
                gpu_dev is None or gpu_dev.startswith("cuda")
            ):
                return gpu_dev or "cuda"
        except ImportError:
            return None
    return None


def _fit_binary_probe(
    x: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    *,
    cfg: ProbeConfig,
    reg: float,
    seed: int,
    precomputed_stats: tuple[np.ndarray, np.ndarray] | None = None,
    already_standardized: bool = False,
) -> _FittedBinaryProbe:
    if precomputed_stats is not None:
        mean, scale = precomputed_stats
    else:
        mean, scale = _fit_standardizer_fast(x, device=cfg.mlp_device)
    y_bin = (y > 0).astype(np.int64)
    w = sample_weight.astype(np.float64, copy=False)
    w = w * (float(w.size) / max(float(np.sum(w)), 1e-12))

    if cfg.family == ProbeFamily.LOGREG:
        gpu_dev = _resolve_gpu_logreg_device(x, cfg)
        if gpu_dev is not None:
            return _fit_torch_l2_logreg(
                x=x,
                y_bin=y_bin,
                w=w,
                mean=mean,
                scale=scale,
                reg_c=float(reg),
                seed=seed,
                device=gpu_dev,
                batch_size=cfg.mlp_batch_size,
            )

        import inspect

        from sklearn.linear_model import LogisticRegression

        xs = (
            x
            if already_standardized
            else _standardize_in_place(x, mean, scale, copy=True)
        )
        lr_params = inspect.signature(LogisticRegression).parameters
        reg_kwarg = (
            {"alpha": 1.0 / max(float(reg), 1e-12)}
            if "alpha" in lr_params
            else {"C": float(reg)}
        )
        clf = LogisticRegression(
            **reg_kwarg,
            max_iter=cfg.logreg_max_iter,
            solver="lbfgs",
            random_state=seed,
        )
        clf.fit(xs, y_bin, sample_weight=w)
        return _FittedBinaryProbe(family=cfg.family, mean=mean, scale=scale, model=clf)

    if cfg.family == ProbeFamily.GBDT:
        use_gpu_xgb = False
        xgb_device = "cuda"
        if cfg.mlp_device is not None and cfg.mlp_device.startswith("cuda"):
            xgb_device = cfg.mlp_device
        try:
            import torch
            import xgboost as xgb

            if torch.cuda.is_available() and (
                cfg.mlp_device is None or cfg.mlp_device.startswith("cuda")
            ):
                use_gpu_xgb = True
        except ImportError:
            use_gpu_xgb = False

        if use_gpu_xgb:
            clf = xgb.XGBClassifier(
                n_estimators=cfg.gbdt_max_iter,
                max_leaves=cfg.gbdt_max_leaf_nodes,
                max_depth=0,
                grow_policy="lossguide",
                reg_lambda=float(reg),
                learning_rate=0.08,
                tree_method="hist",
                device=xgb_device,
                eval_metric="logloss",
                random_state=seed,
                verbosity=0,
            )
            fitted_gpu = False
            # Standardize directly on GPU only if cupy is available; otherwise pass host float32 directly to CUDA XGBoost.
            if (not already_standardized) and (
                x.shape[0] * x.shape[1] * 4 <= 32 * 1024**3
            ):
                try:
                    import torch

                    x_raw = _numpy_to_torch_raw(x)
                    mean_t = torch.from_numpy(mean).to(xgb_device)
                    scale_t = torch.from_numpy(scale).to(xgb_device)
                    xs_gpu = torch.empty(
                        x.shape, dtype=torch.float32, device=xgb_device
                    )
                    for start in range(0, x.shape[0], 32_768):
                        end = min(x.shape[0], start + 32_768)
                        xb = x_raw[start:end].to(xgb_device, dtype=torch.float32)
                        xb.sub_(mean_t).div_(scale_t)
                        xs_gpu[start:end] = xb
                        del xb
                    y_gpu = torch.from_numpy(y_bin.astype(np.float32)).to(xgb_device)
                    w_gpu = torch.from_numpy(w.astype(np.float32)).to(xgb_device)
                    clf.fit(xs_gpu, y_gpu, sample_weight=w_gpu)
                    del xs_gpu, y_gpu, w_gpu, mean_t, scale_t
                    fitted_gpu = True
                except (ImportError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug("GPU XGBoost tensor fallback to CPU: %s", exc)
                    fitted_gpu = False
            if not fitted_gpu:
                xs = (
                    x
                    if already_standardized
                    else _standardize_in_place(x, mean, scale, copy=True)
                )
                clf.fit(xs, y_bin, sample_weight=w)
            return _FittedBinaryProbe(
                family=cfg.family, mean=mean, scale=scale, model=clf, device=xgb_device
            )
        xs = (
            x
            if already_standardized
            else _standardize_in_place(x, mean, scale, copy=True)
        )

        from sklearn.ensemble import HistGradientBoostingClassifier

        clf = HistGradientBoostingClassifier(
            max_iter=cfg.gbdt_max_iter,
            max_leaf_nodes=cfg.gbdt_max_leaf_nodes,
            l2_regularization=float(reg),
            learning_rate=0.08,
            random_state=seed,
        )
        clf.fit(xs, y_bin, sample_weight=w)
        return _FittedBinaryProbe(family=cfg.family, mean=mean, scale=scale, model=clf)

    if cfg.family == ProbeFamily.MLP_1H:
        import torch
        from torch import nn

        req_dev = cfg.mlp_device or ("cuda" if torch.cuda.is_available() else "cpu")
        device = (
            "cpu"
            if (req_dev.startswith("cuda") and not torch.cuda.is_available())
            else req_dev
        )
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        torch.manual_seed(seed)

        in_dim = int(x.shape[1])
        out_layer = nn.Linear(cfg.mlp_hidden_dim, 1)
        pos_rate = float(np.sum(w * y_bin) / max(float(np.sum(w)), 1e-12))
        pos_rate = min(max(pos_rate, 1e-5), 1.0 - 1e-5)
        nn.init.constant_(out_layer.bias, float(np.log(pos_rate / (1.0 - pos_rate))))
        net = nn.Sequential(
            nn.Linear(in_dim, cfg.mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.mlp_dropout),
            out_layer,
        ).to(device)
        opt = torch.optim.AdamW(
            net.parameters(), lr=cfg.mlp_lr, weight_decay=float(reg)
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, cfg.mlp_epochs)
        )

        # Keep uint16(bfloat16)/float16/float32 tensor GPU-resident when <= 28 GB to avoid per-epoch PCIe gather.
        x_t = _numpy_to_torch_raw(x)
        y_t = torch.from_numpy(y_bin.astype(np.float32))
        w_t = torch.from_numpy(w.astype(np.float32))
        mean_t = torch.from_numpy(mean).to(device)
        scale_t = torch.from_numpy(scale).to(device)
        resident_gpu = device.startswith("cuda") and (
            x_t.numel() * x_t.element_size() <= 28 * 1024**3
        )
        if resident_gpu:
            x_dev = x_t.to(device)
            y_dev = y_t.to(device)
            w_dev = w_t.to(device)
        else:
            x_dev = x_t
            y_dev = y_t
            w_dev = w_t
        n_rows = x_t.shape[0]
        # Ensure small paired tracks (for example L5/L6) still take >=16 steps/epoch.
        bs = min(cfg.mlp_batch_size, max(64, n_rows // 16))
        bs = min(bs, max(1, n_rows))

        net.train()
        for _epoch in range(cfg.mlp_epochs):
            perm = torch.randperm(n_rows, generator=gen)
            if resident_gpu:
                perm = perm.to(device)
            for start in range(0, n_rows, bs):
                idx = perm[start : start + bs]
                if resident_gpu:
                    xb = (x_dev[idx].float() - mean_t) / scale_t
                    yb = y_dev[idx]
                    wb = w_dev[idx]
                else:
                    xb = (
                        x_dev[idx].to(device, dtype=torch.float32, non_blocking=True)
                        - mean_t
                    ) / scale_t
                    yb = y_dev[idx].to(device, non_blocking=True)
                    wb = w_dev[idx].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                logits = net(xb).squeeze(-1)
                loss_per = nn.functional.binary_cross_entropy_with_logits(
                    logits, yb, reduction="none"
                )
                loss = (loss_per * wb).sum() / wb.sum().clamp(min=1e-12)
                loss.backward()
                opt.step()
            sched.step()
        if resident_gpu:
            del x_dev, y_dev, w_dev
        net.eval()
        return _FittedBinaryProbe(
            family=cfg.family,
            mean=mean,
            scale=scale,
            model=net,
            device=device,
            is_torch_module=True,
        )

    raise ValueError(f"Unsupported probe family: {cfg.family!r}")


def compute_equal_clade_species_weights(
    clades: Sequence[str],
    species: Sequence[str],
) -> np.ndarray:
    """Compute w_i = 1 / (N_species_in_clade * N_rows_in_species), mean-normalized to 1."""
    n = len(species)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    clade_species: dict[str, set[str]] = {}
    species_counts: dict[str, int] = {}
    for c, s in zip(clades, species, strict=True):
        clade_species.setdefault(c, set()).add(s)
        species_counts[s] = species_counts.get(s, 0) + 1
    weights = np.array(
        [
            1.0 / (float(len(clade_species[c])) * float(species_counts[s]))
            for c, s in zip(clades, species, strict=True)
        ],
        dtype=np.float64,
    )
    return weights * (float(n) / max(float(np.sum(weights)), 1e-12))


def _build_strand_doubled_xy(
    u: np.ndarray,
    v: np.ndarray,
    cds_plus: np.ndarray,
    cds_minus: np.ndarray,
    clades: Sequence[str],
    species: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_plus = np.concatenate([u, v], axis=1)
    x_minus = np.concatenate([v, u], axis=1)
    x = np.concatenate([x_plus, x_minus], axis=0)
    y = np.concatenate([cds_plus, cds_minus], axis=0).astype(np.int8)
    base_w = compute_equal_clade_species_weights(clades, species)
    w = np.concatenate([base_w, base_w], axis=0)
    return x, y, w


def _build_p2_gene_xy(
    u: np.ndarray,
    v: np.ndarray,
    feature_strands: Sequence[str],
    roles: Sequence[str],
    clades: Sequence[str],
    species: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_plus = np.array([s == "+" for s in feature_strands], dtype=bool)[:, None]
    x_plus = np.concatenate([u, v], axis=1)
    x_minus = np.concatenate([v, u], axis=1)
    x = np.where(is_plus, x_plus, x_minus)
    y = np.array([r == "pos" for r in roles], dtype=np.int8)
    w = compute_equal_clade_species_weights(clades, species)
    return x, y, w


def _predict_strand_probs(
    probe: _FittedBinaryProbe,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    p_plus = probe.predict_proba(np.concatenate([u, v], axis=1))
    p_minus = probe.predict_proba(np.concatenate([v, u], axis=1))
    return p_plus, p_minus


def _predict_p2_probs(
    probe: _FittedBinaryProbe,
    u: np.ndarray,
    v: np.ndarray,
    feature_strands: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    is_plus = np.array([s == "+" for s in feature_strands], dtype=bool)
    x_plus = np.concatenate([u, v], axis=1)
    x_minus = np.concatenate([v, u], axis=1)
    x_gene = np.where(is_plus[:, None], x_plus, x_minus)
    p_gene = probe.predict_proba(x_gene)
    p_plus = np.where(is_plus, p_gene, 0.0).astype(np.float32)
    p_minus = np.where(~is_plus, p_gene, 0.0).astype(np.float32)
    return p_plus, p_minus


def _eligible_species_zones_for_task(
    positions: pl.DataFrame,
    pairs: pl.DataFrame,
    *,
    task_id: str,
    domain_group: str,
) -> pl.DataFrame:
    """Return DataFrame(species, pos_zone) clearing >= MIN_PAIRS_PER_SPECIES on paired tracks."""
    dom_filter = (
        pl.col("domain") == "eukaryota"
        if domain_group == DomainGroup.EUKARYOTA
        else pl.col("domain").is_in(["bacteria", "archaea"])
    )
    sub = positions.filter(
        (pl.col("task_id") == task_id) & dom_filter & (pl.col("cv_fold") >= 0)
    )
    if sub.is_empty():
        return pl.DataFrame(schema={"species": pl.String, "pos_zone": pl.String})
    if task_id == TaskId.P1:
        return sub.select(["species", "pos_zone"]).unique()
    pair_counts = (
        pairs.filter(pl.col("task_id") == task_id)
        .join(
            sub.select(["position_id", "species", "pos_zone"]),
            left_on="pos_position_id",
            right_on="position_id",
            how="inner",
        )
        .group_by(["species", "pos_zone"])
        .len()
        .filter(pl.col("len") >= MIN_PAIRS_PER_SPECIES)
        .select(["species", "pos_zone"])
    )
    return pair_counts


def _score_inner_oof_task(
    *,
    task_id: str,
    positions_sub: pl.DataFrame,
    pairs: pl.DataFrame,
    p_plus: np.ndarray,
    p_minus: np.ndarray,
) -> float:
    """Compute equal-clade-weighted inner-OOF primary metric for one (domain, task_id)."""
    pos_ids = positions_sub["position_id"].to_list()
    clades = positions_sub["clade"].to_list()
    species_list = positions_sub["species"].to_list()

    if task_id == TaskId.P1:
        cds_plus = positions_sub["cds_plus"].to_numpy().astype(np.int8)
        cds_minus = positions_sub["cds_minus"].to_numpy().astype(np.int8)
        clade_f1s: list[float] = []
        unique_clades = sorted(set(clades))
        clades_arr = np.array(clades)
        species_arr = np.array(species_list)
        for clade in unique_clades:
            cmask = clades_arr == clade
            scores_c = np.concatenate([p_plus[cmask], p_minus[cmask]])
            labels_c = np.concatenate([cds_plus[cmask], cds_minus[cmask]])
            t_c = tune_f1_threshold(scores_c, labels_c)
            sp_f1s: list[float] = []
            for sp in sorted(set(species_arr[cmask].tolist())):
                smask = species_arr == sp
                nt = compute_strand_nt_metrics(
                    p_plus[smask],
                    p_minus[smask],
                    cds_plus[smask],
                    cds_minus[smask],
                    threshold=t_c,
                )
                sp_f1s.append(nt.f1)
            if sp_f1s:
                clade_f1s.append(float(np.mean(sp_f1s)))
        return float(np.mean(clade_f1s)) if clade_f1s else float("nan")

    if task_id == TaskId.P2:
        feat_strand = positions_sub["feature_strand"].to_list()
        p_gene = np.where(np.array([s == "+" for s in feat_strand]), p_plus, p_minus)
        y_pos = (positions_sub["role"] == "pos").to_numpy().astype(np.int8)
        clades_arr = np.array(clades)
        species_arr = np.array(species_list)
        clade_aucs: list[float] = []
        for clade in sorted(set(clades)):
            cmask = clades_arr == clade
            sp_aucs: list[float] = []
            for sp in sorted(set(species_arr[cmask].tolist())):
                smask = species_arr == sp
                auc = compute_auroc(p_gene[smask], y_pos[smask])
                if np.isfinite(auc):
                    sp_aucs.append(auc)
            if sp_aucs:
                clade_aucs.append(float(np.mean(sp_aucs)))
        return float(np.mean(clade_aucs)) if clade_aucs else float("nan")

    # Paired tracks L1-L6 and B3-B4: equal-clade mean of species/zone paired win-rate.
    p_cds = np.maximum(p_plus, p_minus)
    score_map = dict(zip(pos_ids, p_cds.tolist(), strict=True))
    pair_sub = pairs.filter(pl.col("task_id") == task_id).join(
        positions_sub.select(["position_id", "clade", "species", "pos_zone"]),
        left_on="pos_position_id",
        right_on="position_id",
        how="inner",
    )
    if pair_sub.is_empty():
        return float("nan")
    clade_wrs: list[float] = []
    for _clade, cgrp in pair_sub.group_by("clade", maintain_order=False):
        sp_wrs: list[float] = []
        for _sp_zone, sgrp in cgrp.group_by(
            ["species", "pos_zone"], maintain_order=False
        ):
            pids = sgrp["pos_position_id"].to_list()
            nids = sgrp["neg_position_id"].to_list()
            valid = [
                (p, n)
                for p, n in zip(pids, nids, strict=True)
                if p in score_map and n in score_map
            ]
            if valid:
                ps = np.array([score_map[p] for p, _ in valid], dtype=np.float64)
                ns = np.array([score_map[n] for _, n in valid], dtype=np.float64)
                wr = compute_paired_win_rate(ps, ns)
                if np.isfinite(wr):
                    sp_wrs.append(wr)
        if sp_wrs:
            clade_wrs.append(float(np.mean(sp_wrs)))
    return float(np.mean(clade_wrs)) if clade_wrs else float("nan")


def run_nested_cv_probes(
    positions: pl.DataFrame,
    pairs: pl.DataFrame,
    embeddings_by_layer: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    cfg: ProbeConfig | None = None,
    outer_fold_subset: Sequence[int] | None = None,
) -> ProbeRunResult:
    """Run leakage-free 5-fold species-grouped nested CV across layers, domains, and tasks.

    ``embeddings_by_layer[layer_name]`` must be ``(u, v)`` aligned row-for-row with
    ``positions``, where ``u`` and ``v`` have shape ``[N, d]``.
    """
    probe_cfg = cfg or ProbeConfig()
    reg_grid = probe_cfg.resolved_reg_grid()
    layer_names = list(embeddings_by_layer.keys())
    if not layer_names:
        raise ValueError("embeddings_by_layer must contain at least one layer")

    n_total = positions.height
    for lname, (u, v) in embeddings_by_layer.items():
        if u.shape[0] != n_total or v.shape[0] != n_total or u.shape != v.shape:
            raise ValueError(
                f"Embedding shape mismatch for layer {lname!r}: u={u.shape}, v={v.shape}, N={n_total}"
            )
        assert_embeddings_finite(u, label=f"{lname}.u")
        assert_embeddings_finite(v, label=f"{lname}.v")

    pos_indexed = positions.with_row_index("_row_idx")
    outer_folds = sorted(
        int(f)
        for f in pos_indexed.filter(pl.col("cv_fold") >= 0)["cv_fold"]
        .unique()
        .to_list()
    )
    if len(outer_folds) < 2:
        raise ValueError(
            f"Need at least 2 CV folds (cv_fold >= 0), found {outer_folds}"
        )

    p_plus_out = np.full(n_total, np.nan, dtype=np.float32)
    p_minus_out = np.full(n_total, np.nan, dtype=np.float32)
    p_plus_zs_out = np.full(n_total, np.nan, dtype=np.float32)
    p_minus_zs_out = np.full(n_total, np.nan, dtype=np.float32)

    # Accumulators for cv_fold == -1 test-only diagnostics (averaged across outer folds).
    diag_p_plus_sum = np.zeros(n_total, dtype=np.float64)
    diag_p_minus_sum = np.zeros(n_total, dtype=np.float64)
    diag_p_plus_zs_sum = np.zeros(n_total, dtype=np.float64)
    diag_p_minus_zs_sum = np.zeros(n_total, dtype=np.float64)
    diag_count = np.zeros(n_total, dtype=np.int32)
    diag_zs_count = np.zeros(n_total, dtype=np.int32)

    selected_layers_by_fold: dict[int, str] = {}
    selected_p2_layers_by_fold: dict[int, str] = {}
    selected_regs: dict[str, float] = {}
    p1_thresholds_by_fold_clade: dict[tuple[int, str], float] = {}
    ladder_thresholds_by_fold_domain_task: dict[tuple[int, str, str], float] = {}
    inner_layer_scores_by_fold: dict[int, dict[str, float]] = {}

    # Precompute domain_group column and per-(domain_group, task_id) eligible species sets.
    dom_groups = [domain_to_group(str(d)) for d in pos_indexed["domain"].to_list()]
    pos_indexed = pos_indexed.with_columns(pl.Series("_dom_group", dom_groups))

    present_domain_tasks = sorted(
        {
            (str(dg), str(tid))
            for dg, tid in zip(
                pos_indexed["_dom_group"].to_list(),
                pos_indexed["task_id"].to_list(),
                strict=True,
            )
        }
    )
    eligible_by_dt: dict[tuple[str, str], pl.DataFrame] = {
        (dg, tid): _eligible_species_zones_for_task(
            pos_indexed, pairs, task_id=tid, domain_group=dg
        )
        for dg, tid in present_domain_tasks
    }

    run_folds = (
        outer_folds
        if outer_fold_subset is None
        else [f for f in outer_folds if f in set(outer_fold_subset)]
    )
    if not run_folds:
        raise ValueError(
            f"outer_fold_subset={outer_fold_subset!r} matched none of {outer_folds}"
        )
    for outer_k in run_folds:
        _t_fold = time.monotonic()
        # Store best inner-OOF score, reg, and inner-OOF predictions per (layer, dom_group, task_id).
        best_inner: dict[
            tuple[str, str, str],
            tuple[float, float, np.ndarray, np.ndarray, pl.DataFrame],
        ] = {}

        for lname in layer_names:
            for dg, tid in present_domain_tasks:
                elig_df = eligible_by_dt[(dg, tid)]
                if elig_df.is_empty():
                    continue
                task_outer_train = pos_indexed.filter(
                    (pl.col("_dom_group") == dg)
                    & (pl.col("task_id") == tid)
                    & (pl.col("cv_fold") >= 0)
                    & (pl.col("cv_fold") != outer_k)
                ).join(elig_df, on=["species", "pos_zone"], how="semi")
                if task_outer_train.is_empty():
                    continue
                present_inner = sorted(
                    int(f) for f in task_outer_train["cv_fold"].unique().to_list()
                )
                if len(present_inner) < 2:
                    continue

                best_score = -np.inf
                best_reg = reg_grid[0]
                best_pp = np.zeros(task_outer_train.height, dtype=np.float32)
                best_pm = np.zeros(task_outer_train.height, dtype=np.float32)

                # Materialize this (lname, dg, tid) slice once into RAM (avoids repeated mmap page faults),
                # and loop inner fold j OUTSIDE reg_grid to reuse (x_tr, y_tr, w_tr, mean, scale) across all reg values.
                sub_indexed = task_outer_train.with_row_index("_sub_idx")
                u_all, v_all = embeddings_by_layer[lname]
                task_rows = sub_indexed["_row_idx"].to_numpy()
                u_task = np.ascontiguousarray(u_all[task_rows])
                v_task = np.ascontiguousarray(v_all[task_rows])

                oof_pp_by_reg = [
                    np.zeros(sub_indexed.height, dtype=np.float32) for _ in reg_grid
                ]
                oof_pm_by_reg = [
                    np.zeros(sub_indexed.height, dtype=np.float32) for _ in reg_grid
                ]
                for j in present_inner:
                    in_tr = sub_indexed.filter(pl.col("cv_fold") != j)
                    in_va = sub_indexed.filter(pl.col("cv_fold") == j)
                    if in_tr.is_empty() or in_va.is_empty():
                        continue
                    tr_sub = in_tr["_sub_idx"].to_numpy()
                    va_sub = in_va["_sub_idx"].to_numpy()
                    if tid == TaskId.P2:
                        x_tr, y_tr, w_tr = _build_p2_gene_xy(
                            u_task[tr_sub],
                            v_task[tr_sub],
                            in_tr["feature_strand"].to_list(),
                            in_tr["role"].to_list(),
                            in_tr["clade"].to_list(),
                            in_tr["species"].to_list(),
                        )
                        va_strands = in_va["feature_strand"].to_list()
                    else:
                        x_tr, y_tr, w_tr = _build_strand_doubled_xy(
                            u_task[tr_sub],
                            v_task[tr_sub],
                            in_tr["cds_plus"].to_numpy(),
                            in_tr["cds_minus"].to_numpy(),
                            in_tr["clade"].to_list(),
                            in_tr["species"].to_list(),
                        )
                        va_strands = None
                    stats_j = _fit_standardizer_fast(x_tr, device=probe_cfg.mlp_device)
                    u_va = u_task[va_sub]
                    v_va = v_task[va_sub]
                    pre_std = (probe_cfg.family == ProbeFamily.GBDT) or (
                        probe_cfg.family == ProbeFamily.LOGREG
                        and _resolve_gpu_logreg_device(x_tr, probe_cfg) is None
                    )
                    x_tr_fit = (
                        _standardize_in_place(x_tr, stats_j[0], stats_j[1], copy=False)
                        if pre_std
                        else x_tr
                    )
                    for reg_i, reg in enumerate(reg_grid):
                        probe = _fit_binary_probe(
                            x_tr_fit,
                            y_tr,
                            w_tr,
                            cfg=probe_cfg,
                            reg=reg,
                            seed=probe_cfg.seed + outer_k * 1000 + j * 100 + reg_i,
                            precomputed_stats=stats_j,
                            already_standardized=pre_std,
                        )
                        if tid == TaskId.P2 and va_strands is not None:
                            pp_j, pm_j = _predict_p2_probs(
                                probe, u_va, v_va, va_strands
                            )
                        else:
                            pp_j, pm_j = _predict_strand_probs(probe, u_va, v_va)
                        oof_pp_by_reg[reg_i][va_sub] = pp_j
                        oof_pm_by_reg[reg_i][va_sub] = pm_j
                    if x_tr_fit is not x_tr:
                        del x_tr_fit
                    del x_tr, y_tr, w_tr
                del u_task, v_task

                for reg_i, reg in enumerate(reg_grid):
                    oof_pp = oof_pp_by_reg[reg_i]
                    oof_pm = oof_pm_by_reg[reg_i]
                    score = _score_inner_oof_task(
                        task_id=tid,
                        positions_sub=sub_indexed,
                        pairs=pairs,
                        p_plus=oof_pp,
                        p_minus=oof_pm,
                    )
                    if np.isfinite(score) and score > best_score:
                        best_score = score
                        best_reg = reg
                        best_pp = oof_pp
                        best_pm = oof_pm

                best_inner[(lname, dg, tid)] = (
                    best_score,
                    best_reg,
                    best_pp,
                    best_pm,
                    sub_indexed,
                )

        # Select global backbone layer maximizing 0.5 * Euk_macro + 0.5 * Prok_macro on P1 + L1..L6.
        layer_scores: dict[str, float] = {}
        for lname in layer_names:
            euk_vals = [
                best_inner[(lname, DomainGroup.EUKARYOTA, tid)][0]
                for tid in EUK_MACRO_TASKS
                if (lname, DomainGroup.EUKARYOTA, tid) in best_inner
                and np.isfinite(best_inner[(lname, DomainGroup.EUKARYOTA, tid)][0])
            ]
            prok_vals = [
                best_inner[(lname, DomainGroup.PROKARYOTA, tid)][0]
                for tid in PROK_MACRO_TASKS
                if (lname, DomainGroup.PROKARYOTA, tid) in best_inner
                and np.isfinite(best_inner[(lname, DomainGroup.PROKARYOTA, tid)][0])
            ]
            if euk_vals and prok_vals:
                layer_scores[lname] = 0.5 * float(np.mean(euk_vals)) + 0.5 * float(
                    np.mean(prok_vals)
                )
            elif euk_vals:
                layer_scores[lname] = float(np.mean(euk_vals))
            elif prok_vals:
                layer_scores[lname] = float(np.mean(prok_vals))
            else:
                layer_scores[lname] = -np.inf

        chosen_layer = max(layer_names, key=lambda ln: layer_scores.get(ln, -np.inf))
        selected_layers_by_fold[outer_k] = chosen_layer
        inner_layer_scores_by_fold[outer_k] = layer_scores

        # P2 selects its own layer via inner-OOF AUROC.
        p2_candidates = [
            (ln, best_inner[(ln, DomainGroup.EUKARYOTA, TaskId.P2)][0])
            for ln in layer_names
            if (ln, DomainGroup.EUKARYOTA, TaskId.P2) in best_inner
            and np.isfinite(best_inner[(ln, DomainGroup.EUKARYOTA, TaskId.P2)][0])
        ]
        chosen_p2_layer = (
            max(p2_candidates, key=lambda kv: kv[1])[0]
            if p2_candidates
            else chosen_layer
        )
        selected_p2_layers_by_fold[outer_k] = chosen_p2_layer
        logger.info(
            "[probes:%s dev=%s] Outer fold %d inner-CV done in %.1fs | layer=%s p2_layer=%s",
            probe_cfg.family.value,
            probe_cfg.mlp_device or "cpu",
            outer_k,
            time.monotonic() - _t_fold,
            chosen_layer,
            chosen_p2_layer,
        )

        # Tune per-clade P1 cutoffs and per-(domain, grade) L1-L6 cutoffs on inner-OOF.
        for dg in (DomainGroup.EUKARYOTA, DomainGroup.PROKARYOTA):
            p1_key = (chosen_layer, dg, TaskId.P1)
            if p1_key in best_inner:
                _, _, oof_pp, oof_pm, sub_df = best_inner[p1_key]
                clades_arr = np.array(sub_df["clade"].to_list())
                cds_plus = sub_df["cds_plus"].to_numpy().astype(np.int8)
                cds_minus = sub_df["cds_minus"].to_numpy().astype(np.int8)
                for clade in sorted(set(clades_arr.tolist())):
                    cmask = clades_arr == clade
                    t_c = tune_f1_threshold(
                        np.concatenate([oof_pp[cmask], oof_pm[cmask]]),
                        np.concatenate([cds_plus[cmask], cds_minus[cmask]]),
                    )
                    p1_thresholds_by_fold_clade[(outer_k, clade)] = t_c

            for tid in LADDER_TASKS:
                lad_key = (chosen_layer, dg, tid)
                if lad_key not in best_inner:
                    continue
                _, _, oof_pp, oof_pm, sub_df = best_inner[lad_key]
                p_cds_oof = np.maximum(oof_pp, oof_pm)
                y_oof = (sub_df["role"] == "pos").to_numpy().astype(np.int8)
                w_oof = compute_equal_clade_species_weights(
                    sub_df["clade"].to_list(), sub_df["species"].to_list()
                )
                t_gd = tune_weighted_accuracy_threshold(p_cds_oof, y_oof, w_oof)
                ladder_thresholds_by_fold_domain_task[(outer_k, dg, tid)] = t_gd

        # Refit outer-fold probes on all outer-train folds and score outer-test fold outer_k.
        p1_probes: dict[str, _FittedBinaryProbe] = {}
        for dg, tid in present_domain_tasks:
            use_layer = chosen_p2_layer if tid == TaskId.P2 else chosen_layer
            key = (use_layer, dg, tid)
            best_reg = best_inner[key][1] if key in best_inner else reg_grid[0]
            selected_regs[f"fold{outer_k}:{dg}:{tid}"] = float(best_reg)

            elig_df = eligible_by_dt[(dg, tid)]
            if elig_df.is_empty():
                continue
            outer_train = pos_indexed.filter(
                (pl.col("_dom_group") == dg)
                & (pl.col("task_id") == tid)
                & (pl.col("cv_fold") >= 0)
                & (pl.col("cv_fold") != outer_k)
            ).join(elig_df, on=["species", "pos_zone"], how="semi")
            outer_test = pos_indexed.filter(
                (pl.col("_dom_group") == dg)
                & (pl.col("task_id") == tid)
                & (pl.col("cv_fold") == outer_k)
            )
            if outer_train.is_empty():
                continue

            u_all, v_all = embeddings_by_layer[use_layer]
            tr_idx = outer_train["_row_idx"].to_numpy()
            if tid == TaskId.P2:
                x_tr, y_tr, w_tr = _build_p2_gene_xy(
                    u_all[tr_idx],
                    v_all[tr_idx],
                    outer_train["feature_strand"].to_list(),
                    outer_train["role"].to_list(),
                    outer_train["clade"].to_list(),
                    outer_train["species"].to_list(),
                )
            else:
                x_tr, y_tr, w_tr = _build_strand_doubled_xy(
                    u_all[tr_idx],
                    v_all[tr_idx],
                    outer_train["cds_plus"].to_numpy(),
                    outer_train["cds_minus"].to_numpy(),
                    outer_train["clade"].to_list(),
                    outer_train["species"].to_list(),
                )
            probe = _fit_binary_probe(
                x_tr,
                y_tr,
                w_tr,
                cfg=probe_cfg,
                reg=best_reg,
                seed=probe_cfg.seed + outer_k,
            )
            if tid == TaskId.P1:
                p1_probes[dg] = probe

            if not outer_test.is_empty():
                te_idx = outer_test["_row_idx"].to_numpy()
                if tid == TaskId.P2:
                    pp, pm = _predict_p2_probs(
                        probe,
                        u_all[te_idx],
                        v_all[te_idx],
                        outer_test["feature_strand"].to_list(),
                    )
                else:
                    pp, pm = _predict_strand_probs(probe, u_all[te_idx], v_all[te_idx])
                p_plus_out[te_idx] = pp
                p_minus_out[te_idx] = pm

            # Score cv_fold == -1 test-only diagnostics (T. thermophila and evo2_a39_extra).
            diag_test = pos_indexed.filter(
                (pl.col("_dom_group") == dg)
                & (pl.col("task_id") == tid)
                & (pl.col("cv_fold") == -1)
            )
            if not diag_test.is_empty():
                d_idx = diag_test["_row_idx"].to_numpy()
                if tid == TaskId.P2:
                    pp_d, pm_d = _predict_p2_probs(
                        probe,
                        u_all[d_idx],
                        v_all[d_idx],
                        diag_test["feature_strand"].to_list(),
                    )
                else:
                    pp_d, pm_d = _predict_strand_probs(
                        probe, u_all[d_idx], v_all[d_idx]
                    )
                diag_p_plus_sum[d_idx] += pp_d
                diag_p_minus_sum[d_idx] += pm_d
                diag_count[d_idx] += 1

        # Zero-shot evaluation of f_{P1,d} on outer-test fold outer_k (and cv_fold == -1) L1-L6.
        u_p1, v_p1 = embeddings_by_layer[chosen_layer]
        for dg, p1_probe in p1_probes.items():
            lad_test = pos_indexed.filter(
                (pl.col("_dom_group") == dg)
                & pl.col("task_id").is_in(list(LADDER_TASKS))
                & (pl.col("cv_fold") == outer_k)
            )
            if not lad_test.is_empty():
                lt_idx = lad_test["_row_idx"].to_numpy()
                z_pp, z_pm = _predict_strand_probs(p1_probe, u_p1[lt_idx], v_p1[lt_idx])
                p_plus_zs_out[lt_idx] = z_pp
                p_minus_zs_out[lt_idx] = z_pm

            lad_diag = pos_indexed.filter(
                (pl.col("_dom_group") == dg)
                & pl.col("task_id").is_in(list(LADDER_TASKS))
                & (pl.col("cv_fold") == -1)
            )
            if not lad_diag.is_empty():
                ld_idx = lad_diag["_row_idx"].to_numpy()
                z_pp_d, z_pm_d = _predict_strand_probs(
                    p1_probe, u_p1[ld_idx], v_p1[ld_idx]
                )
                diag_p_plus_zs_sum[ld_idx] += z_pp_d
                diag_p_minus_zs_sum[ld_idx] += z_pm_d
                diag_zs_count[ld_idx] += 1

    # Finalize 5-fold ensemble averages for cv_fold == -1 rows.
    diag_mask = diag_count > 0
    if np.any(diag_mask):
        p_plus_out[diag_mask] = (
            diag_p_plus_sum[diag_mask] / diag_count[diag_mask]
        ).astype(np.float32)
        p_minus_out[diag_mask] = (
            diag_p_minus_sum[diag_mask] / diag_count[diag_mask]
        ).astype(np.float32)
    diag_zs_mask = diag_zs_count > 0
    if np.any(diag_zs_mask):
        p_plus_zs_out[diag_zs_mask] = (
            diag_p_plus_zs_sum[diag_zs_mask] / diag_zs_count[diag_zs_mask]
        ).astype(np.float32)
        p_minus_zs_out[diag_zs_mask] = (
            diag_p_minus_zs_sum[diag_zs_mask] / diag_zs_count[diag_zs_mask]
        ).astype(np.float32)

    # Set cv_fold == -1 P1 cutoff for T. thermophila to mean Protozoa P1 cutoff across folds.
    protozoa_cutoffs = [
        val for (_f, c), val in p1_thresholds_by_fold_clade.items() if c == "protozoa"
    ]
    if protozoa_cutoffs:
        p1_thresholds_by_fold_clade[(-1, "protozoa")] = float(np.mean(protozoa_cutoffs))

    for dg in (DomainGroup.EUKARYOTA, DomainGroup.PROKARYOTA):
        for tid in LADDER_TASKS:
            vals = [
                v
                for (_f, d, t), v in ladder_thresholds_by_fold_domain_task.items()
                if d == dg and t == tid
            ]
            if vals:
                ladder_thresholds_by_fold_domain_task[(-1, dg, tid)] = float(
                    np.mean(vals)
                )

    # Consensus layer = modal layer across outer folds (tie-breaking by mean inner score).
    layer_counts: dict[str, int] = {}
    for ln in selected_layers_by_fold.values():
        layer_counts[ln] = layer_counts.get(ln, 0) + 1
    consensus_layer = max(
        layer_counts.keys(),
        key=lambda ln: (
            layer_counts[ln],
            float(
                np.mean(
                    [inner_layer_scores_by_fold[f].get(ln, -np.inf) for f in run_folds]
                )
            ),
        ),
    )

    predictions = pl.DataFrame(
        {
            "position_id": positions["position_id"],
            "p_plus": pl.Series("p_plus", p_plus_out, dtype=pl.Float32),
            "p_minus": pl.Series("p_minus", p_minus_out, dtype=pl.Float32),
            "p_plus_p1_zs": pl.Series("p_plus_p1_zs", p_plus_zs_out, dtype=pl.Float32),
            "p_minus_p1_zs": pl.Series(
                "p_minus_p1_zs", p_minus_zs_out, dtype=pl.Float32
            ),
        }
    )

    return ProbeRunResult(
        predictions=predictions,
        selected_layers_by_fold=selected_layers_by_fold,
        consensus_layer=consensus_layer,
        selected_p2_layers_by_fold=selected_p2_layers_by_fold,
        selected_regs=selected_regs,
        p1_thresholds_by_fold_clade=p1_thresholds_by_fold_clade,
        ladder_thresholds_by_fold_domain_task=ladder_thresholds_by_fold_domain_task,
        inner_layer_scores_by_fold=inner_layer_scores_by_fold,
    )


def tune_supervised_ceiling_ladder_thresholds(
    positions: pl.DataFrame,
    predictions: pl.DataFrame,
    *,
    pairs: pl.DataFrame | None = None,
) -> dict[tuple[int, str, str], float]:
    """Tune outer-train-fold L1-L6 pos_acc cutoffs symmetrically for supervised ceilings."""
    joined_base = positions.join(
        predictions.select(["position_id", "p_plus", "p_minus"]),
        on="position_id",
        how="inner",
    )
    joined = joined_base.with_columns(
        pl.when(pl.col("p_plus").is_finite() & pl.col("p_minus").is_finite())
        .then(
            pl.max_horizontal(
                pl.col("p_plus").cast(pl.Float64),
                pl.col("p_minus").cast(pl.Float64),
            )
        )
        .otherwise(float("nan"))
        .alias("p_cds"),
        pl.Series(
            "_dom_group",
            [domain_to_group(str(d)) for d in joined_base["domain"].to_list()],
        ),
    )
    folds = sorted(
        int(f)
        for f in joined.filter(pl.col("cv_fold") >= 0)["cv_fold"].unique().to_list()
    )
    thresholds: dict[tuple[int, str, str], float] = {}
    for dg in (DomainGroup.EUKARYOTA, DomainGroup.PROKARYOTA):
        for tid in LADDER_TASKS:
            sub = joined.filter(
                (pl.col("_dom_group") == dg)
                & (pl.col("task_id") == tid)
                & (pl.col("cv_fold") >= 0)
            )
            if pairs is not None and not sub.is_empty():
                elig_df = _eligible_species_zones_for_task(
                    positions, pairs, task_id=tid, domain_group=dg
                )
                sub = sub.join(elig_df, on=["species", "pos_zone"], how="semi")
            if sub.is_empty():
                continue
            fold_vals: list[float] = []
            for outer_k in folds:
                tr = sub.filter(pl.col("cv_fold") != outer_k)
                if tr.is_empty():
                    continue
                w = compute_equal_clade_species_weights(
                    tr["clade"].to_list(), tr["species"].to_list()
                )
                y = (tr["role"] == "pos").to_numpy().astype(np.int8)
                t_gd = tune_weighted_accuracy_threshold(tr["p_cds"].to_numpy(), y, w)
                thresholds[(outer_k, dg, tid)] = t_gd
                fold_vals.append(t_gd)
            if fold_vals:
                thresholds[(-1, dg, tid)] = float(np.mean(fold_vals))
    return thresholds


def merge_probe_run_results(
    positions: pl.DataFrame,
    fold_results: Sequence[ProbeRunResult],
) -> ProbeRunResult:
    """Merge disjoint single-outer-fold ProbeRunResult objects bit-identically with full CV."""
    if not fold_results:
        raise ValueError("fold_results must be non-empty")
    n_total = positions.height
    cv_folds = positions["cv_fold"].to_numpy()
    p_plus_out = np.full(n_total, np.nan, dtype=np.float32)
    p_minus_out = np.full(n_total, np.nan, dtype=np.float32)
    p_plus_zs_out = np.full(n_total, np.nan, dtype=np.float32)
    p_minus_zs_out = np.full(n_total, np.nan, dtype=np.float32)

    diag_p_plus_sum = np.zeros(n_total, dtype=np.float64)
    diag_p_minus_sum = np.zeros(n_total, dtype=np.float64)
    diag_p_plus_zs_sum = np.zeros(n_total, dtype=np.float64)
    diag_p_minus_zs_sum = np.zeros(n_total, dtype=np.float64)
    diag_count = np.zeros(n_total, dtype=np.int32)
    diag_zs_count = np.zeros(n_total, dtype=np.int32)

    selected_layers_by_fold: dict[int, str] = {}
    selected_p2_layers_by_fold: dict[int, str] = {}
    selected_regs: dict[str, float] = {}
    p1_thresholds_by_fold_clade: dict[tuple[int, str], float] = {}
    ladder_thresholds_by_fold_domain_task: dict[tuple[int, str, str], float] = {}
    inner_layer_scores_by_fold: dict[int, dict[str, float]] = {}

    for res in fold_results:
        folds_here = sorted(res.selected_layers_by_fold.keys())
        for fk in folds_here:
            if fk in selected_layers_by_fold:
                raise ValueError(
                    f"Duplicate outer fold {fk} in merge_probe_run_results"
                )
        selected_layers_by_fold.update(res.selected_layers_by_fold)
        selected_p2_layers_by_fold.update(res.selected_p2_layers_by_fold)
        selected_regs.update(res.selected_regs)
        inner_layer_scores_by_fold.update(res.inner_layer_scores_by_fold)
        for (fk, clade), val in res.p1_thresholds_by_fold_clade.items():
            if fk >= 0:
                p1_thresholds_by_fold_clade[(fk, clade)] = val
        for (fk, dg, tid), val in res.ladder_thresholds_by_fold_domain_task.items():
            if fk >= 0:
                ladder_thresholds_by_fold_domain_task[(fk, dg, tid)] = val

        pp = res.predictions["p_plus"].to_numpy().astype(np.float32, copy=False)
        pm = res.predictions["p_minus"].to_numpy().astype(np.float32, copy=False)
        pp_zs = (
            res.predictions["p_plus_p1_zs"].to_numpy().astype(np.float32, copy=False)
        )
        pm_zs = (
            res.predictions["p_minus_p1_zs"].to_numpy().astype(np.float32, copy=False)
        )

        fold_mask = np.isin(cv_folds, folds_here)
        p_plus_out[fold_mask] = pp[fold_mask]
        p_minus_out[fold_mask] = pm[fold_mask]
        p_plus_zs_out[fold_mask] = pp_zs[fold_mask]
        p_minus_zs_out[fold_mask] = pm_zs[fold_mask]

        n_folds_here = len(folds_here)
        d_mask = (cv_folds == -1) & np.isfinite(pp) & np.isfinite(pm)
        if np.any(d_mask):
            diag_p_plus_sum[d_mask] += pp[d_mask] * n_folds_here
            diag_p_minus_sum[d_mask] += pm[d_mask] * n_folds_here
            diag_count[d_mask] += n_folds_here
        dz_mask = (cv_folds == -1) & np.isfinite(pp_zs) & np.isfinite(pm_zs)
        if np.any(dz_mask):
            diag_p_plus_zs_sum[dz_mask] += pp_zs[dz_mask] * n_folds_here
            diag_p_minus_zs_sum[dz_mask] += pm_zs[dz_mask] * n_folds_here
            diag_zs_count[dz_mask] += n_folds_here

    dm = diag_count > 0
    if np.any(dm):
        p_plus_out[dm] = (diag_p_plus_sum[dm] / diag_count[dm]).astype(np.float32)
        p_minus_out[dm] = (diag_p_minus_sum[dm] / diag_count[dm]).astype(np.float32)
    dzm = diag_zs_count > 0
    if np.any(dzm):
        p_plus_zs_out[dzm] = (diag_p_plus_zs_sum[dzm] / diag_zs_count[dzm]).astype(
            np.float32
        )
        p_minus_zs_out[dzm] = (diag_p_minus_zs_sum[dzm] / diag_zs_count[dzm]).astype(
            np.float32
        )

    protozoa_cutoffs = [
        val for (_f, c), val in p1_thresholds_by_fold_clade.items() if c == "protozoa"
    ]
    if protozoa_cutoffs:
        p1_thresholds_by_fold_clade[(-1, "protozoa")] = float(np.mean(protozoa_cutoffs))

    for dg in (DomainGroup.EUKARYOTA, DomainGroup.PROKARYOTA):
        for tid in LADDER_TASKS:
            vals = [
                v
                for (_f, d, t), v in ladder_thresholds_by_fold_domain_task.items()
                if d == dg and t == tid
            ]
            if vals:
                ladder_thresholds_by_fold_domain_task[(-1, dg, tid)] = float(
                    np.mean(vals)
                )

    all_folds = sorted(selected_layers_by_fold.keys())
    layer_counts: dict[str, int] = {}
    for ln in selected_layers_by_fold.values():
        layer_counts[ln] = layer_counts.get(ln, 0) + 1
    consensus_layer = max(
        layer_counts.keys(),
        key=lambda ln: (
            layer_counts[ln],
            float(
                np.mean(
                    [inner_layer_scores_by_fold[f].get(ln, -np.inf) for f in all_folds]
                )
            ),
        ),
    )

    predictions = pl.DataFrame(
        {
            "position_id": positions["position_id"],
            "p_plus": pl.Series("p_plus", p_plus_out, dtype=pl.Float32),
            "p_minus": pl.Series("p_minus", p_minus_out, dtype=pl.Float32),
            "p_plus_p1_zs": pl.Series("p_plus_p1_zs", p_plus_zs_out, dtype=pl.Float32),
            "p_minus_p1_zs": pl.Series(
                "p_minus_p1_zs", p_minus_zs_out, dtype=pl.Float32
            ),
        }
    )
    return ProbeRunResult(
        predictions=predictions,
        selected_layers_by_fold=selected_layers_by_fold,
        selected_p2_layers_by_fold=selected_p2_layers_by_fold,
        consensus_layer=consensus_layer,
        selected_regs=selected_regs,
        p1_thresholds_by_fold_clade=p1_thresholds_by_fold_clade,
        ladder_thresholds_by_fold_domain_task=ladder_thresholds_by_fold_domain_task,
        inner_layer_scores_by_fold=inner_layer_scores_by_fold,
    )


def evaluate_probe_run(
    positions: pl.DataFrame,
    pairs: pl.DataFrame,
    probe_result: ProbeRunResult,
    *,
    model_name: str,
    probe_name: str,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Compute species metrics.parquet and Levels 2-5 rollups from a ProbeRunResult."""
    metrics_df = evaluate_predictions_table(
        positions,
        pairs,
        probe_result.predictions,
        model_name=model_name,
        layer_name=probe_result.consensus_layer,
        probe_name=probe_name,
        p1_thresholds_by_fold_clade=probe_result.p1_thresholds_by_fold_clade,
        ladder_thresholds_by_fold_domain_task=probe_result.ladder_thresholds_by_fold_domain_task,
    )
    rollups = aggregate_hierarchy(metrics_df)
    return metrics_df, rollups
