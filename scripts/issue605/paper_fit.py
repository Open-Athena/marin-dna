"""Verbatim fit functions from marin-dna-paper at 0520a453a9a046cd045670ea4f42112d6cf2440e, src/plot.py."""
import warnings
from pathlib import Path

import numpy as np


def _fit_kaplan_law(
    params: np.ndarray, losses: np.ndarray, report_path: Path
) -> tuple[float, float, float]:
    """Fit L(N) = A * N^(-alpha) + L_inf via nonlinear least squares.

    Returns (A, alpha, L_inf). L_inf is the irreducible-loss asymptote.

    Raises RuntimeError if the optimizer did not converge, if any scipy warning
    fires during the call, if the parameter covariance is non-finite (parameters
    unidentifiable), or if any fit parameter lands within `bound_tol_frac` of a
    bound (which would indicate the bound is binding rather than the data
    determining the parameter).
    """

    def kaplan(N, A, alpha, L_inf):
        return A * N ** (-alpha) + L_inf

    from scipy.optimize import curve_fit  # Slow to import; only this fit needs it.

    L_min = float(np.min(losses))
    L_inf0 = max(0.0, L_min - 0.1)
    alpha0 = 0.1
    N_med = float(np.median(params))
    A0 = max((float(np.median(losses)) - L_inf0) * (N_med**alpha0), 1.0)

    lower = np.array([0.0, 0.0, 0.0])
    upper = np.array([np.inf, 5.0, L_min])
    names = ("A", "alpha", "L_inf")

    with warnings.catch_warnings():
        # Treat any scipy/numpy warning during the fit (covariance estimation,
        # convergence, divide-by-zero, etc.) as a hard failure.
        warnings.simplefilter("error")
        popt, pcov, infodict, mesg, ier = curve_fit(
            kaplan,
            params,
            losses,
            p0=[A0, alpha0, L_inf0],
            bounds=(lower, upper),
            maxfev=10000,
            full_output=True,
        )

    # ier ∈ {1, 2, 3, 4} indicates a successful termination of the underlying
    # least-squares algorithm; everything else (0, 5, ...) is a non-convergence.
    if ier not in (1, 2, 3, 4):
        raise RuntimeError(f"Kaplan fit did not converge: ier={ier}, mesg={mesg!r}")

    if not np.all(np.isfinite(pcov)):
        raise RuntimeError(
            f"Kaplan fit covariance is non-finite (parameters unidentifiable): pcov={pcov!r}"
        )

    # Reject fits where any parameter is glued to a bound. For finite bounds use a
    # fraction of the bound interval; for the semi-infinite A upper bound use a
    # fraction of the parameter scale.
    bound_tol_frac = 0.01
    for val, lo, hi, name in zip(popt, lower, upper, names, strict=True):
        scale = (hi - lo) if np.isfinite(hi) else max(abs(val), 1.0)
        margin = bound_tol_frac * scale
        if val - lo < margin or (np.isfinite(hi) and hi - val < margin):
            raise RuntimeError(
                f"Kaplan fit parameter {name}={val:.6g} is at bound "
                f"(lo={lo}, hi={hi}, margin={margin:.3g})"
            )

    A_fit, alpha_fit, L_inf_fit = float(popt[0]), float(popt[1]), float(popt[2])
    _write_kaplan_fit_report(
        params,
        losses,
        A_fit,
        alpha_fit,
        L_inf_fit,
        pcov,
        lower,
        upper,
        names,
        report_path,
    )
    return A_fit, alpha_fit, L_inf_fit


def _write_kaplan_fit_report(
    params: np.ndarray,
    losses: np.ndarray,
    A: float,
    alpha: float,
    L_inf: float,
    pcov: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    names: tuple[str, ...],
    report_path: Path,
) -> None:
    """Write Kaplan fit parameters, bounds, std-errs, and residual stats to a report file."""
    pred = A * params ** (-alpha) + L_inf
    resid = losses - pred
    rmse = float(np.sqrt(np.mean(resid**2)))
    max_abs = float(np.max(np.abs(resid)))
    perr = np.sqrt(np.diag(pcov))
    values = (A, alpha, L_inf)

    lines = [
        "Kaplan scaling-law fit",
        "======================",
        "",
        "L(N) = A · N^(-α) + L_∞",
        "",
        f"data points : {len(params)}",
        f"RMSE        : {rmse:.4g}",
        f"max |resid| : {max_abs:.4g}",
        "",
        f"{'param':<6} {'value':>14} {'± std err':>14}    bounds",
    ]
    for name, val, err, lo, hi in zip(names, values, perr, lower, upper, strict=True):
        hi_str = "∞" if not np.isfinite(hi) else f"{hi:.4g}"
        lines.append(f"{name:<6} {val:>14.6g} {err:>14.3g}    [{lo:.4g}, {hi_str}]")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n")
