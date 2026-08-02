"""Forecast accuracy metrics.

WMAPE (volume-weighted) is the PRIMARY metric for this framework; plain MAPE
is provided only for reference because it inflates on low-volume SKUs. All
functions accept pandas Series or numpy arrays and return plain floats.

``evaluate`` reports every metric at once and, when Tet phase information is
available, reports Tet-period and non-Tet-period metrics SEPARATELY, as the
domain requires.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from src.calendar.features import PHASE_NORMAL, tet_phase


def _as_float_array(values: Any) -> np.ndarray:
    """Convert a Series/array/sequence to a 1-D float numpy array."""
    array = np.asarray(values, dtype=float).ravel()
    return array


def _check_pair(actual: Any, forecast: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate and coerce an (actual, forecast) pair to aligned float arrays."""
    a = _as_float_array(actual)
    f = _as_float_array(forecast)
    if a.shape != f.shape:
        raise ValueError(
            f"actual and forecast must have the same shape; got "
            f"{a.shape} and {f.shape}."
        )
    if a.size == 0:
        raise ValueError("actual and forecast must not be empty.")
    return a, f


def wmape(actual: Any, forecast: Any, weights: Optional[Any] = None) -> float:
    """Weighted Mean Absolute Percentage Error (PRIMARY metric).

    Computed as a weighted mean of per-point absolute percentage error, with
    weights defaulting to ``|actual|`` (volume weighting). With that default
    it reduces to the standard WMAPE = sum(|actual - forecast|) / sum(|actual|),
    so high-volume points dominate and low-volume SKUs cannot inflate it.

    Args:
        actual: Observed values.
        forecast: Predicted values.
        weights: Optional per-point weights. Defaults to ``|actual|``.

    Returns:
        WMAPE as a non-negative float (0 is perfect). Returns 0.0 when the
        total weight is 0 (e.g. all-zero actuals), so the denominator-zero
        case never raises.
    """
    a, f = _check_pair(actual, forecast)
    w = np.abs(a) if weights is None else _as_float_array(weights)
    if w.shape != a.shape:
        raise ValueError("weights must have the same shape as actual.")

    total_weight = float(np.sum(w))
    if total_weight == 0.0:
        return 0.0

    # Compute each point's weighted contribution as w*|a-f|/|a| WITHOUT forming
    # the bare per-point ratio first. With extreme inputs (|a| tiny, |a-f|
    # large) the ratio abs_err/|a| alone can overflow to +inf and corrupt the
    # weighted sum; folding the weight in first keeps the arithmetic finite
    # (for the default weight |a| the |a| terms cancel cleanly).
    abs_err = np.abs(a - f)
    abs_a = np.abs(a)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        contrib = np.where(abs_a != 0.0, w * abs_err / abs_a, 0.0)
    weighted = float(np.sum(contrib))
    return weighted / total_weight


def mape(actual: Any, forecast: Any) -> float:
    """Mean Absolute Percentage Error (REFERENCE ONLY).

    WARNING: MAPE inflates badly when actuals are small (a low-volume SKU with
    a tiny denominator produces a huge percentage), so it is unreliable for
    cross-SKU comparison. Prefer ``wmape``. Points with actual == 0 are
    excluded since their percentage error is undefined.

    Returns:
        Mean APE over non-zero-actual points, or 0.0 if there are none.
    """
    a, f = _check_pair(actual, forecast)
    mask = a != 0
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs(a[mask] - f[mask]) / np.abs(a[mask])))


def bias(actual: Any, forecast: Any) -> float:
    """Relative forecast bias = sum(forecast - actual) / sum(actual).

    Sign convention: POSITIVE means over-forecast (forecast exceeds actual on
    balance); NEGATIVE means under-forecast. Magnitude is relative to total
    actual volume. Returns 0.0 when total actual is 0.
    """
    a, f = _check_pair(actual, forecast)
    total_actual = float(np.sum(a))
    if total_actual == 0.0:
        return 0.0
    return float(np.sum(f - a) / total_actual)


def rmse(actual: Any, forecast: Any) -> float:
    """Root Mean Squared Error (absolute units)."""
    a, f = _check_pair(actual, forecast)
    return float(np.sqrt(np.mean((a - f) ** 2)))


def mae(actual: Any, forecast: Any) -> float:
    """Mean Absolute Error (absolute units)."""
    a, f = _check_pair(actual, forecast)
    return float(np.mean(np.abs(a - f)))


def _all_metrics(a: np.ndarray, f: np.ndarray) -> dict[str, float]:
    """Compute every scalar metric for an aligned pair."""
    return {
        "wmape": wmape(a, f),
        "mape": mape(a, f),
        "bias": bias(a, f),
        "rmse": rmse(a, f),
        "mae": mae(a, f),
        "n": int(a.size),
    }


def _resolve_phases(
    n: int,
    dates: Optional[Sequence[Any]],
    tet_features: Optional[Sequence[Any]],
) -> Optional[np.ndarray]:
    """Resolve a per-point array of Tet phase labels, or None if unavailable.

    Prefers explicit ``tet_features`` (phase labels); otherwise derives phases
    from ``dates`` via ``tet_phase``.
    """
    if tet_features is not None:
        phases = np.asarray(tet_features, dtype=object).ravel()
    elif dates is not None:
        phases = np.array(
            [tet_phase(pd.Timestamp(d).date()) for d in dates], dtype=object
        )
    else:
        return None
    if phases.shape[0] != n:
        raise ValueError("Tet phase information length must match actual length.")
    return phases


def evaluate(
    actual: Any,
    forecast: Any,
    dates: Optional[Sequence[Any]] = None,
    tet_features: Optional[Sequence[Any]] = None,
) -> dict[str, Any]:
    """Compute all metrics, split into Tet vs non-Tet periods when possible.

    Args:
        actual: Observed values.
        forecast: Predicted values.
        dates: Optional dates aligned to the values; used to derive Tet phases
            when ``tet_features`` is not given.
        tet_features: Optional per-point Tet phase labels (from
            ``calendar.features.tet_phase``). Any phase other than "normal" is
            treated as a Tet period.

    Returns:
        A dict of overall metrics (``wmape``, ``mape``, ``bias``, ``rmse``,
        ``mae``, ``n``). If Tet phase info is available, it also contains
        ``tet`` and ``non_tet`` sub-dicts with the same metrics computed on
        each period (only for periods that have at least one point).
    """
    a, f = _check_pair(actual, forecast)
    result: dict[str, Any] = _all_metrics(a, f)

    phases = _resolve_phases(a.size, dates, tet_features)
    if phases is not None:
        is_tet = phases != PHASE_NORMAL
        if is_tet.any():
            result["tet"] = _all_metrics(a[is_tet], f[is_tet])
        if (~is_tet).any():
            result["non_tet"] = _all_metrics(a[~is_tet], f[~is_tet])
    return result
