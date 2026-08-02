"""Croston forecaster (Tier 2) — implemented.

Croston's method targets INTERMITTENT demand: SKUs that sell in occasional
bursts with many zero periods in between (e.g. Tet gift confectionery bought in
waves). Ordinary smoothing forecasts these poorly because the zeros drag the
average toward 0 and the timing of bursts is lost.

Croston splits the problem in two and smooths each separately:
  1. the demand SIZE on periods that have a sale, and
  2. the INTERVAL (number of periods) between consecutive sales.
The forecast is a flat ``smoothed_size / smoothed_interval`` — the expected
demand per period.

Tet note: classical Croston has no natural place for a Tet regressor (it only
knows sizes and intervals), so we do NOT force Tet in. ``requires_exog`` is
False; Tet-awareness is left to the other models. Croston just does its one job
— intermittent demand — well.

A single smoothing constant ``alpha`` (default 0.1, a common low value that
keeps the estimate stable on noisy sparse data) is applied to both the size and
the interval, read from config.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from src.models.base import BaseForecaster

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"
_DEFAULT_ALPHA = 0.1


def _load_alpha() -> float:
    """Read the Croston smoothing constant from config, with a safe default."""
    try:
        if _CONFIG_PATH.exists():
            with open(_CONFIG_PATH, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            value = (data.get("models", {}) or {}).get("croston", {}).get("alpha")
            if value is not None:
                return float(value)
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return _DEFAULT_ALPHA
    return _DEFAULT_ALPHA


def _croston_forecast(values: np.ndarray, alpha: float) -> float:
    """Croston per-period demand estimate = smoothed_size / smoothed_interval.

    Returns 0.0 for an all-zero series. Intervals are always >= 1 (indices are
    strictly increasing and the first interval counts periods from the start),
    so the division is always safe.
    """
    nonzero_idx = np.flatnonzero(values != 0)
    if nonzero_idx.size == 0:
        return 0.0

    sizes = values[nonzero_idx].astype(float)
    # Interval to each sale: first = index+1 (periods since the start); the rest
    # are gaps between consecutive sales. prepend=-1 makes the first diff idx+1.
    intervals = np.diff(nonzero_idx, prepend=-1).astype(float)

    z = float(sizes[0])
    p = float(intervals[0])
    for k in range(1, nonzero_idx.size):
        z = alpha * float(sizes[k]) + (1.0 - alpha) * z
        p = alpha * float(intervals[k]) + (1.0 - alpha) * p

    if p == 0.0:
        return 0.0
    return z / p


class CrostonForecaster(BaseForecaster):
    """Classical Croston forecaster for intermittent / slow-moving demand."""

    name = "croston"
    tier = 2
    requires_exog = False

    def __init__(self, alpha: Optional[float] = None) -> None:
        super().__init__()
        self.alpha = float(alpha) if alpha is not None else _load_alpha()
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1].")
        self._forecast_value: float = 0.0

    def fit(self, y: Any, X: Optional[Any] = None) -> "CrostonForecaster":
        """Estimate the per-period demand. ``X`` is ignored (no exogenous needs)."""
        arr = np.asarray(y, dtype=float).ravel()
        if arr.size == 0:
            raise ValueError("Cannot fit on an empty series.")
        # Missing periods are treated as no-sale (0) for intermittent demand.
        arr = np.nan_to_num(arr, nan=0.0)
        self._forecast_value = _croston_forecast(arr, self.alpha)
        self._is_fitted = True
        return self

    def predict(self, horizon: int, X: Optional[Any] = None) -> np.ndarray:
        """Return a flat, non-negative per-period demand forecast."""
        self._check_is_fitted()
        if horizon < 1:
            raise ValueError("horizon must be >= 1.")
        value = max(self._forecast_value, 0.0)
        return np.full(horizon, value, dtype=float)
