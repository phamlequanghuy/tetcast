"""Holt-Winters forecaster (Tier 1) — implemented.

How Tet is handled (IMPORTANT):
Tet must NOT be modeled as fixed solar-calendar seasonality, because Lunar New
Year shifts across the solar calendar every year and a fixed 12-month seasonal
cycle would smear the shock onto the wrong months. Instead this model splits the
problem into two layers:

1. A SEPARATE multiplicative Tet effect, learned per ``tet_phase`` as an external
   regressor: for each non-"normal" phase we estimate factor[phase] = (mean
   demand in that phase) / (mean demand in normal periods).
2. A statsmodels Holt level+trend baseline (``seasonal=None`` — NO solar
   seasonality) fit on the DESEASONALIZED series (each point divided by its
   phase factor), so the baseline learns the underlying level/trend cleanly.

At predict time the Holt baseline is forecast for the horizon, then each horizon
point is multiplied by the factor of its Tet phase. With no Tet features the
model degrades gracefully to a pure Holt baseline.

Exogenous input ``X`` provides Tet phase labels (a ``tet_phase`` column in a
DataFrame, or an array of phase strings) aligned to the series / horizon.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.calendar.features import PHASE_NORMAL
from src.models.base import BaseForecaster

# Minimum points before trusting a Holt level+trend fit; below this we fall back
# to a flat mean baseline (avoids unstable fits on tiny series).
_MIN_POINTS_FOR_HOLT = 4


def _extract_phases(X: Optional[Any], n: int) -> Optional[np.ndarray]:
    """Pull an array of ``tet_phase`` labels of length ``n`` from ``X``.

    Accepts a DataFrame with a ``tet_phase`` column, a Series, or an array-like
    of phase strings. Returns None when no phase info is available.
    """
    if X is None:
        return None
    if isinstance(X, pd.DataFrame):
        if "tet_phase" not in X.columns:
            return None
        phases = X["tet_phase"].to_numpy()
    elif isinstance(X, pd.Series):
        phases = X.to_numpy()
    else:
        phases = np.asarray(X, dtype=object).ravel()
    if phases.shape[0] != n:
        raise ValueError(
            f"Tet phase length {phases.shape[0]} does not match expected {n}."
        )
    return phases


class HoltWintersForecaster(BaseForecaster):
    """Holt level+trend baseline with a separate per-phase Tet effect layer."""

    name = "holt_winters"
    tier = 1
    requires_exog = True  # uses Tet phase features as an external regressor

    def __init__(self) -> None:
        super().__init__()
        self._holt_result: Any = None
        self._fallback_level: float = 0.0
        self._phase_factors: dict[str, float] = {}

    def fit(self, y: Any, X: Optional[Any] = None) -> "HoltWintersForecaster":
        """Learn the Tet phase factors and the Holt baseline on clean data."""
        series = pd.Series(np.asarray(y, dtype=float).ravel())
        if series.size == 0:
            raise ValueError("Cannot fit on an empty series.")

        # NaN handling: interpolate, fill ends, then any leftover with 0.
        filled = series.interpolate(limit_direction="both").fillna(0.0)
        values = filled.to_numpy()
        n = values.size

        phases = _extract_phases(X, n)
        self._phase_factors = self._learn_phase_factors(values, phases)

        # Deseasonalize: remove the Tet effect before fitting level/trend.
        deseasonalized = values.copy()
        if phases is not None and self._phase_factors:
            for i, phase in enumerate(phases):
                factor = self._phase_factors.get(phase)
                if factor:
                    deseasonalized[i] = values[i] / factor

        mean_level = float(np.nanmean(deseasonalized))
        self._fallback_level = mean_level if np.isfinite(mean_level) else 0.0
        self._holt_result = self._fit_holt(deseasonalized)
        self._is_fitted = True
        return self

    @staticmethod
    def _learn_phase_factors(
        values: np.ndarray, phases: Optional[np.ndarray]
    ) -> dict[str, float]:
        """Estimate multiplicative factor per non-normal Tet phase."""
        factors: dict[str, float] = {}
        if phases is None:
            return factors
        normal_mask = phases == PHASE_NORMAL
        base_values = values[normal_mask] if normal_mask.any() else values
        base_level = float(np.nanmean(base_values))
        if not np.isfinite(base_level) or base_level <= 0:
            return factors
        for phase in set(phases.tolist()):
            if phase == PHASE_NORMAL:
                continue
            phase_mask = phases == phase
            if not phase_mask.any():
                continue
            phase_mean = float(np.nanmean(values[phase_mask]))
            factor = phase_mean / base_level
            if np.isfinite(factor) and factor > 0:
                factors[phase] = factor
        return factors

    @staticmethod
    def _fit_holt(deseasonalized: np.ndarray) -> Any:
        """Fit a statsmodels Holt level+trend model (no seasonality)."""
        if deseasonalized.size < _MIN_POINTS_FOR_HOLT:
            return None
        # statsmodels can emit convergence/value warnings; we handle the result
        # gracefully so suppressing them here keeps the suite clean.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                from statsmodels.tsa.holtwinters import Holt

                return Holt(
                    deseasonalized, initialization_method="estimated"
                ).fit()
            except Exception:
                return None

    def predict(self, horizon: int, X: Optional[Any] = None) -> np.ndarray:
        """Forecast ``horizon`` points: Holt baseline x Tet phase factor."""
        self._check_is_fitted()
        if horizon < 1:
            raise ValueError("horizon must be >= 1.")

        if self._holt_result is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                baseline = np.asarray(
                    self._holt_result.forecast(horizon), dtype=float
                )
        else:
            baseline = np.full(horizon, self._fallback_level, dtype=float)

        out = baseline.copy()
        phases = _extract_phases(X, horizon)
        if phases is not None and self._phase_factors:
            for i, phase in enumerate(phases):
                factor = self._phase_factors.get(phase)
                if factor:
                    out[i] = baseline[i] * factor

        # Demand cannot be negative; clip a possibly-negative trend forecast.
        return np.clip(out, 0.0, None)
