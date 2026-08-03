"""Moving Average forecaster (Tier 1) — implemented.

Forecast = the mean of the last ``window`` observed periods, repeated flat
across the horizon. Simple, robust, and a sensible baseline every other model
must beat. The window comes from config (``models.moving_average.window``) or
an explicit constructor argument.

Edge cases handled:
- Fewer points than ``window``: average over whatever history exists.
- All-zero series: forecast is 0.
- NaNs: ignored within the window (nan-aware mean); an all-NaN window yields 0.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.models.base import BaseForecaster
from src.config_io import read_section

_DEFAULT_WINDOW = 3


def _config_window(default: int = _DEFAULT_WINDOW) -> int:
    """Read the moving-average window from config, falling back to default."""
    value = read_section("models", "moving_average").get("window")
    try:
        return default if value is None else int(value)
    except (TypeError, ValueError):
        return default


class MovingAverageForecaster(BaseForecaster):
    """Flat forecast equal to the mean of the last ``window`` observations."""

    name = "moving_average"
    tier = 1
    requires_exog = False

    def __init__(self, window: Optional[int] = None) -> None:
        super().__init__()
        self.window = int(window) if window is not None else _config_window()
        if self.window < 1:
            raise ValueError("window must be >= 1.")
        self._y: Optional[np.ndarray] = None

    def fit(self, y: Any, X: Optional[Any] = None) -> "MovingAverageForecaster":
        """Store the target history. ``X`` is ignored (no exogenous needs)."""
        arr = np.asarray(y, dtype=float).ravel()
        if arr.size == 0:
            raise ValueError("Cannot fit on an empty series.")
        self._y = arr
        self._is_fitted = True
        return self

    def predict(self, horizon: int, X: Optional[Any] = None) -> np.ndarray:
        """Return a flat forecast of length ``horizon``.

        Uses only the stored (past) training data — no future leakage.
        """
        self._check_is_fitted()
        if horizon < 1:
            raise ValueError("horizon must be >= 1.")
        assert self._y is not None  # guaranteed by _check_is_fitted
        window = min(self.window, self._y.size)
        recent = self._y[-window:]
        if np.all(np.isnan(recent)):
            value = 0.0
        else:
            value = float(np.nanmean(recent))
        return np.full(horizon, value, dtype=float)
