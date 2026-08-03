"""Shared machinery for the gradient-boosting forecasters (Tier 3).

XGBoost and LightGBM differ only in which library fits the trees. Everything
around that — turning a time series into a supervised table, forecasting
recursively, degrading safely when the library is absent — is identical, so it
lives here once. Same reasoning as ``exog.py``: the plugin boundary is the
MODEL, not a rule that two models must copy-paste the same forty lines.

TURNING A SERIES INTO A TABLE
-----------------------------
A tree cannot read a time series; it reads rows of features. Each training row
is one period, described by:

- LAGS of the target (``y[t-1] .. y[t-lags]``) — how the recent past looked;
- the Tet exogenous block for that period (phase shares or a phase one-hot,
  plus ``days_to_tet``), from ``exog.build_tet_exog``.

TWO LIMITATIONS, STATED RATHER THAN HIDDEN
------------------------------------------
1. **Trees cannot extrapolate.** A tree predicts a constant within each leaf,
   so a series trending beyond anything in training gets clipped to the highest
   level it has seen. That is a property of the method, not a bug — but it is
   why these models are candidates, never a default, and why the per-SKU
   selector must be free to reject them.
2. **Multi-step forecasting is recursive**, feeding each prediction back as the
   next lag. Errors therefore compound across the horizon. Tet forecasting
   wants 3-6 periods ahead, which is short enough for this to be reasonable,
   but the long horizons stay the weak spot.

Robustness follows SARIMAX and Prophet: the library is imported lazily, and any
failure (absent library, too few rows, a fit that raises) falls back to a flat
mean with ``used_fallback`` set, so one SKU can never kill a run.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster
from src.models.exog import build_tet_exog

_log = logging.getLogger(__name__)

DEFAULT_BOOSTING_CONFIG: dict[str, Any] = {
    "lags": 3,
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 3,
}
# Below this many usable training rows a boosted tree is fitting noise.
_MIN_TRAINING_ROWS = 8


def _clean(y: Any) -> np.ndarray:
    """Series as floats with NaNs interpolated away (trees reject NaN targets)."""
    series = pd.Series(np.asarray(y, dtype=float).ravel())
    return series.interpolate(limit_direction="both").fillna(0.0).to_numpy()


def build_supervised(
    values: np.ndarray, exog: Optional[pd.DataFrame], lags: int
) -> tuple[np.ndarray, np.ndarray]:
    """Rows of [lag features | exog features] and their targets.

    The first ``lags`` periods cannot form a row (their history is incomplete)
    and are dropped, which is also what keeps this leakage-free: row ``t`` only
    ever sees values strictly before ``t``.
    """
    n = values.size
    if n <= lags:
        return np.empty((0, 0)), np.empty((0,))

    lag_block = np.column_stack(
        [values[lags - offset: n - offset] for offset in range(1, lags + 1)]
    )
    target = values[lags:]

    if exog is not None and not exog.empty and exog.shape[0] == n:
        features = np.hstack([lag_block, exog.to_numpy(dtype=float)[lags:]])
    else:
        features = lag_block
    return features, target


class BoostingForecaster(BaseForecaster):
    """Gradient-boosted trees over lag + Tet features. Subclass per library."""

    name = "boosting"
    tier = 3
    requires_exog = True

    def __init__(self, config: Optional[dict[str, Any]] = None) -> None:
        super().__init__()
        self._cfg = dict(DEFAULT_BOOSTING_CONFIG)
        if config:
            self._cfg.update(config)
        self._model: Any = None
        self._history: np.ndarray = np.empty((0,))
        self._fallback_level: float = 0.0
        self.used_fallback: bool = False
        # The exog columns seen at FIT time. A one-hot encoder emits a column
        # per value it OBSERVES, and the forecast horizon contains fewer Tet
        # phases than years of history do — so the future frame is narrower and
        # the model rejects it. Remembering the training columns and reindexing
        # the future onto them is what keeps the two aligned.
        self._exog_columns: list[str] = []

    # --- subclass hook --------------------------------------------------------
    def _make_regressor(self) -> Any:
        """Return an unfitted regressor, or raise ImportError if unavailable."""
        raise NotImplementedError

    # --- interface ------------------------------------------------------------
    def fit(self, y: Any, X: Optional[Any] = None) -> "BoostingForecaster":
        values = _clean(y)
        if values.size == 0:
            raise ValueError("Cannot fit on an empty series.")

        self._history = values
        self._fallback_level = float(values.mean())
        self._model = None
        self.used_fallback = True  # until a fit actually succeeds

        lags = int(self._cfg["lags"])
        exog = build_tet_exog(X, values.size) if X is not None else None
        self._exog_columns = list(exog.columns) if exog is not None else []
        features, target = build_supervised(values, exog, lags)

        if features.shape[0] < _MIN_TRAINING_ROWS:
            _log.info(
                "%s: only %d usable rows; using the mean fallback.",
                self.name, features.shape[0],
            )
            self._is_fitted = True
            return self

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = self._make_regressor()
                model.fit(features, target)
            self._model = model
            self.used_fallback = False
        except Exception as exc:  # noqa: BLE001 - a bad SKU must not kill the run
            _log.warning("%s fit failed (%r); using the mean fallback.", self.name, exc)

        self._is_fitted = True
        return self

    def predict(self, horizon: int, X: Optional[Any] = None) -> np.ndarray:
        """Recursive multi-step forecast: each prediction becomes the next lag."""
        self._check_is_fitted()
        if horizon < 1:
            raise ValueError("horizon must be >= 1.")

        if self._model is None:
            return np.full(horizon, max(self._fallback_level, 0.0), dtype=float)

        lags = int(self._cfg["lags"])
        future_exog = build_tet_exog(X, horizon) if X is not None else None
        if self._exog_columns:
            # Force the training column set: a phase absent from the horizon
            # must appear as a zero column, not vanish and shift every feature.
            future_exog = (
                pd.DataFrame(index=range(horizon)) if future_exog is None
                else future_exog
            ).reindex(columns=self._exog_columns, fill_value=0.0).fillna(0.0)

        window = list(self._history[-lags:])
        preds: list[float] = []

        for step in range(horizon):
            row = [window[-offset] for offset in range(1, lags + 1)]
            if future_exog is not None and not future_exog.empty:
                row.extend(future_exog.iloc[step].to_numpy(dtype=float))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    value = float(self._model.predict(np.asarray([row]))[0])
            except Exception as exc:  # noqa: BLE001 - degrade mid-horizon
                _log.warning("%s predict failed (%r); falling back.", self.name, exc)
                self.used_fallback = True
                return np.full(horizon, max(self._fallback_level, 0.0), dtype=float)
            if not np.isfinite(value):
                value = self._fallback_level
            preds.append(value)
            window.append(value)

        return np.clip(np.asarray(preds, dtype=float), 0.0, None)
