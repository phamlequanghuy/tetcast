"""Ensemble forecaster (Tier 3) — implemented.

Per-SKU selection already picks a winner, but winner-takes-all throws
information away: on a noisy SKU the second-best model is often nearly as good,
and which one wins can flip year to year on very little evidence. Averaging
several models is the boring, standard defence. It rarely beats the best single
model on any one series — but it is much harder to be BADLY wrong with, which
is what a planner staring at the Tet peak actually cares about.

HOW THE WEIGHTS ARE SET
-----------------------
Two modes, config-driven:

- ``equal``: a plain average. Nothing is fitted, so nothing can overfit.
- ``inverse_error`` (default): each member is scored by a rolling-origin
  backtest on the SAME training series, then weighted by 1/WMAPE and
  normalised. A model twice as accurate gets twice the say.

Weights come from backtested error on TRAINING data only, never from the
horizon being predicted, so there is no leakage. When the series is too short
to backtest, the ensemble falls back to equal weights rather than inventing a
ranking out of nothing.

Robustness matches the rest of the framework: a member that raises is dropped
(logged) and the remainder re-normalised; if every member fails, the forecast
degrades to a flat mean rather than killing the run.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from src.config_io import load_section_config
from src.models.base import BaseForecaster

_log = logging.getLogger(__name__)

WEIGHTING_EQUAL = "equal"
WEIGHTING_INVERSE_ERROR = "inverse_error"

_DEFAULT_ENSEMBLE_CONFIG: dict[str, Any] = {
    "members": ["moving_average", "holt_winters", "linear_regression"],
    "weighting": WEIGHTING_INVERSE_ERROR,
    "backtest_horizon": 3,
    "backtest_min_train": 12,
    "backtest_step": 3,
}
# Stops one implausibly good backtest from taking all the weight.
_MIN_WMAPE = 1e-3


def load_ensemble_config(path: Optional[Any] = None) -> dict[str, Any]:
    """Read ensemble options from config, with safe defaults."""
    return load_section_config(("models", "ensemble"), _DEFAULT_ENSEMBLE_CONFIG, path)


class EnsembleForecaster(BaseForecaster):
    """Weighted combination of several base forecasters."""

    name = "ensemble"
    tier = 3
    requires_exog = True  # passes exog straight through to members that use it

    def __init__(
        self,
        members: Optional[list[str]] = None,
        weighting: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        cfg = config or load_ensemble_config()
        self._cfg = cfg
        self._member_names: list[str] = list(members or cfg["members"])
        self._weighting: str = weighting or cfg["weighting"]
        self._fitted: dict[str, BaseForecaster] = {}
        self._weights: dict[str, float] = {}
        self._fallback_level: float = 0.0

    # --- weighting ------------------------------------------------------------
    def _backtest_weights(self, y: np.ndarray, X: Optional[Any]) -> dict[str, float]:
        """1/WMAPE weights from a rolling-origin backtest of each member.

        Imported lazily on purpose: a model importing the evaluation layer at
        module scope would make the thing being scored depend on the scorer.
        """
        from src.evaluation.backtest import rolling_origin_backtest
        from src.models.registry import get_model

        horizon = int(self._cfg["backtest_horizon"])
        min_train = int(self._cfg["backtest_min_train"])
        step = max(int(self._cfg["backtest_step"]), 1)
        if y.size < min_train + horizon:
            return {}

        initial = min(max(min_train, y.size - horizon * 4), y.size - horizon)
        scores: dict[str, float] = {}
        for name in self._member_names:
            try:
                result = rolling_origin_backtest(
                    y, get_model(name)(), initial, horizon, step, exog=X
                )
                wmape = float(result["metrics"]["wmape"])
            except Exception as exc:  # noqa: BLE001 - one member must not break the rest
                _log.warning("Ensemble member %r failed scoring: %r", name, exc)
                continue
            if np.isfinite(wmape):
                scores[name] = max(wmape, _MIN_WMAPE)

        if not scores:
            return {}
        inverse = {name: 1.0 / wmape for name, wmape in scores.items()}
        total = sum(inverse.values())
        return {name: value / total for name, value in inverse.items()}

    # --- interface ------------------------------------------------------------
    def fit(self, y: Any, X: Optional[Any] = None) -> "EnsembleForecaster":
        """Fit every member and work out how much to trust each one."""
        values = np.asarray(y, dtype=float).ravel()
        if values.size == 0:
            raise ValueError("Cannot fit on an empty series.")

        finite = values[np.isfinite(values)]
        self._fallback_level = float(finite.mean()) if finite.size else 0.0

        weights = (
            self._backtest_weights(values, X)
            if self._weighting == WEIGHTING_INVERSE_ERROR
            else {}
        )

        from src.models.registry import get_model

        self._fitted = {}
        for name in self._member_names:
            try:
                self._fitted[name] = get_model(name)().fit(values, X=X)
            except Exception as exc:  # noqa: BLE001 - drop the member, keep the run
                _log.warning("Ensemble member %r failed to fit: %r", name, exc)

        if not self._fitted:
            self._weights = {}
        else:
            usable = {name: weights.get(name, 0.0) for name in self._fitted}
            total = sum(usable.values())
            self._weights = (
                {name: weight / total for name, weight in usable.items()}
                if total > 0
                else {name: 1.0 / len(self._fitted) for name in self._fitted}
            )

        self._is_fitted = True
        return self

    def predict(self, horizon: int, X: Optional[Any] = None) -> np.ndarray:
        """Weighted average of the member forecasts."""
        self._check_is_fitted()
        if horizon < 1:
            raise ValueError("horizon must be >= 1.")

        if not self._fitted:
            return np.full(horizon, max(self._fallback_level, 0.0), dtype=float)

        combined = np.zeros(horizon, dtype=float)
        used = 0.0
        for name, model in self._fitted.items():
            try:
                preds = np.asarray(model.predict(horizon, X=X), dtype=float)
            except Exception as exc:  # noqa: BLE001 - drop it from this forecast
                _log.warning("Ensemble member %r failed to predict: %r", name, exc)
                continue
            if preds.shape[0] != horizon or not np.isfinite(preds).all():
                continue
            weight = self._weights.get(name, 0.0)
            combined += weight * preds
            used += weight

        if used <= 0:
            return np.full(horizon, max(self._fallback_level, 0.0), dtype=float)
        # Re-normalise for anything dropped at predict time.
        return np.clip(combined / used, 0.0, None)

    # --- transparency ---------------------------------------------------------
    def get_weights(self) -> dict[str, float]:
        """How much each member contributed.

        A blended number nobody can decompose is little use in a planning
        review, so the weights are exposed the same way linear_regression
        exposes its coefficients.
        """
        self._check_is_fitted()
        return dict(self._weights)
