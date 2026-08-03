"""XGBoost forecaster (Tier 3) — implemented.

Gradient-boosted trees over lag + Tet features. All the series-to-table
machinery, the recursive multi-step forecast and the fallback behaviour live in
``_boosting``; this module only supplies the regressor and its config, so a
change to one boosting model cannot disturb the other.

See ``_boosting`` for the two honest limitations of the approach: trees cannot
extrapolate a trend beyond the training range, and recursive multi-step
forecasting compounds error across the horizon.

``xgboost`` is imported lazily. If it is not installed the model still runs and
falls back to a flat mean with ``used_fallback`` set — the same contract as
SARIMAX and Prophet, so a missing optional dependency degrades a forecast
rather than breaking a run.
"""

from __future__ import annotations

from typing import Any, Optional

from src.config_io import load_section_config
from src.models._boosting import DEFAULT_BOOSTING_CONFIG, BoostingForecaster

_DEFAULT_XGBOOST_CONFIG: dict[str, Any] = dict(DEFAULT_BOOSTING_CONFIG)


def load_xgboost_config(path: Optional[Any] = None) -> dict[str, Any]:
    """Read XGBoost options from config, with safe defaults."""
    return load_section_config(("models", "xgboost"), _DEFAULT_XGBOOST_CONFIG, path)


class XGBoostForecaster(BoostingForecaster):
    """XGBoost regression over lag + Tet features."""

    name = "xgboost"
    tier = 3
    requires_exog = True

    def __init__(self, config: Optional[dict[str, Any]] = None) -> None:
        super().__init__(config or load_xgboost_config())

    def _make_regressor(self) -> Any:
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=int(self._cfg["n_estimators"]),
            learning_rate=float(self._cfg["learning_rate"]),
            max_depth=int(self._cfg["max_depth"]),
            objective="reg:squarederror",
            verbosity=0,
            n_jobs=1,          # the selector already fits many SKUs in sequence
            random_state=0,    # reproducible: the same data must score the same
        )
