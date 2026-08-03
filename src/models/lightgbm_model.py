"""LightGBM forecaster (Tier 3) — implemented.

Gradient-boosted trees over lag + Tet features, sharing all the series-to-table
machinery in ``_boosting`` with the XGBoost model; only the regressor and its
config live here.

LightGBM is leaf-wise where XGBoost is depth-wise, which makes it faster and
more prone to overfitting small data — and FMCG SKU series are small (a few
dozen monthly periods, a few hundred weekly). ``min_child_samples`` is
therefore set well below the library default, which assumes far more rows than
one SKU ever has.

``lightgbm`` is imported lazily; if it is absent the model falls back to a flat
mean with ``used_fallback`` set, the same contract as SARIMAX and Prophet.
"""

from __future__ import annotations

from typing import Any, Optional

from src.config_io import load_section_config
from src.models._boosting import DEFAULT_BOOSTING_CONFIG, BoostingForecaster

_DEFAULT_LIGHTGBM_CONFIG: dict[str, Any] = {
    **DEFAULT_BOOSTING_CONFIG,
    # The library default (20) exceeds the number of rows many SKU series have,
    # which silently produces a single-leaf tree that predicts one constant.
    "min_child_samples": 3,
    "num_leaves": 7,
}


def load_lightgbm_config(path: Optional[Any] = None) -> dict[str, Any]:
    """Read LightGBM options from config, with safe defaults."""
    return load_section_config(("models", "lightgbm"), _DEFAULT_LIGHTGBM_CONFIG, path)


class LightGBMForecaster(BoostingForecaster):
    """LightGBM regression over lag + Tet features."""

    name = "lightgbm"
    tier = 3
    requires_exog = True

    def __init__(self, config: Optional[dict[str, Any]] = None) -> None:
        super().__init__(config or load_lightgbm_config())

    def _make_regressor(self) -> Any:
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=int(self._cfg["n_estimators"]),
            learning_rate=float(self._cfg["learning_rate"]),
            max_depth=int(self._cfg["max_depth"]),
            num_leaves=int(self._cfg["num_leaves"]),
            min_child_samples=int(self._cfg["min_child_samples"]),
            verbose=-1,
            n_jobs=1,
            random_state=0,
        )
