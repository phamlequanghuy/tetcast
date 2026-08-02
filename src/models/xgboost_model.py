"""XGBoost forecaster (Tier 3) — scaffold.

Gradient-boosted trees over engineered features (incl. Tet features). Planned.
"""

from __future__ import annotations

from typing import Any, Optional

from src.models.base import BaseForecaster


class XGBoostForecaster(BaseForecaster):
    name = "xgboost"
    tier = 3
    requires_exog = True

    def fit(self, y: Any, X: Optional[Any] = None) -> "XGBoostForecaster":
        raise NotImplementedError("planned")

    def predict(self, horizon: int, X: Optional[Any] = None) -> Any:
        raise NotImplementedError("planned")
