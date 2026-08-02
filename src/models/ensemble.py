"""Ensemble forecaster (Tier 3) — scaffold.

Combines multiple base models (e.g. weighted average / stacking). Planned.
"""

from __future__ import annotations

from typing import Any, Optional

from src.models.base import BaseForecaster


class EnsembleForecaster(BaseForecaster):
    name = "ensemble"
    tier = 3
    requires_exog = False

    def fit(self, y: Any, X: Optional[Any] = None) -> "EnsembleForecaster":
        raise NotImplementedError("planned")

    def predict(self, horizon: int, X: Optional[Any] = None) -> Any:
        raise NotImplementedError("planned")
