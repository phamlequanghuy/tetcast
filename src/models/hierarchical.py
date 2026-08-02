"""Hierarchical forecaster (Tier 3) — scaffold.

Reconciles forecasts across a company -> region -> SKU hierarchy. Planned.
"""

from __future__ import annotations

from typing import Any, Optional

from src.models.base import BaseForecaster


class HierarchicalForecaster(BaseForecaster):
    name = "hierarchical"
    tier = 3
    requires_exog = False

    def fit(self, y: Any, X: Optional[Any] = None) -> "HierarchicalForecaster":
        raise NotImplementedError("planned")

    def predict(self, horizon: int, X: Optional[Any] = None) -> Any:
        raise NotImplementedError("planned")
