"""GRU forecaster (Tier 4) — scaffold.

Gated recurrent unit network for sequence forecasting. Planned.
"""

from __future__ import annotations

from typing import Any, Optional

from src.models.base import BaseForecaster


class GRUForecaster(BaseForecaster):
    name = "gru"
    tier = 4
    requires_exog = False

    def fit(self, y: Any, X: Optional[Any] = None) -> "GRUForecaster":
        raise NotImplementedError("planned")

    def predict(self, horizon: int, X: Optional[Any] = None) -> Any:
        raise NotImplementedError("planned")
