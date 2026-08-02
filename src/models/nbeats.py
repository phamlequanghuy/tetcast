"""N-BEATS forecaster (Tier 4) — scaffold.

Neural basis expansion analysis for time series. Planned.
"""

from __future__ import annotations

from typing import Any, Optional

from src.models.base import BaseForecaster


class NBEATSForecaster(BaseForecaster):
    name = "nbeats"
    tier = 4
    requires_exog = False

    def fit(self, y: Any, X: Optional[Any] = None) -> "NBEATSForecaster":
        raise NotImplementedError("planned")

    def predict(self, horizon: int, X: Optional[Any] = None) -> Any:
        raise NotImplementedError("planned")
