"""LSTM forecaster (Tier 4) — scaffold.

Recurrent neural network for sequence forecasting. Use only with sufficient
data. Planned.
"""

from __future__ import annotations

from typing import Any, Optional

from src.models.base import BaseForecaster


class LSTMForecaster(BaseForecaster):
    name = "lstm"
    tier = 4
    requires_exog = False

    def fit(self, y: Any, X: Optional[Any] = None) -> "LSTMForecaster":
        raise NotImplementedError("planned")

    def predict(self, horizon: int, X: Optional[Any] = None) -> Any:
        raise NotImplementedError("planned")
