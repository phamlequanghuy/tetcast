"""Temporal Fusion Transformer forecaster (Tier 4) — scaffold.

Attention-based model with static/known/observed covariates (incl. Tet).
Planned.
"""

from __future__ import annotations

from typing import Any, Optional

from src.models.base import BaseForecaster


class TFTForecaster(BaseForecaster):
    name = "tft"
    tier = 4
    requires_exog = True

    def fit(self, y: Any, X: Optional[Any] = None) -> "TFTForecaster":
        raise NotImplementedError("planned")

    def predict(self, horizon: int, X: Optional[Any] = None) -> Any:
        raise NotImplementedError("planned")
