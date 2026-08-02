"""Model registry: name -> forecaster class.

Central plugin registry so the auto-select layer and the UI can discover
models without importing each one directly. Adding a model here (and nowhere
else) makes it selectable.
"""

from __future__ import annotations

from typing import Optional

from src.models.base import BaseForecaster
from src.models.croston import CrostonForecaster
from src.models.ensemble import EnsembleForecaster
from src.models.gru import GRUForecaster
from src.models.hierarchical import HierarchicalForecaster
from src.models.holt_winters import HoltWintersForecaster
from src.models.lightgbm_model import LightGBMForecaster
from src.models.linear_regression import LinearRegressionForecaster
from src.models.lstm import LSTMForecaster
from src.models.moving_average import MovingAverageForecaster
from src.models.nbeats import NBEATSForecaster
from src.models.prophet_model import ProphetForecaster
from src.models.sarimax import SarimaxForecaster
from src.models.tft import TFTForecaster
from src.models.tsb import TSBForecaster
from src.models.xgboost_model import XGBoostForecaster

_ALL_MODELS: list[type[BaseForecaster]] = [
    # Tier 1
    MovingAverageForecaster,
    HoltWintersForecaster,
    LinearRegressionForecaster,
    # Tier 2
    SarimaxForecaster,
    ProphetForecaster,
    CrostonForecaster,
    TSBForecaster,
    # Tier 3
    XGBoostForecaster,
    LightGBMForecaster,
    EnsembleForecaster,
    HierarchicalForecaster,
    # Tier 4
    LSTMForecaster,
    GRUForecaster,
    NBEATSForecaster,
    TFTForecaster,
]

MODEL_REGISTRY: dict[str, type[BaseForecaster]] = {
    model.name: model for model in _ALL_MODELS
}


def list_models(tier: Optional[int] = None) -> list[str]:
    """Return registered model names, optionally filtered by tier.

    Args:
        tier: If given, only models of that tier (1-4) are returned.

    Returns:
        A sorted list of model names.
    """
    names = [
        name
        for name, model in MODEL_REGISTRY.items()
        if tier is None or model.tier == tier
    ]
    return sorted(names)


def get_model(name: str) -> type[BaseForecaster]:
    """Return the forecaster class registered under ``name``.

    Raises:
        KeyError: If no model is registered under that name.
    """
    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model {name!r}. Available: {sorted(MODEL_REGISTRY)}."
        )
    return MODEL_REGISTRY[name]
