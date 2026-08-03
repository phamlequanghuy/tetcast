"""Tests for the model registry and scaffold integrity."""

import pytest

from src.models.base import BaseForecaster
from src.models.moving_average import MovingAverageForecaster
from src.models.registry import MODEL_REGISTRY, get_model, list_models

EXPECTED_MODEL_COUNT = 15
TIER1 = {"moving_average", "holt_winters", "linear_regression"}
TIER2 = {"sarimax", "prophet", "croston", "tsb"}
TIER3 = {"xgboost", "lightgbm", "ensemble", "hierarchical"}
TIER4 = {"lstm", "gru", "nbeats", "tft"}


def test_registry_has_all_fifteen_models() -> None:
    assert len(MODEL_REGISTRY) == EXPECTED_MODEL_COUNT
    assert len(list_models()) == EXPECTED_MODEL_COUNT


def test_list_models_by_tier() -> None:
    assert set(list_models(tier=1)) == TIER1
    assert set(list_models(tier=2)) == TIER2
    assert set(list_models(tier=3)) == TIER3
    assert set(list_models(tier=4)) == TIER4


def test_get_model_returns_correct_class() -> None:
    assert get_model("moving_average") is MovingAverageForecaster


def test_get_model_unknown_raises() -> None:
    with pytest.raises(KeyError):
        get_model("does_not_exist")


def test_every_model_is_baseforecaster_with_consistent_metadata() -> None:
    for name, model_cls in MODEL_REGISTRY.items():
        assert issubclass(model_cls, BaseForecaster)
        # The registry key matches the class' declared name.
        assert model_cls.name == name
        assert model_cls.tier in (1, 2, 3, 4)
        assert isinstance(model_cls.requires_exog, bool)


# Implemented models (no longer scaffolds) are excluded from the scaffold check.
IMPLEMENTED = {
    "moving_average",
    "holt_winters",
    "linear_regression",
    "sarimax",
    "prophet",
    "croston",
    "tsb",
    # Tier 3, session 34
    "ensemble",
    "xgboost",
    "lightgbm",
}


def test_scaffold_models_instantiate_but_fit_raises_not_implemented() -> None:
    """Remaining (unimplemented) scaffolds construct fine, but fit/predict 'planned'."""
    scaffold_names = (TIER2 | TIER3 | TIER4) - IMPLEMENTED
    for name in scaffold_names:
        model = get_model(name)()  # instantiation must work for registry use
        assert isinstance(model, BaseForecaster)
        with pytest.raises(NotImplementedError):
            model.fit([1, 2, 3])
        with pytest.raises(NotImplementedError):
            model.predict(3)
