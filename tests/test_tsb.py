"""Standard test battery for the TSB forecaster (Tier 2, intermittent + obsolescence)."""

import inspect

import numpy as np
import pytest

from src.evaluation.backtest import rolling_origin_backtest
from src.models.base import BaseForecaster, NotFittedError
from src.models.croston import CrostonForecaster
from src.models.tsb import TSBForecaster


def _obsolescent_series(active: int = 12, tail: int = 30, size: float = 10.0):
    """A SKU that sells every 3 periods for a while, then stops selling entirely."""
    values = np.zeros(active + tail)
    values[0:active:3] = size  # sales during the active window only
    return values


# --- 1. Interface conformance ------------------------------------------------
def test_is_baseforecaster_with_metadata() -> None:
    model = TSBForecaster()
    assert isinstance(model, BaseForecaster)
    assert model.name == "tsb"
    assert model.tier == 2
    assert model.requires_exog is False


def test_fit_predict_signatures() -> None:
    fit_params = list(inspect.signature(TSBForecaster.fit).parameters)
    predict_params = list(inspect.signature(TSBForecaster.predict).parameters)
    assert fit_params[:3] == ["self", "y", "X"]
    assert predict_params[:3] == ["self", "horizon", "X"]


def test_fit_returns_self() -> None:
    model = TSBForecaster()
    assert model.fit([0, 0, 5, 0]) is model
    assert model.is_fitted


def test_invalid_alpha_rejected() -> None:
    with pytest.raises(ValueError):
        TSBForecaster(alpha_prob=0.0)
    with pytest.raises(ValueError):
        TSBForecaster(alpha_size=1.5)


# --- 2. Shape contract -------------------------------------------------------
def test_predict_returns_horizon_length() -> None:
    model = TSBForecaster().fit([0, 0, 20, 0, 0, 0, 20])
    out = model.predict(horizon=5)
    assert np.asarray(out).shape == (5,)
    assert len(set(out.tolist())) == 1  # flat forecast


# --- 3. Deterministic baseline (p * size, hand-checkable within tolerance) ---
def test_deterministic_probability_times_size() -> None:
    """Sale of 20 every 4 periods -> p ~ 0.25, size ~ 20 -> forecast ~ 5."""
    values = np.zeros(40)
    values[3::4] = 20
    model = TSBForecaster().fit(values)
    assert model.predict(1)[0] == pytest.approx(5.0, abs=1.5)


# --- CORE TSB FEATURE: obsolescence decay (vs Croston) -----------------------
def test_obsolescence_decays_toward_zero_unlike_croston() -> None:
    """After a SKU stops selling, TSB decays to ~0 while Croston stays high."""
    values = _obsolescent_series(active=12, tail=30)
    tsb = TSBForecaster().fit(values).predict(1)[0]
    croston = CrostonForecaster().fit(values).predict(1)[0]

    assert tsb < 1.0  # TSB has faded to near zero over the long zero tail
    assert croston > 3.0  # Croston ignored the tail and stayed at its level
    assert tsb < croston * 0.3  # TSB clearly lower — the distinguishing behaviour


# --- 4. Intermittent-specific edge cases ------------------------------------
def test_all_zero_series_forecasts_zero() -> None:
    model = TSBForecaster().fit([0, 0, 0, 0, 0])
    assert model.predict(3).tolist() == [0.0, 0.0, 0.0]


def test_dense_series_is_roughly_level() -> None:
    """Selling every period (prob ~ 1) -> forecast ~ the demand level."""
    model = TSBForecaster().fit([10.0] * 20)
    assert model.predict(1)[0] == pytest.approx(10.0, abs=0.5)


def test_single_sale_does_not_crash() -> None:
    model = TSBForecaster().fit([0, 0, 5, 0, 0])
    out = model.predict(2)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0.0)


def test_nan_treated_as_no_sale() -> None:
    values = np.array([0, 0, 20, np.nan, 0, 0, 0, 20], dtype=float)
    model = TSBForecaster().fit(values)
    out = model.predict(1)
    assert np.all(np.isfinite(out))
    assert out[0] >= 0.0


def test_forecast_is_non_negative() -> None:
    model = TSBForecaster().fit([0, 0, 7, 0, 0, 0, 0, 3])
    assert np.all(model.predict(4) >= 0.0)


def test_empty_series_raises() -> None:
    with pytest.raises(ValueError):
        TSBForecaster().fit([])


def test_short_history_single_value() -> None:
    model = TSBForecaster().fit([8.0])
    out = model.predict(1)
    assert np.all(np.isfinite(out))
    assert out[0] >= 0.0


# --- 5. Not fitted -----------------------------------------------------------
def test_predict_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        TSBForecaster().predict(3)


# --- 6 & 7. No leakage + end-to-end backtest --------------------------------
def test_end_to_end_rolling_origin_backtest() -> None:
    values = np.zeros(24)
    values[2::3] = 15.0
    result = rolling_origin_backtest(
        values, TSBForecaster(), initial_train_size=12, horizon=2, step=2
    )
    assert result["n_folds"] == 6
    for fold in result["folds"]:
        assert fold["train_index"].max() < fold["test_index"].min()
    assert np.isfinite(result["metrics"]["wmape"])
    assert result["metrics"]["wmape"] >= 0.0
