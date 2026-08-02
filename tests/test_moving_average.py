"""Standard test battery for the Moving Average forecaster (Tier 1)."""

import inspect

import numpy as np
import pytest

from src.evaluation.backtest import rolling_origin_backtest
from src.models.base import BaseForecaster, NotFittedError
from src.models.moving_average import MovingAverageForecaster


# --- 1. Interface conformance ------------------------------------------------
def test_is_baseforecaster_with_metadata() -> None:
    model = MovingAverageForecaster()
    assert isinstance(model, BaseForecaster)
    assert model.name == "moving_average"
    assert model.tier == 1
    assert model.requires_exog is False


def test_fit_predict_signatures() -> None:
    fit_params = list(inspect.signature(MovingAverageForecaster.fit).parameters)
    predict_params = list(
        inspect.signature(MovingAverageForecaster.predict).parameters
    )
    assert fit_params[:3] == ["self", "y", "X"]
    assert predict_params[:3] == ["self", "horizon", "X"]


def test_fit_returns_self() -> None:
    model = MovingAverageForecaster()
    assert model.fit([1, 2, 3]) is model
    assert model.is_fitted


# --- 2. Shape contract -------------------------------------------------------
def test_predict_returns_horizon_length() -> None:
    model = MovingAverageForecaster(window=2).fit([10, 20, 30, 40])
    out = model.predict(horizon=5)
    assert len(out) == 5
    assert np.asarray(out).shape == (5,)


# --- 3. Deterministic baseline (hand-calculated) ----------------------------
def test_deterministic_window_2() -> None:
    # mean of last 2 of [10,20,30,40] = (30+40)/2 = 35, flat across horizon.
    model = MovingAverageForecaster(window=2).fit([10, 20, 30, 40])
    out = model.predict(3)
    assert np.allclose(out, [35.0, 35.0, 35.0])


def test_deterministic_window_3() -> None:
    # mean of last 3 = (20+30+40)/3 = 30.
    model = MovingAverageForecaster(window=3).fit([10, 20, 30, 40])
    assert model.predict(1)[0] == pytest.approx(30.0)


def test_default_window_comes_from_config() -> None:
    # config/config.yaml sets models.moving_average.window = 3.
    assert MovingAverageForecaster().window == 3


# --- 4. Edge cases -----------------------------------------------------------
def test_history_shorter_than_window_uses_all() -> None:
    model = MovingAverageForecaster(window=5).fit([4, 8])
    assert model.predict(1)[0] == pytest.approx(6.0)  # mean(4, 8)


def test_window_one_is_valid_boundary() -> None:
    """window=1 is allowed (>= 1) and forecasts the last value."""
    model = MovingAverageForecaster(window=1)
    assert model.window == 1
    model.fit([10, 20, 30, 40])
    assert model.predict(1)[0] == pytest.approx(40.0)  # mean of last 1


def test_window_zero_is_rejected() -> None:
    """window < 1 is rejected (pins the >= 1 boundary)."""
    with pytest.raises(ValueError):
        MovingAverageForecaster(window=0)


def test_all_zero_series() -> None:
    model = MovingAverageForecaster(window=3).fit([0, 0, 0, 0])
    assert model.predict(2).tolist() == [0.0, 0.0]


def test_nan_within_window_is_ignored() -> None:
    # last 2 of [10,20,nan,40] = [nan, 40] -> nan-aware mean = 40.
    model = MovingAverageForecaster(window=2).fit([10, 20, np.nan, 40])
    assert model.predict(1)[0] == pytest.approx(40.0)


def test_all_nan_window_yields_zero() -> None:
    model = MovingAverageForecaster(window=2).fit([np.nan, np.nan])
    assert model.predict(1)[0] == 0.0


def test_empty_series_raises() -> None:
    with pytest.raises(ValueError):
        MovingAverageForecaster().fit([])


# --- 5. Not fitted -----------------------------------------------------------
def test_predict_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        MovingAverageForecaster().predict(3)


# --- 6. No future-data leakage ----------------------------------------------
def test_no_leakage_uses_only_training_window() -> None:
    """Forecast depends only on fitted (past) data, not on anything later."""
    model = MovingAverageForecaster(window=2).fit([10, 20, 30, 40])
    # mean of last 2 training points = 35; future actuals never enter predict.
    assert model.predict(10).tolist() == [35.0] * 10


# --- 7. End-to-end through the backtest harness ------------------------------
def test_end_to_end_rolling_origin_backtest() -> None:
    values = np.arange(1, 21, dtype=float)  # 1..20
    result = rolling_origin_backtest(
        values,
        MovingAverageForecaster(window=3),
        initial_train_size=10,
        horizon=2,
        step=2,
    )
    # train_end = 10,12,14,16,18 -> 5 folds.
    assert result["n_folds"] == 5
    # Fold 1 trains on 1..10; mean of last 3 = (8+9+10)/3 = 9 -> proves no leak.
    assert result["folds"][0]["forecast"][0] == pytest.approx(9.0)
    wmape_value = result["metrics"]["wmape"]
    assert np.isfinite(wmape_value)
    assert wmape_value >= 0.0
