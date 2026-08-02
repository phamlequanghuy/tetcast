"""Standard test battery for the Croston forecaster (Tier 2, intermittent demand)."""

import inspect

import numpy as np
import pytest

from src.evaluation.backtest import rolling_origin_backtest
from src.models.base import BaseForecaster, NotFittedError
from src.models.croston import CrostonForecaster


# --- 1. Interface conformance ------------------------------------------------
def test_is_baseforecaster_with_metadata() -> None:
    model = CrostonForecaster()
    assert isinstance(model, BaseForecaster)
    assert model.name == "croston"
    assert model.tier == 2
    assert model.requires_exog is False  # classical Croston has no Tet exog


def test_fit_predict_signatures() -> None:
    fit_params = list(inspect.signature(CrostonForecaster.fit).parameters)
    predict_params = list(inspect.signature(CrostonForecaster.predict).parameters)
    assert fit_params[:3] == ["self", "y", "X"]
    assert predict_params[:3] == ["self", "horizon", "X"]


def test_fit_returns_self() -> None:
    model = CrostonForecaster()
    assert model.fit([0, 0, 5, 0]) is model
    assert model.is_fitted


def test_invalid_alpha_rejected() -> None:
    with pytest.raises(ValueError):
        CrostonForecaster(alpha=0.0)
    with pytest.raises(ValueError):
        CrostonForecaster(alpha=1.5)


# --- 2. Shape contract -------------------------------------------------------
def test_predict_returns_horizon_length() -> None:
    model = CrostonForecaster().fit([0, 0, 20, 0, 0, 0, 20])
    out = model.predict(horizon=5)
    assert np.asarray(out).shape == (5,)
    # Croston produces a flat per-period forecast.
    assert len(set(out.tolist())) == 1


# --- 3. Deterministic baseline (hand-calculated) ----------------------------
def test_deterministic_size_over_interval() -> None:
    """Sale of 20 every 4 periods -> per-period demand = 20/4 = 5."""
    values = np.zeros(20)
    values[3::4] = 20  # sales at indices 3,7,11,15,19; interval 4, size 20
    model = CrostonForecaster().fit(values)
    assert model.predict(1)[0] == pytest.approx(5.0)


# --- 4. Intermittent-specific edge cases ------------------------------------
def test_all_zero_series_forecasts_zero() -> None:
    model = CrostonForecaster().fit([0, 0, 0, 0, 0])
    assert model.predict(3).tolist() == [0.0, 0.0, 0.0]


def test_dense_series_no_gaps_is_level() -> None:
    """A series that sells every period (no zeros) degenerates to its level."""
    model = CrostonForecaster().fit([10.0] * 12)
    # sizes all 10, intervals all 1 -> 10 / 1 = 10.
    assert model.predict(1)[0] == pytest.approx(10.0)


def test_single_sale_does_not_divide_by_zero() -> None:
    model = CrostonForecaster().fit([0, 0, 5, 0, 0])  # one sale at index 2
    out = model.predict(2)
    assert np.all(np.isfinite(out))
    assert out[0] == pytest.approx(5.0 / 3.0)  # size 5 over interval (2+1)


def test_nan_treated_as_no_sale() -> None:
    values = np.array([0, 0, 20, np.nan, 0, 0, 0, 20], dtype=float)
    model = CrostonForecaster().fit(values)
    out = model.predict(1)
    assert np.all(np.isfinite(out))
    assert out[0] >= 0.0


def test_forecast_is_non_negative() -> None:
    model = CrostonForecaster().fit([0, 0, 7, 0, 0, 0, 0, 3])
    assert np.all(model.predict(4) >= 0.0)


def test_empty_series_raises() -> None:
    with pytest.raises(ValueError):
        CrostonForecaster().fit([])


def test_short_history_single_value() -> None:
    model = CrostonForecaster().fit([8.0])  # one period, one sale
    assert model.predict(1)[0] == pytest.approx(8.0)  # size 8 / interval 1


# --- 5. Not fitted -----------------------------------------------------------
def test_predict_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        CrostonForecaster().predict(3)


# --- 6 & 7. No leakage + end-to-end backtest --------------------------------
def test_end_to_end_rolling_origin_backtest() -> None:
    values = np.zeros(24)
    values[2::3] = 15.0  # a sale every 3 periods
    result = rolling_origin_backtest(
        values, CrostonForecaster(), initial_train_size=12, horizon=2, step=2
    )
    assert result["n_folds"] == 6
    for fold in result["folds"]:
        assert fold["train_index"].max() < fold["test_index"].min()
    assert np.isfinite(result["metrics"]["wmape"])
    assert result["metrics"]["wmape"] >= 0.0
