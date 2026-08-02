"""Strict unit tests for evaluation metrics and the backtest harness."""

import numpy as np
import pandas as pd
import pytest

from src.calendar.features import (
    PHASE_NORMAL,
    PHASE_POST_TET_COLLAPSE,
    PHASE_PRE_TET_PEAK,
    PHASE_TET_HOLIDAY,
)
from src.evaluation.backtest import rolling_origin_backtest
from src.evaluation.metrics import bias, evaluate, mae, mape, rmse, wmape
from src.models.moving_average import MovingAverageForecaster

# Hand-computable example:
# |a - f| = [10, 10, 30], sum = 50 ; sum|a| = 600
ACTUAL = [100, 200, 300]
FORECAST = [90, 210, 330]


# --- Scalar metrics (exact hand-calculated values) ---------------------------
def test_wmape_exact() -> None:
    assert wmape(ACTUAL, FORECAST) == pytest.approx(50 / 600)


def test_mape_exact() -> None:
    # APE = [0.10, 0.05, 0.10] -> mean = 0.25/3
    assert mape(ACTUAL, FORECAST) == pytest.approx(0.25 / 3)


def test_bias_exact_and_sign() -> None:
    # sum(f - a) = -10 + 10 + 30 = +30 ; /600 -> +0.05 (over-forecast)
    result = bias(ACTUAL, FORECAST)
    assert result == pytest.approx(30 / 600)
    assert result > 0  # positive == over-forecast


def test_mae_exact() -> None:
    assert mae(ACTUAL, FORECAST) == pytest.approx(50 / 3)


def test_rmse_exact() -> None:
    # squared errors = [100, 100, 900] -> mean 1100/3
    assert rmse(ACTUAL, FORECAST) == pytest.approx(np.sqrt(1100 / 3))


def test_wmape_perfect_forecast_is_zero() -> None:
    assert wmape(ACTUAL, ACTUAL) == 0.0


def test_wmape_handles_zero_denominator_without_crash() -> None:
    # All-zero actuals -> total weight 0 -> safe 0.0, no division error.
    assert wmape([0, 0, 0], [5, 5, 5]) == 0.0


def test_wmape_custom_weights() -> None:
    # Weight only the first point -> WMAPE = APE of point 0 = 0.10
    assert wmape(ACTUAL, FORECAST, weights=[1, 0, 0]) == pytest.approx(0.10)


def test_mismatched_shapes_raise() -> None:
    with pytest.raises(ValueError):
        wmape([1, 2, 3], [1, 2])


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError):
        wmape([], [])


# --- evaluate: Tet vs non-Tet split -----------------------------------------
def test_evaluate_returns_all_metrics() -> None:
    result = evaluate(ACTUAL, FORECAST)
    for key in ("wmape", "mape", "bias", "rmse", "mae", "n"):
        assert key in result
    assert "tet" not in result  # no phase info supplied


def test_evaluate_splits_tet_and_non_tet() -> None:
    actual = [100, 100, 100, 100, 100, 100]
    # non-Tet points perfect; Tet points carry the error.
    forecast = [100, 100, 80, 120, 100, 100]
    phases = [
        PHASE_NORMAL,
        PHASE_NORMAL,
        PHASE_PRE_TET_PEAK,
        PHASE_TET_HOLIDAY,
        PHASE_POST_TET_COLLAPSE,
        PHASE_NORMAL,
    ]
    result = evaluate(actual, forecast, tet_features=phases)

    assert "tet" in result and "non_tet" in result
    assert result["tet"]["n"] == 3
    assert result["non_tet"]["n"] == 3
    # Tet WMAPE: |err| = [20, 20, 0] = 40 ; sum|a| = 300
    assert result["tet"]["wmape"] == pytest.approx(40 / 300)
    # Non-Tet forecast is perfect.
    assert result["non_tet"]["wmape"] == 0.0


def test_evaluate_splits_from_dates() -> None:
    # Dates around Tet 2024 (2024-02-10): one in peak, one far away (normal).
    dates = ["2024-02-05", "2024-07-01"]
    result = evaluate([100, 100], [80, 100], dates=dates)
    assert "tet" in result and "non_tet" in result
    assert result["tet"]["n"] == 1
    assert result["non_tet"]["n"] == 1


# --- Backtest harness --------------------------------------------------------
class NaiveLastValue:
    """Dummy model (BaseForecaster interface): predict the last training value."""

    def __init__(self) -> None:
        self._last: float = 0.0

    def fit(self, y: np.ndarray, X=None) -> "NaiveLastValue":
        self._last = float(np.asarray(y, dtype=float).ravel()[-1])
        return self

    def predict(self, horizon: int, X=None) -> np.ndarray:
        return np.full(horizon, self._last, dtype=float)


def test_backtest_no_leakage_train_before_test() -> None:
    """Every training index must be strictly before every test index."""
    values = np.arange(20, dtype=float)
    result = rolling_origin_backtest(
        values, NaiveLastValue(), initial_train_size=10, horizon=3, step=3
    )
    for fold in result["folds"]:
        assert fold["train_index"].max() < fold["test_index"].min()


def test_backtest_fold_count_and_horizon() -> None:
    """Fold count and per-fold forecast length match the configuration."""
    values = np.arange(20, dtype=float)
    result = rolling_origin_backtest(
        values, NaiveLastValue(), initial_train_size=10, horizon=3, step=3
    )
    # train_end starts at 10, advances by 3 while train_end + 3 <= 20: 10, 13, 16
    assert result["n_folds"] == 3
    for fold in result["folds"]:
        assert len(fold["forecast"]) == 3
        assert len(fold["actual"]) == 3


def test_backtest_naive_model_produces_sensible_metrics() -> None:
    """Backtest runs end-to-end with a dummy model and yields finite metrics."""
    values = np.arange(1, 21, dtype=float)  # strictly increasing
    result = rolling_origin_backtest(
        values, NaiveLastValue(), initial_train_size=10, horizon=2, step=2
    )
    wmape_value = result["metrics"]["wmape"]
    assert np.isfinite(wmape_value)
    assert wmape_value >= 0.0
    # Naive lags an increasing series, so it under-forecasts -> negative bias.
    assert result["metrics"]["bias"] < 0


def test_backtest_naive_predicts_last_train_value() -> None:
    """Sanity: naive forecast equals the last training value of each fold."""
    values = np.array([5, 5, 5, 5, 9, 9], dtype=float)
    result = rolling_origin_backtest(
        values, NaiveLastValue(), initial_train_size=4, horizon=1, step=1
    )
    # Fold 1: train [5,5,5,5] -> predict 5 ; Fold 2: train [...,9] -> predict 9
    assert result["folds"][0]["forecast"][0] == 5.0
    assert result["folds"][1]["forecast"][0] == 9.0


def test_backtest_raises_when_no_fold_fits() -> None:
    values = np.arange(5, dtype=float)
    with pytest.raises(ValueError):
        rolling_origin_backtest(
            values, NaiveLastValue(), initial_train_size=10, horizon=3, step=1
        )


# --- Mutation-hardening: metrics with zeros in actual (mutant a!=0 -> a!=1) ---
def test_wmape_with_zeros_in_actual() -> None:
    # a has a zero: |a-f|=[5,10,10], weights=|a|=[0,100,200].
    # contributions = [0, 10, 10] -> 20 ; total weight 300 -> 20/300.
    assert wmape([0, 100, 200], [5, 90, 210]) == pytest.approx(20 / 300)


def test_mape_with_zeros_in_actual() -> None:
    # The zero-actual point is excluded; only |100-90|/100 = 0.10 remains.
    assert mape([0, 100], [5, 90]) == pytest.approx(0.10)


# --- Mutation-hardening: WMAPE stays finite on extreme inputs (overflow) ------
def test_wmape_no_overflow_on_extreme_inputs() -> None:
    """A tiny non-zero actual with a large forecast must not overflow to inf."""
    result = wmape([1.0, 1e-303], [1e6, 1e6])
    assert np.isfinite(result)
    assert result >= 0.0


# --- Mutation-hardening: backtest with a pd.Series + DatetimeIndex ------------
def test_backtest_with_series_datetimeindex_splits_tet() -> None:
    """A Series with a DatetimeIndex drives the Tet vs non-Tet metric split."""
    # Weekly points around Tet 2024 (2024-02-10): early ones land in Tet phases,
    # later ones are normal -> the aggregate metrics must contain both splits.
    idx = pd.date_range("2024-01-07", periods=20, freq="W")
    series = pd.Series(np.arange(1, 21, dtype=float), index=idx)
    result = rolling_origin_backtest(
        series,
        MovingAverageForecaster(window=3),
        initial_train_size=4,
        horizon=2,
        step=1,
    )
    metrics = result["metrics"]
    assert "tet" in metrics
    assert "non_tet" in metrics
    assert np.isfinite(metrics["wmape"])
