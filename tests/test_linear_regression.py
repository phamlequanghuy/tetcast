"""Standard test battery for the Linear Regression forecaster (Tier 1)."""

import inspect

import numpy as np
import pandas as pd
import pytest

from src.calendar.features import (
    PHASE_NORMAL,
    PHASE_PRE_TET_PEAK,
    PHASE_TET_HOLIDAY,
)
from src.evaluation.backtest import rolling_origin_backtest
from src.models.base import BaseForecaster, NotFittedError
from src.models.linear_regression import LinearRegressionForecaster


# --- 1. Interface conformance ------------------------------------------------
def test_is_baseforecaster_with_metadata() -> None:
    model = LinearRegressionForecaster()
    assert isinstance(model, BaseForecaster)
    assert model.name == "linear_regression"
    assert model.tier == 1
    assert model.requires_exog is True


def test_fit_predict_signatures() -> None:
    fit_params = list(inspect.signature(LinearRegressionForecaster.fit).parameters)
    predict_params = list(
        inspect.signature(LinearRegressionForecaster.predict).parameters
    )
    assert fit_params[:3] == ["self", "y", "X"]
    assert predict_params[:3] == ["self", "horizon", "X"]


# --- 2. Shape contract -------------------------------------------------------
def test_predict_returns_horizon_length() -> None:
    promo = [0, 1] * 6
    y = [100 + 50 * p for p in promo]
    model = LinearRegressionForecaster().fit(y, X={"promo": promo})
    out = model.predict(3, X={"promo": [1, 0, 1]})
    assert np.asarray(out).shape == (3,)


# --- 3. Deterministic baseline (recovers known coefficients) ----------------
def test_recovers_known_linear_relationship() -> None:
    """sales = 100 + 50*promo -> learned coef ~50, intercept ~100."""
    promo = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    y = [100 + 50 * p for p in promo]
    model = LinearRegressionForecaster().fit(y, X={"promo": promo})
    coefs = model.get_coefficients()
    assert coefs["promo"] == pytest.approx(50.0, abs=1e-6)
    assert model.intercept_ == pytest.approx(100.0, abs=1e-6)


# --- Dummy-variable trap avoided --------------------------------------------
def test_phase_onehot_drops_reference() -> None:
    """One-hot phase columns = (#distinct phases) - 1; 'normal' is the reference."""
    phases = (
        [PHASE_NORMAL] * 6 + [PHASE_PRE_TET_PEAK] * 3 + [PHASE_TET_HOLIDAY] * 3
    )
    y = [100] * 6 + [150] * 3 + [200] * 3
    model = LinearRegressionForecaster().fit(y, X={"tet_phase": phases})
    phase_cols = [f for f in model.get_coefficients() if f.startswith("phase_")]
    # 3 distinct phases -> 2 dummy columns; normal dropped.
    assert len(phase_cols) == 2
    assert f"phase_{PHASE_NORMAL}" not in model.get_coefficients()


# --- Tet awareness -----------------------------------------------------------
def test_responds_to_tet_features() -> None:
    phases = [PHASE_NORMAL, PHASE_TET_HOLIDAY] * 6
    y = [100 if p == PHASE_NORMAL else 200 for p in phases]
    model = LinearRegressionForecaster().fit(y, X={"tet_phase": phases})
    tet = model.predict(1, X={"tet_phase": [PHASE_TET_HOLIDAY]})[0]
    normal = model.predict(1, X={"tet_phase": [PHASE_NORMAL]})[0]
    assert tet > normal * 1.5


# --- get_coefficients --------------------------------------------------------
def test_get_coefficients_returns_all_features() -> None:
    promo = [0, 1] * 6
    price = [10, 12] * 6
    y = list(range(12))
    model = LinearRegressionForecaster().fit(y, X={"promo": promo, "price": price})
    coefs = model.get_coefficients()
    assert isinstance(coefs, dict)
    assert "promo" in coefs and "price" in coefs


# --- 4. Edge cases -----------------------------------------------------------
def test_missing_promo_price_still_runs() -> None:
    """With only Tet features (no promo/price), the model still fits/predicts."""
    phases = [PHASE_NORMAL, PHASE_TET_HOLIDAY] * 6
    y = [100 if p == PHASE_NORMAL else 200 for p in phases]
    model = LinearRegressionForecaster().fit(y, X={"tet_phase": phases})
    out = model.predict(2, X={"tet_phase": [PHASE_TET_HOLIDAY, PHASE_NORMAL]})
    assert out.shape == (2,)
    assert "promo" not in model.get_coefficients()


def test_short_data_falls_back_without_crash() -> None:
    """Too few rows for the design -> safe mean fallback, still produces output."""
    model = LinearRegressionForecaster().fit([100.0], X={"promo": [1]})
    out = model.predict(3, X={"promo": [1, 0, 1]})
    assert out.shape == (3,)
    assert np.all(np.isfinite(out))


def test_all_zero_series() -> None:
    promo = [0, 1] * 6
    model = LinearRegressionForecaster().fit([0.0] * 12, X={"promo": promo})
    out = model.predict(2, X={"promo": [1, 1]})
    assert np.allclose(out, 0.0)


def test_nan_handling() -> None:
    promo = [0, 1] * 6
    y = [100, np.nan, 100, 150, 100, 150, 100, 150, 100, 150, 100, 150]
    model = LinearRegressionForecaster().fit(y, X={"promo": promo})
    out = model.predict(2, X={"promo": [1, 0]})
    assert np.all(np.isfinite(out))


def test_forecast_non_negative() -> None:
    # Strong negative price effect could drive a raw forecast below 0.
    price = list(range(1, 13))
    y = [100 - 8 * p for p in price]
    model = LinearRegressionForecaster().fit(y, X={"price": price})
    out = model.predict(3, X={"price": [50, 60, 70]})  # extrapolate downward
    assert np.all(out >= 0.0)


# --- 5. Not fitted -----------------------------------------------------------
def test_predict_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        LinearRegressionForecaster().predict(3)


def test_get_coefficients_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        LinearRegressionForecaster().get_coefficients()


# --- 6. No leakage + 7. end-to-end backtest with DataFrame exog -------------
def test_end_to_end_rolling_origin_backtest_with_dataframe_exog() -> None:
    n = 24
    phases = np.array([PHASE_NORMAL] * n, dtype=object)
    values = np.full(n, 100.0)
    for i in range(5, n, 6):
        phases[i] = PHASE_TET_HOLIDAY
        values[i] = 200.0
    exog = pd.DataFrame({"tet_phase": phases})

    result = rolling_origin_backtest(
        values,
        LinearRegressionForecaster(),
        initial_train_size=12,
        horizon=2,
        step=2,
        exog=exog,
    )
    assert result["n_folds"] == 6
    for fold in result["folds"]:
        assert fold["train_index"].max() < fold["test_index"].min()
    assert np.isfinite(result["metrics"]["wmape"])
    assert result["metrics"]["wmape"] >= 0.0
