"""Standard test battery for the SARIMAX forecaster (Tier 2)."""

import inspect

import numpy as np
import pandas as pd
import pytest

from src.calendar.features import PHASE_NORMAL, PHASE_TET_HOLIDAY
from src.evaluation.backtest import rolling_origin_backtest
from src.models.base import BaseForecaster, NotFittedError
from src.models.sarimax import SarimaxForecaster


def _tet_series(n: int = 48, base: float = 100.0, tet_bump: float = 150.0):
    """Mild upward trend with a recurring Tet spike every 12 steps."""
    values = base + 0.3 * np.arange(n)
    phases = np.array([PHASE_NORMAL] * n, dtype=object)
    for i in range(5, n, 12):
        values[i] += tet_bump
        phases[i] = PHASE_TET_HOLIDAY
    return values, phases


# --- 1. Interface conformance ------------------------------------------------
def test_is_baseforecaster_with_metadata() -> None:
    model = SarimaxForecaster()
    assert isinstance(model, BaseForecaster)
    assert model.name == "sarimax"
    assert model.tier == 2
    assert model.requires_exog is True


def test_fit_predict_signatures() -> None:
    fit_params = list(inspect.signature(SarimaxForecaster.fit).parameters)
    predict_params = list(inspect.signature(SarimaxForecaster.predict).parameters)
    assert fit_params[:3] == ["self", "y", "X"]
    assert predict_params[:3] == ["self", "horizon", "X"]


def test_fit_returns_self() -> None:
    values, _ = _tet_series()
    model = SarimaxForecaster()
    assert model.fit(values) is model
    assert model.is_fitted


# --- 2. Shape contract -------------------------------------------------------
def test_predict_returns_horizon_length() -> None:
    values, _ = _tet_series()
    model = SarimaxForecaster().fit(values)
    out = model.predict(horizon=4)
    assert np.asarray(out).shape == (4,)


# --- 3. Deterministic-ish baseline -------------------------------------------
def test_baseline_forecast_is_finite_and_plausible() -> None:
    values, _ = _tet_series(n=36)
    model = SarimaxForecaster(order=(1, 0, 0)).fit(values)
    out = model.predict(3)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0.0)
    # Plausibility: nowhere near absurd relative to the observed range.
    assert np.all(out <= values.max() * 3)


# --- Tet awareness -----------------------------------------------------------
def test_responds_to_tet_exog() -> None:
    """With the Tet exog, a Tet-phase forecast differs from a normal one."""
    values, phases = _tet_series(n=48, tet_bump=150.0)
    model = SarimaxForecaster(order=(1, 0, 0)).fit(values, X={"tet_phase": phases})
    assert model.used_fallback is False  # a real SARIMAX fit, not the fallback

    tet = model.predict(1, X={"tet_phase": [PHASE_TET_HOLIDAY]})[0]
    normal = model.predict(1, X={"tet_phase": [PHASE_NORMAL]})[0]
    assert tet > normal + 10.0


# --- 4. FALLBACK (hard requirement) ------------------------------------------
def test_fallback_on_short_history_does_not_crash() -> None:
    model = SarimaxForecaster().fit([1.0, 2.0, 3.0])  # below _MIN_OBS
    assert model.used_fallback is True
    out = model.predict(4)
    assert out.shape == (4,)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0.0)


def test_fallback_value_is_history_mean() -> None:
    model = SarimaxForecaster().fit([10.0, 20.0, 30.0])  # short -> fallback
    out = model.predict(2)
    assert np.allclose(out, 20.0)  # mean(10,20,30)


# --- 5. Not fitted -----------------------------------------------------------
def test_predict_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        SarimaxForecaster().predict(3)


# --- Edge cases --------------------------------------------------------------
def test_all_zero_series() -> None:
    model = SarimaxForecaster().fit([0.0] * 24)
    out = model.predict(3)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0.0)


def test_nan_handling() -> None:
    values, _ = _tet_series(n=24)
    values[7] = np.nan
    model = SarimaxForecaster(order=(1, 0, 0)).fit(values)
    out = model.predict(2)
    assert np.all(np.isfinite(out))


def test_empty_series_raises() -> None:
    with pytest.raises(ValueError):
        SarimaxForecaster().fit([])


# --- 6 & 7. No leakage + end-to-end backtest with exog -----------------------
def test_end_to_end_rolling_origin_backtest_with_tet_exog() -> None:
    values, phases = _tet_series(n=36)
    exog = pd.DataFrame({"tet_phase": phases})
    result = rolling_origin_backtest(
        values,
        SarimaxForecaster(),
        initial_train_size=24,
        horizon=6,
        step=6,
        exog=exog,
    )
    assert result["n_folds"] == 2
    for fold in result["folds"]:
        assert fold["train_index"].max() < fold["test_index"].min()
    assert np.isfinite(result["metrics"]["wmape"])
    assert result["metrics"]["wmape"] >= 0.0
