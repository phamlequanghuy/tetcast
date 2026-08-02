"""Standard test battery for the Holt-Winters forecaster (Tier 1)."""

import inspect

import numpy as np
import pytest

from src.calendar.features import PHASE_NORMAL, PHASE_TET_HOLIDAY
from src.evaluation.backtest import rolling_origin_backtest
from src.models.base import BaseForecaster, NotFittedError
from src.models.holt_winters import HoltWintersForecaster


def _tet_series(n: int = 24, base: float = 100.0, tet_mult: float = 2.0):
    """Constant base demand with a Tet spike every 6th point."""
    values = np.full(n, base, dtype=float)
    phases = np.array([PHASE_NORMAL] * n, dtype=object)
    for i in range(5, n, 6):
        values[i] = base * tet_mult
        phases[i] = PHASE_TET_HOLIDAY
    return values, phases


# --- 1. Interface conformance ------------------------------------------------
def test_is_baseforecaster_with_metadata() -> None:
    model = HoltWintersForecaster()
    assert isinstance(model, BaseForecaster)
    assert model.name == "holt_winters"
    assert model.tier == 1
    assert model.requires_exog is True  # needs the Tet regressor


def test_fit_predict_signatures() -> None:
    fit_params = list(inspect.signature(HoltWintersForecaster.fit).parameters)
    predict_params = list(
        inspect.signature(HoltWintersForecaster.predict).parameters
    )
    assert fit_params[:3] == ["self", "y", "X"]
    assert predict_params[:3] == ["self", "horizon", "X"]


def test_fit_returns_self() -> None:
    model = HoltWintersForecaster()
    assert model.fit([1, 2, 3, 4, 5]) is model
    assert model.is_fitted


# --- 2. Shape contract -------------------------------------------------------
def test_predict_returns_horizon_length() -> None:
    model = HoltWintersForecaster().fit([10, 12, 14, 16, 18, 20])
    out = model.predict(horizon=4)
    assert np.asarray(out).shape == (4,)


# --- 3. Deterministic baseline ----------------------------------------------
def test_constant_series_forecasts_constant() -> None:
    """On a flat series with no Tet info, the Holt baseline stays near level."""
    model = HoltWintersForecaster().fit([100.0] * 24)
    out = model.predict(3)
    assert np.allclose(out, 100.0, atol=1.0)


# --- 4. Edge cases -----------------------------------------------------------
def test_short_history_does_not_crash() -> None:
    model = HoltWintersForecaster().fit([10.0, 20.0])  # below Holt minimum
    out = model.predict(3)
    assert out.shape == (3,)
    assert np.all(np.isfinite(out))


def test_nan_handling() -> None:
    model = HoltWintersForecaster().fit([100.0, np.nan, 100.0, 100.0, 100.0])
    out = model.predict(2)
    assert np.all(np.isfinite(out))


def test_missing_tet_history_degrades_gracefully() -> None:
    """With no Tet in history, a Tet-phase forecast equals the normal baseline."""
    model = HoltWintersForecaster().fit([100.0] * 12)  # all normal, no phases
    tet_forecast = model.predict(1, X=[PHASE_TET_HOLIDAY])[0]
    normal_forecast = model.predict(1, X=[PHASE_NORMAL])[0]
    assert tet_forecast == pytest.approx(normal_forecast)


def test_forecast_non_negative() -> None:
    model = HoltWintersForecaster().fit([50, 40, 30, 20, 10, 5])
    out = model.predict(6)
    assert np.all(out >= 0.0)


# --- 5. Not fitted -----------------------------------------------------------
def test_predict_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        HoltWintersForecaster().predict(3)


# --- Tet awareness: the model RESPONDS to Tet features -----------------------
def test_responds_to_tet_features() -> None:
    """Feeding Tet phases changes the forecast around Tet vs normal periods."""
    values, phases = _tet_series(n=24, base=100.0, tet_mult=2.0)
    model = HoltWintersForecaster().fit(values, X=phases)

    tet_forecast = model.predict(1, X=[PHASE_TET_HOLIDAY])[0]
    normal_forecast = model.predict(1, X=[PHASE_NORMAL])[0]

    # The learned Tet factor (~2x) must lift the Tet-period forecast clearly.
    assert tet_forecast > normal_forecast * 1.5
    assert normal_forecast == pytest.approx(100.0, abs=10.0)


def test_without_tet_features_no_spike() -> None:
    """Same data but no phases supplied -> baseline absorbs spikes, no 2x jump."""
    values, _ = _tet_series(n=24)
    model = HoltWintersForecaster().fit(values)  # no X
    out = model.predict(1)
    # Pure baseline near the overall mean, nowhere near the 200 Tet spike.
    assert out[0] < 160.0


# --- 6 & 7. No leakage + end-to-end through the backtest harness -------------
def test_end_to_end_rolling_origin_backtest_with_tet_exog() -> None:
    values, phases = _tet_series(n=24, base=100.0, tet_mult=2.0)
    result = rolling_origin_backtest(
        values,
        HoltWintersForecaster(),
        initial_train_size=12,
        horizon=2,
        step=2,
        exog=phases,
    )
    assert result["n_folds"] == 6
    # No leakage: every training index strictly precedes the test indices.
    for fold in result["folds"]:
        assert fold["train_index"].max() < fold["test_index"].min()
    wmape_value = result["metrics"]["wmape"]
    assert np.isfinite(wmape_value)
    assert wmape_value >= 0.0
