"""Standard test battery for the Prophet forecaster (Tier 2).

Tests that need a real Prophet fit use ``pytest.importorskip("prophet")`` so
they skip cleanly when the Prophet library is not installed. Interface, the
fallback path, and NotFittedError run WITHOUT Prophet (they must always work).
"""

import inspect

import numpy as np
import pandas as pd
import pytest

from src.calendar.features import tet_phase
from src.evaluation.backtest import rolling_origin_backtest
from src.models.base import BaseForecaster, NotFittedError
from src.models.prophet_model import ProphetForecaster


def _monthly_tet_data(start: str = "2016-01-01", months: int = 84):
    """Monthly series elevated on any non-normal (Tet-window) month, with dates."""
    dates = pd.date_range(start, periods=months, freq="MS")
    values = np.array(
        [100.0 + (120.0 if tet_phase(d.date()) != "normal" else 0.0) for d in dates]
    )
    return dates, values


# --- Always-on tests (no Prophet library required) ---------------------------
def test_is_baseforecaster_with_metadata() -> None:
    model = ProphetForecaster()
    assert isinstance(model, BaseForecaster)
    assert model.name == "prophet"
    assert model.tier == 2
    assert model.requires_exog is True


def test_fit_predict_signatures() -> None:
    fit_params = list(inspect.signature(ProphetForecaster.fit).parameters)
    predict_params = list(inspect.signature(ProphetForecaster.predict).parameters)
    assert fit_params[:3] == ["self", "y", "X"]
    assert predict_params[:3] == ["self", "horizon", "X"]


def test_predict_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        ProphetForecaster().predict(3)


def test_empty_series_raises() -> None:
    with pytest.raises(ValueError):
        ProphetForecaster().fit([])


def test_fallback_on_short_history_does_not_crash() -> None:
    """Short history -> mean fallback, no Prophet needed, no crash."""
    dates = pd.date_range("2020-01-01", periods=3, freq="MS")
    model = ProphetForecaster().fit([10.0, 20.0, 30.0], X={"date": dates})
    assert model.used_fallback is True
    out = model.predict(2, X={"date": pd.date_range("2020-04-01", periods=2, freq="MS")})
    assert out.shape == (2,)
    assert np.all(np.isfinite(out))
    assert np.allclose(out, 20.0)  # mean(10,20,30)


def test_fallback_when_no_dates_available() -> None:
    """No calendar dates -> Prophet cannot run -> fallback (still valid output)."""
    model = ProphetForecaster().fit([100.0] * 24)  # no X, no DatetimeIndex
    assert model.used_fallback is True
    out = model.predict(3)
    assert out.shape == (3,)
    assert np.all(out >= 0.0)


# --- Prophet-dependent tests (skip if the library is missing; marked slow) ---
@pytest.mark.slow
def test_baseline_forecast_is_finite_and_plausible() -> None:
    pytest.importorskip("prophet")
    dates, values = _monthly_tet_data(months=48)
    model = ProphetForecaster().fit(values, X={"date": dates})
    assert model.used_fallback is False
    future = pd.date_range("2020-01-01", periods=3, freq="MS")
    out = model.predict(3, X={"date": future})
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0.0)
    assert np.all(out <= values.max() * 3)


@pytest.mark.slow
def test_responds_to_tet_holiday() -> None:
    """A forecast on a Tet-window date is clearly higher than a normal month."""
    pytest.importorskip("prophet")
    dates, values = _monthly_tet_data(months=84)  # 2016-2022, several Tet seasons
    model = ProphetForecaster().fit(values, X={"date": dates})
    assert model.used_fallback is False

    tet = model.predict(1, X={"date": ["2023-02-01"]})[0]      # near Tet 2023 (Jan 22)
    normal = model.predict(1, X={"date": ["2023-07-01"]})[0]   # summer, no holiday
    assert tet > normal + 20.0


@pytest.mark.slow
def test_all_zero_series() -> None:
    pytest.importorskip("prophet")
    dates, _ = _monthly_tet_data(months=24)
    model = ProphetForecaster().fit([0.0] * 24, X={"date": dates})
    future = pd.date_range("2018-01-01", periods=3, freq="MS")
    out = model.predict(3, X={"date": future})
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0.0)


@pytest.mark.slow
def test_nan_handling() -> None:
    pytest.importorskip("prophet")
    dates, values = _monthly_tet_data(months=36)
    values[7] = np.nan
    model = ProphetForecaster().fit(values, X={"date": dates})
    future = pd.date_range("2019-01-01", periods=2, freq="MS")
    out = model.predict(2, X={"date": future})
    assert np.all(np.isfinite(out))


@pytest.mark.slow
def test_end_to_end_rolling_origin_backtest_with_dates() -> None:
    pytest.importorskip("prophet")
    dates, values = _monthly_tet_data(months=48)
    exog = pd.DataFrame({"date": dates})
    result = rolling_origin_backtest(
        values,
        ProphetForecaster(),
        initial_train_size=36,
        horizon=6,
        step=6,
        exog=exog,
    )
    assert result["n_folds"] == 2
    for fold in result["folds"]:
        assert fold["train_index"].max() < fold["test_index"].min()
    assert np.isfinite(result["metrics"]["wmape"])
    assert result["metrics"]["wmape"] >= 0.0
