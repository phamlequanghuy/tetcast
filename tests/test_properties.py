"""Property-based tests (hypothesis) for core invariants.

These complement the example-based tests: instead of fixed inputs they generate
hundreds of random valid inputs and assert invariants that must ALWAYS hold.
"""

import datetime

import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.calendar.features import (
    PHASE_NORMAL,
    PHASE_POST_TET_COLLAPSE,
    PHASE_PRE_TET_BUILDUP,
    PHASE_PRE_TET_PEAK,
    PHASE_TET_HOLIDAY,
    add_tet_features,
    days_to_tet,
    tet_phase,
)
from src.calendar.tet_lookup import get_supported_year_range
from src.evaluation.backtest import rolling_origin_backtest
from src.evaluation.metrics import wmape
from src.models.holt_winters import HoltWintersForecaster
from src.models.linear_regression import LinearRegressionForecaster
from src.models.moving_average import MovingAverageForecaster

VALID_PHASES = {
    PHASE_PRE_TET_BUILDUP,
    PHASE_PRE_TET_PEAK,
    PHASE_TET_HOLIDAY,
    PHASE_POST_TET_COLLAPSE,
    PHASE_NORMAL,
}

_MIN_YEAR, _MAX_YEAR = get_supported_year_range()
_SUPPORTED_DATES = st.dates(
    min_value=datetime.date(_MIN_YEAR, 1, 1),
    max_value=datetime.date(_MAX_YEAR, 12, 31),
)

_NON_NEG = st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False)
_FINITE = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)


# --- 1. Tier 1 models always forecast non-negative demand --------------------
@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    series=st.lists(_NON_NEG, min_size=1, max_size=40),
    horizon=st.integers(min_value=1, max_value=12),
)
def test_all_tier1_models_forecast_non_negative(series, horizon) -> None:
    for factory in (
        MovingAverageForecaster,
        HoltWintersForecaster,
        LinearRegressionForecaster,
    ):
        model = factory().fit(series)
        out = np.asarray(model.predict(horizon), dtype=float)
        assert out.shape == (horizon,)
        assert np.all(out >= 0.0), f"{factory.__name__} produced a negative forecast"


# --- 2. WMAPE invariants -----------------------------------------------------
# Realistic WMAPE domain: a value is either exactly 0 or has a sane magnitude.
# This excludes denormally-tiny non-zero actuals whose true relative error is
# astronomically large (a meaningless, overflow-prone regime for a volume metric).
_WMAPE_VAL = st.one_of(
    st.just(0.0),
    st.floats(min_value=1e-2, max_value=1e6, allow_nan=False, allow_infinity=False),
    st.floats(min_value=-1e6, max_value=-1e-2, allow_nan=False, allow_infinity=False),
)


@st.composite
def _actual_forecast_pair(draw):
    n = draw(st.integers(min_value=1, max_value=30))
    actual = draw(st.lists(_WMAPE_VAL, min_size=n, max_size=n))
    forecast = draw(st.lists(_WMAPE_VAL, min_size=n, max_size=n))
    return actual, forecast


@settings(max_examples=200, deadline=None)
@given(pair=_actual_forecast_pair())
def test_wmape_is_non_negative(pair) -> None:
    actual, forecast = pair
    assert wmape(actual, forecast) >= 0.0


@settings(max_examples=200, deadline=None)
@given(actual=st.lists(_FINITE, min_size=1, max_size=30))
def test_wmape_zero_on_perfect_forecast(actual) -> None:
    assert wmape(actual, actual) == 0.0


# --- 3. Calendar features never crash and return valid labels ----------------
@settings(max_examples=300, deadline=None)
@given(date=_SUPPORTED_DATES)
def test_days_to_tet_and_phase_are_well_defined(date) -> None:
    offset = days_to_tet(date)
    assert isinstance(offset, int)
    phase = tet_phase(date)
    assert phase in VALID_PHASES


# --- 4. Backtest never leaks: train index always before test index -----------
@st.composite
def _backtest_config(draw):
    n = draw(st.integers(min_value=3, max_value=40))
    initial = draw(st.integers(min_value=1, max_value=n - 1))
    horizon = draw(st.integers(min_value=1, max_value=n - initial))
    step = draw(st.integers(min_value=1, max_value=n))
    return n, initial, horizon, step


@settings(max_examples=200, deadline=None)
@given(config=_backtest_config())
def test_backtest_has_no_temporal_leakage(config) -> None:
    n, initial, horizon, step = config
    values = np.arange(1, n + 1, dtype=float)
    result = rolling_origin_backtest(
        values,
        MovingAverageForecaster(window=3),
        initial_train_size=initial,
        horizon=horizon,
        step=step,
    )
    for fold in result["folds"]:
        assert fold["train_index"].max() < fold["test_index"].min()


# --- 5. add_tet_features never mutates the input DataFrame --------------------
@settings(max_examples=100, deadline=None)
@given(
    rows=st.lists(
        st.tuples(_SUPPORTED_DATES, _FINITE), min_size=1, max_size=20
    )
)
def test_add_tet_features_does_not_mutate_input(rows) -> None:
    df = pd.DataFrame(
        {"date": [r[0] for r in rows], "value": [r[1] for r in rows]}
    )
    snapshot = df.copy(deep=True)
    _ = add_tet_features(df, "date")
    assert list(df.columns) == ["date", "value"]
    pd.testing.assert_frame_equal(df, snapshot)
