"""Standard battery for the Ensemble forecaster (Tier 3).

The point of an ensemble is not to win — it is to be hard to be badly wrong
with. So alongside the usual interface/shape/edge-case checks, these tests pin
the two things that make it trustworthy: the weights come from BACKTESTED error
on training data only (no leakage), and one broken member cannot take the
forecast down with it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.calendar.features import tet_phase
from src.evaluation.backtest import rolling_origin_backtest
from src.models.base import BaseForecaster, NotFittedError
from src.models.ensemble import (
    WEIGHTING_EQUAL,
    WEIGHTING_INVERSE_ERROR,
    EnsembleForecaster,
    load_ensemble_config,
)

FAST = ["moving_average", "holt_winters"]


def _series(n: int = 72, tet_lift: float = 60.0, trend: float = 1.5):
    dates = pd.date_range("2019-01-01", periods=n, freq="MS")
    phases = [tet_phase(d.date()) for d in dates]
    y = np.array(
        [100 + i * trend + (tet_lift if p != "normal" else 0.0)
         for i, p in enumerate(phases)],
        dtype=float,
    )
    X = pd.DataFrame({"date": dates, "tet_phase": phases})
    return y, X


def _future(start: str = "2025-01-01", n: int = 4):
    dates = pd.date_range(start, periods=n, freq="MS")
    return pd.DataFrame(
        {"date": dates, "tet_phase": [tet_phase(d.date()) for d in dates]}
    )


# --- 1. interface conformance --------------------------------------------------
def test_implements_the_base_interface() -> None:
    model = EnsembleForecaster()
    assert isinstance(model, BaseForecaster)
    assert model.name == "ensemble"
    assert model.tier == 3
    assert model.requires_exog is True


def test_predict_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        EnsembleForecaster().predict(3)


def test_empty_series_raises() -> None:
    with pytest.raises(ValueError):
        EnsembleForecaster(members=FAST).fit(np.array([]))


@pytest.mark.parametrize("horizon", [0, -1])
def test_invalid_horizon_raises(horizon: int) -> None:
    y, X = _series()
    model = EnsembleForecaster(members=FAST).fit(y, X=X)
    with pytest.raises(ValueError):
        model.predict(horizon, X=_future())


# --- 2. shape contract ---------------------------------------------------------
@pytest.mark.parametrize("horizon", [1, 3, 6])
def test_predict_returns_exactly_the_horizon(horizon: int) -> None:
    y, X = _series()
    model = EnsembleForecaster(members=FAST).fit(y, X=X)
    preds = model.predict(horizon, X=_future(n=horizon))
    assert preds.shape == (horizon,)
    assert np.isfinite(preds).all()


# --- 3. deterministic baseline -------------------------------------------------
def test_equal_weighting_is_the_plain_average_of_its_members() -> None:
    """Hand-checkable: with equal weights the result IS the member mean."""
    from src.models.registry import get_model

    y, X = _series()
    future = _future()
    ensemble = EnsembleForecaster(members=FAST, weighting=WEIGHTING_EQUAL).fit(y, X=X)

    members = [get_model(n)().fit(y, X=X).predict(4, X=future) for n in FAST]
    expected = np.mean(np.vstack(members), axis=0)
    np.testing.assert_allclose(ensemble.predict(4, X=future), expected, rtol=1e-9)


def test_equal_weights_are_actually_equal() -> None:
    y, X = _series()
    weights = EnsembleForecaster(members=FAST, weighting=WEIGHTING_EQUAL).fit(
        y, X=X
    ).get_weights()
    assert set(weights) == set(FAST)
    assert all(abs(w - 0.5) < 1e-9 for w in weights.values())


def test_weights_always_sum_to_one() -> None:
    y, X = _series()
    for weighting in (WEIGHTING_EQUAL, WEIGHTING_INVERSE_ERROR):
        weights = EnsembleForecaster(members=FAST, weighting=weighting).fit(
            y, X=X
        ).get_weights()
        assert sum(weights.values()) == pytest.approx(1.0)


def test_inverse_error_favours_the_more_accurate_member() -> None:
    """The weighting must reflect measured accuracy, not member order.

    On a trending, Tet-driven series Holt-Winters backtests better than a flat
    moving average, so it must carry more weight — otherwise "inverse_error"
    is just an equal average wearing a different name.
    """
    y, X = _series()
    weights = EnsembleForecaster(members=FAST, weighting=WEIGHTING_INVERSE_ERROR).fit(
        y, X=X
    ).get_weights()

    scores = {}
    for name in FAST:
        from src.models.registry import get_model
        result = rolling_origin_backtest(y, get_model(name)(), 60, 3, 3, exog=X)
        scores[name] = result["metrics"]["wmape"]

    better = min(scores, key=scores.get)
    worse = max(scores, key=scores.get)
    assert weights[better] > weights[worse], (
        f"weights {weights} do not follow backtest error {scores}"
    )


# --- 4. Tet awareness ----------------------------------------------------------
def test_forecast_responds_to_tet_phases() -> None:
    """Members see the exog, so the blend must inherit their Tet response."""
    y, X = _series(tet_lift=120.0)
    model = EnsembleForecaster(members=FAST).fit(y, X=X)

    dates = pd.date_range("2025-01-01", periods=6, freq="MS")
    future = pd.DataFrame(
        {"date": dates, "tet_phase": [tet_phase(d.date()) for d in dates]}
    )
    preds = model.predict(6, X=future)

    is_tet = np.array([p != "normal" for p in future["tet_phase"]])
    assert is_tet.any() and (~is_tet).any(), "test needs both Tet and normal periods"
    assert preds[is_tet].mean() > preds[~is_tet].mean() * 1.15


# --- 5. no leakage -------------------------------------------------------------
def test_weights_do_not_depend_on_the_future() -> None:
    """Weights come from backtested TRAINING error, never from the horizon.

    Fitting on identical history and predicting two very different futures must
    produce identical weights; if the horizon could influence them, the model
    would be scoring itself on data it is supposed to be predicting.
    """
    y, X = _series()
    first = EnsembleForecaster(members=FAST).fit(y, X=X)
    second = EnsembleForecaster(members=FAST).fit(y, X=X)

    first.predict(4, X=_future("2025-01-01"))
    second.predict(4, X=_future("2025-07-01"))
    assert first.get_weights() == second.get_weights()


def test_short_history_falls_back_to_equal_weights() -> None:
    """Too short to backtest -> no ranking is invented from nothing."""
    y, X = _series(n=8)
    weights = EnsembleForecaster(members=FAST).fit(y, X=X).get_weights()
    assert len(set(round(w, 9) for w in weights.values())) == 1


# --- 6. robustness -------------------------------------------------------------
def test_a_broken_member_is_dropped_and_the_rest_still_forecast() -> None:
    """One bad model must not take a whole SKU's forecast down."""
    y, X = _series()
    model = EnsembleForecaster(members=["moving_average", "no_such_model"]).fit(y, X=X)

    assert set(model.get_weights()) == {"moving_average"}
    preds = model.predict(4, X=_future())
    assert preds.shape == (4,) and np.isfinite(preds).all()


def test_all_members_failing_degrades_instead_of_crashing() -> None:
    y, X = _series()
    model = EnsembleForecaster(members=["no_such_model", "also_missing"]).fit(y, X=X)
    preds = model.predict(3, X=_future(n=3))
    assert preds.shape == (3,)
    assert np.isfinite(preds).all() and (preds >= 0).all()


# --- 7. edge cases -------------------------------------------------------------
def test_all_zero_series_forecasts_zero() -> None:
    y, X = _series()
    preds = EnsembleForecaster(members=FAST).fit(np.zeros_like(y), X=X).predict(
        3, X=_future(n=3)
    )
    assert np.allclose(preds, 0.0)


def test_nan_values_are_handled() -> None:
    y, X = _series()
    y[5] = np.nan
    preds = EnsembleForecaster(members=FAST).fit(y, X=X).predict(3, X=_future(n=3))
    assert np.isfinite(preds).all()


def test_forecast_is_never_negative() -> None:
    y, X = _series(trend=-3.0)
    preds = EnsembleForecaster(members=FAST).fit(y, X=X).predict(6, X=_future(n=6))
    assert (preds >= 0).all()


def test_works_without_exog() -> None:
    """Members that need no exog must still combine cleanly."""
    y, _ = _series()
    preds = EnsembleForecaster(members=["moving_average"]).fit(y).predict(3)
    assert preds.shape == (3,) and np.isfinite(preds).all()


# --- 8. config + end-to-end ----------------------------------------------------
def test_config_supplies_the_default_members() -> None:
    cfg = load_ensemble_config()
    assert cfg["members"] and isinstance(cfg["members"], list)
    assert cfg["weighting"] in (WEIGHTING_EQUAL, WEIGHTING_INVERSE_ERROR)


def test_end_to_end_backtest_runs() -> None:
    """The harness that scores every other model must drive this one too."""
    y, X = _series()
    result = rolling_origin_backtest(
        y, EnsembleForecaster(members=FAST), 60, 3, 3, exog=X
    )
    assert result["folds"]
    assert np.isfinite(result["metrics"]["wmape"])


# --- gaps found by mutation testing (session 42) --------------------------------
def test_inverse_error_weights_are_normalised() -> None:
    """Weights are exposed for a planner to review, and a weighted average is
    only an average if they sum to one.

    NOTE ON A MUTANT THIS CANNOT KILL, checked by applying it by hand: changing
    `value / total` to `value * total` inside `_backtest_weights` survives, and
    no test can kill it. `fit` normalises the weights AGAIN before storing them,
    so scaling them all by the same constant beforehand cancels out exactly.
    That mutant is equivalent, not a gap — and the second normalisation is
    therefore redundant, which is worth knowing before anyone "simplifies" it.

    The assertion below is still worth having: it pins the invariant a planner
    actually relies on, wherever the normalisation happens to live.
    """
    y, X = _series()
    model = EnsembleForecaster(members=FAST, weighting="inverse_error").fit(y, X=X)

    weights = model.get_weights()
    assert weights, "no weights were produced"
    assert sum(weights.values()) == pytest.approx(1.0)
    assert all(0.0 <= w <= 1.0 for w in weights.values())


def test_a_member_returning_the_wrong_length_is_dropped() -> None:
    """A member whose output is finite but the wrong SHAPE must be discarded.

    Accepting it would broadcast against the running total — either an error in
    front of the customer or, worse, a silently reshaped forecast.
    """
    class WrongLength(BaseForecaster):
        name, tier, requires_exog = "wrong_length", 1, False

        def fit(self, y, X=None):
            self._is_fitted = True
            return self

        def predict(self, horizon, X=None):
            return np.ones(horizon + 2, dtype=float)   # finite, but too long

    y, X = _series()
    model = EnsembleForecaster(members=FAST).fit(y, X=X)
    model._fitted["wrong_length"] = WrongLength().fit(y)
    model._weights["wrong_length"] = 0.5

    preds = model.predict(4, X=_future(n=4))
    assert preds.shape == (4,)
    assert np.isfinite(preds).all()


def test_every_member_failing_at_predict_falls_back_instead_of_dividing_by_zero() -> None:
    """With nothing left to average, the weight total is zero. Dividing by it
    would hand the planner NaN dressed as a forecast."""
    class Boom(BaseForecaster):
        name, tier, requires_exog = "boom", 1, False

        def fit(self, y, X=None):
            self._is_fitted = True
            return self

        def predict(self, horizon, X=None):
            raise RuntimeError("member exploded at predict time")

    y, X = _series()
    model = EnsembleForecaster(members=FAST).fit(y, X=X)
    model._fitted = {"boom": Boom().fit(y)}
    model._weights = {"boom": 1.0}

    preds = model.predict(4, X=_future(n=4))
    assert preds.shape == (4,)
    assert np.isfinite(preds).all(), "an all-failed ensemble produced NaN"
    assert (preds >= 0).all()
