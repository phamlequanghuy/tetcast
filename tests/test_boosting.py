"""Standard battery for the gradient-boosting forecasters (Tier 3).

XGBoost and LightGBM share `_boosting`, so both run the same battery — a bug in
the shared machinery must fail for both, and anything library-specific still
gets its own case.

The battery is deliberately heavy on two things a tree-based forecaster gets
wrong in ways a planner would not notice:

- FEATURE ALIGNMENT between fit and predict. The Tet one-hot emits a column per
  phase it OBSERVES, and a 6-period horizon contains fewer phases than 7 years
  of history. The first implementation shipped with mismatched widths; every
  prediction silently fell back to a flat mean while still looking like a
  forecast. That is the regression test below.
- The DOCUMENTED LIMITATIONS (no extrapolation, compounding recursive error).
  Pinned as tests so nobody mistakes them for bugs later — or quietly forgets
  them when quoting accuracy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.calendar.features import tet_phase
from src.evaluation.backtest import rolling_origin_backtest
from src.models._boosting import build_supervised
from src.models.base import BaseForecaster, NotFittedError
from src.models.lightgbm_model import LightGBMForecaster, load_lightgbm_config
from src.models.xgboost_model import XGBoostForecaster, load_xgboost_config

MODELS = [XGBoostForecaster, LightGBMForecaster]
IDS = ["xgboost", "lightgbm"]


def _series(n: int = 84, tet_lift: float = 80.0, trend: float = 0.5):
    dates = pd.date_range("2018-01-01", periods=n, freq="MS")
    phases = [tet_phase(d.date()) for d in dates]
    y = np.array(
        [100 + i * trend + (tet_lift if p != "normal" else 0.0)
         for i, p in enumerate(phases)],
        dtype=float,
    )
    return y, pd.DataFrame({"date": dates, "tet_phase": phases})


def _future(start: str = "2025-01-01", n: int = 5):
    dates = pd.date_range(start, periods=n, freq="MS")
    return pd.DataFrame(
        {"date": dates, "tet_phase": [tet_phase(d.date()) for d in dates]}
    )


# --- 1. interface conformance --------------------------------------------------
@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_implements_the_base_interface(cls) -> None:
    model = cls()
    assert isinstance(model, BaseForecaster)
    assert model.tier == 3
    assert model.requires_exog is True
    assert model.name in ("xgboost", "lightgbm")


@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_predict_before_fit_raises(cls) -> None:
    with pytest.raises(NotFittedError):
        cls().predict(3)


@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_empty_series_raises(cls) -> None:
    with pytest.raises(ValueError):
        cls().fit(np.array([]))


@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_invalid_horizon_raises(cls) -> None:
    y, X = _series()
    model = cls().fit(y, X=X)
    with pytest.raises(ValueError):
        model.predict(0, X=_future())


# --- 2. shape contract ---------------------------------------------------------
@pytest.mark.parametrize("cls", MODELS, ids=IDS)
@pytest.mark.parametrize("horizon", [1, 3, 6])
def test_predict_returns_exactly_the_horizon(cls, horizon: int) -> None:
    y, X = _series()
    preds = cls().fit(y, X=X).predict(horizon, X=_future(n=horizon))
    assert preds.shape == (horizon,)
    assert np.isfinite(preds).all()


# --- 3. THE regression: fit/predict feature alignment --------------------------
@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_horizon_with_fewer_tet_phases_than_history_still_forecasts(cls) -> None:
    """The bug that shipped in the first draft of this model.

    Seven years of history contain every Tet phase; a five-month horizon
    contains two or three. The one-hot therefore produced a NARROWER frame at
    predict time, the regressor rejected it, and the model fell back to a flat
    mean — a perfectly plausible-looking forecast that carried no information.
    """
    y, X = _series()
    model = cls().fit(y, X=X)
    future = _future(n=5)

    history_phases = set(X["tet_phase"])
    horizon_phases = set(future["tet_phase"])
    assert horizon_phases < history_phases, "test needs the horizon to be narrower"

    preds = model.predict(5, X=future)
    assert model.used_fallback is False, "fell back instead of predicting"
    assert len(set(np.round(preds, 6))) > 1, (
        "every period identical — this is the flat-mean fallback wearing a "
        "forecast's clothes"
    )


# --- 4. Tet awareness ----------------------------------------------------------
@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_forecast_responds_to_tet_phases(cls) -> None:
    y, X = _series(tet_lift=120.0)
    future = _future(n=6)
    preds = cls().fit(y, X=X).predict(6, X=future)

    is_tet = np.array([p != "normal" for p in future["tet_phase"]])
    assert is_tet.any() and (~is_tet).any()
    assert preds[is_tet].mean() > preds[~is_tet].mean() * 1.15


# --- 5. no leakage -------------------------------------------------------------
def test_supervised_rows_only_see_the_past() -> None:
    """Row t is built from values strictly before t — the leakage guarantee."""
    values = np.arange(10, dtype=float)
    features, target = build_supervised(values, None, lags=3)

    assert features.shape == (7, 3)
    assert target.tolist() == list(range(3, 10))
    for row, actual in zip(features, target):
        assert all(value < actual for value in row)


def test_supervised_handles_a_series_shorter_than_the_lags() -> None:
    features, target = build_supervised(np.arange(2, dtype=float), None, lags=3)
    assert features.shape[0] == 0 and target.shape[0] == 0


# --- 6. documented limitations, pinned -----------------------------------------
@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_trees_do_not_extrapolate_a_trend(cls) -> None:
    """A known property, asserted so it is never mistaken for a bug.

    Trees predict a constant per leaf, so a strongly trending series is capped
    near the highest level seen in training. This is why boosting models are
    candidates for per-SKU selection, never a blanket default.
    """
    y, X = _series(n=84, tet_lift=0.0, trend=5.0)
    model = cls().fit(y, X=X)
    preds = model.predict(6, X=_future(n=6))

    if model.used_fallback:
        pytest.skip("library unavailable; extrapolation behaviour not exercised")
    assert preds.max() <= y.max() * 1.05, (
        "a tree extrapolated beyond its training range, which it cannot do — "
        "check whether the model still is what this test assumes"
    )


# --- 7. robustness / fallback --------------------------------------------------
@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_missing_library_degrades_to_a_mean_forecast(cls) -> None:
    """An absent optional dependency must cost accuracy, not the run."""
    class Unavailable(cls):  # type: ignore[misc, valid-type]
        def _make_regressor(self):
            raise ImportError("library not installed")

    y, X = _series()
    model = Unavailable().fit(y, X=X)
    preds = model.predict(4, X=_future(n=4))

    assert model.used_fallback is True
    assert preds.shape == (4,)
    assert np.isfinite(preds).all() and (preds >= 0).all()


@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_short_history_falls_back_instead_of_fitting_noise(cls) -> None:
    y, X = _series(n=6)
    model = cls().fit(y, X=X)
    assert model.used_fallback is True
    assert model.predict(2, X=_future(n=2)).shape == (2,)


# --- 8. edge cases -------------------------------------------------------------
@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_all_zero_series(cls) -> None:
    y, X = _series()
    preds = cls().fit(np.zeros_like(y), X=X).predict(3, X=_future(n=3))
    assert np.allclose(preds, 0.0)


@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_nan_values_are_handled(cls) -> None:
    y, X = _series()
    y[10] = np.nan
    preds = cls().fit(y, X=X).predict(3, X=_future(n=3))
    assert np.isfinite(preds).all()


@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_forecast_is_never_negative(cls) -> None:
    y, X = _series(tet_lift=0.0, trend=-1.0)
    preds = cls().fit(np.clip(y, 0, None), X=X).predict(6, X=_future(n=6))
    assert (preds >= 0).all()


@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_works_without_exog(cls) -> None:
    y, _ = _series()
    preds = cls().fit(y).predict(3)
    assert preds.shape == (3,) and np.isfinite(preds).all()


# --- 9. config + end-to-end ----------------------------------------------------
def test_config_defaults_are_sane() -> None:
    for loader in (load_xgboost_config, load_lightgbm_config):
        cfg = loader()
        assert cfg["lags"] >= 1
        assert cfg["n_estimators"] >= 1
        assert 0 < cfg["learning_rate"] <= 1


def test_lightgbm_defaults_suit_small_sku_series() -> None:
    """The library default min_child_samples (20) exceeds many SKU series."""
    assert load_lightgbm_config()["min_child_samples"] < 20


@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_end_to_end_backtest_runs(cls) -> None:
    y, X = _series()
    result = rolling_origin_backtest(y, cls(), 70, 3, 3, exog=X)
    assert result["folds"]
    assert np.isfinite(result["metrics"]["wmape"])


# --- 10. NOT default candidates, and why ---------------------------------------
def test_boosting_models_are_not_default_selection_candidates() -> None:
    """Measured: adding them makes the shipped forecast WORSE, not better.

    On the synthetic market (tests/accuracy, weekly, 3 rolling origins) the
    Tet-window WMAPE moved:

        Tier 1+2 only ............ 27.5%
        + xgboost ................ 32.6%
        + lightgbm ............... 28.2%
        + all three Tier 3 ....... 34.0%

    The mechanism is selection overfitting, and it is worth understanding
    rather than just avoiding. Given the full exog block, a boosted tree scores
    BETTER than Holt-Winters on the backtest folds (0.219 vs 0.179 on one SKU
    with the richer feature frame) — so the selector picks it — and then
    forecasts worse out of sample, because it cannot extrapolate and its
    recursive multi-step errors compound.

    So these stay REGISTERED and configurable but out of the defaults. Turning
    them on is a deliberate act for a client whose data justifies it, not a
    free upgrade. If someone adds them to the default lists, this test should
    fail and send them to re-measure first.

    SESSION 38-39 RE-EXAMINED THIS AND THE PIN SURVIVED, with better evidence.

    Session 38 added an optional selection guard (hold the most recent backtest
    fold out of scoring and use it as a veto, `selection.guards.holdout_folds`)
    aimed exactly at the mechanism above. With it enabled, Tier 3 looked
    promising on the five-SKU market: better than the shipped Tier 1+2 list on
    three of four seeds.

    Session 39 asked why that catalogue was so friendly, and the answer was that
    it grows only 2-8% a year — so nearly every test point sits inside the range
    the trees trained on, the one condition under which they do NOT fail. On a
    catalogue that also contains fast-growing and declining SKUs
    (`WIDE_CATALOGUE` in tests/accuracy/generate_market.py, shapes pinned by
    tests/test_market_generator.py), Tier 3 loses:

        market        T1+2    T1+2 +guard    +T3     +T3 +guard
        wide/default  33.3    33.4           39.0    41.0
        wide/seed 7   34.4    33.7           36.4    32.0

    Across six market/catalogue combinations Tier 3 wins some and loses badly on
    others, and the losses line up with the SKUs that TREND — the documented
    limitation appearing exactly where theory says it should. That is a far
    better reason to keep these out of the defaults than the single measurement
    session 34 had.

    Not noise either: repeats of an identical configuration differ by 0.0pp
    (measured, three repeats), so these gaps are real.

    Re-measure with: python -m tests.accuracy.run_selection_guard [--wide]
    """
    from src.selection.selector import load_selection_config

    cfg = load_selection_config()
    defaults = set(cfg["regular_candidates"]) | set(cfg["intermittent_candidates"])
    assert not ({"xgboost", "lightgbm", "ensemble"} & defaults), (
        "a Tier 3 model entered the default candidate list — re-run "
        "tests/accuracy/run_accuracy.py and check it actually helps first"
    )


# --- gaps found by mutation testing (session 42) --------------------------------
@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_the_training_size_check_counts_ROWS_not_columns(cls) -> None:
    """`features.shape[0] < _MIN_TRAINING_ROWS` guards against fitting a tree on
    almost no data. Reading shape[1] counts FEATURES instead, and the two only
    diverge when a model is configured with many lags on a short series — which
    is exactly the situation where fitting is least defensible.

    The fixture is built to separate them: 10 periods with `lags=6` yields
    4 training rows (below the guard) and 9 feature columns (above it). A first
    attempt used a wide block of extra driver columns and did NOT discriminate,
    because build_tet_exog keeps only the Tet features and drops the rest — both
    readings then fell back and the test proved nothing.
    """
    dates = pd.date_range("2024-08-01", periods=10, freq="MS")
    y = np.arange(10, dtype=float) + 100.0
    X = pd.DataFrame({"date": dates, "tet_phase": [tet_phase(d.date()) for d in dates]})

    model = cls(config={"lags": 6}).fit(y, X=X)
    assert model.used_fallback is True, (
        "fitted a gradient-boosted tree on 4 rows because the guard counted "
        "columns instead"
    )


@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_a_non_finite_prediction_does_not_poison_the_recursion(cls) -> None:
    """The forecast is recursive: each prediction is appended to the window that
    produces the next one. Substituting None for a non-finite value would put
    None into that window and every later period is built on it."""
    class NaNModel:
        def predict(self, rows):
            return np.array([float("nan")])

    y, X = _series()
    model = cls().fit(y, X=X)
    model._model = NaNModel()

    preds = model.predict(4, X=_future(n=4))
    assert preds.shape == (4,)
    assert np.isfinite(preds).all(), "a NaN prediction leaked into the forecast"


@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_a_tet_phase_absent_from_the_horizon_is_encoded_as_ABSENT(cls) -> None:
    """Columns missing at predict time are filled with 0, and the value matters.

    The one-hot emits a column per phase it OBSERVES, so a horizon that contains
    no Tet at all is missing those columns entirely. Filling them with 1 would
    tell the model every Tet phase is active at once, and a quiet mid-year
    horizon would be forecast as though it were the Tet peak.
    """
    y, X = _series(tet_lift=200.0)
    model = cls().fit(y, X=X)
    if model.used_fallback:
        pytest.skip("library unavailable; the encoding path is not exercised")

    quiet = pd.date_range("2025-06-01", periods=3, freq="MS")
    quiet_exog = pd.DataFrame(
        {"date": quiet, "tet_phase": [tet_phase(d.date()) for d in quiet]}
    )
    assert set(quiet_exog["tet_phase"]) == {"normal"}, "fixture must be Tet-free"

    preds = model.predict(3, X=quiet_exog)
    tet_level = float(np.max(y))
    assert preds.max() < tet_level * 0.9, (
        f"a Tet-free horizon forecast at {preds.max():.0f} against a Tet peak of "
        f"{tet_level:.0f} — missing phase columns are being read as present"
    )


@pytest.mark.parametrize("cls", MODELS, ids=IDS)
def test_a_zero_demand_series_falls_back_to_zero_not_one(cls) -> None:
    """The fallback floor is 0. Making it 1 invents a unit of demand for a SKU
    that sells nothing — small per period, and wrong in every one of them."""
    y = np.zeros(6)
    X = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=6, freq="MS"),
                      "tet_phase": ["normal"] * 6})

    model = cls().fit(y, X=X)
    preds = model.predict(3, X=_future(n=3))
    assert model.used_fallback is True
    assert preds.tolist() == [0.0, 0.0, 0.0]
