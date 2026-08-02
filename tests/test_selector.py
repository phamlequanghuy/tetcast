"""Strict tests for the per-SKU model selector."""

import numpy as np
import pandas as pd
import pytest

from src.calendar.features import tet_phase
from src.models.base import BaseForecaster
from src.models.moving_average import MovingAverageForecaster
from src.selection.selector import (
    default_candidates,
    load_selection_config,
    select_best_model,
    select_for_all_skus,
)


# --- helpers -----------------------------------------------------------------
class _Constant(BaseForecaster):
    """Fake model that always forecasts a fixed value (ignores everything)."""

    name = "const"
    tier = 1
    requires_exog = False

    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = float(value)

    def fit(self, y, X=None) -> "_Constant":
        self._is_fitted = True
        return self

    def predict(self, horizon, X=None):
        return np.full(horizon, self.value, dtype=float)


class _Boom(BaseForecaster):
    """Fake model that always raises (to test robustness)."""

    name = "boom"
    tier = 1
    requires_exog = False

    def fit(self, y, X=None):
        raise RuntimeError("boom in fit")

    def predict(self, horizon, X=None):
        raise RuntimeError("boom in predict")


def _step_seasonal(start: str = "2018-01-01", months: int = 60):
    """Monthly series: 150 on Tet-window months, 100 otherwise (with dates)."""
    dates = pd.date_range(start, periods=months, freq="MS")
    values = np.array(
        [150.0 if tet_phase(d.date()) != "normal" else 100.0 for d in dates]
    )
    return values, dates


def _trend(start: str = "2018-01-01", months: int = 48):
    dates = pd.date_range(start, periods=months, freq="MS")
    values = 10.0 + 5.0 * np.arange(months)
    return values, dates


# --- Candidate filtering -----------------------------------------------------
def test_candidate_filtering_intermittent_excludes_sarimax() -> None:
    values = np.zeros(40)
    values[::5] = 20  # 80% zeros -> intermittent
    cands = default_candidates(values)
    assert set(cands) <= {"croston", "tsb", "moving_average"}
    assert "sarimax" not in cands


def test_candidate_filtering_regular_includes_smooth_models() -> None:
    values = 100 + np.arange(40, dtype=float)  # dense, no zeros
    cands = default_candidates(values)
    assert "holt_winters" in cands and "sarimax" in cands
    assert "croston" not in cands
    # Prophet off by default (slow).
    assert "prophet" not in cands


# --- Picks the genuinely better model ----------------------------------------
def test_picks_trend_model_over_moving_average() -> None:
    # No dates -> pure Holt trend (no spurious Tet factors); HW must beat flat MA
    # on a strong linear trend, proving the selector scores by real accuracy.
    values, _ = _trend()
    result = select_best_model(
        values, candidate_models=["holt_winters", "moving_average"]
    )
    assert result["best_model"] == "holt_winters"


# --- Tet-weighted scoring (the subtle, important behaviour) -------------------
def test_tet_weight_changes_the_winner() -> None:
    """Model A nails non-Tet, B nails Tet; high Tet weight makes B win, low -> A."""
    values, dates = _step_seasonal()
    cands = {"A": lambda: _Constant(100), "B": lambda: _Constant(150)}
    base = load_selection_config()

    hi = select_best_model(values, cands, dates=dates, config={**base, "tet_weight": 0.7})
    lo = select_best_model(values, cands, dates=dates, config={**base, "tet_weight": 0.3})

    assert hi["best_model"] == "B"  # Tet-heavy weighting prefers the Tet specialist
    assert lo["best_model"] == "A"  # non-Tet weighting prefers the non-Tet specialist


# --- Robustness to failing models --------------------------------------------
def test_failing_model_is_skipped_not_fatal() -> None:
    values, dates = _trend()
    cands = {"boom": lambda: _Boom(), "moving_average": lambda: MovingAverageForecaster()}
    result = select_best_model(values, cands, dates=dates)
    assert result["best_model"] == "moving_average"
    assert result["scores"]["boom"] is None  # recorded as failed, transparently


def test_all_models_fail_falls_back_to_moving_average() -> None:
    values, dates = _trend()
    result = select_best_model(values, {"boom": lambda: _Boom()}, dates=dates)
    assert result["best_model"] == "moving_average"
    assert "Fallback" in result["reason"]


# --- Transparency ------------------------------------------------------------
def test_result_exposes_all_candidate_scores() -> None:
    values, dates = _trend()
    result = select_best_model(
        values, candidate_models=["holt_winters", "moving_average"], dates=dates
    )
    assert set(result["scores"].keys()) == {"holt_winters", "moving_average"}
    assert all(k in result["details"]["holt_winters"] for k in ("wmape", "score"))


# --- Edge cases --------------------------------------------------------------
def test_short_history_falls_back() -> None:
    values = np.arange(10, dtype=float)  # < min_train + horizon
    dates = pd.date_range("2020-01-01", periods=10, freq="MS")
    result = select_best_model(values, ["moving_average"], dates=dates)
    assert result["best_model"] == "moving_average"
    assert "Fallback" in result["reason"]


def test_all_zero_series_does_not_crash() -> None:
    values = np.zeros(36)
    dates = pd.date_range("2018-01-01", periods=36, freq="MS")
    result = select_best_model(values, dates=dates)
    assert result["is_intermittent"] is True
    assert result["best_model"] in result["candidates"] or result["best_model"] == "moving_average"


def test_empty_series_raises() -> None:
    with pytest.raises(ValueError):
        select_best_model([])


# --- Multi-SKU ---------------------------------------------------------------
def test_select_for_all_skus_picks_per_sku() -> None:
    dates = pd.date_range("2018-01-01", periods=36, freq="MS")
    rows = []
    for i, d in enumerate(dates):
        rows.append({"sku": "TREND", "date": d, "quantity": 10.0 + 3.0 * i})
        rows.append({"sku": "INT", "date": d, "quantity": 20.0 if i % 4 == 0 else 0.0})
        rows.append({"sku": "FLAT", "date": d, "quantity": 100.0})
    df = pd.DataFrame(rows)

    # Keep the regular candidate set fast (drop SARIMAX) for the test.
    base = load_selection_config()
    cfg = {**base, "regular_candidates": ["holt_winters", "moving_average"]}

    results = select_for_all_skus(df, value_col="quantity", config=cfg)

    assert set(results.keys()) == {"TREND", "INT", "FLAT"}
    for res in results.values():
        assert isinstance(res["best_model"], str)
        assert "scores" in res
    # The intermittent SKU must be routed to intermittent models.
    assert results["INT"]["is_intermittent"] is True
    assert results["INT"]["best_model"] in {"croston", "tsb", "moving_average"}
    # The smooth SKUs go to the regular set.
    assert results["TREND"]["is_intermittent"] is False
    assert results["TREND"]["best_model"] in {"holt_winters", "moving_average"}
