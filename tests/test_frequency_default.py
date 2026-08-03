"""Weekly is the default, and the backtest follows the frequency.

Session 33 measured that Tet-awareness pays at WEEKLY resolution and not at
monthly (see tests/test_accuracy.py), so the shipped default moved to weekly.
Two things had to be true for that switch to mean anything, and neither was
tested before:

1. `run_forecast` must actually honour `aggregation.default_freq`. It used to
   hardcode "M", so the config key had no effect on the main entry point at
   all — another config value that did nothing.
2. The backtest shape must follow the frequency. It is expressed in PERIODS,
   so the monthly numbers (horizon 3, ~4 folds) would score only the last ~12
   WEEKS of a weekly series — usually a stretch containing no Tet. The
   Tet-weighted selection score would then have no Tet data to weigh and would
   quietly degrade to plain overall WMAPE.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.aggregation.aggregator import load_aggregation_config
from src.pipeline import run_forecast
from src.selection.selector import apply_frequency, load_selection_config

_TUNED = ("backtest_horizon", "backtest_min_train", "backtest_step")


def _daily(years: int = 5) -> pd.DataFrame:
    rows = []
    for year in range(2026 - years, 2026):
        for month in range(1, 13):
            for day in (5, 15, 25):
                rows.append({
                    "date": f"{year}-{month:02d}-{day:02d}", "sku": "A",
                    "channel": "MT", "region": "North",
                    "quantity": 100 + month, "value": (100 + month) * 10,
                })
    return pd.DataFrame(rows)


# --- the shipped default -------------------------------------------------------
def test_shipped_default_frequency_is_weekly() -> None:
    """Pinned deliberately: this is a product decision, not an accident.

    If someone changes it back to monthly, that should be a conscious act with
    the accuracy evidence in view — not a silent edit.
    """
    assert load_aggregation_config()["default_freq"] == "W"


def test_run_forecast_honours_the_configured_default() -> None:
    """The config key must reach the main entry point.

    It used to be hardcoded "M" in run_forecast, so `aggregation.default_freq`
    was dead for every real caller.
    """
    result = run_forecast(_daily(), horizon=4, candidate_models=["moving_average"])
    dates = pd.to_datetime(result["forecast"]["date"]).sort_values().to_list()

    assert len(dates) >= 2
    assert (dates[1] - dates[0]).days == 7, (
        f"expected weekly periods from the configured default, got "
        f"{(dates[1] - dates[0]).days}-day steps"
    )


def test_explicit_frequency_still_wins_over_the_default() -> None:
    result = run_forecast(
        _daily(), freq="M", horizon=3, candidate_models=["moving_average"]
    )
    dates = pd.to_datetime(result["forecast"]["date"]).sort_values().to_list()
    assert all(date.day == 1 for date in dates), "monthly periods start on day 1"


# --- the backtest follows the frequency ----------------------------------------
def test_weekly_overrides_widen_the_backtest_window() -> None:
    """A week is not a month: the monthly shape scores far too little history."""
    monthly = load_selection_config()
    weekly = apply_frequency(monthly, "W")

    assert weekly["backtest_horizon"] > monthly["backtest_horizon"]
    assert weekly["backtest_min_train"] > monthly["backtest_min_train"]
    # The scored window must span at least a year so a Tet season is always in it.
    assert weekly["backtest_horizon"] * 4 >= 52


def test_monthly_config_is_left_alone(monkeypatch) -> None:
    monthly = load_selection_config()
    assert apply_frequency(monthly, "M") == dict(monthly)


def test_apply_frequency_never_mutates_its_input() -> None:
    config = load_selection_config()
    snapshot = dict(config)
    apply_frequency(config, "W")
    assert config == snapshot


def test_missing_weekly_block_falls_back_to_the_monthly_shape() -> None:
    """A config without the weekly block must still work, not KeyError."""
    config = {k: v for k, v in load_selection_config().items() if k != "weekly"}
    tuned = apply_frequency(config, "W")
    for key in _TUNED:
        assert tuned[key] == config[key]


@pytest.mark.parametrize("freq", ["W", "w", "Weekly", "W-MON"])
def test_weekly_is_recognised_however_it_is_spelled(freq: str) -> None:
    tuned = apply_frequency(load_selection_config(), freq)
    assert tuned["backtest_horizon"] == 13
