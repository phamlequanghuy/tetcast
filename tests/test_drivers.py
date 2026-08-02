"""Tests for demand drivers (promo / price) flowing end-to-end.

The models have always accepted promo/price features, but nothing carried them
from the sales file to the model, so the capability was unreachable. These
tests pin the wiring AND the rule that keeps it honest: a driver is used only
when the caller can also state it for the forecast horizon.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.aggregation.aggregator import aggregate_sales, aggregate_sales_from_csv
from src.ingestion.loader import REQUIRED_COLUMNS, load_sales_data
from src.pipeline import _history_drivers, _usable_drivers, run_forecast


def _raw_with_promo(n_years: int = 4, with_promo: bool = True) -> pd.DataFrame:
    """Monthly transactions where promo months sell measurably more."""
    rows = []
    for year in range(2016, 2016 + n_years):
        for month in range(1, 13):
            promo = 1 if month in (3, 9) else 0
            qty = 100 + (60 if promo else 0)
            row = {
                "date": f"{year}-{month:02d}-15",
                "sku": "SKU001",
                "channel": "MT",
                "region": "North",
                "quantity": qty,
                "value": qty * 10,
            }
            if with_promo:
                row["promo"] = promo
            rows.append(row)
    return pd.DataFrame(rows)


def _future_plan(dates: list[str], promo: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime(dates), "promo": promo})


TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "data" / "templates"


# --- The shipped templates are the customer contract -------------------------
def test_sales_template_carries_promo_through_aggregation() -> None:
    """promo must be optional in the schema yet survive to the model."""
    df = load_sales_data(TEMPLATE_DIR / "sales_input_template.csv")
    assert "promo" in df.columns
    assert "promo" not in REQUIRED_COLUMNS  # optional, not required
    assert "promo" in aggregate_sales(df, freq="M").columns


def test_promo_plan_template_covers_a_full_horizon() -> None:
    """The plan template must demonstrate a usable (complete) plan."""
    plan = pd.read_csv(TEMPLATE_DIR / "promo_plan_template.csv")
    assert {"date", "promo"}.issubset(plan.columns)

    for sku, group in plan.groupby("sku"):
        dates = pd.to_datetime(group["date"])
        hist = pd.DataFrame({"date": dates, "promo": [1.0] * len(group)})
        assert _usable_drivers(hist, group, dates) == ["promo"], (
            f"template plan for {sku} would be rejected as incomplete"
        )


# --- Aggregation carries the driver ------------------------------------------
def test_aggregation_sums_promo_into_the_period() -> None:
    out = aggregate_sales(_raw_with_promo(n_years=1), freq="M")
    assert "promo" in out.columns
    march = out[pd.to_datetime(out["date"]).dt.month == 3]
    april = out[pd.to_datetime(out["date"]).dt.month == 4]
    assert float(march["promo"].iloc[0]) == 1.0
    assert float(april["promo"].iloc[0]) == 0.0


def test_promo_absent_means_no_promo_column() -> None:
    out = aggregate_sales(_raw_with_promo(with_promo=False), freq="M")
    assert "promo" not in out.columns


def test_chunked_aggregation_still_equals_single_pass_with_promo(tmp_path) -> None:
    """The RAM-safe path must stay exact now that it carries an extra column.

    promo is SUMMED precisely so this associativity holds; a mean would have
    broken chunked == single-pass, the invariant that makes big files safe.
    """
    path = tmp_path / "sales.csv"
    _raw_with_promo().to_csv(path, index=False)

    single = aggregate_sales(pd.read_csv(path), freq="M")
    chunked = aggregate_sales_from_csv(path, freq="M", chunk_size=7)
    pd.testing.assert_frame_equal(single, chunked)


# --- Price is derived, not stored --------------------------------------------
def test_price_is_derived_as_volume_weighted_unit_price() -> None:
    group = pd.DataFrame(
        {"date": ["2024-01-01"], "quantity": [200.0], "value": [3000.0]}
    )
    assert _history_drivers(group)["price"].iloc[0] == pytest.approx(15.0)


def test_price_is_omitted_when_quantity_is_zero() -> None:
    """A zero-quantity period has no meaningful unit price — never 0 or inf."""
    group = pd.DataFrame({"date": ["2024-01-01"], "quantity": [0.0], "value": [0.0]})
    price = _history_drivers(group).get("price")
    assert price is None or not np.isfinite(price.iloc[0])


# --- The no-invention rule ---------------------------------------------------
def test_driver_is_unusable_without_a_future_plan() -> None:
    """History alone is not enough: predicting needs the future value too."""
    hist = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=3, freq="MS"),
                         "promo": [1.0, 0.0, 1.0]})
    future_dates = pd.date_range("2024-04-01", periods=2, freq="MS")
    assert _usable_drivers(hist, None, future_dates) == []


def test_driver_is_unusable_when_the_plan_is_incomplete() -> None:
    """A plan covering only part of the horizon is dropped, not filled in.

    Filling the gap would train the model on a promo signal it cannot see at
    predict time — a self-inflicted distribution shift.
    """
    hist = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=3, freq="MS"),
                         "promo": [1.0, 0.0, 1.0]})
    future_dates = pd.date_range("2024-04-01", periods=3, freq="MS")
    partial = _future_plan(["2024-04-01"], [1])  # only the first period
    assert _usable_drivers(hist, partial, future_dates) == []


def test_driver_is_used_when_fully_planned() -> None:
    hist = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=3, freq="MS"),
                         "promo": [1.0, 0.0, 1.0]})
    future_dates = pd.date_range("2024-04-01", periods=3, freq="MS")
    full = _future_plan(["2024-04-01", "2024-05-01", "2024-06-01"], [1, 0, 1])
    assert _usable_drivers(hist, full, future_dates) == ["promo"]


def test_gap_in_history_disqualifies_the_driver() -> None:
    hist = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=3, freq="MS"),
                         "promo": [1.0, float("nan"), 1.0]})
    future_dates = pd.date_range("2024-04-01", periods=1, freq="MS")
    full = _future_plan(["2024-04-01"], [1])
    assert _usable_drivers(hist, full, future_dates) == []


# --- End to end ---------------------------------------------------------------
def test_planned_promo_changes_the_forecast() -> None:
    """The payoff: a planned promo must move the number the planner sees."""
    raw = _raw_with_promo()
    dates = ["2020-01-01", "2020-02-01", "2020-03-01"]

    quiet = run_forecast(
        raw, freq="M", horizon=3,
        candidate_models=["linear_regression"],
        future_drivers=_future_plan(dates, [0, 0, 0]),
    )
    promoted = run_forecast(
        raw, freq="M", horizon=3,
        candidate_models=["linear_regression"],
        future_drivers=_future_plan(dates, [1, 1, 1]),
    )

    # The selector silently falls back to moving_average when a candidate
    # fails (by design — one bad SKU must not kill a run). Assert the model we
    # are actually testing won, so a fallback reports itself instead of
    # surfacing as two mysteriously identical forecasts.
    for label, result in (("quiet", quiet), ("promoted", promoted)):
        best = result["forecast"]["best_model"].iloc[0]
        assert best == "linear_regression", (
            f"{label} run fell back to {best!r}; promo sensitivity untested"
        )

    quiet_total = quiet["forecast"]["baseline_forecast"].sum()
    promo_total = promoted["forecast"]["baseline_forecast"].sum()
    assert promo_total > quiet_total, (
        f"planned promo did not lift the forecast ({promo_total} vs {quiet_total})"
    )


def test_pipeline_runs_unchanged_without_any_driver_plan() -> None:
    """No plan supplied -> the pipeline behaves exactly as before."""
    raw = _raw_with_promo()
    result = run_forecast(raw, freq="M", horizon=3, candidate_models=["moving_average"])
    assert not result["blocked"]
    assert len(result["forecast"]) == 3
    assert result["forecast"]["baseline_forecast"].notna().all()


def test_future_drivers_are_scoped_per_sku() -> None:
    """A plan naming one SKU must lift THAT SKU and leave the other alone.

    Asserting only "it ran and both SKUs appear" is not enough: a scope filter
    inverted to ``!=`` still returns two SKUs and still runs clean, it just
    hands every SKU somebody else's promo plan. That exact mutation shipped
    once. So the test has to check WHICH SKU moved.

    Both SKUs have identical history. The plan promotes SKU001 only, so
    SKU001 must forecast higher than SKU002 — and under the inverted filter
    the comparison flips, failing loudly.
    """
    raw = _raw_with_promo()
    other = raw.copy()
    other["sku"] = "SKU002"
    both = pd.concat([raw, other], ignore_index=True)

    plan = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"]),
            "sku": ["SKU001"] * 3,
            "promo": [1, 1, 1],
        }
    )
    result = run_forecast(
        both, freq="M", horizon=3,
        candidate_models=["linear_regression"], future_drivers=plan,
    )
    assert not result["blocked"]

    forecast = result["forecast"]
    assert set(forecast["sku"]) == {"SKU001", "SKU002"}
    assert set(forecast["best_model"]) == {"linear_regression"}, (
        "selection fell back; promo scoping untested"
    )

    promoted = forecast[forecast["sku"] == "SKU001"]["baseline_forecast"].sum()
    untouched = forecast[forecast["sku"] == "SKU002"]["baseline_forecast"].sum()
    assert promoted > untouched, (
        f"the plan targeted SKU001 but SKU001={promoted} is not above "
        f"SKU002={untouched} — the scope filter is not narrowing correctly"
    )
