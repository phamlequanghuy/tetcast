"""Regression tests for 3 bugs the pre-demo stress test surfaced.

BUG A + GAP C: unparseable / NaT dates must not crash the pipeline, and the
input gate must flag them even after the loader has coerced them to NaT.
BUG B: a SKU with no Tet period in its backtest yields wmape_tet = None, which
must become NaN (numeric) and not blow up the output gate.
"""

import math

import pandas as pd
import pytest

from src.calendar.features import add_tet_features
from src.ingestion.validator import validate_sales_data
from src.pipeline import run_forecast

_FAST = ["moving_average"]


def _good_raw(months: int = 30, start: str = "2022-01-01", sku: str = "S1") -> pd.DataFrame:
    dates = pd.date_range(start, periods=months, freq="MS")
    return pd.DataFrame(
        {
            "date": dates,
            "sku": sku,
            "channel": "MT",
            "region": "North",
            "quantity": [100.0 + (i % 5) * 3 for i in range(months)],
            "value": [(100.0 + (i % 5) * 3) * 10 for i in range(months)],
        }
    )


# --- BUG A: pipeline survives unparseable dates ------------------------------
def test_run_forecast_survives_unparseable_dates() -> None:
    df = _good_raw(months=30)
    df["date"] = df["date"].astype(object)
    df.loc[df.index[:5], "date"] = "not-a-date"  # 5 bad rows

    result = run_forecast(df, freq="M", horizon=3, candidate_models=_FAST)  # must not raise

    codes = {m.code for m in result["warnings"]}
    assert "DATE_UNPARSEABLE" in codes  # gate flagged the bad dates
    fc = result["forecast"]
    assert len(fc) > 0  # good rows still forecast
    assert fc["adjusted_forecast"].notna().all()
    assert (fc["adjusted_forecast"] >= 0).all()


# --- BUG A (layer 3): the UI chart path aggregates the RAW df directly --------
def test_forecast_chart_aggregation_path_survives_bad_dates() -> None:
    """`_forecast_chart` calls ``aggregate_sales`` on the *uncleaned* raw_df to
    draw history. That df still holds rows like "2021-13-45", which previously
    crashed ``pd.to_datetime(format="mixed")``. The chart's history rollup must
    tolerate them (drop the bad rows) just like the main pipeline does."""
    from src.aggregation.aggregator import aggregate_sales

    df = _good_raw(months=30)
    df["date"] = df["date"].astype(object)
    df.loc[df.index[:3], "date"] = "2021-13-45"  # month 13, day 45 -> unparseable

    # Mirror exactly what _forecast_chart does with the raw frame.
    history = aggregate_sales(df, freq="M", group_cols=["sku"])  # must not raise

    assert len(history) == 27  # 30 months minus the 3 dropped bad-date rows
    assert history["quantity"].notna().all()


# --- BUG A (layer 2): add_tet_features tolerates NaT -------------------------
def test_add_tet_features_handles_nat_without_crashing() -> None:
    df = pd.DataFrame({"date": ["2024-02-10", "not-a-date", "2024-06-15"]})
    out = add_tet_features(df, "date")
    assert len(out) == 3
    # The bad row gets a null phase / NaN offset, the good rows are computed.
    assert out["tet_phase"].iloc[0] == "tet_holiday"
    assert pd.isna(out["tet_phase"].iloc[1])  # None or NaN — both acceptable
    assert math.isnan(out["days_to_tet"].iloc[1])
    assert out["tet_phase"].iloc[2] == "normal"


# --- BUG B: short history with no Tet -> wmape_tet is NaN, not None ----------
def test_short_history_without_tet_period_is_numeric_nan() -> None:
    # Jul 2023 .. Dec 2024: the backtest test points (Jul-Dec 2024) contain no
    # Tet month, so wmape_tet is None internally -> must surface as NaN.
    df = _good_raw(months=18, start="2023-07-01", sku="SHORT")
    result = run_forecast(df, freq="M", horizon=3, candidate_models=_FAST)  # must not raise

    fc = result["forecast"]
    assert pd.api.types.is_numeric_dtype(fc["wmape_tet"])  # output gate passed
    wmape_tet = result["per_sku"]["SHORT"]["wmape_tet"]
    assert isinstance(wmape_tet, float) and math.isnan(wmape_tet)  # NaN, never None


# --- GAP C: validator flags NaT even after the loader coerced it ------------
def test_validator_flags_nat_dates_after_loader() -> None:
    df = _good_raw(months=12)
    df["date"] = pd.to_datetime(df["date"])  # already datetime, like loader output
    df.loc[df.index[0], "date"] = pd.NaT  # a coerced-bad date

    codes = {m.code for m in validate_sales_data(df)}
    assert "DATE_UNPARSEABLE" in codes
