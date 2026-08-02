"""Strict tests for transaction aggregation and scale protection."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.aggregation.aggregator import (
    CODE_LARGE_DATASET,
    CODE_SCALE_OVERVIEW,
    CODE_SLOW_SELECTION,
    aggregate_sales,
    aggregate_sales_from_csv,
    estimate_scale,
    load_aggregation_config,
    scale_warnings,
)
from src.calendar.features import add_tet_features


def _txn_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-15", "2024-01-31", "2024-02-10"],
            "sku": ["A", "A", "A", "A"],
            "channel": ["MT", "MT", "MT", "MT"],
            "region": ["North", "North", "North", "North"],
            "quantity": [10, 20, 30, 5],
            "value": [100, 200, 300, 50],
        }
    )


def _codes(messages) -> set:
    return {m.code for m in messages}


# --- aggregation correctness -------------------------------------------------
def test_monthly_aggregation_sums_correctly() -> None:
    out = aggregate_sales(_txn_df(), freq="M")
    assert len(out) == 2
    jan = out[out["date"] == pd.Timestamp("2024-01-01")].iloc[0]
    assert jan["quantity"] == 60 and jan["value"] == 600
    feb = out[out["date"] == pd.Timestamp("2024-02-01")].iloc[0]
    assert feb["quantity"] == 5 and feb["value"] == 50


def test_skus_do_not_mix() -> None:
    df = _txn_df()
    df.loc[3, "sku"] = "B"  # the Feb row becomes SKU B
    out = aggregate_sales(df, freq="M")
    a_jan = out[(out["sku"] == "A") & (out["date"] == pd.Timestamp("2024-01-01"))]
    b_feb = out[(out["sku"] == "B") & (out["date"] == pd.Timestamp("2024-02-01"))]
    assert a_jan.iloc[0]["quantity"] == 60
    assert b_feb.iloc[0]["quantity"] == 5
    assert len(out) == 2


def test_weekly_aggregation_normalizes_to_monday() -> None:
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-03", "2024-01-08"],  # Mon, Wed, next Mon
            "sku": ["A", "A", "A"],
            "quantity": [10, 20, 5],
            "value": [100, 200, 50],
        }
    )
    out = aggregate_sales(df, freq="W")
    # Week 1 (Jan 1-7) sums 10+20=30; week 2 (from Jan 8) = 5.
    assert out["quantity"].tolist() == [30, 5]
    assert all(pd.Timestamp(d).weekday() == 0 for d in out["date"])  # all Mondays


def test_group_by_channel() -> None:
    df = _txn_df()
    df.loc[2:, "channel"] = "GT"  # last two rows -> GT
    out = aggregate_sales(df, freq="M", group_cols=["sku", "channel"])
    mt_jan = out[(out["channel"] == "MT") & (out["date"] == pd.Timestamp("2024-01-01"))]
    gt_jan = out[(out["channel"] == "GT") & (out["date"] == pd.Timestamp("2024-01-01"))]
    assert mt_jan.iloc[0]["quantity"] == 30  # rows 0,1
    assert gt_jan.iloc[0]["quantity"] == 30  # row 2


# --- CHUNKED == FULL (the most important property) ---------------------------
def test_chunked_equals_full(tmp_path: Path) -> None:
    n = 3000
    big = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-01-01") + pd.Timedelta(days=i % 180) for i in range(n)],
            "sku": [f"S{i % 10}" for i in range(n)],
            "channel": "MT",
            "region": "North",
            "quantity": [(i % 7) + 1 for i in range(n)],
            "value": [((i % 7) + 1) * 10 for i in range(n)],
        }
    )
    path = tmp_path / "big.csv"
    big.to_csv(path, index=False)

    full = aggregate_sales(pd.read_csv(path), freq="M")
    chunked = aggregate_sales_from_csv(path, freq="M", chunk_size=500)
    pd.testing.assert_frame_equal(full, chunked)


# --- period normalization ----------------------------------------------------
def test_monthly_periods_are_month_starts() -> None:
    out = aggregate_sales(_txn_df(), freq="M")
    assert all(pd.Timestamp(d).day == 1 for d in out["date"])


# --- scale warnings ----------------------------------------------------------
def test_scale_warnings_silent_when_small() -> None:
    msgs = scale_warnings(_txn_df())
    assert CODE_SCALE_OVERVIEW in _codes(msgs)  # info overview present
    assert CODE_LARGE_DATASET not in _codes(msgs)
    assert CODE_SLOW_SELECTION not in _codes(msgs)


def test_scale_warning_fires_for_large_dataset() -> None:
    cfg = {**load_aggregation_config(), "large_dataset_row_threshold": 2}
    msgs = scale_warnings(_txn_df(), config=cfg)
    assert CODE_LARGE_DATASET in _codes(msgs)


def test_slow_selection_warning_fires() -> None:
    cfg = {**load_aggregation_config(), "large_selection_product_threshold": 1}
    msgs = scale_warnings(_txn_df(), n_candidate_models=4, config=cfg)
    assert CODE_SLOW_SELECTION in _codes(msgs)


def test_estimate_scale() -> None:
    scale = estimate_scale(_txn_df())
    assert scale["rows"] == 4
    assert scale["skus"] == 1


# --- safety / edges ----------------------------------------------------------
def test_does_not_mutate_input() -> None:
    df = _txn_df()
    snapshot = df.copy(deep=True)
    _ = aggregate_sales(df, freq="M")
    pd.testing.assert_frame_equal(df, snapshot)


def test_single_sku_single_period() -> None:
    df = pd.DataFrame(
        {"date": ["2024-01-10"], "sku": ["A"], "quantity": [42], "value": [420]}
    )
    out = aggregate_sales(df, freq="M")
    assert len(out) == 1
    assert out.iloc[0]["quantity"] == 42


def test_empty_dataframe_returns_schema() -> None:
    df = pd.DataFrame(columns=["date", "sku", "quantity", "value"])
    out = aggregate_sales(df, freq="M")
    assert len(out) == 0
    assert list(out.columns) == ["date", "sku", "quantity", "value"]


def test_nan_quantity_is_summed_as_skip() -> None:
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-15", "2024-01-20"],
            "sku": ["A", "A", "A"],
            "quantity": [10.0, np.nan, 20.0],
            "value": [100.0, 200.0, 50.0],
        }
    )
    out = aggregate_sales(df, freq="M")
    assert out.iloc[0]["quantity"] == 30.0  # NaN ignored in the sum


def test_unparseable_date_drops_row_without_raising() -> None:
    # "2021-13-45" (month 13, day 45) cannot be parsed. Policy: drop the row,
    # never raise — good rows still aggregate.
    df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2021-13-45", "2024-01-15"],
            "sku": ["A", "A", "A"],
            "quantity": [10, 999, 20],
            "value": [100, 9990, 200],
        }
    )
    out = aggregate_sales(df, freq="M")
    assert len(out) == 1
    assert out.iloc[0]["quantity"] == 30  # only the two good rows; bad row dropped
    assert out.iloc[0]["value"] == 300


def test_all_dates_unparseable_returns_empty_schema() -> None:
    df = pd.DataFrame(
        {
            "date": ["2021-13-45", "not-a-date"],
            "sku": ["A", "A"],
            "quantity": [10, 20],
            "value": [100, 200],
        }
    )
    out = aggregate_sales(df, freq="M")
    assert len(out) == 0
    assert list(out.columns) == ["date", "sku", "quantity", "value"]


def test_invalid_freq_raises() -> None:
    with pytest.raises(ValueError):
        aggregate_sales(_txn_df(), freq="D")


def test_missing_column_raises() -> None:
    df = _txn_df().drop(columns=["value"])
    with pytest.raises(KeyError):
        aggregate_sales(df, freq="M")


# --- integration smoke: output feeds add_tet_features ------------------------
def test_output_schema_feeds_add_tet_features() -> None:
    out = aggregate_sales(_txn_df(), freq="M")
    enriched = add_tet_features(out, "date")
    assert "tet_phase" in enriched.columns
    assert "days_to_tet" in enriched.columns
    assert len(enriched) == len(out)
