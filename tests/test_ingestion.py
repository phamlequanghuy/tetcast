"""Strict unit tests for the ingestion input gate (loader + validator)."""

from pathlib import Path

import pandas as pd
import pytest

from src.ingestion.loader import REQUIRED_COLUMNS, load_sales_data
from src.ingestion.validator import (
    CODE_COVID_YEAR_DATA,
    CODE_DATA_GAP,
    CODE_DATA_OVERVIEW,
    CODE_DATE_UNPARSEABLE,
    CODE_INSUFFICIENT_HISTORY,
    CODE_MISSING_COLUMNS,
    CODE_NEGATIVE_QUANTITY,
    CODE_QUANTITY_NOT_NUMERIC,
    CODE_SUSPECTED_OUTLIER,
    CODE_VALUE_NOT_NUMERIC,
    LEVEL_INFO,
    has_errors,
    messages_with_code,
    validate_sales_data,
)

TEMPLATE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "templates"
    / "sales_input_template.csv"
)


def _clean_df(start_year: int = 2016, n_years: int = 4, skus=("SKU001",)) -> pd.DataFrame:
    """Build continuous, clean monthly sales data with no quality issues."""
    rows = []
    for sku in skus:
        for year in range(start_year, start_year + n_years):
            for month in range(1, 13):
                qty = 100 + (month % 5) * 3  # mild variation, no outliers
                rows.append(
                    {
                        "date": f"{year}-{month:02d}-15",
                        "sku": sku,
                        "channel": "MT",
                        "region": "North",
                        "quantity": qty,
                        "value": qty * 10,
                    }
                )
    return pd.DataFrame(rows)


# --- Loader ------------------------------------------------------------------
def test_load_template_succeeds_with_correct_schema() -> None:
    """The shipped template loads and exposes all required columns."""
    df = load_sales_data(TEMPLATE_PATH)
    for col in REQUIRED_COLUMNS:
        assert col in df.columns
    assert len(df) > 0
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_loader_missing_column_raises(tmp_path: Path) -> None:
    """A CSV missing a required column raises ValueError."""
    csv = tmp_path / "bad.csv"
    csv.write_text("date,sku,channel,region,quantity\n2023-01-15,S1,MT,North,10\n")
    with pytest.raises(ValueError):
        load_sales_data(csv)


def test_loader_parses_actual_date_values() -> None:
    """Dates must be parsed to the correct values, not silently coerced to NaT.

    (Guards against a broken date format that would NaT every row while still
    leaving the column dtype datetime — caught by checking real values.)
    """
    df = load_sales_data(TEMPLATE_PATH)
    assert df["date"].notna().all()
    assert df["date"].iloc[0] == pd.Timestamp("2023-01-15")


# --- Validator: errors -------------------------------------------------------
def test_missing_required_column_is_error() -> None:
    """Dropping a required column yields a MISSING_COLUMNS error."""
    df = _clean_df().drop(columns=["value"])
    messages = validate_sales_data(df)
    assert has_errors(messages)
    assert messages_with_code(messages, CODE_MISSING_COLUMNS)


def test_unparseable_date_is_error() -> None:
    """A non-date string in the date column yields a DATE_UNPARSEABLE error."""
    df = _clean_df()
    df.loc[0, "date"] = "not-a-date"
    messages = validate_sales_data(df)
    assert has_errors(messages)
    assert messages_with_code(messages, CODE_DATE_UNPARSEABLE)


def test_negative_quantity_is_error() -> None:
    """A negative quantity is flagged as an error."""
    df = _clean_df()
    df.loc[0, "quantity"] = -5
    messages = validate_sales_data(df)
    assert has_errors(messages)
    assert messages_with_code(messages, CODE_NEGATIVE_QUANTITY)


def test_non_numeric_value_is_error() -> None:
    """A non-numeric entry in the value column yields VALUE_NOT_NUMERIC."""
    df = _clean_df().astype({"value": object})
    df.loc[0, "value"] = "not-a-number"
    messages = validate_sales_data(df)
    assert has_errors(messages)
    assert messages_with_code(messages, CODE_VALUE_NOT_NUMERIC)


def test_non_numeric_quantity_is_error() -> None:
    """A non-numeric entry in the quantity column yields QUANTITY_NOT_NUMERIC."""
    df = _clean_df().astype({"quantity": object})
    df.loc[0, "quantity"] = "abc"
    messages = validate_sales_data(df)
    assert has_errors(messages)
    assert messages_with_code(messages, CODE_QUANTITY_NOT_NUMERIC)


# --- Validator: warnings -----------------------------------------------------
def test_insufficient_history_is_warning() -> None:
    """Less than the configured minimum history yields a warning."""
    df = _clean_df(start_year=2018, n_years=1)  # ~1 year only
    messages = validate_sales_data(df)
    assert not has_errors(messages)
    assert messages_with_code(messages, CODE_INSUFFICIENT_HISTORY)


def test_month_gap_is_warning() -> None:
    """A missing month inside the range yields a DATA_GAP warning."""
    df = _clean_df()
    df = df[~((pd.to_datetime(df["date"]).dt.year == 2017)
             & (pd.to_datetime(df["date"]).dt.month == 6))]
    messages = validate_sales_data(df.reset_index(drop=True))
    assert not has_errors(messages)
    assert messages_with_code(messages, CODE_DATA_GAP)


def test_outlier_is_warning() -> None:
    """A clearly abnormal quantity yields a SUSPECTED_OUTLIER warning."""
    df = _clean_df()
    df.loc[10, "quantity"] = 1_000_000
    messages = validate_sales_data(df)
    assert not has_errors(messages)
    assert messages_with_code(messages, CODE_SUSPECTED_OUTLIER)


def _mixed_volume_df(n_small: int = 9) -> pd.DataFrame:
    """One flagship SKU among many niche SKUs, volumes differing by 1000x.

    The proportions matter. A pooled z-score only misbehaves once the
    high-volume SKU is a MINORITY of the rows (it then sits far from the
    pooled mean). One big SKU against nine small ones is the ordinary shape
    of an FMCG catalogue — and the shape that breaks pooling.
    """
    big = _clean_df(skus=("BIG",))
    big["quantity"] = big["quantity"] * 1000
    big["value"] = big["quantity"] * 10
    small = _clean_df(skus=tuple(f"S{i}" for i in range(1, n_small + 1)))
    return pd.concat([big, small], ignore_index=True)


def test_outlier_zscore_is_computed_within_each_sku() -> None:
    """A high-volume SKU must not be flagged merely for being high-volume.

    Every series here is individually well-behaved. Pooling them made all 28
    of BIG's rows exceed 3 sigma against the catalogue mean (verified against
    the old pooled implementation), so the planner saw a permanent false
    alarm on their most important SKU. A per-SKU z-score stays silent.
    """
    messages = validate_sales_data(_mixed_volume_df())
    assert not has_errors(messages)
    assert not messages_with_code(messages, CODE_SUSPECTED_OUTLIER)


def test_outlier_inside_a_low_volume_sku_is_detected() -> None:
    """A spike inside a niche SKU is caught even next to a flagship SKU.

    The spike is 10x S1's own level but still 100x below BIG's normal volume,
    so the pooled z-score never saw it — it only ever reported BIG. Scoring
    within S1 catches the row that actually matters.
    """
    df = _mixed_volume_df()
    spike_idx = df.index[df["sku"] == "S1"][5]
    df.loc[spike_idx, "quantity"] = 1_000

    messages = validate_sales_data(df)
    outliers = messages_with_code(messages, CODE_SUSPECTED_OUTLIER)
    assert outliers, "spike inside the low-volume SKU was not detected"
    assert spike_idx in outliers[0].affected
    # And BIG, which is merely large, is not dragged in.
    assert set(df.loc[outliers[0].affected, "sku"]) == {"S1"}


def test_covid_year_is_warning() -> None:
    """Data covering a COVID year yields a COVID_YEAR_DATA warning."""
    df = _clean_df(start_year=2019, n_years=4)  # includes 2021 & 2022
    messages = validate_sales_data(df)
    assert not has_errors(messages)
    assert messages_with_code(messages, CODE_COVID_YEAR_DATA)


# --- Validator: clean data ---------------------------------------------------
def test_clean_data_has_no_errors_only_info() -> None:
    """Clean, sufficient, continuous, non-COVID data produces only info."""
    df = _clean_df(start_year=2016, n_years=4)
    messages = validate_sales_data(df)
    assert not has_errors(messages)
    assert all(msg.level == LEVEL_INFO for msg in messages)
    assert messages_with_code(messages, CODE_DATA_OVERVIEW)
