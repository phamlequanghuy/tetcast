"""Tests for excluding abnormal Tet seasons (e.g. COVID) from modeling."""

from __future__ import annotations

import pandas as pd
import pytest

from src.calendar.features import add_tet_features
from src.ingestion.exclusion import (
    CODE_EXCLUDED_YEAR_ABSENT,
    CODE_EXCLUSION_LEFT_NO_DATA,
    CODE_YEARS_EXCLUDED,
    filter_excluded_years,
    load_excluded_years,
)
from src.ingestion.validator import messages_with_code


def _monthly(start_year: int = 2019, n_years: int = 5) -> pd.DataFrame:
    """Monthly rows spanning several Tet seasons."""
    rows = []
    for year in range(start_year, start_year + n_years):
        for month in range(1, 13):
            rows.append(
                {
                    "date": f"{year}-{month:02d}-15",
                    "sku": "SKU001",
                    "quantity": 100,
                    "value": 1000,
                }
            )
    return pd.DataFrame(rows)


def test_no_exclusions_is_a_no_op() -> None:
    df = _monthly()
    result = filter_excluded_years(df, [])
    assert len(result.frame) == len(df)
    assert result.rows_removed == 0
    assert result.excluded_years == []


def test_excluding_a_season_removes_its_rows() -> None:
    result = filter_excluded_years(_monthly(), [2021])
    assert result.rows_removed > 0
    assert 2021 in result.excluded_years
    assert messages_with_code(result.messages, CODE_YEARS_EXCLUDED)

    remaining = add_tet_features(result.frame, "date")
    assert 2021 not in set(remaining["tet_year"])


def test_exclusion_is_by_tet_season_not_calendar_year() -> None:
    """December 2020 belongs to the Tet 2021 SEASON and must go with it.

    Excluding by calendar year would keep the abnormal Dec-2020 COVID buildup
    while deleting normal months of 2021 — wrong in both directions.
    """
    df = _monthly()
    result = filter_excluded_years(df, [2021])
    kept = pd.to_datetime(result.frame["date"])

    assert not ((kept.dt.year == 2020) & (kept.dt.month == 12)).any(), (
        "Dec 2020 is part of the Tet 2021 season and should have been removed"
    )
    # ...while later 2021 months, which belong to the Tet 2022 season, survive.
    assert ((kept.dt.year == 2021) & (kept.dt.month == 12)).any()


def test_multiple_covid_seasons_excluded_together() -> None:
    result = filter_excluded_years(_monthly(), [2021, 2022])
    assert result.excluded_years == [2021, 2022]
    remaining = set(add_tet_features(result.frame, "date")["tet_year"])
    assert remaining.isdisjoint({2021, 2022})


def test_reuses_an_existing_tet_year_column() -> None:
    """When tet_year is already computed the filter must not recompute it."""
    enriched = add_tet_features(_monthly(), "date")
    result = filter_excluded_years(enriched, [2021])
    assert result.rows_removed > 0
    assert 2021 not in set(result.frame["tet_year"])


def test_input_is_never_mutated() -> None:
    df = _monthly()
    before = df.copy()
    filter_excluded_years(df, [2021])
    pd.testing.assert_frame_equal(df, before)


def test_excluding_everything_is_refused_with_a_warning() -> None:
    """Wiping out the whole dataset is worse than not filtering — warn instead."""
    df = _monthly(start_year=2021, n_years=1)
    result = filter_excluded_years(df, [2021, 2022])
    assert result.rows_removed == 0
    assert len(result.frame) == len(df)
    assert messages_with_code(result.messages, CODE_EXCLUSION_LEFT_NO_DATA)


def test_absent_season_reports_info_not_silence() -> None:
    result = filter_excluded_years(_monthly(), [2035])
    assert result.rows_removed == 0
    assert messages_with_code(result.messages, CODE_EXCLUDED_YEAR_ABSENT)


@pytest.mark.parametrize("value", [["2021"], [2021.0], "2021"])
def test_year_values_are_coerced(value: object) -> None:
    """Config may hand us strings or floats; they must still match."""
    assert filter_excluded_years(_monthly(), value).rows_removed > 0


def test_garbage_year_values_are_ignored() -> None:
    result = filter_excluded_years(_monthly(), ["not-a-year", None])
    assert result.rows_removed == 0


def test_rows_with_unparseable_dates_are_kept() -> None:
    """Dropping NaT rows is the date gate's job, not this module's."""
    df = _monthly()
    df.loc[0, "date"] = "not-a-date"
    result = filter_excluded_years(df, [2021])
    kept = result.frame["date"].astype(str)
    assert "not-a-date" in set(kept)


def test_empty_frame_is_safe() -> None:
    empty = pd.DataFrame(columns=["date", "sku", "quantity", "value"])
    assert filter_excluded_years(empty, [2021]).frame.empty


def test_excluding_the_latest_season_does_not_move_the_forecast_window() -> None:
    """Exclusion removes TRAINING rows; it must not rewind the forecast start.

    A planner who drops the most recent (bad) Tet still wants next period
    forecast, not periods that already happened.
    """
    from src.pipeline import run_forecast

    raw = _monthly(start_year=2019, n_years=5)
    raw["channel"] = "MT"
    raw["region"] = "North"
    latest_season = max(add_tet_features(raw, "date")["tet_year"])

    baseline = run_forecast(raw, freq="M", horizon=3,
                            candidate_models=["moving_average"])
    filtered = run_forecast(raw, freq="M", horizon=3,
                            candidate_models=["moving_average"],
                            excluded_years=[int(latest_season)])

    assert list(filtered["forecast"]["date"]) == list(baseline["forecast"]["date"])


def test_load_excluded_years_from_config() -> None:
    """The shipped config must parse into a list of ints."""
    years = load_excluded_years()
    assert isinstance(years, list)
    assert all(isinstance(year, int) for year in years)


def test_load_excluded_years_missing_file_is_empty(tmp_path) -> None:
    assert load_excluded_years(tmp_path / "nope.yaml") == []
