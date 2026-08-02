"""Strict unit tests for the hardcoded Tet date lookup table.

Calendar mapping is a "silently wrong" risk: a single bad day corrupts the
whole `days_to_tet` axis. These tests assert known anchors, full coverage,
type correctness, and physical sanity bounds for Vietnamese Tet.
"""

import datetime

import pytest

from src.calendar.tet_lookup import (
    TET_DATES,
    get_supported_year_range,
    get_tet_date,
)

SUPPORTED_YEARS = range(2015, 2036)  # 2015-2035 inclusive

# Anchors that are historically certain (already happened / officially published).
KNOWN_TET_DATES = {
    2023: datetime.date(2023, 1, 22),
    2024: datetime.date(2024, 2, 10),
    2025: datetime.date(2025, 1, 29),
}

# The FULL table as independently verified (2026-08-01) against the standard
# Vietnamese lunar algorithm (Ho Ngoc Duc, UTC+7) and VN perpetual-calendar
# references. Pinned here so no future edit can silently shift a Tet date: the
# whole days_to_tet axis of a season depends on each one of these.
VERIFIED_TET_DATES = {
    2015: "2015-02-19", 2016: "2016-02-08", 2017: "2017-01-28",
    2018: "2018-02-16", 2019: "2019-02-05", 2020: "2020-01-25",
    2021: "2021-02-12", 2022: "2022-02-01", 2023: "2023-01-22",
    2024: "2024-02-10", 2025: "2025-01-29", 2026: "2026-02-17",
    2027: "2027-02-06", 2028: "2028-01-26", 2029: "2029-02-13",
    2030: "2030-02-02", 2031: "2031-01-23", 2032: "2032-02-11",
    2033: "2033-01-31", 2034: "2034-02-19", 2035: "2035-02-08",
}


@pytest.mark.parametrize("year,expected", KNOWN_TET_DATES.items())
def test_known_anchor_dates(year: int, expected: datetime.date) -> None:
    """Well-known Tet dates must match exactly."""
    assert get_tet_date(year) == expected


@pytest.mark.parametrize("year,expected", VERIFIED_TET_DATES.items())
def test_every_year_matches_the_verified_table(year: int, expected: str) -> None:
    """Every entry must match the independently verified VN (UTC+7) date."""
    assert get_tet_date(year).isoformat() == expected


def test_tet_2030_uses_the_vietnamese_not_chinese_date() -> None:
    """Regression: Tet 2030 is 2030-02-02 in Vietnam, 2030-02-03 in China.

    The table originally held the Chinese (UTC+8) date. Vietnam's lunar
    calendar uses UTC+7, so the two disagree by a day here — the exact
    meridian trap tet_lookup's docstring warns about.
    """
    assert get_tet_date(2030) == datetime.date(2030, 2, 2)
    assert get_tet_date(2030) != datetime.date(2030, 2, 3)


def test_all_years_present_and_parseable() -> None:
    """Every year 2015-2035 must have an entry that parses to a valid date."""
    for year in SUPPORTED_YEARS:
        date = get_tet_date(year)
        assert isinstance(date, datetime.date)
        assert date.year == year


def test_return_type_is_date_not_datetime() -> None:
    """Return value must be a plain ``datetime.date`` (not ``datetime.datetime``)."""
    result = get_tet_date(2024)
    assert type(result) is datetime.date


@pytest.mark.parametrize("year", [2014, 2036, 1900, 2100, 0, -1])
def test_out_of_range_raises_value_error(year: int) -> None:
    """Years outside the supported range raise ValueError mentioning the range."""
    with pytest.raises(ValueError) as exc_info:
        get_tet_date(year)
    message = str(exc_info.value)
    assert "2015" in message and "2035" in message


def test_supported_year_range() -> None:
    """The advertised range must match the table bounds."""
    assert get_supported_year_range() == (2015, 2035)


def test_table_covers_exactly_the_supported_years() -> None:
    """The hardcoded table holds exactly years 2015-2035, no more, no less."""
    assert set(TET_DATES.keys()) == set(SUPPORTED_YEARS)


def test_every_tet_falls_in_late_jan_to_mid_feb() -> None:
    """Vietnamese Tet always falls between Jan 21 and Feb 20 inclusive."""
    lower = (1, 21)  # Jan 21
    upper = (2, 20)  # Feb 20
    for year in SUPPORTED_YEARS:
        date = get_tet_date(year)
        assert lower <= (date.month, date.day) <= upper, (
            f"Tet {year} = {date.isoformat()} is outside Jan 21 - Feb 20"
        )


def test_consecutive_tet_gap_within_lunar_bounds() -> None:
    """Gap between two consecutive solar Tets must be ~350-385 days.

    Lunar years (with or without a leap month) keep this gap inside that
    window; a value outside it signals a mistyped date.
    """
    for year in range(2015, 2035):
        gap = (get_tet_date(year + 1) - get_tet_date(year)).days
        assert 350 <= gap <= 385, (
            f"Gap between Tet {year} and {year + 1} is {gap} days "
            f"(expected 350-385)"
        )
