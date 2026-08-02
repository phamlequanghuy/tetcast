"""Lunar New Year (Tet) date lookup for the Vietnamese solar calendar.

This module exposes a HARDCODED table mapping each solar year to the
Gregorian date of Tet Lunar New Year Day (mung 1 Tet) for 2015-2035.

Design decision: dates are hardcoded on purpose. We do NOT compute the
lunar-to-solar conversion at runtime and we do NOT depend on any external
lunar-calendar library, because library results can disagree (timezone /
meridian differences between the Vietnamese and Chinese lunar calendars)
and a single wrong day silently corrupts the entire `days_to_tet` axis.
"""

from __future__ import annotations

import datetime

# Solar year -> Gregorian date of Tet Lunar New Year Day ("mung 1 Tet"),
# as ISO "YYYY-MM-DD" strings.
#
# VERIFIED (2026-08-01) for all 21 years by two independent sources:
#   1. The standard Vietnamese lunar algorithm (Ho Ngoc Duc) run at UTC+7.
#   2. Vietnamese perpetual-calendar references.
# One error was found and corrected: 2030 previously held 2030-02-03, which is
# the CHINESE (UTC+8) date. Vietnam observes 2030-02-02. This is exactly the
# meridian trap described above, and it silently shifted the whole days_to_tet
# axis for the 2030 season by one day.
TET_DATES: dict[int, str] = {
    2015: "2015-02-19",
    2016: "2016-02-08",
    2017: "2017-01-28",
    2018: "2018-02-16",
    2019: "2019-02-05",
    2020: "2020-01-25",
    2021: "2021-02-12",
    2022: "2022-02-01",
    2023: "2023-01-22",
    2024: "2024-02-10",
    2025: "2025-01-29",
    2026: "2026-02-17",
    2027: "2027-02-06",
    2028: "2028-01-26",
    2029: "2029-02-13",
    2030: "2030-02-02",  # CORRECTED: was 2030-02-03 (the Chinese UTC+8 date)
    2031: "2031-01-23",
    2032: "2032-02-11",
    2033: "2033-01-31",
    2034: "2034-02-19",
    2035: "2035-02-08",
}

_MIN_YEAR: int = min(TET_DATES)
_MAX_YEAR: int = max(TET_DATES)


def get_supported_year_range() -> tuple[int, int]:
    """Return the inclusive (min_year, max_year) covered by the Tet table."""
    return (_MIN_YEAR, _MAX_YEAR)


def get_tet_date(year: int) -> datetime.date:
    """Return the Gregorian date of Tet Lunar New Year Day for a solar year.

    Args:
        year: Solar (Gregorian) year to look up.

    Returns:
        The date of mung 1 Tet for that year as a ``datetime.date``.

    Raises:
        ValueError: If ``year`` is outside the supported range. The message
            states the valid inclusive range.
    """
    if year not in TET_DATES:
        raise ValueError(
            f"No Tet date for year {year}. Supported range is "
            f"{_MIN_YEAR}-{_MAX_YEAR} inclusive."
        )
    return datetime.date.fromisoformat(TET_DATES[year])
