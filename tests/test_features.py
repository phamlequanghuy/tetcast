"""Strict unit tests for Tet-relative feature generation."""

import datetime

import pandas as pd
import pytest

from src.calendar.features import (
    COL_DAYS_TO_TET,
    COL_TET_PHASE,
    COL_TET_YEAR,
    PHASE_NORMAL,
    PHASE_POST_TET_COLLAPSE,
    PHASE_PRE_TET_BUILDUP,
    PHASE_PRE_TET_PEAK,
    PHASE_TET_HOLIDAY,
    add_tet_features,
    days_to_tet,
    tet_phase,
)

# Tet 2024 = 2024-02-10 (Saturday); used as a stable anchor for phase tests.
TET_2024 = datetime.date(2024, 2, 10)


def test_days_to_tet_zero_on_tet_day() -> None:
    """Mung 1 Tet itself is offset 0."""
    assert days_to_tet(TET_2024) == 0


def test_days_to_tet_negative_before_tet() -> None:
    """A date before Tet has a negative offset."""
    assert days_to_tet(datetime.date(2024, 2, 1)) == -9


def test_days_to_tet_positive_after_tet() -> None:
    """A date after Tet has a positive offset."""
    assert days_to_tet(datetime.date(2024, 2, 20)) == 10


def test_year_end_boundary_anchors_to_next_tet() -> None:
    """2025-12-20 must measure against Tet 2026 (2026-02-17), not Tet 2025."""
    date = datetime.date(2025, 12, 20)
    expected = (date - datetime.date(2026, 2, 17)).days
    assert days_to_tet(date) == expected
    assert expected < 0  # December is BEFORE the upcoming Tet


def test_year_end_boundary_tet_year_is_next_year() -> None:
    """The tet_year for a late-December date is the following solar year."""
    df = pd.DataFrame({"date": ["2025-12-20"]})
    out = add_tet_features(df, "date")
    assert out[COL_TET_YEAR].iloc[0] == 2026


@pytest.mark.parametrize(
    "offset_days,expected_phase",
    [
        (-30, PHASE_PRE_TET_BUILDUP),    # ~4 weeks before
        (-7, PHASE_PRE_TET_PEAK),        # 1 week before
        (0, PHASE_TET_HOLIDAY),          # Tet day
        (3, PHASE_TET_HOLIDAY),          # within holiday week
        (14, PHASE_POST_TET_COLLAPSE),   # dead zone
        (-100, PHASE_NORMAL),            # far before
    ],
)
def test_phase_mapping(offset_days: int, expected_phase: str) -> None:
    """Each representative offset maps to the right phase."""
    date = TET_2024 + datetime.timedelta(days=offset_days)
    assert tet_phase(date) == expected_phase


def test_far_from_tet_is_normal() -> None:
    """A mid-year date (15 June) is in the normal phase."""
    assert tet_phase(datetime.date(2024, 6, 15)) == PHASE_NORMAL


def test_phase_boundaries_exact() -> None:
    """Phase edges land in the intended phase (no off-by-one gaps)."""
    assert tet_phase(TET_2024 + datetime.timedelta(days=-42)) == PHASE_PRE_TET_BUILDUP
    assert tet_phase(TET_2024 + datetime.timedelta(days=-15)) == PHASE_PRE_TET_BUILDUP
    assert tet_phase(TET_2024 + datetime.timedelta(days=-14)) == PHASE_PRE_TET_PEAK
    assert tet_phase(TET_2024 + datetime.timedelta(days=-1)) == PHASE_PRE_TET_PEAK
    assert tet_phase(TET_2024 + datetime.timedelta(days=6)) == PHASE_TET_HOLIDAY
    assert tet_phase(TET_2024 + datetime.timedelta(days=7)) == PHASE_POST_TET_COLLAPSE
    assert tet_phase(TET_2024 + datetime.timedelta(days=21)) == PHASE_POST_TET_COLLAPSE
    assert tet_phase(TET_2024 + datetime.timedelta(days=22)) == PHASE_NORMAL
    assert tet_phase(TET_2024 + datetime.timedelta(days=-43)) == PHASE_NORMAL


def test_add_tet_features_does_not_mutate_input() -> None:
    """The original DataFrame must be untouched."""
    df = pd.DataFrame({"date": ["2024-02-01", "2024-02-10"], "sales": [100, 200]})
    original_cols = list(df.columns)
    snapshot = df.copy()
    _ = add_tet_features(df, "date")
    assert list(df.columns) == original_cols
    pd.testing.assert_frame_equal(df, snapshot)


def test_add_tet_features_adds_all_columns_and_rows() -> None:
    """Output has the three new columns (by LITERAL name) and same row count."""
    df = pd.DataFrame(
        {"date": ["2024-01-10", "2024-02-10", "2024-06-15"], "sales": [1, 2, 3]}
    )
    out = add_tet_features(df, "date")
    # Assert the literal column names (not the COL_* constants) so that mutating
    # a constant's value cannot hide a wrong/None output column name.
    for col in ("days_to_tet", "tet_phase", "tet_year"):
        assert col in out.columns
    assert len(out) == len(df)
    # The constants must equal the contract literals.
    assert (COL_DAYS_TO_TET, COL_TET_PHASE, COL_TET_YEAR) == (
        "days_to_tet",
        "tet_phase",
        "tet_year",
    )
    # Spot-check values (addressed by literal column name).
    assert out["days_to_tet"].tolist() == [-31, 0, 126]
    assert out["tet_phase"].tolist() == [
        PHASE_PRE_TET_BUILDUP,
        PHASE_TET_HOLIDAY,
        PHASE_NORMAL,
    ]
    assert out["tet_year"].tolist() == [2024, 2024, 2024]


def test_add_tet_features_missing_column_raises() -> None:
    """A missing date column raises KeyError."""
    df = pd.DataFrame({"day": ["2024-02-10"]})
    with pytest.raises(KeyError):
        add_tet_features(df, "date")
