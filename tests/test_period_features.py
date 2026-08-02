"""Tests for period-aware Tet features (day-level phase mix per period).

Aggregating to months destroys the resolution the Tet model depends on. These
tests pin the fix: each period's Tet exposure is measured across its days, so a
month that is half buildup and half peak is represented as exactly that instead
of being labelled by whatever its first day happened to be.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.calendar.features import (
    PHASE_LABELS,
    PHASE_NORMAL,
    PHASE_POST_TET_COLLAPSE,
    PHASE_PRE_TET_BUILDUP,
    PHASE_PRE_TET_PEAK,
    PHASE_SHARE_COLUMNS,
    add_tet_period_features,
    dominant_tet_phase,
    phase_share_column,
    tet_phase,
    tet_phase_shares,
)
from src.models.exog import build_tet_exog
from src.pipeline import _exog_frame, run_forecast


# --- Shares are a well-formed distribution -----------------------------------
@pytest.mark.parametrize(
    "period,freq",
    [
        ("2025-01-01", "M"), ("2025-02-01", "M"), ("2025-07-01", "M"),
        ("2024-02-01", "M"), ("2026-01-01", "M"),
        ("2025-01-27", "W"), ("2025-06-02", "W"),
    ],
)
def test_shares_sum_to_one(period: str, freq: str) -> None:
    shares = tet_phase_shares(period, freq)
    assert sum(shares.values()) == pytest.approx(1.0)
    assert set(shares) == set(PHASE_LABELS)
    assert all(value >= 0.0 for value in shares.values())


def test_january_2025_shares_are_exact() -> None:
    """Hand-checked: Tet 2025 is 29 Jan, so January splits 14/14/3 of 31 days.

    Days 1-14 sit 42-15 days out (buildup), days 15-28 sit 14-1 days out
    (peak), and days 29-31 are the holiday itself.
    """
    shares = tet_phase_shares("2025-01-01", "M")
    assert shares[PHASE_PRE_TET_BUILDUP] == pytest.approx(14 / 31)
    assert shares[PHASE_PRE_TET_PEAK] == pytest.approx(14 / 31)
    assert shares["tet_holiday"] == pytest.approx(3 / 31)
    assert shares[PHASE_NORMAL] == 0.0


def test_weekly_period_covers_seven_days() -> None:
    shares = tet_phase_shares("2025-01-27", "W")
    assert all(
        value == pytest.approx(round(value * 7) / 7) for value in shares.values()
    )


def test_unusable_date_gives_zero_shares() -> None:
    assert tet_phase_shares(pd.NaT) == {phase: 0.0 for phase in PHASE_LABELS}


# --- Dominance and tie-breaking ----------------------------------------------
def test_dominant_phase_breaks_ties_toward_the_peak() -> None:
    """January 2025 is exactly 14 days buildup and 14 days peak.

    A tie must resolve to the phase whose mis-labelling costs most. Calling
    that month "buildup" hides the entire pre-Tet peak.
    """
    shares = tet_phase_shares("2025-01-01", "M")
    assert shares[PHASE_PRE_TET_BUILDUP] == shares[PHASE_PRE_TET_PEAK]
    assert dominant_tet_phase(shares) == PHASE_PRE_TET_PEAK


def test_normal_never_wins_a_tie_against_a_tet_phase() -> None:
    tied = {phase: 0.0 for phase in PHASE_LABELS}
    tied[PHASE_NORMAL] = 0.5
    tied[PHASE_POST_TET_COLLAPSE] = 0.5
    assert dominant_tet_phase(tied) == PHASE_POST_TET_COLLAPSE


def test_all_zero_shares_fall_back_to_normal() -> None:
    assert dominant_tet_phase({phase: 0.0 for phase in PHASE_LABELS}) == PHASE_NORMAL


# --- The behaviour this whole change exists for ------------------------------
def test_january_2026_is_no_longer_called_a_normal_month() -> None:
    """The headline failure of first-day labelling.

    Tet 2026 falls on 17 Feb, so 1 Jan 2026 is still 47 days out and reads as
    "normal" — yet 84% of that January is pre-Tet buildup. The old rule threw
    away the single biggest buildup month of the season.
    """
    start = pd.Timestamp("2026-01-01")
    shares = tet_phase_shares(start, "M")

    assert tet_phase(start.date()) == PHASE_NORMAL          # the old label
    assert shares[PHASE_PRE_TET_BUILDUP] > 0.8              # the reality
    assert dominant_tet_phase(shares) == PHASE_PRE_TET_BUILDUP


def test_december_keeps_its_buildup_signal_even_when_labelled_normal() -> None:
    """A month can be minority-Tet and still matter.

    December 2024 is 45% buildup. Its dominant label is still "normal", so a
    label alone would report no Tet signal at all — the SHARE is what carries
    it through to the model.
    """
    shares = tet_phase_shares("2024-12-01", "M")
    assert dominant_tet_phase(shares) == PHASE_NORMAL
    assert shares[PHASE_PRE_TET_BUILDUP] > 0.4


def test_shares_track_the_tet_shift_across_years() -> None:
    """Tet moves, so the SAME calendar month has a different mix each year."""
    mixes = {
        year: tet_phase_shares(f"{year}-02-01", "M")[PHASE_PRE_TET_PEAK]
        for year in (2024, 2025, 2026)
    }
    assert len(set(mixes.values())) > 1, f"February looks identical every year: {mixes}"


# --- DataFrame integration ----------------------------------------------------
def test_add_tet_period_features_adds_every_share_column() -> None:
    df = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=3, freq="MS")})
    out = add_tet_period_features(df, "date", "M")
    for col in PHASE_SHARE_COLUMNS:
        assert col in out.columns
    assert out[list(PHASE_SHARE_COLUMNS)].sum(axis=1).round(9).eq(1.0).all()


def test_add_tet_period_features_does_not_mutate_input() -> None:
    df = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=3, freq="MS")})
    before = df.copy()
    add_tet_period_features(df, "date", "M")
    pd.testing.assert_frame_equal(df, before)


def test_add_tet_period_features_tolerates_unusable_dates() -> None:
    df = pd.DataFrame({"date": ["2025-01-01", "not-a-date"]})
    out = add_tet_period_features(df, "date", "M")
    # Null phase (pandas may store the missing marker as None or NaN).
    assert pd.isna(out["tet_phase"].iloc[1])
    assert pd.isna(out["days_to_tet"].iloc[1])
    assert out[list(PHASE_SHARE_COLUMNS)].iloc[1].sum() == 0.0
    # ...and the good row is untouched.
    assert out["tet_phase"].iloc[0] == PHASE_PRE_TET_PEAK


def test_missing_date_column_raises() -> None:
    with pytest.raises(KeyError):
        add_tet_period_features(pd.DataFrame({"other": [1]}), "date")


# --- What the model actually receives ----------------------------------------
def test_design_matrix_uses_shares_and_drops_normal_as_reference() -> None:
    """Shares sum to 1, so keeping all of them with an intercept is singular."""
    dates = pd.date_range("2024-11-01", periods=5, freq="MS")
    design = build_tet_exog(_exog_frame(dates, None, None, "M"), len(dates))

    assert phase_share_column(PHASE_PRE_TET_PEAK) in design.columns
    assert phase_share_column(PHASE_NORMAL) not in design.columns
    # The lossy one-hot must not be bolted on alongside the shares.
    assert not [col for col in design.columns if col.startswith("phase_")]


def test_design_matrix_falls_back_to_one_hot_without_shares() -> None:
    """Callers that only supply a phase label still get a usable encoding."""
    frame = pd.DataFrame(
        {"date": pd.date_range("2025-01-01", periods=2, freq="MS"),
         "tet_phase": [PHASE_PRE_TET_PEAK, PHASE_NORMAL]}
    )
    design = build_tet_exog(frame, 2)
    assert [col for col in design.columns if col.startswith("phase_")]


def test_supplied_phase_is_not_overwritten_by_the_date_column() -> None:
    """Regression: a caller-computed phase must survive alongside ``date``.

    build_tet_frame used to re-derive tet_phase from ``date`` whenever a date
    was present, silently discarding the caller's profile — so sell-in windows
    never reached linear_regression or SARIMAX, which scored and forecast on
    sell-out labels instead.
    """
    frame = pd.DataFrame(
        {"date": [pd.Timestamp("2024-12-04")], "tet_phase": [PHASE_PRE_TET_BUILDUP]}
    )
    design = build_tet_exog(frame, 1)
    assert f"phase_{PHASE_PRE_TET_BUILDUP}" in design.columns


# --- End to end ---------------------------------------------------------------
def _monthly_history() -> pd.DataFrame:
    rows = []
    for year in range(2020, 2026):
        for month in range(1, 13):
            rows.append({
                "date": f"{year}-{month:02d}-15", "sku": "SKU001",
                "channel": "MT", "region": "North",
                "quantity": 100, "value": 1000,
            })
    return pd.DataFrame(rows)


def test_pipeline_flags_january_2026_as_a_tet_period() -> None:
    """End to end: the mostly-buildup month is reported as a Tet period.

    Under first-day labelling this row came back is_tet_period=False, so the
    planner saw no Tet flag on the month carrying most of the run-up.
    """
    result = run_forecast(
        _monthly_history(), freq="M", horizon=3,
        candidate_models=["moving_average"],
    )
    forecast = result["forecast"]
    january = forecast[pd.to_datetime(forecast["date"]) == pd.Timestamp("2026-01-01")]

    assert not january.empty, "expected a January 2026 forecast row"
    assert bool(january["is_tet_period"].iloc[0]) is True
