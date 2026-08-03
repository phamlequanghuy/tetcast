"""Tests for fitting Tet phase windows to a client's own sales history.

The shipped sell-in windows are a reasoned estimate, not a measurement. This
module replaces the guess when a client's data can support it — so the tests
have to establish two things:

1. It RECOVERS a known pattern. Synthetic data is built with windows we chose,
   and the fitter must find those windows, not the defaults it started from.
   Three deliberately different shapes are used, because recovering one shape
   that happens to match the shipped profile would prove nothing.
2. It REFUSES when the data cannot support a fit. A confidently wrong window
   is worse than keeping an estimate everyone knows is an estimate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.calendar.features import DEFAULT_PHASE_WINDOWS, TetPhaseWindows
from src.calendar.fit_windows import (
    CODE_FITTED,
    CODE_NO_TET_SIGNAL,
    CODE_TOO_FEW_SEASONS,
    compare_to_shipped,
    demand_curve,
    fit_phase_windows,
    windows_to_config,
)
from src.calendar.tet_lookup import get_tet_date
from src.ingestion.validator import messages_with_code

# Distinct shapes, none of which is the shipped profile.
SHAPES = {
    "very_early": {"buildup": (-150, -100), "peak": (-99, -60),
                   "holiday": (-59, -20), "collapse": (-19, 20)},
    "very_late": {"buildup": (-30, -16), "peak": (-15, -3),
                  "holiday": (-2, 10), "collapse": (11, 25)},
    "long_collapse": {"buildup": (-60, -30), "peak": (-29, -10),
                      "holiday": (-9, 5), "collapse": (6, 95)},
}


def _market(shape: dict, years=range(2018, 2026), noise: float = 0.05, seed: int = 7):
    """Daily sales built from KNOWN windows, so the truth is checkable."""
    rng = np.random.default_rng(seed)
    tets = {year: get_tet_date(year) for year in years}
    rows = []
    for year in years:
        for offset in range(-200, 200):
            date = pd.Timestamp(tets[year]) + pd.Timedelta(days=offset)
            if date.year not in years:
                continue
            if shape["buildup"][0] <= offset <= shape["buildup"][1]:
                multiplier = 2.0
            elif shape["peak"][0] <= offset <= shape["peak"][1]:
                multiplier = 4.0
            elif shape["holiday"][0] <= offset <= shape["holiday"][1]:
                multiplier = 1.5
            elif shape["collapse"][0] <= offset <= shape["collapse"][1]:
                multiplier = 0.4
            else:
                multiplier = 1.0
            rows.append({
                "date": date.date().isoformat(),
                "quantity": round(100 * multiplier * rng.lognormal(0, noise)),
            })
    return pd.DataFrame(rows)


def _bounds(windows: TetPhaseWindows) -> dict[str, tuple[int, int]]:
    return {
        "buildup": (windows.buildup_start, windows.buildup_end),
        "peak": (windows.peak_start, windows.peak_end),
        "holiday": (windows.holiday_start, windows.holiday_end),
        "collapse": (windows.collapse_start, windows.collapse_end),
    }


# --- 1. it recovers a known pattern -------------------------------------------
@pytest.mark.parametrize("name", list(SHAPES), ids=list(SHAPES))
def test_recovers_the_windows_the_data_was_built_from(name: str) -> None:
    """Three unlike shapes, so a match cannot be coincidence.

    "very_early" is a distributor ordering five months ahead; "very_late" is a
    channel that buys in the final fortnight. If the fitter returned anything
    resembling a fixed answer, at most one of these could pass.
    """
    shape = SHAPES[name]
    fit = fit_phase_windows(_market(shape))

    assert fit.fitted, f"refused to fit: {[m.message for m in fit.messages]}"
    measured = _bounds(fit.windows)
    for phase, (start, end) in shape.items():
        got_start, got_end = measured[phase]
        assert abs(got_start - start) <= 3, f"{phase} start {got_start} vs {start}"
        assert abs(got_end - end) <= 3, f"{phase} end {got_end} vs {end}"


def test_the_fit_is_not_just_the_shipped_default() -> None:
    """Guard against a fit that silently returns its own fallback."""
    fit = fit_phase_windows(_market(SHAPES["very_early"]))
    assert fit.windows != DEFAULT_PHASE_WINDOWS
    assert messages_with_code(fit.messages, CODE_FITTED)


def test_peak_ratio_reflects_the_injected_lift() -> None:
    fit = fit_phase_windows(_market(SHAPES["very_late"]))
    assert fit.peak_ratio == pytest.approx(4.0, abs=0.3)


def test_survives_heavy_noise() -> None:
    fit = fit_phase_windows(_market(SHAPES["very_late"], noise=0.25))
    assert fit.fitted
    measured = _bounds(fit.windows)["peak"]
    assert abs(measured[0] - SHAPES["very_late"]["peak"][0]) <= 7


# --- 2. it refuses when the data cannot support a fit --------------------------
def test_a_single_season_is_refused() -> None:
    """One season is one year's noise, not a pattern.

    The data must be confined to a single Tet's neighbourhood: points more than
    ~half a year out are nearest to the NEXT Tet and would count as a second
    season.
    """
    tet = pd.Timestamp(get_tet_date(2022))
    rng = np.random.default_rng(1)
    rows = []
    for offset in range(-120, 121):
        multiplier = 4.0 if -40 <= offset <= -10 else 1.0
        rows.append({
            "date": (tet + pd.Timedelta(days=offset)).date().isoformat(),
            "quantity": round(100 * multiplier * rng.lognormal(0, 0.05)),
        })

    fit = fit_phase_windows(pd.DataFrame(rows))
    assert fit.fitted is False
    assert fit.windows == DEFAULT_PHASE_WINDOWS
    assert messages_with_code(fit.messages, CODE_TOO_FEW_SEASONS)


def test_a_series_with_no_tet_signal_is_refused() -> None:
    """A year-round staple legitimately has no Tet peak to measure."""
    rng = np.random.default_rng(3)
    dates = pd.date_range("2019-01-01", "2025-12-31", freq="D")
    flat = pd.DataFrame({
        "date": [d.date().isoformat() for d in dates],
        "quantity": rng.normal(100, 3, len(dates)).round(),
    })

    fit = fit_phase_windows(flat)
    assert fit.fitted is False
    assert messages_with_code(fit.messages, CODE_NO_TET_SIGNAL)


def test_empty_input_is_refused_not_crashed() -> None:
    empty = pd.DataFrame({"date": [], "quantity": []})
    fit = fit_phase_windows(empty)
    assert fit.fitted is False
    assert fit.windows == DEFAULT_PHASE_WINDOWS


def _confined_seasons(years: list[int], shape: dict, seed: int = 5) -> pd.DataFrame:
    """Data within +/-120 days of each Tet, so the season count is exact.

    The wider `_market` span reaches the neighbouring Tet, and `add_tet_features`
    anchors those dates to it — which silently inflates the season count. This
    builder exists because that artefact made an earlier version of the
    two-season test pass for the wrong reason.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for year in years:
        tet = pd.Timestamp(get_tet_date(year))
        for offset in range(-120, 121):
            if shape["buildup"][0] <= offset <= shape["buildup"][1]:
                multiplier = 2.0
            elif shape["peak"][0] <= offset <= shape["peak"][1]:
                multiplier = 4.0
            elif shape["collapse"][0] <= offset <= shape["collapse"][1]:
                multiplier = 0.4
            else:
                multiplier = 1.0
            rows.append({
                "date": (tet + pd.Timedelta(days=offset)).date().isoformat(),
                "quantity": round(100 * multiplier * rng.lognormal(0, 0.05)),
            })
    return pd.DataFrame(rows)


def test_two_seasons_fit_but_are_flagged_as_provisional() -> None:
    """Enough to fit, not enough to trust — say so rather than imply confidence."""
    from src.calendar.features import add_tet_features

    data = _confined_seasons([2022, 2023], SHAPES["very_late"])
    assert add_tet_features(data, "date")["tet_year"].nunique() == 2, (
        "this test is meaningless unless the data really has two seasons"
    )

    fit = fit_phase_windows(data)
    assert fit.fitted, "two seasons should be enough to attempt a fit"
    fitted = messages_with_code(fit.messages, CODE_FITTED)[0]
    assert fitted.level == "warning"
    assert "provisional" in fitted.message


def test_three_seasons_are_reported_without_the_provisional_caveat() -> None:
    data = _confined_seasons([2021, 2022, 2023], SHAPES["very_late"])
    fit = fit_phase_windows(data)
    assert fit.fitted
    fitted = messages_with_code(fit.messages, CODE_FITTED)[0]
    assert fitted.level == "info"
    assert "provisional" not in fitted.message


# --- 3. the curve itself -------------------------------------------------------
def test_demand_curve_is_indexed_by_days_to_tet() -> None:
    curve, baseline, seasons = demand_curve(_market(SHAPES["very_late"]))
    assert not curve.empty
    assert baseline > 0 and seasons >= 3
    assert curve.index.min() < 0 < curve.index.max()
    assert curve.loc[-10] > curve.loc[-180], "the Tet peak is not above normal"


def test_baseline_uses_the_median_so_a_spike_cannot_move_it() -> None:
    """One promotional outlier must not redefine "normal"."""
    data = _market(SHAPES["very_late"])
    _, clean_baseline, _ = demand_curve(data)

    spiked = data.copy()
    spiked.loc[spiked.index[0], "quantity"] = 10_000_000
    _, spiked_baseline, _ = demand_curve(spiked)

    assert spiked_baseline == pytest.approx(clean_baseline, rel=0.02)


# --- 4. handing the result to a human ------------------------------------------
def test_config_block_is_pasteable_and_complete() -> None:
    fit = fit_phase_windows(_market(SHAPES["very_early"]))
    block = windows_to_config(fit.windows, "sell_in")

    assert block.startswith("tet_phase_windows:")
    assert "  sell_in:" in block
    for field in DEFAULT_PHASE_WINDOWS.__dataclass_fields__:
        assert f"    {field}: " in block

    import yaml
    parsed = yaml.safe_load(block)["tet_phase_windows"]["sell_in"]
    assert parsed["peak_start"] == fit.windows.peak_start


def test_a_large_gap_from_the_shipped_profile_is_raised_not_applied() -> None:
    """A big difference is the signal, not the problem — it must be seen."""
    fit = fit_phase_windows(_market(SHAPES["very_early"]))
    messages = compare_to_shipped(fit.windows)

    assert messages and messages[0].level == "warning"
    assert "differ" in messages[0].message


def test_matching_windows_report_no_change() -> None:
    messages = compare_to_shipped(DEFAULT_PHASE_WINDOWS)
    assert messages[0].level == "info"
    assert "match" in messages[0].message
