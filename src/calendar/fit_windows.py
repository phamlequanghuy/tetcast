"""Measure a client's Tet phase windows from their own sales history.

The shipped ``tet_phase_windows`` are a REASONED ESTIMATE of distributor lead
time, not a measurement — flagged as such since they were introduced. Every
channel is different: a modern-trade chain orders on a different rhythm than a
general-trade distributor, and a confectionery maker's Tet is not a beverage
maker's. Shipping one guess for all of them is the weakest part of the Tet
model.

This module replaces the guess with a measurement, from the client's own data.

HOW IT WORKS
------------
Tet moves, so the raw calendar is useless for this. Everything is projected
onto the ``days_to_tet`` axis first — that is what makes several seasons
comparable at all. Then:

1. BASELINE: the median level far from any Tet (``|days_to_tet| > baseline_gap``).
   Median, not mean, so one promotional spike cannot move it.
2. RATIO CURVE: for each day-offset, mean demand / baseline, smoothed with a
   rolling median across neighbouring offsets. Multiple Tet seasons stack onto
   the same axis, which is what makes the curve stable.
3. BOUNDARIES: read off the curve where it crosses interpretable thresholds —
   demand rising above normal, entering the peak, falling back, dropping under
   normal, and recovering.

WHAT IT CANNOT DO
-----------------
- It needs at least two Tet seasons to say anything; three or more before the
  answer is worth acting on. With one season the "curve" is a single year's
  noise and this module says so rather than returning a confident number.
- It measures what the DATA did, which for sell-in includes channel stocking
  and any promotional distortion. That is usually the point — you want the
  windows the shipments actually follow — but it is not consumer demand.
- Every returned window comes with the evidence (season count, peak ratio,
  observations) so a planner can judge whether to adopt it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from src.calendar.features import (
    DEFAULT_PHASE_WINDOWS,
    TetPhaseWindows,
    add_tet_features,
)
from src.ingestion.validator import (
    LEVEL_INFO,
    LEVEL_WARNING,
    ValidationMessage,
)

CODE_FITTED = "TET_WINDOWS_FITTED"
CODE_TOO_FEW_SEASONS = "TET_WINDOWS_TOO_FEW_SEASONS"
CODE_NO_TET_SIGNAL = "TET_WINDOWS_NO_SIGNAL"
CODE_KEPT_DEFAULT = "TET_WINDOWS_KEPT_DEFAULT"

# Reading the ratio curve. Deliberately interpretable rather than tuned:
# a planner has to be able to agree with the definition.
RISE_THRESHOLD = 1.10      # "demand is above normal"
PEAK_FRACTION = 0.50       # halfway from normal to the observed maximum
COLLAPSE_THRESHOLD = 0.90  # "demand is below normal"
BASELINE_GAP = 90          # days from Tet that count as an ordinary period
SMOOTHING_DAYS = 7         # rolling median width across the offset axis
MIN_SEASONS = 2
RECOMMENDED_SEASONS = 3


@dataclass
class WindowFit:
    """A fitted profile plus the evidence behind it.

    Attributes:
        windows: The fitted ``TetPhaseWindows`` (defaults where nothing could
            be measured).
        messages: Graded findings — including why a boundary was not fitted.
        seasons: How many Tet seasons contributed.
        peak_ratio: Demand at the peak relative to a normal period.
        curve: The smoothed ratio indexed by ``days_to_tet``, for plotting or
            for a planner to sanity-check the fit against their own instinct.
        fitted: False when the defaults were kept.
    """

    windows: TetPhaseWindows
    messages: list[ValidationMessage]
    seasons: int
    peak_ratio: float
    curve: pd.Series
    fitted: bool


def demand_curve(
    df: pd.DataFrame,
    date_col: str = "date",
    value_col: str = "quantity",
    baseline_gap: int = BASELINE_GAP,
    smoothing: int = SMOOTHING_DAYS,
) -> tuple[pd.Series, float, int]:
    """Demand relative to normal, as a function of ``days_to_tet``.

    Returns:
        ``(ratio_curve, baseline, seasons)``. The curve is indexed by day
        offset and smoothed; ``baseline`` is the median far-from-Tet level.
    """
    enriched = add_tet_features(df, date_col)
    enriched = enriched.dropna(subset=["days_to_tet"])
    if enriched.empty:
        return pd.Series(dtype=float), 0.0, 0

    values = pd.to_numeric(enriched[value_col], errors="coerce")
    frame = pd.DataFrame({
        "offset": enriched["days_to_tet"].astype(int),
        "tet_year": enriched["tet_year"],
        "value": values,
    }).dropna(subset=["value"])

    seasons = int(frame["tet_year"].nunique())
    far = frame[frame["offset"].abs() > baseline_gap]["value"]
    # Median, so a single promotional spike cannot move "normal".
    baseline = float(far.median()) if not far.empty else float(frame["value"].median())
    if not np.isfinite(baseline) or baseline <= 0:
        return pd.Series(dtype=float), 0.0, seasons

    by_offset = frame.groupby("offset")["value"].mean().sort_index()
    smoothed = by_offset.rolling(smoothing, center=True, min_periods=1).median()
    return smoothed / baseline, baseline, seasons


def _first_offset(curve: pd.Series, mask: pd.Series, default: int) -> int:
    hits = curve.index[mask]
    return int(hits[0]) if len(hits) else default


def _last_offset(curve: pd.Series, mask: pd.Series, default: int) -> int:
    hits = curve.index[mask]
    return int(hits[-1]) if len(hits) else default


def fit_phase_windows(
    df: pd.DataFrame,
    date_col: str = "date",
    value_col: str = "quantity",
    fallback: Optional[TetPhaseWindows] = None,
    min_seasons: int = MIN_SEASONS,
) -> WindowFit:
    """Fit Tet phase windows to a sales history.

    Args:
        df: Sales rows with a date and a quantity. Filter to ONE channel or
            data type first — mixing sell-in and sell-out averages away the
            very difference the windows exist to capture.
        fallback: Profile to keep when the data cannot support a fit.

    Returns:
        A ``WindowFit``. When the data is too thin the fallback is returned
        with an explanatory message rather than a confidently wrong profile.
    """
    fallback = fallback or DEFAULT_PHASE_WINDOWS
    messages: list[ValidationMessage] = []

    curve, _baseline, seasons = demand_curve(df, date_col, value_col)

    if curve.empty:
        messages.append(ValidationMessage(
            LEVEL_WARNING, CODE_NO_TET_SIGNAL,
            "No usable demand curve could be built (no dated rows, or a "
            "non-positive baseline); keeping the existing windows.",
        ))
        return WindowFit(fallback, messages, seasons, float("nan"), curve, False)

    if seasons < min_seasons:
        messages.append(ValidationMessage(
            LEVEL_WARNING, CODE_TOO_FEW_SEASONS,
            f"Only {seasons} Tet season(s) of history. At least {min_seasons} "
            f"are needed to separate a Tet pattern from one year's noise "
            f"({RECOMMENDED_SEASONS}+ before acting on it); keeping the "
            "existing windows.",
            affected=seasons,
        ))
        return WindowFit(fallback, messages, seasons, float("nan"), curve, False)

    pre = curve[curve.index < 0]
    if pre.empty or not np.isfinite(pre.max()):
        messages.append(ValidationMessage(
            LEVEL_WARNING, CODE_NO_TET_SIGNAL,
            "No pre-Tet observations; keeping the existing windows.",
        ))
        return WindowFit(fallback, messages, seasons, float("nan"), curve, False)

    peak_ratio = float(pre.max())
    if peak_ratio < RISE_THRESHOLD:
        messages.append(ValidationMessage(
            LEVEL_WARNING, CODE_NO_TET_SIGNAL,
            f"Pre-Tet demand never rises {RISE_THRESHOLD:.0%} above normal "
            f"(peak {peak_ratio:.2f}x). This series has no Tet signal to fit — "
            "keeping the existing windows. A year-round staple can look like "
            "this legitimately.",
            affected=round(peak_ratio, 3),
        ))
        return WindowFit(fallback, messages, seasons, peak_ratio, curve, False)

    peak_level = 1.0 + PEAK_FRACTION * (peak_ratio - 1.0)

    # Walk the curve: rise -> peak -> fall back -> below normal -> recovery.
    buildup_start = _first_offset(curve, curve.ge(RISE_THRESHOLD) & (curve.index < 0),
                                  fallback.buildup_start)
    peak_start = _first_offset(curve, curve.ge(peak_level) & (curve.index < 0),
                               fallback.peak_start)
    peak_end = _last_offset(curve, curve.ge(peak_level), fallback.peak_end)

    after_peak = curve.index > peak_end
    collapse_start = _first_offset(curve, curve.le(COLLAPSE_THRESHOLD) & after_peak,
                                   fallback.collapse_start)
    below = curve.le(COLLAPSE_THRESHOLD) & (curve.index >= collapse_start)
    collapse_end = _last_offset(curve, below, fallback.collapse_end)

    windows = TetPhaseWindows(
        buildup_start=min(buildup_start, peak_start - 1),
        buildup_end=peak_start - 1,
        peak_start=peak_start,
        peak_end=peak_end,
        holiday_start=peak_end + 1,
        holiday_end=max(collapse_start - 1, peak_end + 1),
        collapse_start=max(collapse_start, peak_end + 2),
        collapse_end=max(collapse_end, collapse_start),
    )

    level = LEVEL_INFO if seasons >= RECOMMENDED_SEASONS else LEVEL_WARNING
    note = "" if seasons >= RECOMMENDED_SEASONS else (
        f" Only {seasons} seasons — treat as provisional and re-fit as more "
        "history arrives."
    )
    messages.append(ValidationMessage(
        level, CODE_FITTED,
        f"Fitted Tet windows from {seasons} season(s): demand peaks at "
        f"{peak_ratio:.2f}x normal, rising from day {windows.buildup_start} and "
        f"below normal until day {windows.collapse_end}.{note}",
        affected={"seasons": seasons, "peak_ratio": round(peak_ratio, 3)},
    ))
    return WindowFit(windows, messages, seasons, peak_ratio, curve, True)


def windows_to_config(windows: TetPhaseWindows, data_type: str = "sell_in") -> str:
    """Render a fitted profile as a config.yaml block, ready to paste."""
    lines = [f"tet_phase_windows:", f"  {data_type}:"]
    for field in DEFAULT_PHASE_WINDOWS.__dataclass_fields__:
        lines.append(f"    {field}: {getattr(windows, field)}")
    return "\n".join(lines) + "\n"


def compare_to_shipped(
    fitted: TetPhaseWindows, shipped: Optional[TetPhaseWindows] = None
) -> list[ValidationMessage]:
    """Report how far a fitted profile sits from the one in use.

    A large gap is not automatically wrong — it is exactly the signal that the
    shipped estimate does not describe this client — but it should be seen and
    decided on, never applied silently.
    """
    shipped = shipped or DEFAULT_PHASE_WINDOWS
    diffs = {
        field: getattr(fitted, field) - getattr(shipped, field)
        for field in DEFAULT_PHASE_WINDOWS.__dataclass_fields__
        if getattr(fitted, field) != getattr(shipped, field)
    }
    if not diffs:
        return [ValidationMessage(
            LEVEL_INFO, CODE_KEPT_DEFAULT,
            "The fitted windows match the profile already in use.",
        )]

    worst = max(abs(delta) for delta in diffs.values())
    return [ValidationMessage(
        LEVEL_WARNING if worst >= 14 else LEVEL_INFO,
        CODE_FITTED,
        f"Fitted windows differ from the profile in use on "
        f"{len(diffs)} boundary/boundaries, by up to {worst} days: "
        + ", ".join(f"{k} {v:+d}" for k, v in sorted(diffs.items())),
        affected=diffs,
    )]
