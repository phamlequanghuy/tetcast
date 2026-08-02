"""Tet-relative time features for demand forecasting.

Turns a raw sales date into features the models actually need: how far the
date sits from Lunar New Year Day (``days_to_tet``), which demand phase it
falls in (``tet_phase``), and which Tet season it belongs to (``tet_year``).

All Tet dates come from the hardcoded table in ``tet_lookup``. Nothing here
computes a lunar calendar at runtime.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml

from src.calendar.tet_lookup import get_supported_year_range, get_tet_date

# --- Phase thresholds (in days_to_tet units; negative = before Tet) ----------
# Domain model from CLAUDE.md, describing CONSUMER demand (sell-out).
# These remain the module defaults; see TetPhaseWindows for per-data-type
# profiles loaded from config.
PRE_TET_BUILDUP_START: int = -42  # ~6 weeks before Tet, demand starts rising
PRE_TET_BUILDUP_END: int = -15    # up to ~2 weeks before Tet
PRE_TET_PEAK_START: int = -14     # 1-2 weeks before Tet, the buying peak
PRE_TET_PEAK_END: int = -1        # day before Tet
TET_HOLIDAY_START: int = 0        # mung 1 Tet
TET_HOLIDAY_END: int = 6          # the Tet holiday week
POST_TET_COLLAPSE_START: int = 7  # the post-Tet "dead zone"
POST_TET_COLLAPSE_END: int = 21   # ~3 weeks after Tet

# Phase label constants.
PHASE_PRE_TET_BUILDUP: str = "pre_tet_buildup"
PHASE_PRE_TET_PEAK: str = "pre_tet_peak"
PHASE_TET_HOLIDAY: str = "tet_holiday"
PHASE_POST_TET_COLLAPSE: str = "post_tet_collapse"
PHASE_NORMAL: str = "normal"

# Output column names produced by add_tet_features.
COL_DAYS_TO_TET: str = "days_to_tet"
COL_TET_PHASE: str = "tet_phase"
COL_TET_YEAR: str = "tet_year"

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"


@dataclass(frozen=True)
class TetPhaseWindows:
    """Day-offset boundaries defining each Tet demand phase.

    Sell-in and sell-out do not peak at the same time. Distributors stock up
    ahead of consumers, so a sell-in series leads a sell-out series and its
    phases sit earlier on the ``days_to_tet`` axis. Rather than hardcode one
    profile, the windows are a value object loaded per ``data_type`` from
    ``config/config.yaml`` (section ``tet_phase_windows``), so a planner can
    tune them to their own channel without touching code.

    Boundaries are inclusive on both ends and are checked in the order
    buildup -> peak -> holiday -> collapse; anything unmatched is "normal".
    """

    buildup_start: int = PRE_TET_BUILDUP_START
    buildup_end: int = PRE_TET_BUILDUP_END
    peak_start: int = PRE_TET_PEAK_START
    peak_end: int = PRE_TET_PEAK_END
    holiday_start: int = TET_HOLIDAY_START
    holiday_end: int = TET_HOLIDAY_END
    collapse_start: int = POST_TET_COLLAPSE_START
    collapse_end: int = POST_TET_COLLAPSE_END

    def phase_for(self, offset: int) -> str:
        """Map a signed ``days_to_tet`` offset to a phase label."""
        if self.buildup_start <= offset <= self.buildup_end:
            return PHASE_PRE_TET_BUILDUP
        if self.peak_start <= offset <= self.peak_end:
            return PHASE_PRE_TET_PEAK
        if self.holiday_start <= offset <= self.holiday_end:
            return PHASE_TET_HOLIDAY
        if self.collapse_start <= offset <= self.collapse_end:
            return PHASE_POST_TET_COLLAPSE
        return PHASE_NORMAL


DEFAULT_PHASE_WINDOWS = TetPhaseWindows()


def load_phase_windows(
    data_type: Optional[str] = None, path: str | Path | None = None
) -> TetPhaseWindows:
    """Load the phase-window profile for a data type, with safe defaults.

    Any key missing from config keeps its default, so a partial or absent
    ``tet_phase_windows`` section can never produce an incoherent profile.

    Args:
        data_type: ``sell_in`` / ``sell_out``. When None, the profile is
            looked up from the top-level ``data_type`` key in config.
        path: Optional config path (defaults to ``config/config.yaml``).

    Returns:
        A ``TetPhaseWindows``; ``DEFAULT_PHASE_WINDOWS`` if config is
        unreadable or has no profile for the data type.
    """
    config_path = Path(path) if path is not None else _CONFIG_PATH
    try:
        if not config_path.exists():
            return DEFAULT_PHASE_WINDOWS
        with open(config_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if data_type is None:
            data_type = data.get("data_type")
        section = (data.get("tet_phase_windows", {}) or {}).get(data_type, {}) or {}
        fields = {
            key: int(section[key])
            for key in DEFAULT_PHASE_WINDOWS.__dataclass_fields__
            if key in section
        }
        return TetPhaseWindows(**fields)
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return DEFAULT_PHASE_WINDOWS


def _resolve_windows(windows: Optional[Any]) -> TetPhaseWindows:
    """Accept a TetPhaseWindows, a data-type string, or None."""
    if windows is None:
        return DEFAULT_PHASE_WINDOWS
    if isinstance(windows, TetPhaseWindows):
        return windows
    return load_phase_windows(str(windows))


# All phase labels, and the order used to break a tie when two phases cover the
# same number of days in a period. A tie is resolved toward the phase whose
# mis-labelling would cost the most: getting the pre-Tet peak wrong is a
# stock-out or a warehouse full of dead Tet stock, so it outranks the others,
# and "normal" can never win a tie against a real Tet phase.
PHASE_LABELS: tuple[str, ...] = (
    PHASE_PRE_TET_BUILDUP,
    PHASE_PRE_TET_PEAK,
    PHASE_TET_HOLIDAY,
    PHASE_POST_TET_COLLAPSE,
    PHASE_NORMAL,
)
_TIE_BREAK_ORDER: tuple[str, ...] = (
    PHASE_PRE_TET_PEAK,
    PHASE_TET_HOLIDAY,
    PHASE_PRE_TET_BUILDUP,
    PHASE_POST_TET_COLLAPSE,
    PHASE_NORMAL,
)


def phase_share_column(phase: str) -> str:
    """Column name holding the share of a period spent in ``phase``."""
    return f"tet_share_{phase}"


PHASE_SHARE_COLUMNS: tuple[str, ...] = tuple(
    phase_share_column(phase) for phase in PHASE_LABELS
)


def tet_phase_shares(
    period_start: Any, freq: str = "M", windows: Optional[Any] = None
) -> dict[str, float]:
    """Fraction of a PERIOD's days falling in each Tet phase.

    Aggregating to months or weeks destroys the very resolution the Tet model
    depends on. January 2025 is roughly half pre-Tet buildup and half pre-Tet
    peak, yet labelling the month by its first day calls the whole thing
    "buildup" and the peak simply disappears. Tet moves every year, so which
    part of a month is affected moves too — the error is not even consistent
    between years.

    This expands the period back into its individual days, classifies each one,
    and returns the mix. The result is a pure CALENDAR property: it depends
    only on the period and the phase windows, never on sales. That is what
    makes it usable for future periods, where no sales exist yet.

    Args:
        period_start: First day of the period (as produced by aggregation).
        freq: ``"M"`` (monthly) or ``"W"`` (weekly).
        windows: Optional phase-window profile or data-type string.

    Returns:
        A dict with one entry per phase label, summing to 1.0. All-zero (every
        share 0.0) when ``period_start`` is not a usable date.
    """
    timestamp = pd.Timestamp(period_start) if not pd.isna(period_start) else pd.NaT
    if pd.isna(timestamp):
        return {phase: 0.0 for phase in PHASE_LABELS}
    return dict(
        _shares_for_period(
            timestamp, str(freq).upper()[:1], _resolve_windows(windows)
        )
    )


@lru_cache(maxsize=4096)
def _shares_for_period(
    start: pd.Timestamp, freq: str, profile: TetPhaseWindows
) -> tuple[tuple[str, float], ...]:
    """Cached per-period share computation.

    Expanding a period costs ~30 date lookups, and every SKU in a run asks for
    the same handful of periods, so without this a 1000-SKU batch would repeat
    the identical calendar work a thousand times. Cached on the frozen window
    profile too, so sell-in and sell-out never share an entry. Returned as a
    tuple because a cached value must not be mutable.
    """
    shares = {phase: 0.0 for phase in PHASE_LABELS}
    period = pd.Period(start, freq=freq)
    days = pd.date_range(
        period.start_time.normalize(), period.end_time.normalize(), freq="D"
    )
    if len(days) == 0:
        return tuple(shares.items())

    for day in days:
        date = day.date()
        shares[profile.phase_for((date - _nearest_tet(date)[1]).days)] += 1.0
    return tuple((phase, count / len(days)) for phase, count in shares.items())


def dominant_tet_phase(shares: dict[str, float]) -> str:
    """The phase covering most of a period, ties broken by consequence."""
    best = max(shares.values(), default=0.0)
    if best <= 0.0:
        return PHASE_NORMAL
    for phase in _TIE_BREAK_ORDER:
        if shares.get(phase, 0.0) == best:
            return phase
    return PHASE_NORMAL


def add_tet_period_features(
    df: pd.DataFrame,
    date_col: str,
    freq: str = "M",
    windows: Optional[Any] = None,
) -> pd.DataFrame:
    """Add Tet features to AGGREGATED data, treating each date as a period.

    Use this on data that has already been rolled up to months or weeks;
    ``add_tet_features`` is for point-in-time (transaction-level) dates.

    On top of the columns ``add_tet_features`` produces, this adds one
    ``tet_share_<phase>`` column per phase, giving each period's day-level
    phase mix, and sets ``tet_phase`` to the DOMINANT phase of the period
    rather than the phase of its first day.

    Returns:
        A copy of ``df`` with the feature columns appended; the input is never
        mutated. Rows with an unusable date get NaN offsets, a null phase and
        zero shares.
    """
    if date_col not in df.columns:
        raise KeyError(f"Column {date_col!r} not found in DataFrame.")

    profile = _resolve_windows(windows)
    result = df.copy()
    timestamps = pd.to_datetime(result[date_col], format="mixed", errors="coerce")

    tet_years: list = []
    days: list = []
    phases: list = []
    share_rows: list[dict[str, float]] = []
    # Periods repeat across SKUs, and expanding one costs ~30 date lookups.
    cache: dict[pd.Timestamp, tuple] = {}

    for timestamp in timestamps:
        if pd.isna(timestamp):
            tet_years.append(float("nan"))
            days.append(float("nan"))
            phases.append(None)
            share_rows.append({phase: 0.0 for phase in PHASE_LABELS})
            continue
        if timestamp not in cache:
            date = timestamp.date()
            tet_year, tet_date = _nearest_tet(date)
            shares = tet_phase_shares(timestamp, freq, profile)
            cache[timestamp] = (
                tet_year,
                (date - tet_date).days,
                dominant_tet_phase(shares),
                shares,
            )
        tet_year, offset, phase, shares = cache[timestamp]
        tet_years.append(tet_year)
        days.append(offset)
        phases.append(phase)
        share_rows.append(shares)

    result[COL_TET_YEAR] = tet_years
    result[COL_DAYS_TO_TET] = days
    result[COL_TET_PHASE] = phases
    for phase in PHASE_LABELS:
        result[phase_share_column(phase)] = [row[phase] for row in share_rows]
    return result


def _candidate_tet_years(year: int) -> dict[int, datetime.date]:
    """Return supported Tet dates for the years adjacent to ``year``.

    A given date can be nearest to the Tet of the previous, same, or next
    solar year, so we consider all three (clamped to the supported range).
    """
    min_year, max_year = get_supported_year_range()
    candidates: dict[int, datetime.date] = {}
    for candidate in (year - 1, year, year + 1):
        if min_year <= candidate <= max_year:
            candidates[candidate] = get_tet_date(candidate)
    return candidates


def _nearest_tet(date: datetime.date) -> tuple[int, datetime.date]:
    """Resolve the Tet nearest to ``date``.

    A date is anchored to the closest Lunar New Year Day, so e.g. a December
    date belongs to next year's Tet rather than the one already passed.

    Returns:
        A ``(tet_year, tet_date)`` tuple.

    Raises:
        ValueError: If no Tet within the supported range is near the date.
    """
    candidates = _candidate_tet_years(date.year)
    if not candidates:
        min_year, max_year = get_supported_year_range()
        raise ValueError(
            f"Date {date.isoformat()} has no Tet within the supported range "
            f"{min_year}-{max_year}."
        )
    tet_year = min(candidates, key=lambda y: abs((date - candidates[y]).days))
    return tet_year, candidates[tet_year]


def days_to_tet(date: datetime.date) -> int:
    """Signed day offset from a date to the nearest Tet Lunar New Year Day.

    Negative means before Tet, positive means after Tet, and 0 is mung 1 Tet
    itself. The date is anchored to the NEAREST Tet, so a date in December
    correctly belongs to next year's Tet rather than the one already passed.

    Returns:
        The signed number of days from ``date`` to the nearest Tet.
    """
    _, tet_date = _nearest_tet(date)
    return (date - tet_date).days


def tet_phase(date: datetime.date, windows: Optional[Any] = None) -> str:
    """Classify a date into a Tet demand phase.

    Phases follow the domain model: pre-Tet buildup, pre-Tet peak, the Tet
    holiday week, the post-Tet collapse "dead zone", or normal otherwise.
    Anchored to the nearest Tet.

    Args:
        date: The date to classify.
        windows: Optional ``TetPhaseWindows`` profile, or a data-type string
            (``sell_in`` / ``sell_out``) to load one for. Defaults to the
            module's sell-out-style windows, so existing callers are
            unaffected.

    Returns:
        One of the ``PHASE_*`` label constants.
    """
    return _resolve_windows(windows).phase_for(days_to_tet(date))


def add_tet_features(
    df: pd.DataFrame, date_col: str, windows: Optional[Any] = None
) -> pd.DataFrame:
    """Add Tet-relative feature columns to a copy of a DataFrame.

    Adds ``days_to_tet``, ``tet_phase`` and ``tet_year`` (the solar year of
    the Tet each row is anchored to, nearest). The input DataFrame is never
    mutated; a new copy is returned.

    Args:
        df: Source data with a date column.
        date_col: Name of the column holding the sales dates. Values may be
            strings, ``datetime.date``, or pandas timestamps.
        windows: Optional ``TetPhaseWindows`` profile, or a data-type string
            to load one for (see ``tet_phase``).

    Returns:
        A copy of ``df`` with the three feature columns appended. Rows whose
        date is unparseable (NaT) get NaN ``days_to_tet`` / ``tet_year`` and a
        None ``tet_phase`` instead of crashing — a missing date is reported by
        the input gate, not exploded here.

    Raises:
        KeyError: If ``date_col`` is not a column in ``df``.
    """
    if date_col not in df.columns:
        raise KeyError(f"Column {date_col!r} not found in DataFrame.")

    profile = _resolve_windows(windows)
    result = df.copy()
    timestamps = pd.to_datetime(result[date_col], format="mixed", errors="coerce")

    tet_years: list = []
    days: list = []
    phases: list = []
    for timestamp in timestamps:
        if pd.isna(timestamp):  # NaT -> unforecastable row; do not crash
            tet_years.append(float("nan"))
            days.append(float("nan"))
            phases.append(None)
            continue
        date = timestamp.date()
        tet_year, tet_date = _nearest_tet(date)
        offset = (date - tet_date).days
        tet_years.append(tet_year)
        days.append(offset)
        phases.append(profile.phase_for(offset))

    result[COL_TET_YEAR] = tet_years
    result[COL_DAYS_TO_TET] = days
    result[COL_TET_PHASE] = phases
    return result
