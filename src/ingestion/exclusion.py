"""Exclude abnormal seasons from the data before modeling.

Some seasons are not worth learning from. The COVID Tets (2021, 2022) are the
canonical example: lockdowns, closed wet markets and cancelled gatherings
produced a Tet shape that will never repeat, and leaving them in teaches every
model a peak-and-collapse profile that is simply wrong for a normal year.

The planner marks such seasons in ``config/config.yaml`` under
``validation.excluded_years`` and this module removes them.

WHY EXCLUSION IS BY TET SEASON, NOT CALENDAR YEAR
-------------------------------------------------
A Tet season straddles the new year: the buildup for Tet 2021 (12 Feb 2021)
starts in December 2020, and the post-Tet collapse runs into March 2021.
Dropping "calendar year 2021" would keep the abnormal December 2020 buildup
while cutting normal months, i.e. it would remove the wrong rows in both
directions. So a year listed in ``excluded_years`` means "the Tet SEASON
anchored to that year" — exactly the ``tet_year`` the calendar module already
assigns to every row.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd
import yaml

from src.calendar.features import COL_TET_YEAR, add_tet_features
from src.ingestion.validator import LEVEL_INFO, LEVEL_WARNING, ValidationMessage

CODE_YEARS_EXCLUDED = "YEARS_EXCLUDED"
CODE_EXCLUSION_LEFT_NO_DATA = "EXCLUSION_LEFT_NO_DATA"
CODE_EXCLUDED_YEAR_ABSENT = "EXCLUDED_YEAR_ABSENT"

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"


@dataclass
class ExclusionResult:
    """Outcome of applying season exclusions.

    Attributes:
        frame: The data with excluded seasons removed (a copy; never the input).
        messages: Graded messages describing what was removed and what was not.
        excluded_years: The Tet seasons that were actually applied.
        rows_removed: How many rows were dropped.
    """

    frame: pd.DataFrame
    messages: list[ValidationMessage]
    excluded_years: list[int]
    rows_removed: int


def load_excluded_years(path: str | Path | None = None) -> list[int]:
    """Read ``validation.excluded_years`` from config, with a safe default."""
    config_path = Path(path) if path is not None else _CONFIG_PATH
    try:
        if not config_path.exists():
            return []
        with open(config_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        section = data.get("validation", {}) or {}
        return _coerce_years(section.get("excluded_years", []))
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return []


def _coerce_years(years: Any) -> list[int]:
    """Normalize a config value into a clean list of int years."""
    if years is None:
        return []
    if isinstance(years, (str, bytes)) or not isinstance(years, Iterable):
        years = [years]
    out: list[int] = []
    for year in years:
        try:
            out.append(int(year))
        except (TypeError, ValueError):
            continue
    return sorted(set(out))


def filter_excluded_years(
    df: pd.DataFrame,
    excluded_years: Optional[Iterable[int]] = None,
    date_col: str = "date",
) -> ExclusionResult:
    """Drop rows belonging to excluded Tet seasons.

    Args:
        df: Sales data (raw or aggregated). If it already carries a
            ``tet_year`` column that column is reused; otherwise the Tet
            season is derived from ``date_col``.
        excluded_years: Tet seasons to remove. Loaded from config when None.
        date_col: Name of the date column (only used when ``tet_year`` is
            absent).

    Returns:
        An ``ExclusionResult``. The input is never mutated. Rows with no
        resolvable season (NaT dates) are always KEPT here — dropping them is
        the date gate's job, not this module's.
    """
    years = _coerce_years(
        excluded_years if excluded_years is not None else load_excluded_years()
    )
    if not years or df.empty:
        return ExclusionResult(df.copy(), [], [], 0)

    if COL_TET_YEAR in df.columns:
        tet_years = df[COL_TET_YEAR]
    else:
        tet_years = add_tet_features(df, date_col)[COL_TET_YEAR]
    tet_years = pd.to_numeric(tet_years, errors="coerce")

    drop_mask = tet_years.isin(years)
    n_removed = int(drop_mask.sum())
    messages: list[ValidationMessage] = []

    present = sorted({int(y) for y in tet_years[drop_mask].dropna().unique()})
    absent = [year for year in years if year not in present]
    if absent:
        messages.append(
            ValidationMessage(
                LEVEL_INFO,
                CODE_EXCLUDED_YEAR_ABSENT,
                f"Excluded season(s) {absent} are not present in the data; "
                "nothing to remove for them.",
                affected=absent,
            )
        )

    if n_removed == 0:
        return ExclusionResult(df.copy(), messages, [], 0)

    filtered = df[~drop_mask].copy()
    if filtered.empty:
        # Removing everything would leave nothing to forecast. Keep the data
        # and tell the planner: silently forecasting an empty frame is worse
        # than an unfiltered forecast they were warned about.
        messages.append(
            ValidationMessage(
                LEVEL_WARNING,
                CODE_EXCLUSION_LEFT_NO_DATA,
                f"Excluding Tet season(s) {present} would remove ALL "
                f"{n_removed} rows, so the exclusion was NOT applied. Narrow "
                "validation.excluded_years in config/config.yaml.",
                affected=present,
            )
        )
        return ExclusionResult(df.copy(), messages, [], 0)

    messages.append(
        ValidationMessage(
            LEVEL_INFO,
            CODE_YEARS_EXCLUDED,
            f"Excluded Tet season(s) {present}: removed {n_removed} row(s) "
            "from model training as configured.",
            affected=present,
        )
    )
    return ExclusionResult(filtered, messages, present, n_removed)
