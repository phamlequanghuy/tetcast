"""Export a multi-scenario comparison — the decision document.

Two formats, matching how the output is actually used:

- CSV: the LONG table (one row per scenario per cell), for Power BI or a
  database. A dashboard can pivot it however it wants.
- Excel: a workbook with a ``summary`` sheet first (totals and the difference
  from the baseline — what a decision is made from), then ``side_by_side``
  (one column per scenario, the shape a planner reads), then ``long``.

Summary comes first on purpose: an eight-sheet workbook where the answer is on
sheet three does not get read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.comparison.report import (
    DEFAULT_VALUE_COLUMN,
    comparison_long,
    comparison_summary,
    comparison_wide,
)
from src.comparison.scenarios import ComparisonRun
from src.export.schema import COMPARISON_SCHEMA_VERSION, prepare_comparison_output


def _comparison_frames(
    run: ComparisonRun,
    value_col: str = DEFAULT_VALUE_COLUMN,
    baseline: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(long, summary, side-by-side) — the three views every export is built of.

    Extracted so the file exporters and the in-memory ones (``export.in_memory``,
    which serves downloads without touching disk) cannot drift into disagreeing
    about what a comparison export contains.

    Raises:
        ValueError: If no scenario produced a forecast. Writing an empty
            comparison would present "nothing ran" as "nothing to sell".
    """
    long = comparison_long(run)
    if long.empty:
        raise ValueError("No scenario produced a forecast; nothing to export.")
    return long, comparison_summary(run, value_col, baseline), comparison_wide(
        run, value_col, baseline
    )


def export_comparison_csv(
    run: ComparisonRun, path: str | Path, value_col: str = DEFAULT_VALUE_COLUMN
) -> str:
    """Write the long comparison table to CSV, through the output gate."""
    long, _, _ = _comparison_frames(run, value_col)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prepare_comparison_output(long).to_csv(path, index=False)
    return str(path)


def export_comparison_excel(
    run: ComparisonRun,
    path: str | Path,
    value_col: str = DEFAULT_VALUE_COLUMN,
    baseline: Optional[str] = None,
) -> str:
    """Write a summary / side-by-side / long workbook."""
    long, summary, wide = _comparison_frames(run, value_col, baseline)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        wide.to_excel(writer, sheet_name="side_by_side", index=False)
        prepare_comparison_output(long).to_excel(
            writer, sheet_name="long", index=False
        )
    return str(path)


def comparison_schema_markdown() -> str:
    """Describe the comparison contract for whoever connects a report to it."""
    return "\n".join([
        f"# FMCG Tet Forecast — scenario comparison schema "
        f"(version {COMPARISON_SCHEMA_VERSION})",
        "",
        "The `long` table is the single-forecast output schema with one extra",
        "leading column, `scenario`. Column names and order are part of the",
        "contract and will not change without a version bump.",
        "",
        "| column | description |",
        "|--------|-------------|",
        "| scenario | Name of the scenario that produced the row. |",
        "",
        "The remaining columns are exactly those of the single-forecast export;",
        "see that schema for their descriptions.",
        "",
        "`summary` carries one row per scenario: totals overall and split Tet /",
        "non-Tet, plus the absolute and percentage difference from the baseline",
        "scenario. A failed scenario keeps its row with blank totals and an",
        "`error` message — a blank total means no forecast, never zero demand.",
        "",
    ])
