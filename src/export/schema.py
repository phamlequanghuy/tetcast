"""Stable OUTPUT schema — the OUTPUT GATE, defined in ONE place.

This is the contract customers build their Power BI / Excel dashboards against.
If a later release renamed or dropped a column, those dashboards would silently
break. So the schema (column names, order, version) lives here and is pinned by
strict tests; changing it must be a deliberate, versioned act.

Column order is FIXED:
    date, sku, [channel], [region], baseline_forecast, adjusted_forecast,
    best_model, wmape, wmape_tet, wmape_nontet, is_tet_period, bias_flag

``channel`` / ``region`` are optional scope columns: included (in this position)
only when present in the input.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd
from src.config_io import load_section_config
from src.licensing import FEATURE_EXPORT, enforce

OUTPUT_SCHEMA_VERSION = "1.0.0"

# The multi-scenario comparison export is a SEPARATE contract with its own
# version: it is a different table that customers point different reports at,
# and it must be free to evolve without forcing a bump of the single-forecast
# schema above (or vice versa).
COMPARISON_SCHEMA_VERSION = "1.0.0"

_LEAD_COLUMNS = ["date", "sku"]
OPTIONAL_SCOPE_COLUMNS = ["channel", "region"]
_TAIL_COLUMNS = [
    "baseline_forecast",
    "adjusted_forecast",
    "best_model",
    "wmape",
    "wmape_tet",
    "wmape_nontet",
    "is_tet_period",
    "bias_flag",
]
# Columns that must always be present (scope columns are optional).
REQUIRED_COLUMNS = _LEAD_COLUMNS + _TAIL_COLUMNS
# Columns that must be numeric.
NUMERIC_COLUMNS = [
    "baseline_forecast",
    "adjusted_forecast",
    "wmape",
    "wmape_tet",
    "wmape_nontet",
]

COLUMN_DESCRIPTIONS = {
    "date": "Period start date (month/week) of the forecast.",
    "sku": "Stock-keeping unit identifier.",
    "channel": "Sales channel (optional scope).",
    "region": "Sales region (optional scope).",
    "baseline_forecast": "Model forecast before any business override.",
    "adjusted_forecast": "Forecast after business overrides (the planning number).",
    "best_model": "Model auto-selected for this SKU.",
    "wmape": "Overall volume-weighted MAPE from backtest (lower is better).",
    "wmape_tet": "WMAPE over Tet periods (NaN if no Tet history).",
    "wmape_nontet": "WMAPE over non-Tet periods (NaN if none).",
    "is_tet_period": "True if this row's period falls in a Tet window.",
    "bias_flag": "True if the selected model showed bias beyond the threshold.",
}

_DEFAULT_EXPORT_CONFIG = {"default_format": "csv", "include_wide_sheet": False}


def load_export_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load export config with safe defaults."""
    return load_section_config("export", _DEFAULT_EXPORT_CONFIG, path)



def output_columns(df: pd.DataFrame) -> list[str]:
    """The fixed output column order for ``df`` (scope columns only if present)."""
    cols = ["date", "sku"]
    for col in OPTIONAL_SCOPE_COLUMNS:
        if col in df.columns:
            cols.append(col)
    cols.extend(_TAIL_COLUMNS)
    return cols


def prepare_output(df: pd.DataFrame) -> pd.DataFrame:
    """Validate (OUTPUT GATE) and return a schema-ordered COPY of ``df``.

    Every exporter — CSV, Excel, Power BI, and the comparison exporters via
    ``prepare_comparison_output`` — passes through here, so this is also where
    the commercial build gates export. It CHECKS without consuming: the run was
    already paid for when the forecast was produced, and charging again to write
    the same numbers to a second file format would be indefensible. An EXPIRED
    licence still stops here, which is the case that matters.

    Args:
        df: A pipeline result containing at least the required columns.

    Returns:
        A new DataFrame with exactly the schema columns in the fixed order.
        The input is never mutated.

    Raises:
        KeyError: If a required column is missing.
        TypeError: If a numeric column is not numeric.
        LicenseError: If a commercial build refuses export.
    """
    enforce(FEATURE_EXPORT, consume=False)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise KeyError(
            f"Output is missing required column(s): {', '.join(missing)}."
        )
    for col in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Output column {col!r} must be numeric.")
    return df[output_columns(df)].copy()


def prepare_comparison_output(df: pd.DataFrame) -> pd.DataFrame:
    """Validate (OUTPUT GATE) the LONG comparison table.

    Same contract as ``prepare_output`` plus a leading ``scenario`` column:
    the comparison table is the single-forecast table stacked per scenario, so
    reusing the gate keeps the two from drifting apart.

    Raises:
        KeyError: If ``scenario`` or a required forecast column is missing.
        TypeError: If a numeric column is not numeric.
    """
    if "scenario" not in df.columns:
        raise KeyError("Comparison output is missing required column: scenario.")
    validated = prepare_output(df)
    validated.insert(0, "scenario", df["scenario"].to_numpy())
    return validated


def schema_markdown(df: pd.DataFrame) -> str:
    """A markdown description of the exported schema (for customers to map)."""
    lines = [
        f"# FMCG Tet Forecast — output schema (version {OUTPUT_SCHEMA_VERSION})",
        "",
        "Stable, long-format dataset. Connect Power BI directly to the data file.",
        "Column names and order are part of the contract and will not change "
        "without a version bump.",
        "",
        "| column | description |",
        "|--------|-------------|",
    ]
    for col in output_columns(df):
        lines.append(f"| {col} | {COLUMN_DESCRIPTIONS.get(col, '')} |")
    return "\n".join(lines) + "\n"
