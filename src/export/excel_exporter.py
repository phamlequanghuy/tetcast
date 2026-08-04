"""Excel exporter — multi-sheet .xlsx via openpyxl.

Sheets:
  - ``forecast``: the long format (one row per date x sku), the canonical data.
  - ``summary``: one row per SKU (chosen model, WMAPE, bias flag) for a quick read.
  - ``wide`` (optional): SKUs as rows, periods as columns — easy human scanning.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.export.schema import load_export_config, prepare_output


def _summary(out: pd.DataFrame) -> pd.DataFrame:
    """One row per SKU: model, WMAPE breakdown, whether bias was flagged."""
    return out.groupby("sku", as_index=False).agg(
        best_model=("best_model", "first"),
        wmape=("wmape", "first"),
        wmape_tet=("wmape_tet", "first"),
        wmape_nontet=("wmape_nontet", "first"),
        bias_flag=("bias_flag", "any"),
    )


def export_excel(
    df: pd.DataFrame,
    path: str | Path,
    include_wide: Optional[bool] = None,
    config: Optional[dict[str, Any]] = None,
) -> str:
    """Write a multi-sheet Excel workbook (schema-validated; input not mutated)."""
    cfg = config or load_export_config()
    if include_wide is None:
        include_wide = bool(cfg["include_wide_sheet"])

    out = prepare_output(df)
    summary = _summary(out)

    path = Path(path)
    # Create the directory the customer named. The PDF and comparison exporters
    # already did this; CSV, Excel and Power BI raised instead, so exporting to
    # `reports/2026/forecast.csv` worked or crashed depending on which format
    # was chosen. Found by a privacy test that exported into a fresh folder.
    path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name="forecast", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        if include_wide:
            wide = out.pivot_table(
                index="sku", columns="date", values="adjusted_forecast", aggfunc="sum"
            )
            wide.to_excel(writer, sheet_name="wide")
    return str(path)
