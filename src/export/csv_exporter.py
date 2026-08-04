"""CSV exporter — tidy long-format output (the standard Power BI connects to)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.export.schema import prepare_output


def export_csv(df: pd.DataFrame, path: str | Path) -> str:
    """Write the forecast output to a tidy long-format CSV (schema-validated).

    The input is validated against the stable output schema and never mutated.
    """
    out = prepare_output(df)
    path = Path(path)
    # Create the directory the customer named. The PDF and comparison exporters
    # already did this; CSV, Excel and Power BI raised instead, so exporting to
    # `reports/2026/forecast.csv` worked or crashed depending on which format
    # was chosen. Found by a privacy test that exported into a fresh folder.
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return str(path)
