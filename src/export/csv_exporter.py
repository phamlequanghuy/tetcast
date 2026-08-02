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
    out.to_csv(path, index=False)
    return str(path)
