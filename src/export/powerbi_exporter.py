"""Power BI dataset exporter.

Writes a clean, stable, long-format data file that Power BI connects to — we do
NOT embed or call Power BI, we only produce the source. A companion schema
markdown file is written so the customer can map the columns. CSV is used by
default (Power BI ingests it directly and it needs no heavy dependency); Parquet
is supported only when ``pyarrow`` is installed, otherwise it falls back to CSV.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from src.export.schema import prepare_output, schema_markdown

_log = logging.getLogger(__name__)


def export_powerbi(
    df: pd.DataFrame,
    path: str | Path,
    fmt: str = "csv",
    write_schema_doc: bool = True,
) -> dict[str, str]:
    """Write the Power BI source dataset (schema-validated; input not mutated).

    Args:
        df: Pipeline output.
        path: Destination data file path.
        fmt: "csv" (default) or "parquet" (falls back to CSV if pyarrow absent).
        write_schema_doc: Also write a ``<path>.schema.md`` describing the columns.

    Returns:
        A dict with the written ``data`` path and (if requested) the ``schema``
        path.
    """
    out = prepare_output(df)
    path = Path(path)
    # Create the directory the customer named. The PDF and comparison exporters
    # already did this; CSV, Excel and Power BI raised instead, so exporting to
    # `reports/2026/forecast.csv` worked or crashed depending on which format
    # was chosen. Found by a privacy test that exported into a fresh folder.
    path.parent.mkdir(parents=True, exist_ok=True)

    used_fmt = fmt
    if fmt == "parquet":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out.to_parquet(path, index=False)
        except Exception as exc:  # noqa: BLE001 - pyarrow optional / may be missing
            _log.warning("Parquet export failed (%r); falling back to CSV.", exc)
            out.to_csv(path, index=False)
            used_fmt = "csv"
    else:
        out.to_csv(path, index=False)
        used_fmt = "csv"

    result = {"data": str(path), "format": used_fmt}
    if write_schema_doc:
        schema_path = path.with_suffix(path.suffix + ".schema.md")
        with open(schema_path, "w", encoding="utf-8") as handle:
            handle.write(schema_markdown(out))
        result["schema"] = str(schema_path)
    return result
