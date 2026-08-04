"""Exports as BYTES, so serving a download never writes customer data to disk.

WHY THIS EXISTS
---------------
STRATEGY.md section 2 forbids claiming "your data is never stored" until it is
true and verified. Auditing the code for section 5 found it was NOT true: the
Streamlit download buttons wrote the forecast to a temporary directory and read
it back, so every download put a customer's demand plan on disk — briefly, in
the OS temp folder, outside their control. The files were cleaned up, but
"deleted afterwards" is a different and much weaker claim than "never written".

Every function here produces the SAME bytes the file exporter would write, via
the same output gate, without a filesystem path existing at any point. The file
exporters stay: writing a file the customer ASKED for is the point of an
exporter. What changes is that nothing incidental is written on the way.

VERIFIED, NOT ASSERTED: tests/test_privacy.py runs a full forecast and every
export in this module inside a sandboxed working directory and temp folder, and
fails if a single new file appears.
"""

from __future__ import annotations

import io
from typing import Any, Optional

import pandas as pd

from src.export.comparison_exporter import _comparison_frames
from src.export.excel_exporter import _summary
from src.export.schema import (
    load_export_config,
    prepare_comparison_output,
    prepare_output,
    schema_markdown,
)

_ENCODING = "utf-8"


def forecast_csv_bytes(df: pd.DataFrame) -> bytes:
    """The CSV export, as bytes."""
    return prepare_output(df).to_csv(index=False).encode(_ENCODING)


def forecast_excel_bytes(
    df: pd.DataFrame,
    include_wide: Optional[bool] = None,
    config: Optional[dict[str, Any]] = None,
) -> bytes:
    """The multi-sheet Excel workbook, as bytes.

    Sheet layout is produced by the same helpers the file exporter uses, so the
    two cannot drift into disagreeing about what an export contains.
    """
    cfg = config or load_export_config()
    if include_wide is None:
        include_wide = bool(cfg["include_wide_sheet"])

    out = prepare_output(df)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        out.to_excel(writer, sheet_name="forecast", index=False)
        _summary(out).to_excel(writer, sheet_name="summary", index=False)
        if include_wide:
            out.pivot_table(
                index="sku", columns="date", values="adjusted_forecast", aggfunc="sum"
            ).to_excel(writer, sheet_name="wide")
    return buffer.getvalue()


def powerbi_bytes(df: pd.DataFrame) -> dict[str, bytes]:
    """The Power BI dataset and its schema document, as bytes.

    CSV only: the parquet path exists in the file exporter for customers who
    want it on disk, and it needs a real path for pyarrow.
    """
    out = prepare_output(df)
    return {
        "data": out.to_csv(index=False).encode(_ENCODING),
        "schema": schema_markdown(out).encode(_ENCODING),
    }


def comparison_csv_bytes(run: Any) -> bytes:
    """The long-format scenario comparison, as bytes."""
    long, _, _ = _comparison_frames(run)
    return prepare_comparison_output(long).to_csv(index=False).encode(_ENCODING)


def comparison_excel_bytes(run: Any) -> bytes:
    """The scenario comparison workbook, as bytes (summary sheet first)."""
    long, summary, wide = _comparison_frames(run)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        wide.to_excel(writer, sheet_name="side_by_side", index=False)
        prepare_comparison_output(long).to_excel(
            writer, sheet_name="long", index=False
        )
    return buffer.getvalue()


def report_pdf_bytes(
    result: dict[str, Any],
    raw: Optional[pd.DataFrame] = None,
    freq: str = "W",
    config: Optional[dict[str, Any]] = None,
) -> bytes:
    """The PDF report, as bytes.

    ``PdfPages`` accepts a file object, so the document is assembled entirely in
    memory — charts included, which is the part that would otherwise spill
    through matplotlib's own temporary files.
    """
    from src.export.pdf_exporter import _pyplot, render_pdf_to
    from src.export.report import build_report

    if not result.get("blocked"):
        forecast = result.get("forecast")
        if forecast is not None and not forecast.empty:
            prepare_output(forecast)

    _pyplot()                      # fail early and clearly if matplotlib is absent
    report = build_report(result, raw=raw, freq=freq, config=config)
    buffer = io.BytesIO()
    render_pdf_to(report, buffer)
    return buffer.getvalue()
