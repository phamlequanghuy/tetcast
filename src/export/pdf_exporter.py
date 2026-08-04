"""Render a report model to PDF. Drawing only — every decision lives in ``report``.

CLAUDE.md section 8: exporters are pluggable, and this is the one that produces
something a planner hands to a director rather than a file they load into
another tool.

WHY MATPLOTLIB AND NOT A PDF LIBRARY: matplotlib is already a dependency of the
charting path, writes multi-page PDFs natively, and draws the forecast charts
that are the point of the document. Adding reportlab would mean a second
dependency for the customer to install, and the charts would still have to come
from somewhere. The renderer is deliberately thin, so swapping it later means
rewriting this file and nothing else.

A missing matplotlib RAISES rather than degrading. Models fall back to a mean
because a slightly worse forecast beats no forecast; there is no "approximate"
PDF, and silently writing nothing where a customer expected a document would be
worse than a clear error.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.export.report import (
    KIND_CHART,
    KIND_KPIS,
    KIND_MESSAGES,
    KIND_TABLE,
    KIND_TEXT,
    Report,
    build_report,
)
from src.export.schema import prepare_output

# Page geometry, in inches: A4 landscape. Landscape because the per-SKU table is
# wide and a director should not have to turn the page sideways.
_PAGE = (11.69, 8.27)
_LEVEL_MARK = {"error": "[!]", "warning": "[*]", "info": "[i]"}


class PdfExportError(RuntimeError):
    """Raised when the report cannot be rendered at all."""


def _pyplot():
    """Import matplotlib lazily, with an error that says what to do."""
    try:
        import matplotlib
        matplotlib.use("Agg")            # headless: never try to open a window
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001 - any import failure means no PDF
        raise PdfExportError(
            "The PDF report needs matplotlib, which is not available "
            f"({type(exc).__name__}). Install it with: pip install matplotlib"
        ) from exc
    return plt


def _format_number(value: Any) -> str:
    """Numbers as a planner writes them; WMAPE fractions as percentages."""
    if isinstance(value, bool):
        return "yes" if value else ""
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if value != value:                       # NaN
            return "n/a"
        if 0.0 <= value <= 1.5:
            return f"{value:.1%}"
        return f"{value:,.0f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _page(plt, title: str, subtitle: str = ""):
    figure = plt.figure(figsize=_PAGE)
    figure.text(0.05, 0.94, title, fontsize=18, weight="bold")
    if subtitle:
        figure.text(0.05, 0.90, subtitle, fontsize=10, color="#555555")
    return figure


def _draw_kpis(plt, pdf, section, title: str, subtitle: str) -> None:
    figure = _page(plt, title, subtitle)
    figure.text(0.05, 0.84, section.title, fontsize=13, weight="bold")

    items = list(section.payload.items())
    for index, (label, value) in enumerate(items):
        column, row = index % 3, index // 3
        x = 0.06 + column * 0.31
        y = 0.68 - row * 0.22
        figure.text(x, y, _format_number(value), fontsize=26, weight="bold")
        figure.text(x, y - 0.05, label, fontsize=11, color="#444444")
    pdf.savefig(figure)
    plt.close(figure)


def _draw_chart(plt, pdf, section, title: str, subtitle: str) -> None:
    payload = section.payload
    figure = _page(plt, title, subtitle)
    axes = figure.add_axes((0.07, 0.12, 0.88, 0.72))

    history = payload.get("history")
    if history is not None and not history.empty:
        axes.plot(pd.to_datetime(history["date"]), history["quantity"],
                  color="#c0392b", linewidth=1.4, label="history")

    forecast = payload.get("forecast")
    if forecast is not None and not forecast.empty:
        dates = pd.to_datetime(forecast["date"])
        axes.plot(dates, forecast["baseline_forecast"], color="#2471a3",
                  linewidth=1.8, linestyle="--", label="baseline forecast")
        if not forecast["adjusted_forecast"].equals(forecast["baseline_forecast"]):
            axes.plot(dates, forecast["adjusted_forecast"], color="#1e8449",
                      linewidth=1.8, linestyle="--", label="adjusted (overrides)")
        # Shade the Tet window: the whole point of the document is what happens
        # there, and a reader should not have to work out which weeks those are.
        tet = forecast[forecast.get("is_tet_period", False) == True]  # noqa: E712
        if not tet.empty:
            axes.axvspan(pd.to_datetime(tet["date"]).min(),
                         pd.to_datetime(tet["date"]).max(),
                         color="#f4d03f", alpha=0.25, label="Tet window")

    axes.set_title(section.title, fontsize=13, loc="left")
    axes.set_ylabel("Quantity")
    axes.grid(alpha=0.25)
    axes.legend(loc="upper left", fontsize=9, frameon=False)
    pdf.savefig(figure)
    plt.close(figure)


def _draw_table(plt, pdf, section, title: str, subtitle: str) -> None:
    frame: pd.DataFrame = section.payload
    figure = _page(plt, title, subtitle)
    figure.text(0.05, 0.84, section.title, fontsize=13, weight="bold")
    if section.note:
        figure.text(0.05, 0.80, section.note, fontsize=9, color="#555555")

    if frame is None or frame.empty:
        figure.text(0.05, 0.7, "No SKUs to report.", fontsize=11)
        pdf.savefig(figure)
        plt.close(figure)
        return

    axes = figure.add_axes((0.05, 0.08, 0.9, 0.68))
    axes.axis("off")
    cells = [[_format_number(v) for v in row] for row in frame.to_numpy()]
    table = axes.table(cellText=cells, colLabels=list(frame.columns),
                       loc="upper center", cellLoc="right")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    for (row, _), cell in table.get_celld().items():
        cell.set_linewidth(0.3)
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#eeeeee")
    pdf.savefig(figure)
    plt.close(figure)


def _draw_messages(plt, pdf, section, title: str, subtitle: str) -> None:
    figure = _page(plt, title, subtitle)
    figure.text(0.05, 0.84, section.title, fontsize=13, weight="bold")

    messages = section.payload or []
    if not messages:
        figure.text(0.05, 0.78, section.note or "Nothing to report.", fontsize=11)
        pdf.savefig(figure)
        plt.close(figure)
        return

    # Errors first: the reader's attention is finite and spent top-down.
    order = {"error": 0, "warning": 1, "info": 2}
    messages = sorted(messages, key=lambda m: order.get(getattr(m, "level", "info"), 3))

    y = 0.78
    for message in messages:
        if y < 0.06:
            pdf.savefig(figure)
            plt.close(figure)
            figure = _page(plt, title, subtitle)
            y = 0.84
        level = getattr(message, "level", "info")
        code = getattr(message, "code", "")
        text = str(getattr(message, "message", message))
        wrapped = _wrap(f"{_LEVEL_MARK.get(level, '-')} {code}: {text}", 150)
        figure.text(0.05, y, wrapped, fontsize=9, va="top",
                    color={"error": "#b03a2e", "warning": "#b9770e"}.get(level, "#333333"))
        y -= 0.035 + 0.022 * wrapped.count("\n")
    pdf.savefig(figure)
    plt.close(figure)


def _draw_text(plt, pdf, section, title: str, subtitle: str) -> None:
    figure = _page(plt, title, subtitle)
    figure.text(0.05, 0.84, section.title, fontsize=13, weight="bold")
    figure.text(0.05, 0.76, _wrap(str(section.payload), 110), fontsize=11, va="top")
    pdf.savefig(figure)
    plt.close(figure)


def _wrap(text: str, width: int) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(text, width=width)) or text


_DRAW = {
    KIND_KPIS: _draw_kpis,
    KIND_CHART: _draw_chart,
    KIND_TABLE: _draw_table,
    KIND_MESSAGES: _draw_messages,
    KIND_TEXT: _draw_text,
}


def render_pdf(report: Report, path: str | Path) -> str:
    """Draw a report model to ``path``. Returns the path written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    render_pdf_to(report, path)
    return str(path)


def render_pdf_to(report: Report, target: Any) -> None:
    """Draw a report to any PdfPages target: a path or an open file object.

    The file-object form is what lets a download be served without the document
    ever existing on disk (``export.in_memory``). Both forms run the identical
    drawing code, so a privacy improvement cannot quietly change the output.
    """
    plt = _pyplot()
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(target) as pdf:
        drawn = 0
        for section in report.sections:
            draw = _DRAW.get(section.kind)
            if draw is None:                     # unknown kind: skip, never crash
                continue
            draw(plt, pdf, section, report.title, report.subtitle)
            drawn += 1
        if drawn == 0:
            # A PdfPages with no pages writes an unopenable file.
            figure = _page(plt, report.title, report.subtitle)
            figure.text(0.05, 0.7, "This report has no content.", fontsize=12)
            pdf.savefig(figure)
            plt.close(figure)


def export_pdf(
    result: dict[str, Any],
    path: str | Path,
    raw: Optional[pd.DataFrame] = None,
    freq: str = "W",
    config: Optional[dict[str, Any]] = None,
) -> str:
    """Build and render a report for a ``run_forecast`` result.

    Passes the forecast through the OUTPUT GATE first, so a PDF can never carry
    a shape the CSV and Excel exports would have rejected — and so the same
    licence check applies to every export path.

    A BLOCKED run is still rendered: the document states the block and lists the
    errors. That is the honest artefact for "we could not forecast this", and it
    is far better than a silent absence of file.
    """
    if not result.get("blocked"):
        forecast = result.get("forecast")
        if forecast is not None and not forecast.empty:
            prepare_output(forecast)

    report = build_report(result, raw=raw, freq=freq, config=config)
    return render_pdf(report, path)
