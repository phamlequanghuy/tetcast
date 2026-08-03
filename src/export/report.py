"""The REPORT MODEL: what a demand-plan report says, decided without drawing it.

CLAUDE.md section 8's last unbuilt item is a PDF / templated report. The
exporters that already exist ship DATA — a planner still has to build something
to put in front of a commercial director. This module decides what that document
contains; ``pdf_exporter`` draws it.

WHY THE SPLIT: rendering needs a drawing library and produces bytes nobody can
assert on. Every decision worth testing — which SKUs make the summary, how a
blocked run is presented, whether an override is disclosed — lives here, in
plain data structures, and is covered by ordinary tests. A rendering bug loses a
chart; a content bug tells a director something untrue.

THE ONE RULE THIS MODULE ENFORCES: **the report never presents numbers it does
not have.** A blocked run produces a report that says so and shows the blocking
errors, not an empty table that reads as zero demand. A scenario the engine
could not forecast is absent, not zero. This is the same principle the
comparison report already follows, and it matters more here, because a PDF is
the artefact that leaves the building.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.config_io import load_section_config

# Section kinds the renderer knows how to draw. A section whose kind is not
# recognised is skipped rather than crashing an export.
KIND_KPIS = "kpis"
KIND_TABLE = "table"
KIND_CHART = "chart"
KIND_MESSAGES = "messages"
KIND_TEXT = "text"

DEFAULT_REPORT_CONFIG: dict[str, Any] = {
    "title": "Tet Demand Forecast",
    "company": "",
    "chart_skus": 3,          # how many SKUs get their own history+forecast chart
    "table_skus": 15,         # rows in the per-SKU table (by volume)
    "include_warnings": True,
    "include_method_note": True,
}


def load_report_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the report section of the export config, with safe defaults."""
    export_cfg = load_section_config("export", {"report": {}}, path)
    report = export_cfg.get("report") or {}
    merged = {**DEFAULT_REPORT_CONFIG}
    for key, value in report.items():
        if key in merged and value is not None:
            merged[key] = value
    return merged


@dataclass
class ReportSection:
    """One block of the document.

    ``payload`` is whatever the kind needs: a dict of KPIs, a DataFrame, a chart
    spec, a list of messages. The renderer switches on ``kind``; nothing here
    knows about pages, fonts or colours.
    """

    kind: str
    title: str
    payload: Any = None
    note: str = ""


@dataclass
class Report:
    """A finished report, ready to render."""

    title: str
    subtitle: str
    sections: list[ReportSection] = field(default_factory=list)
    blocked: bool = False

    def section(self, kind: str) -> Optional[ReportSection]:
        """First section of a kind — convenience for tests and renderers."""
        return next((s for s in self.sections if s.kind == kind), None)


# --- the numbers ---------------------------------------------------------------
def sku_volumes(raw: Optional[pd.DataFrame]) -> pd.Series:
    """Historical quantity per SKU, used only for ranking and weighting."""
    if raw is None or "sku" not in raw.columns or "quantity" not in raw.columns:
        return pd.Series(dtype=float)
    quantity = pd.to_numeric(raw["quantity"], errors="coerce")
    return quantity.groupby(raw["sku"].astype(str)).sum()


def lookup_volume(volumes: pd.Series, label: str) -> float:
    """Volume for a group label, tolerating 'sku|channel' composite labels."""
    value = volumes.get(label)
    if value is None:
        value = volumes.get(str(label).split("|")[0])
    return float(value) if (value is not None and value == value) else 0.0


def volume_weighted_wmape(per_sku: dict, volumes: pd.Series) -> float:
    """WMAPE weighted by each SKU's historical volume.

    A plain mean lets a thousand tiny SKUs drown out the flagship, which is the
    opposite of what a demand planner cares about. Returns NaN when there is
    nothing to weigh — never 0, which would read as perfect accuracy.
    """
    numerator = denominator = 0.0
    for label, info in per_sku.items():
        wmape = info.get("wmape")
        if wmape is None or wmape != wmape:          # skip NaN
            continue
        weight = lookup_volume(volumes, label)
        numerator += float(wmape) * weight
        denominator += weight
    return numerator / denominator if denominator > 0 else float("nan")


def headline_kpis(
    forecast: pd.DataFrame, per_sku: dict, raw: Optional[pd.DataFrame]
) -> dict[str, Any]:
    """The numbers a director reads first. Pure."""
    volumes = sku_volumes(raw)
    tet_rows = (
        forecast[forecast["is_tet_period"]] if "is_tet_period" in forecast else
        forecast.iloc[0:0]
    )
    return {
        "SKUs forecast": len(per_sku),
        "Forecast periods": int(forecast["date"].nunique()) if not forecast.empty else 0,
        "Volume-weighted WMAPE": volume_weighted_wmape(per_sku, volumes),
        "Bias-flagged SKUs": sum(1 for v in per_sku.values() if v.get("bias_flag")),
        "Total forecast": float(forecast["adjusted_forecast"].sum())
        if not forecast.empty else 0.0,
        "Of which Tet window": float(tet_rows["adjusted_forecast"].sum())
        if not tet_rows.empty else 0.0,
    }


def per_sku_table(
    forecast: pd.DataFrame,
    per_sku: dict,
    raw: Optional[pd.DataFrame],
    limit: int,
) -> pd.DataFrame:
    """Per-SKU summary, biggest sellers first.

    Ranked by HISTORICAL volume rather than forecast size: a SKU whose forecast
    collapsed is exactly the row a planner must not have pushed off the page.
    """
    if not per_sku:
        return pd.DataFrame()

    volumes = sku_volumes(raw)
    totals = (
        forecast.groupby("sku")[["baseline_forecast", "adjusted_forecast"]].sum()
        if not forecast.empty else pd.DataFrame()
    )
    tet_totals = (
        forecast[forecast["is_tet_period"]].groupby("sku")["adjusted_forecast"].sum()
        if not forecast.empty and "is_tet_period" in forecast else pd.Series(dtype=float)
    )

    rows = []
    for label, info in per_sku.items():
        baseline = float(totals["baseline_forecast"].get(label, float("nan"))) \
            if not totals.empty else float("nan")
        adjusted = float(totals["adjusted_forecast"].get(label, float("nan"))) \
            if not totals.empty else float("nan")
        rows.append({
            "SKU": label,
            "Model": info.get("best_model", ""),
            "WMAPE": info.get("wmape"),
            "Tet WMAPE": info.get("wmape_tet"),
            "Forecast": adjusted,
            "Tet window": float(tet_totals.get(label, 0.0)),
            "Adjusted": bool(
                baseline == baseline and adjusted == adjusted
                and abs(adjusted - baseline) > 1e-9
            ),
            "Bias flag": bool(info.get("bias_flag")),
            "_volume": lookup_volume(volumes, label),
        })

    table = pd.DataFrame(rows).sort_values("_volume", ascending=False)
    if limit and limit > 0:
        table = table.head(int(limit))
    return table.drop(columns="_volume").reset_index(drop=True)


def drop_partial_final_period(
    history: pd.DataFrame, raw_last_date: Optional[pd.Timestamp], freq: str
) -> pd.DataFrame:
    """Drop a trailing period the data does not fully cover.

    Sales history almost never ends exactly on a period boundary. Aggregated,
    that last stub becomes a bucket holding a day or two of sales — which plots
    as demand falling off a cliff immediately before the forecast starts. It is
    an artefact of where the export was taken, and on a document going to a
    commercial director it is the first thing they would ask about.
    """
    if history.empty or raw_last_date is None or pd.isna(raw_last_date):
        return history

    last_start = pd.Timestamp(history["date"].iloc[-1])
    if str(freq).upper().startswith("M"):
        period_end = last_start + pd.offsets.MonthEnd(0)
    else:
        period_end = last_start + pd.Timedelta(days=6)

    if pd.Timestamp(raw_last_date) < period_end:
        return history.iloc[:-1]
    return history


def chart_series(
    raw: Optional[pd.DataFrame], forecast: pd.DataFrame, sku: str, freq: str
) -> dict[str, Any]:
    """History and forecast for one SKU, ready to plot.

    Aggregates the RAW upload, which is where a production bug once lived: the
    pipeline cleans bad dates out of its own path, and anything drawing from the
    raw frame meets them anyway. ``aggregate_sales`` now drops unparseable dates
    itself, and this path is covered by a test that feeds it a broken date.
    """
    from src.aggregation.aggregator import aggregate_sales

    history = pd.DataFrame(columns=["date", "quantity"])
    if raw is not None and not raw.empty:
        aggregated = aggregate_sales(raw, freq=freq, group_cols=["sku"])
        history = (
            aggregated[aggregated["sku"] == sku][["date", "quantity"]]
            .dropna(subset=["date"])
            .sort_values("date")
        )
        raw_dates = pd.to_datetime(raw["date"], format="mixed", errors="coerce")
        history = drop_partial_final_period(history, raw_dates.max(), freq)

    future = (
        forecast[forecast["sku"] == sku][
            ["date", "baseline_forecast", "adjusted_forecast", "is_tet_period"]
        ].sort_values("date")
        if not forecast.empty else pd.DataFrame()
    )
    return {"sku": sku, "history": history, "forecast": future}


def chart_skus(
    forecast: pd.DataFrame, raw: Optional[pd.DataFrame], limit: int
) -> list[str]:
    """Which SKUs get a chart: the biggest sellers.

    Defaulting to alphabetical opens the report on whatever is called AAA001,
    which in a real catalogue is usually a dead line.
    """
    if forecast.empty or limit <= 0:
        return []
    volumes = sku_volumes(raw)
    names = sorted(forecast["sku"].astype(str).unique())
    return sorted(names, key=lambda s: -lookup_volume(volumes, s))[: int(limit)]


# --- assembly ------------------------------------------------------------------
_METHOD_NOTE = (
    "Method: each SKU is forecast with the model that scored best on a "
    "rolling-origin backtest of its own history, weighted toward the Tet "
    "window because that is where an error costs most. Tet is modelled on a "
    "days-to-Tet axis, not as fixed calendar seasonality, so the shifting date "
    "is handled directly. WMAPE is volume-weighted error: lower is better."
)


def build_report(
    result: dict[str, Any],
    raw: Optional[pd.DataFrame] = None,
    freq: str = "W",
    config: Optional[dict[str, Any]] = None,
) -> Report:
    """Turn a ``run_forecast`` result into a document model.

    Args:
        result: The pipeline result dict.
        raw: The raw transactions, for history charts and volume ranking. The
            report still builds without them — it simply carries no charts.
        freq: Aggregation period the run used, for the history series.
        config: Optional report config (else read from config.yaml).

    Returns:
        A ``Report``. A BLOCKED run yields a report that states the block and
        lists the errors, with no forecast sections at all: presenting an empty
        table would read as "no demand" rather than "no forecast".
    """
    cfg = {**DEFAULT_REPORT_CONFIG, **(config or load_report_config())}
    data_type = str(result.get("data_type", ""))
    company = str(cfg.get("company") or "").strip()

    subtitle_parts = [p for p in (company, data_type.replace("_", "-")) if p]
    report = Report(
        title=str(cfg.get("title") or DEFAULT_REPORT_CONFIG["title"]),
        subtitle=" — ".join(subtitle_parts),
        blocked=bool(result.get("blocked")),
    )

    if report.blocked:
        report.sections.append(ReportSection(
            KIND_TEXT, "Forecast blocked",
            "The uploaded data has problems serious enough that forecasting it "
            "would be misleading. Nothing was forecast. Fix the issues below "
            "and re-run.",
        ))
        report.sections.append(ReportSection(
            KIND_MESSAGES, "Blocking errors", list(result.get("errors", []))
        ))
        return report

    forecast = result.get("forecast", pd.DataFrame())
    per_sku = result.get("per_sku", {}) or {}

    report.sections.append(ReportSection(
        KIND_KPIS, "Summary", headline_kpis(forecast, per_sku, raw)
    ))

    for sku in chart_skus(forecast, raw, int(cfg["chart_skus"])):
        report.sections.append(ReportSection(
            KIND_CHART, f"{sku} — history and forecast",
            chart_series(raw, forecast, sku, freq),
        ))

    report.sections.append(ReportSection(
        KIND_TABLE, "Per-SKU detail",
        per_sku_table(forecast, per_sku, raw, int(cfg["table_skus"])),
        note="Ranked by historical volume. 'Adjusted' marks a SKU where a "
             "business override changed the baseline.",
    ))

    if cfg["include_warnings"]:
        messages = list(result.get("warnings", []))
        report.sections.append(ReportSection(
            KIND_MESSAGES, "Data quality and interpretation", messages,
            note="" if messages else "No warnings were raised.",
        ))

    if cfg["include_method_note"]:
        report.sections.append(ReportSection(KIND_TEXT, "How to read this", _METHOD_NOTE))

    return report
