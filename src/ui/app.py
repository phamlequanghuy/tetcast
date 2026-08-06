"""Streamlit UI — a THIN display layer over the headless engine.

Hard rule: this file contains NO forecasting/business logic. It only (1) collects
user input, (2) CALLS engine functions, and (3) displays results. Any numbers it
shows are either returned by the engine or trivial display-level rollups
(groupby/mean) of engine output — it never re-runs a forecast. The engine
(src/pipeline.py and the modules it wires) holds all logic, so this layer can be
swapped for a web/SaaS front end without touching the core.
"""

from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run src/ui/app.py` puts this file's directory on sys.path, not the
# project root, so the `src` package isn't importable. Put the project root
# (src/ui/app.py -> parents[2]) on sys.path BEFORE any `from src...` import.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from src.adjustment.overrides import (
    MANUAL_ADD,
    MANUAL_SET,
    PROMO_UPLIFT,
    Override,
    apply_overrides,
)
from src.aggregation.aggregator import aggregate_sales, load_aggregation_config
from src.calendar.features import COL_TET_YEAR, add_tet_features
from src.comparison.report import (
    COL_DELTA_PCT,
    COL_TET,
    COL_TET_DELTA_PCT,
    COL_TOTAL,
    alignment_warnings,
    comparison_summary,
    comparison_wide,
)
from src.comparison.scenarios import COL_SCENARIO, Scenario, run_scenarios
from src.export.in_memory import (
    comparison_csv_bytes,
    comparison_excel_bytes,
    forecast_csv_bytes,
    forecast_excel_bytes,
    powerbi_bytes,
    report_pdf_bytes,
)
from src.export.pdf_exporter import PdfExportError
from src.export.report import (
    drop_partial_final_period,
    lookup_volume,
    sku_volumes,
    volume_weighted_wmape,
)
from src.ingestion.data_type import SELL_IN, SELL_OUT
from src.export.excel_exporter import export_excel
from src.export.powerbi_exporter import export_powerbi
from src.licensing import LicenseError, LicenseStatus, licence_status
from src.pipeline import run_forecast

_LEVEL_ICON = {"error": "🔴", "warning": "🟠", "info": "🔵"}
_WMAPE_COLS = ("wmape", "wmape_tet", "wmape_nontet")

# Layout-only styling: with layout="wide" the page uses the full width; this CSS
# constrains the main content to a centred, comfortable max-width (so it does not
# drift to one side) and bumps the base font size for demo readability.
_CSS = """
<style>
.block-container { max-width: 1080px; margin: 0 auto; padding-top: 2.2rem; padding-bottom: 3rem; }
html, body, [data-testid="stAppViewContainer"] { font-size: 16px; }
.stMarkdown p, .stMarkdown li, [data-testid="stCaptionContainer"] p { font-size: 1.05rem; line-height: 1.55; }
[data-testid="stMetricValue"] { font-size: 2.1rem; }
[data-testid="stMetricLabel"] { font-size: 1rem; }
h1 { font-size: 2.3rem; }
h2 { font-size: 1.6rem; }
</style>
"""


def _inject_css() -> None:
    """Inject layout/readability CSS (no logic — presentation only)."""
    st.markdown(_CSS, unsafe_allow_html=True)


def _show_warnings(messages: list) -> None:
    """Render graded engine messages with colour."""
    if not messages:
        st.success("No warnings.")
        return
    for msg in messages:
        level = getattr(msg, "level", "info")
        line = f"{_LEVEL_ICON.get(level, '•')} **{getattr(msg, 'code', '')}** — {getattr(msg, 'message', msg)}"
        (st.error if level == "error" else st.warning if level == "warning" else st.info)(line)


def licence_banner(status: LicenseStatus) -> tuple[str, str] | None:
    """(level, text) for the licence panel, or None when there is nothing to say.

    Pure — no Streamlit — because this decides what a customer is told about
    their own licence, and "you have 0 runs left" appearing a run early (or
    late) is a support call.

    Returns None for an unrestricted build: the open build and the owner's own
    use should show no licensing furniture at all, per the seam's first design
    rule. A build with a licence gets a panel even while everything is fine, so
    the terms are visible before they bite rather than at the moment they do.
    """
    if status.licensee is None and not status.is_limited:
        return None

    parts = []
    if status.licensee:
        parts.append(f"**{status.licensee}**")
    if status.runs_remaining is not None:
        run_word = "run" if status.runs_remaining == 1 else "runs"
        parts.append(f"{status.runs_remaining} {run_word} remaining")
    if status.expires_on is not None:
        parts.append(f"valid until {status.expires_on.isoformat()}")

    if not status.allowed:
        # The refusal already explains what to DO; do not paraphrase it.
        return ("error", f"🔒 {status.reason}")
    # One run left is the point at which a planner needs to know BEFORE clicking.
    running_out = status.runs_remaining is not None and status.runs_remaining <= 1
    return ("warning" if running_out else "info", "Licence: " + " — ".join(parts))


def _licence_panel() -> None:
    """Render the licence state in the sidebar.

    Uses ``licence_status()``, which CHECKS without consuming — displaying the
    remaining runs must not spend one of them.
    """
    banner = licence_banner(licence_status())
    if banner is None:
        return
    level, text = banner
    st.sidebar.markdown("---")
    {"error": st.sidebar.error, "warning": st.sidebar.warning}.get(
        level, st.sidebar.info
    )(text)


def _licence_refused(exc: LicenseError) -> None:
    """Show a licence refusal as a message a planner can act on.

    The whole point of carrying the reason on ``LicenseError`` is that the
    customer reads it. Letting it escape as a Streamlit traceback would show
    them a stack instead of "trial exhausted, contact ...".
    """
    st.error(f"🔒 {exc.status.reason or 'This build is not licensed for that.'}")


def _season_choices(raw_df: pd.DataFrame) -> list[int]:
    """Tet seasons present in the uploaded data (engine-derived, display only)."""
    if "date" not in raw_df.columns:
        return []
    try:
        years = add_tet_features(raw_df, "date")[COL_TET_YEAR].dropna()
    except (KeyError, ValueError):
        return []
    return sorted({int(year) for year in years})


# Volume ranking and volume-weighted WMAPE live in the engine (export.report),
# because the PDF report needs exactly the same numbers and a UI copy would
# drift from it. These stay as names here only so this file reads as one layer.
_sku_volumes = sku_volumes
_lookup_volume = lookup_volume


def summary_metrics(
    forecast: pd.DataFrame, per_sku: dict, raw_df: pd.DataFrame
) -> dict[str, object]:
    """Compute the headline numbers. Pure — no Streamlit, no re-forecast.

    Kept separate from the rendering below because this is where a display bug
    can actually change what a planner believes: the WMAPE shown is VOLUME
    WEIGHTED, so a thousand tiny SKUs cannot drown out the flagship.
    """
    return {
        "skus": len(per_sku),
        "volume_weighted_wmape": volume_weighted_wmape(per_sku, _sku_volumes(raw_df)),
        "bias_flagged": sum(1 for v in per_sku.values() if v.get("bias_flag")),
        "intermittent": sum(
            1
            for v in per_sku.values()
            if str(v.get("reason", "")).lower().startswith("intermittent")
        ),
        "periods": int(forecast["date"].nunique()) if not forecast.empty else 0,
    }


def _metric_cards(forecast: pd.DataFrame, per_sku: dict, raw_df: pd.DataFrame) -> None:
    """Render the summary cards."""
    metrics = summary_metrics(forecast, per_sku, raw_df)
    wmape = metrics["volume_weighted_wmape"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("SKUs", metrics["skus"])
    c2.metric("Volume-weighted WMAPE", f"{wmape:.1%}" if wmape == wmape else "n/a")
    c3.metric("Bias-flagged SKUs", metrics["bias_flagged"])
    c4.metric("Intermittent SKUs", metrics["intermittent"])
    c5.metric("Forecast periods", metrics["periods"])


def default_chart_sku(forecast: pd.DataFrame, raw_df: pd.DataFrame) -> list:
    """(sku list, index of the highest-volume one) — the clearest Tet pattern.

    Defaulting to the alphabetically-first SKU tends to open the demo on a dead
    product with no visible Tet shape.
    """
    skus = sorted(forecast["sku"].unique()) if not forecast.empty else []
    if not skus:
        return [skus, 0]
    volumes = _sku_volumes(raw_df)
    return [skus, skus.index(max(skus, key=lambda s: _lookup_volume(volumes, s)))]


def chart_data(raw_df: pd.DataFrame, freq: str, forecast: pd.DataFrame, sku: str):
    """History + forecast for one SKU, in Altair long form. Pure.

    This is the part that broke in production once: it aggregates the RAW,
    still-uncleaned upload, so it meets whatever bad dates the file contained
    before the pipeline's cleaning has been applied. It is separated from the
    rendering precisely so it can be tested against dirty input.

    It also drops a trailing period the data does not fully cover, using the
    same engine helper the PDF report uses. Sales history almost never ends on
    a period boundary, and that last stub bucket — a day or two of sales — plots
    as demand falling off a cliff immediately before the forecast begins. It is
    an artefact of when the export was taken, and the first thing anyone looking
    at the screen asks about.
    """
    history = aggregate_sales(raw_df, freq=freq, group_cols=["sku"])
    history = (
        history[history["sku"] == sku][["date", "quantity"]]
        .dropna(subset=["date"])
        .sort_values("date")
    )
    raw_dates = pd.to_datetime(raw_df["date"], format="mixed", errors="coerce")
    history = drop_partial_final_period(history, raw_dates.max(), freq).rename(
        columns={"quantity": "history"}
    )
    future = forecast[forecast["sku"] == sku][
        ["date", "baseline_forecast", "adjusted_forecast"]
    ]
    merged = pd.merge(history, future, on="date", how="outer").sort_values("date")
    return merged.melt("date", var_name="series", value_name="value").dropna(
        subset=["value"]
    )


def _forecast_chart(raw_df: pd.DataFrame, freq: str, forecast: pd.DataFrame) -> None:
    """History (aggregated) + baseline/adjusted forecast for one SKU.

    Defaults to the highest-volume SKU, and draws history solid vs. forecast
    dashed so the forecast portion is obvious.
    """
    skus, default_idx = default_chart_sku(forecast, raw_df)
    sku = st.selectbox("SKU to chart", skus, index=default_idx)

    long = chart_data(raw_df, freq, forecast, sku)
    order = ["history", "baseline_forecast", "adjusted_forecast"]
    chart = (
        alt.Chart(long)
        .mark_line(point=False)
        .encode(
            x=alt.X("date:T", title="Period"),
            y=alt.Y("value:Q", title="Quantity"),
            color=alt.Color(
                "series:N", title="",
                scale=alt.Scale(domain=order, range=["#d62728", "#1f77b4", "#2ca02c"]),
            ),
            strokeDash=alt.StrokeDash(
                "series:N",
                scale=alt.Scale(domain=order, range=[[1, 0], [6, 4], [6, 4]]),
                legend=None,
            ),
        )
        .properties(height=340)
    )
    st.altair_chart(chart, use_container_width=True)
    st.caption("Red solid = history; dashed blue/green = baseline/adjusted forecast — watch the Tet build-up and peak.")


def display_table(forecast: pd.DataFrame) -> pd.DataFrame:
    """Format engine output for display. Pure — never mutates the input.

    WMAPE is stored as a fraction and shown as a percent. Scaling the wrong
    column, or scaling in place, would silently corrupt the numbers a planner
    then exports.
    """
    display = forecast.copy()
    display["baseline_forecast"] = display["baseline_forecast"].round(1)
    display["adjusted_forecast"] = display["adjusted_forecast"].round(1)
    for col in _WMAPE_COLS:
        display[col] = (display[col] * 100).round(1)
    return display


def _forecast_table(forecast: pd.DataFrame) -> None:
    """The forecast table with tidy number formatting (engine output unchanged)."""
    display = display_table(forecast)
    st.dataframe(
        display,
        use_container_width=True,
        column_config={col: st.column_config.NumberColumn(format="%.1f%%") for col in _WMAPE_COLS},
    )
    st.caption("WMAPE columns are percentages.")


_COMPARISON_MODELS = [
    "moving_average", "holt_winters", "linear_regression", "sarimax",
    "croston", "tsb",
]
_PCT_COLUMNS = (COL_DELTA_PCT, COL_TET_DELTA_PCT)


def build_scenarios(
    models: list[str], uplift: float = 0.0, drop_covid: bool = False
) -> list[Scenario]:
    """Turn the sidebar choices into Scenario objects. Pure.

    Always leads with the auto-select case so it becomes the comparison
    BASELINE — every delta is then read as "versus what the tool would do on
    its own", which is the question a planner is actually asking.
    """
    scenarios = [Scenario("Auto-select", "Best model chosen per SKU.")]
    scenarios.extend(
        Scenario(name, f"Forecast every SKU with {name}.",
                 {"candidate_models": [name]})
        for name in models
    )
    if uplift:
        scenarios.append(Scenario(
            f"Promo {uplift:+.0%}", "Trade promo on the auto-selected baseline.",
            {"overrides": [Override(type=PROMO_UPLIFT, value=float(uplift),
                                    author="planner", reason="scenario comparison")]},
        ))
    if drop_covid:
        scenarios.append(Scenario(
            "Excl. COVID", "COVID Tet seasons dropped from model training.",
            {"excluded_years": [2021, 2022]},
        ))
    return scenarios


def _comparison_section(raw_df: pd.DataFrame, freq: str, run_kwargs: dict) -> None:
    """Build and run scenarios, then show the side-by-side (engine does the work)."""
    st.caption(
        "Run the plan several ways and see what actually changes. Every "
        "scenario uses the same source data, so any difference comes from the "
        "scenario itself."
    )
    col1, col2 = st.columns(2)
    models = col1.multiselect(
        "Compare models", _COMPARISON_MODELS, default=["moving_average", "holt_winters"],
        help="One scenario per model — what each would have said for every SKU.",
    )
    uplift = col2.number_input(
        "Add a promo-uplift scenario (0 = none)", value=0.0, step=0.05, format="%.2f",
        help="A trade-promo case layered on the auto-selected baseline.",
    )
    drop_covid = st.checkbox(
        "Add a scenario excluding the COVID Tet seasons (2021, 2022)", value=False
    )

    scenarios = build_scenarios(models, uplift, drop_covid)

    if not st.button("Run comparison"):
        return

    progress = st.progress(0.0, text="Starting…")
    try:
        with st.spinner("Running scenarios…"):
            run = run_scenarios(
                raw_df, scenarios,
                progress_callback=lambda i, n, name: progress.progress(
                    i / n, text=f"Scenario {i}/{n}: {name}"
                ),
                freq=freq, **run_kwargs,
            )
    except LicenseError as exc:
        progress.empty()
        _licence_refused(exc)
        return
    progress.empty()
    st.session_state["comparison"] = run


def _show_comparison(run) -> None:
    """Render a finished comparison."""
    messages = alignment_warnings(run)
    for msg in messages:
        if getattr(msg, "level", "info") != "info":
            _show_warnings([msg])
    if not run.succeeded:
        return

    st.markdown("**Scenario summary** — totals and the difference from the baseline.")
    summary = comparison_summary(run)
    display = summary.drop(columns=["error"] if not run.failed else [])
    st.dataframe(
        display, use_container_width=True,
        column_config={
            col: st.column_config.NumberColumn(format="%.1f%%")
            for col in _PCT_COLUMNS if col in display.columns
        },
    )
    st.caption(
        f"Tet-window totals are shown separately ({COL_TET}) — a scenario can "
        "look modest overall and still move the Tet peak sharply."
    )

    st.markdown("**Side by side** — one column per scenario.")
    st.dataframe(comparison_wide(run), use_container_width=True)

    try:
        _comparison_downloads(run)
    except LicenseError as exc:
        _licence_refused(exc)


def _comparison_downloads(run) -> None:
    """Offer the comparison exports. Built in memory — see export.in_memory."""
    st.download_button(
        "Download comparison (Excel)", comparison_excel_bytes(run),
        "comparison.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.download_button(
        "Download comparison (CSV, long)", comparison_csv_bytes(run),
        "comparison.csv", "text/csv",
    )


def _download_buttons(forecast: pd.DataFrame) -> None:
    """Offer every export as a download.

    Everything is built IN MEMORY. This used to write the forecast into a
    temporary directory and read it back, which put a customer's demand plan on
    disk on every download — briefly, in the OS temp folder, outside their
    control. Nothing incidental is written now, and tests/test_privacy.py fails
    if that changes.
    """
    try:
        st.download_button("Download CSV", forecast_csv_bytes(forecast),
                           "forecast.csv", "text/csv")
        st.download_button(
            "Download Excel", forecast_excel_bytes(forecast), "forecast.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        powerbi = powerbi_bytes(forecast)
        st.download_button("Download Power BI dataset (CSV)", powerbi["data"],
                           "powerbi.csv", "text/csv")
        st.download_button("Download Power BI schema (.md)", powerbi["schema"],
                           "powerbi.schema.md", "text/markdown")
        _report_download()
    except LicenseError as exc:
        _licence_refused(exc)


def _report_download() -> None:
    """The PDF report — the one export a planner hands to a director.

    Built from what is already in session state, so it says exactly what the
    screen says. A missing matplotlib is reported as a message rather than a
    traceback: everything else on this page still works without it.
    """
    try:
        pdf = report_pdf_bytes(
            st.session_state["result"],
            raw=st.session_state.get("raw_df"),
            freq=st.session_state.get("freq", "W"),
        )
    except PdfExportError as exc:
        st.info(f"PDF report unavailable: {exc}")
        return
    st.download_button("Download PDF report", pdf,
                       "tet_forecast_report.pdf", "application/pdf")


def main() -> None:
    """Render the app. Pure UI: it only calls engine functions."""
    st.set_page_config(page_title="TetCast", layout="wide")
    _inject_css()
    st.title("TetCast")
    st.caption(
        "Tet-aware demand forecasting for FMCG — upload your sales data and get "
        "per-SKU forecasts that account for the shifting Lunar New Year."
    )

    # Licence state first, and OUTSIDE the upload guard: a customer whose trial
    # has ended should learn it before spending time preparing a file, not after
    # clicking Run. Shows nothing at all in an unlicensed (open) build.
    _licence_panel()

    # --- 1. Upload --------------------------------------------------------
    uploaded = st.file_uploader(
        "Upload sales CSV (date, sku, channel, region, quantity, value)", type="csv"
    )
    if uploaded is None:
        st.info("Upload a sales CSV to begin.")
        return
    raw_df = pd.read_csv(uploaded)
    with st.expander("Preview uploaded data"):
        st.dataframe(raw_df.head(), use_container_width=True)

    # --- 2. Configuration -------------------------------------------------
    st.sidebar.header("Configuration")
    periods = ["W", "M"]
    default_freq = load_aggregation_config()["default_freq"]
    freq = st.sidebar.selectbox(
        "Aggregation period", periods,
        index=periods.index(default_freq) if default_freq in periods else 0,
        help="Weekly is the default: that is where Tet-awareness measurably "
             "helps. At monthly resolution Tet is always 'January or February' "
             "and an ordinary seasonal model captures most of it. Choose "
             "monthly if you plan monthly or your data is too sparse weekly.",
    )
    data_type = st.sidebar.selectbox(
        "Data type", [SELL_IN, SELL_OUT], index=0,
        help="Sell-in peaks earlier than sell-out: distributors stock up before "
             "consumers buy. This switches the Tet phase windows accordingly.",
    )
    tet_weight = st.sidebar.slider("Tet weight (vs non-Tet)", 0.0, 1.0, 0.7, 0.05)
    horizon = st.sidebar.number_input("Forecast horizon (periods)", 1, 24, 6)
    excluded_years = st.sidebar.multiselect(
        "Exclude Tet seasons", _season_choices(raw_df), default=[],
        help="Abnormal seasons (e.g. COVID Tet 2021/2022) are dropped from "
             "model training. A season covers its whole run-up, so Dec of the "
             "previous year goes with it.",
    )
    prophet_on = st.sidebar.checkbox("Include Prophet (slow!)", value=False)
    if prophet_on:
        st.sidebar.warning("Prophet fits are slow; selection will take longer.")

    st.sidebar.markdown("---")
    plan_file = st.sidebar.file_uploader(
        "Promo/price plan (optional CSV)", type="csv",
        help="Columns: date, promo and/or price (optionally sku to scope it). "
             "Used only when it covers every forecast period — the engine "
             "never guesses a future promo.",
    )
    future_drivers = pd.read_csv(plan_file) if plan_file is not None else None

    # --- 3. Run (with progress) ------------------------------------------
    if st.button("Run forecast", type="primary"):
        progress = st.progress(0.0, text="Starting…")

        def _on_progress(done: int, total: int) -> None:
            progress.progress(done / total, text=f"Forecasting SKU {done}/{total}")

        try:
            with st.spinner("Running forecast…"):
                result = run_forecast(
                    raw_df,
                    freq=freq,
                    horizon=int(horizon),
                    tet_weight=float(tet_weight),
                    prophet_in_selection=bool(prophet_on),
                    progress_callback=_on_progress,
                    data_type=data_type,
                    excluded_years=excluded_years or None,
                    future_drivers=future_drivers,
                )
        except LicenseError as exc:
            progress.empty()
            _licence_refused(exc)
            return
        progress.empty()
        st.session_state["result"] = result
        st.session_state["raw_df"] = raw_df
        st.session_state["freq"] = freq

    if "result" not in st.session_state:
        return
    result = st.session_state["result"]

    # --- 4a. Blocked? Show the blocking errors prominently and STOP. ------
    if result.get("blocked"):
        st.error("Forecast blocked — the uploaded data has critical problems.")
        for err in result.get("errors", []):
            st.error(f"🔴 **{getattr(err, 'code', '')}** — {getattr(err, 'message', err)}")
        st.subheader("All messages")
        _show_warnings(result["warnings"])
        st.info("Fix the source data per the messages above and re-upload.")
        return  # do not render an empty/misleading forecast table

    forecast = result["forecast"]
    per_sku = result["per_sku"]

    # --- 4b. Summary cards -----------------------------------------------
    st.subheader("Summary")
    resolved_type = result.get("data_type", SELL_IN)
    st.caption(
        f"Forecasting **{resolved_type}** — Tet phase windows for this data "
        "type are in use. See the warnings panel for how to read the peak."
    )
    _metric_cards(forecast, per_sku, st.session_state["raw_df"])

    # --- 4c. Forecast chart ----------------------------------------------
    st.subheader("Forecast chart")
    _forecast_chart(st.session_state["raw_df"], st.session_state["freq"], forecast)

    # --- 4d. Warnings ----------------------------------------------------
    with st.expander("Warnings & data-quality messages"):
        _show_warnings(result["warnings"])

    # --- 4e. Per-SKU selection + forecast table --------------------------
    st.subheader("Per-SKU model selection")
    st.dataframe(pd.DataFrame(per_sku).T, use_container_width=True)

    st.subheader("Forecast (baseline vs adjusted)")
    _forecast_table(forecast)

    # --- 5. Business overrides -------------------------------------------
    st.subheader("Business override")
    col1, col2, col3 = st.columns(3)
    ov_type = col1.selectbox("Type", [PROMO_UPLIFT, MANUAL_ADD, MANUAL_SET])
    ov_value = col2.number_input("Value (uplift fraction / delta / target)", value=0.0)
    ov_sku = col3.text_input("SKU scope (blank = all)")
    author = st.text_input("Author", value="planner")
    reason = st.text_input("Reason", value="")
    if st.button("Apply override"):
        override = Override(
            type=ov_type, value=float(ov_value), sku=ov_sku or None,
            author=author, reason=reason,
        )
        adjusted = apply_overrides(forecast, [override], forecast_col="baseline_forecast")
        st.dataframe(adjusted.frame, use_container_width=True)
        _show_warnings(adjusted.messages)

    # --- 6. Scenario comparison ------------------------------------------
    st.subheader("Compare scenarios")
    _comparison_section(
        st.session_state["raw_df"],
        st.session_state["freq"],
        {
            "horizon": int(horizon),
            "tet_weight": float(tet_weight),
            "data_type": data_type,
            "excluded_years": excluded_years or None,
            "future_drivers": future_drivers,
        },
    )
    if "comparison" in st.session_state:
        _show_comparison(st.session_state["comparison"])

    # --- 7. Export --------------------------------------------------------
    st.subheader("Export")
    _download_buttons(forecast)


if __name__ == "__main__":
    main()
