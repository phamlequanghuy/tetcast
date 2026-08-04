"""Tests for the PDF report — content first, drawing second.

A PDF is the artefact that LEAVES THE BUILDING. A chart that renders badly is
embarrassing; a document that tells a commercial director something untrue is
expensive. So the split is deliberate: `src/export/report.py` makes every
decision worth arguing about and is tested here in full, and
`src/export/pdf_exporter.py` only draws what it is given.

The rule the content tests exist to defend: **the report never presents numbers
it does not have.** A blocked run must not produce an empty table that reads as
"no demand".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.export.report import (
    DEFAULT_REPORT_CONFIG,
    KIND_CHART,
    KIND_KPIS,
    KIND_MESSAGES,
    KIND_TABLE,
    KIND_TEXT,
    build_report,
    chart_series,
    chart_skus,
    drop_partial_final_period,
    load_report_config,
    per_sku_table,
    volume_weighted_wmape,
)
from src.ingestion.validator import ValidationMessage


def _raw(skus=("BIG", "small"), end: str = "2024-12-31") -> pd.DataFrame:
    """Raw transactions where BIG outsells `small` roughly 100x."""
    dates = pd.date_range("2021-01-04", end, freq="D")
    rows = []
    for sku in skus:
        scale = 100 if sku == "BIG" else 1
        for date in dates:
            rows.append({
                "date": date.date().isoformat(), "sku": sku,
                "channel": "MT", "region": "North",
                "quantity": 10.0 * scale, "value": 100.0 * scale,
            })
    return pd.DataFrame(rows)


def _forecast() -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.to_datetime(["2025-01-06", "2025-01-13"] * 2),
        "sku": ["BIG", "BIG", "small", "small"],
        "baseline_forecast": [1000.0, 1100.0, 10.0, 11.0],
        "adjusted_forecast": [1200.0, 1100.0, 10.0, 11.0],   # BIG was overridden
        "best_model": ["holt_winters"] * 4,
        "wmape": [0.10, 0.10, 0.60, 0.60],
        "wmape_tet": [0.15, 0.15, 0.70, 0.70],
        "wmape_nontet": [0.05, 0.05, 0.50, 0.50],
        "is_tet_period": [True, False, True, False],
        "bias_flag": [False, False, True, True],
    })


def _per_sku() -> dict:
    return {
        "BIG": {"best_model": "holt_winters", "wmape": 0.10, "wmape_tet": 0.15,
                "bias_flag": False},
        "small": {"best_model": "moving_average", "wmape": 0.60, "wmape_tet": 0.70,
                  "bias_flag": True},
    }


def _result(**overrides) -> dict:
    base = {
        "blocked": False, "errors": [],
        "forecast": _forecast(), "per_sku": _per_sku(),
        "warnings": [ValidationMessage("warning", "GAPS", "Two weeks missing.", "BIG")],
        "data_type": "sell_in", "schema_version": "1.0.0",
    }
    base.update(overrides)
    return base


# --- 1. a blocked run must not look like zero demand ----------------------------
def test_a_blocked_run_reports_the_block_and_no_numbers() -> None:
    """The failure mode this guards: an empty forecast table in a PDF reads as
    "we forecast nothing to sell", not "we could not forecast"."""
    errors = [ValidationMessage("error", "NEGATIVE_QTY", "412 negative rows.", "file")]
    report = build_report(_result(blocked=True, errors=errors, forecast=pd.DataFrame(),
                                 per_sku={}))

    assert report.blocked is True
    assert report.section(KIND_KPIS) is None, "a blocked run must show no KPIs"
    assert report.section(KIND_TABLE) is None
    assert report.section(KIND_CHART) is None

    text = report.section(KIND_TEXT)
    assert "blocked" in text.title.lower()
    assert report.section(KIND_MESSAGES).payload == errors


# --- 2. the headline numbers ----------------------------------------------------
def test_wmape_is_weighted_by_volume_not_averaged() -> None:
    """A thousand tiny SKUs must not drown out the flagship."""
    volumes = pd.Series({"BIG": 1_000_000.0, "small": 1_000.0})
    weighted = volume_weighted_wmape(_per_sku(), volumes)

    assert weighted == pytest.approx(0.1005, abs=1e-3)
    assert weighted < 0.35, "this looks like a plain mean of 0.10 and 0.60"


def test_no_volume_information_gives_nan_not_zero() -> None:
    """Zero would print as 0.0% — a perfect forecast — which is a lie."""
    assert np.isnan(volume_weighted_wmape(_per_sku(), pd.Series(dtype=float)))


def test_the_summary_separates_the_tet_window() -> None:
    report = build_report(_result(), raw=_raw())
    kpis = report.section(KIND_KPIS).payload

    assert kpis["SKUs forecast"] == 2
    assert kpis["Forecast periods"] == 2
    assert kpis["Total forecast"] == pytest.approx(2321.0)
    assert kpis["Of which Tet window"] == pytest.approx(1210.0)
    assert kpis["Bias-flagged SKUs"] == 1


# --- 3. the per-SKU table -------------------------------------------------------
def test_the_table_leads_with_the_biggest_sellers() -> None:
    table = per_sku_table(_forecast(), _per_sku(), _raw(), limit=10)
    assert list(table["SKU"]) == ["BIG", "small"]


def test_the_table_discloses_that_an_override_moved_a_number() -> None:
    """A planner's manual adjustment must be visible in the document, or the
    reader cannot tell the model's opinion from the planner's."""
    table = per_sku_table(_forecast(), _per_sku(), _raw(), limit=10).set_index("SKU")
    assert bool(table.loc["BIG", "Adjusted"]) is True
    assert bool(table.loc["small", "Adjusted"]) is False


def test_the_table_can_be_limited_without_dropping_the_big_sellers() -> None:
    table = per_sku_table(_forecast(), _per_sku(), _raw(), limit=1)
    assert list(table["SKU"]) == ["BIG"]


def test_an_empty_run_yields_an_empty_table_not_an_error() -> None:
    assert per_sku_table(pd.DataFrame(), {}, None, limit=5).empty


# --- 4. charts ------------------------------------------------------------------
def test_charts_open_on_the_biggest_seller() -> None:
    """Alphabetical order opens the report on whatever is called AAA001, which
    in a real catalogue is usually a dead line."""
    assert chart_skus(_forecast(), _raw(), limit=1) == ["BIG"]
    assert chart_skus(pd.DataFrame(), _raw(), limit=3) == []


def test_a_partial_final_period_is_dropped() -> None:
    """Sales data rarely ends on a period boundary, and the stub bucket plots as
    demand falling off a cliff right before the forecast starts."""
    history = pd.DataFrame({
        "date": pd.to_datetime(["2024-12-16", "2024-12-23", "2024-12-30"]),
        "quantity": [700.0, 720.0, 200.0],       # last week holds 2 days
    })
    trimmed = drop_partial_final_period(history, pd.Timestamp("2024-12-31"), "W")
    assert len(trimmed) == 2
    assert trimmed["quantity"].iloc[-1] == 720.0


def test_a_complete_final_period_is_kept() -> None:
    history = pd.DataFrame({
        "date": pd.to_datetime(["2024-12-16", "2024-12-23"]),
        "quantity": [700.0, 720.0],
    })
    kept = drop_partial_final_period(history, pd.Timestamp("2024-12-29"), "W")
    assert len(kept) == 2


def test_the_chart_path_survives_an_unparseable_date() -> None:
    """The session-26 bug class: the pipeline cleans its own path, and anything
    drawing from the RAW upload meets the bad rows anyway."""
    raw = _raw()
    raw.loc[0, "date"] = "2021-13-45"

    series = chart_series(raw, _forecast(), "BIG", "W")
    assert not series["history"].empty
    assert series["sku"] == "BIG"


# --- 5. what the document contains is configurable -------------------------------
def test_sections_can_be_switched_off() -> None:
    config = {"chart_skus": 0, "include_warnings": False,
              "include_method_note": False, "table_skus": 5,
              "title": "Q1 plan", "company": "Acme JSC"}
    report = build_report(_result(), raw=_raw(), config=config)

    assert report.title == "Q1 plan"
    assert "Acme JSC" in report.subtitle
    assert report.section(KIND_CHART) is None
    assert report.section(KIND_MESSAGES) is None
    assert report.section(KIND_TABLE) is not None


def test_report_config_is_read_from_the_file(tmp_path: Path) -> None:
    """A config value equal to its code default is untested by construction
    (session 32's finding), so this asserts a NON-default value."""
    config = tmp_path / "config.yaml"
    config.write_text(
        "export:\n  report:\n    title: Bao cao Tet\n    chart_skus: 7\n",
        encoding="utf-8",
    )
    loaded = load_report_config(config)
    assert loaded["title"] == "Bao cao Tet"
    assert loaded["chart_skus"] == 7
    assert loaded["table_skus"] == 15, "an omitted key must keep its default"


def test_a_malformed_config_falls_back_to_defaults(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("export:\n  report:\n   : : :\n", encoding="utf-8")
    assert load_report_config(config)["title"] == "Tet Demand Forecast"


# --- 6. gaps found by mutation testing (session 42) ------------------------------
def test_the_volume_ranking_actually_reads_the_volumes() -> None:
    """The old ranking test passed even when every volume came back empty.

    With all weights zero the sort is stable, so the dict order alone produced
    the expected answer — a mutation that gutted `sku_volumes` survived. This
    flips the volumes instead, so only real weighting gives the right order.
    """
    raw = _raw()
    quantities = {"BIG": 1.0, "small": 999.0}          # deliberately inverted
    raw["quantity"] = raw["sku"].map(quantities)

    table = per_sku_table(_forecast(), _per_sku(), raw, limit=10)
    assert list(table["SKU"]) == ["small", "BIG"]


def test_a_sku_with_no_wmape_does_not_poison_the_headline() -> None:
    """One un-scored SKU must not turn the whole summary into 'n/a'."""
    per_sku = {**_per_sku(), "new_sku": {"best_model": "moving_average",
                                         "wmape": float("nan")}}
    volumes = pd.Series({"BIG": 1_000.0, "small": 10.0, "new_sku": 500.0})

    assert volume_weighted_wmape(per_sku, volumes) == pytest.approx(0.105, abs=1e-2)


def test_an_empty_forecast_reports_zero_periods() -> None:
    """Reporting "1 period" for a run that produced nothing is a lie a reader
    cannot detect."""
    kpis = build_report(
        _result(forecast=pd.DataFrame(), per_sku={}), raw=_raw()
    ).section(KIND_KPIS).payload
    assert kpis["Forecast periods"] == 0
    assert kpis["Total forecast"] == 0.0


def test_the_tet_window_column_is_populated() -> None:
    """The Tet column is the reason the table exists; all-zeros would read as
    "nothing sells at Tet" on a document about Tet."""
    table = per_sku_table(_forecast(), _per_sku(), _raw(), limit=10).set_index("SKU")
    assert table.loc["BIG", "Tet window"] == pytest.approx(1200.0)
    assert table.loc["small", "Tet window"] == pytest.approx(10.0)


def test_the_table_columns_are_what_the_reader_sees() -> None:
    """These become the headers of the PDF table in front of a director."""
    table = per_sku_table(_forecast(), _per_sku(), _raw(), limit=10)
    assert list(table.columns) == [
        "SKU", "Model", "WMAPE", "Tet WMAPE", "Forecast", "Tet window",
        "Adjusted", "Bias flag",
    ]


def test_a_partial_final_month_is_dropped_too() -> None:
    """The monthly branch had no test at all: a mutation that made the monthly
    rule unreachable survived, leaving monthly data trimmed by the weekly rule."""
    history = pd.DataFrame({
        "date": pd.to_datetime(["2024-10-01", "2024-11-01", "2024-12-01"]),
        "quantity": [700.0, 720.0, 90.0],
    })
    trimmed = drop_partial_final_period(history, pd.Timestamp("2024-12-04"), "M")
    assert len(trimmed) == 2

    kept = drop_partial_final_period(history, pd.Timestamp("2024-12-31"), "M")
    assert len(kept) == 3


def test_the_chart_really_trims_the_stub_bucket() -> None:
    """End to end through chart_series, not just the helper.

    A mutation that broke the date parsing made every date unreadable, so the
    trim silently stopped happening — which is exactly the artefact this was
    built to remove, back as if it had never been fixed.
    """
    raw = _raw(end="2024-12-31")                       # ends mid-week
    series = chart_series(raw, _forecast(), "BIG", "W")
    history = series["history"]

    assert not history.empty
    last, previous = history["quantity"].iloc[-1], history["quantity"].iloc[-2]
    assert last == pytest.approx(previous), (
        "the final bucket is a stub — history appears to collapse right before "
        "the forecast starts"
    )


def test_the_warnings_reach_the_document() -> None:
    """Switching the section ON was tested; carrying the messages was not."""
    messages = [ValidationMessage("warning", "GAPS", "Two weeks missing.", "BIG")]
    section = build_report(_result(warnings=messages), raw=_raw()).section(KIND_MESSAGES)
    assert section.payload == messages


def test_an_unknown_config_key_is_ignored() -> None:
    """A typo in config must not inject a key the renderer never expects."""
    report = build_report(
        _result(), raw=_raw(),
        config={**DEFAULT_REPORT_CONFIG, "chart_skus": 1},
    )
    assert len([s for s in report.sections if s.kind == KIND_CHART]) == 1
