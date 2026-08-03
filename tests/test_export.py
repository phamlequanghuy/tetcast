"""Strict OUTPUT-GATE tests for the export layer.

The schema tests assert LITERAL column names/order (not via the schema
constants) so a mutation that renames or reorders a column cannot slip past the
test — the lesson from the mutation-testing milestone. A breaking change to the
Power BI / Excel contract must turn this file RED.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.export.csv_exporter import export_csv
from src.export.excel_exporter import export_excel
from src.export.powerbi_exporter import export_powerbi
from src.export.schema import (
    COLUMN_DESCRIPTIONS,
    COMPARISON_SCHEMA_VERSION,
    OUTPUT_SCHEMA_VERSION,
    load_export_config,
    output_columns,
    prepare_output,
    schema_markdown,
)


def _output_df(with_scope: bool = True) -> pd.DataFrame:
    data = {
        "date": pd.date_range("2024-01-01", periods=3, freq="MS"),
        "sku": ["A", "A", "B"],
        "baseline_forecast": [100.0, 120.0, 50.0],
        "adjusted_forecast": [110.0, 120.0, 45.0],
        "best_model": ["holt_winters", "holt_winters", "croston"],
        "wmape": [0.12, 0.12, 0.30],
        "wmape_tet": [0.18, 0.18, np.nan],
        "wmape_nontet": [0.08, 0.08, 0.30],
        "is_tet_period": [True, False, False],
        "bias_flag": [False, False, True],
    }
    df = pd.DataFrame(data)
    if with_scope:
        df.insert(2, "channel", ["MT", "MT", "GT"])
        df.insert(3, "region", ["North", "North", "South"])
    return df


# --- SCHEMA STABILITY (the most important — literal column contract) ---------
def test_schema_columns_with_scope_exact_literal() -> None:
    out = prepare_output(_output_df(with_scope=True))
    assert list(out.columns) == [
        "date",
        "sku",
        "channel",
        "region",
        "baseline_forecast",
        "adjusted_forecast",
        "best_model",
        "wmape",
        "wmape_tet",
        "wmape_nontet",
        "is_tet_period",
        "bias_flag",
    ]


def test_schema_columns_without_scope_exact_literal() -> None:
    out = prepare_output(_output_df(with_scope=False))
    assert list(out.columns) == [
        "date",
        "sku",
        "baseline_forecast",
        "adjusted_forecast",
        "best_model",
        "wmape",
        "wmape_tet",
        "wmape_nontet",
        "is_tet_period",
        "bias_flag",
    ]


def test_schema_version_is_pinned() -> None:
    assert OUTPUT_SCHEMA_VERSION == "1.0.0"
    assert COMPARISON_SCHEMA_VERSION == "1.0.0"


def test_every_exported_column_is_documented() -> None:
    """The Power BI companion file must describe every column it ships.

    Mutation testing found that the KEYS of COLUMN_DESCRIPTIONS could be
    renamed freely — nothing checked they line up with the columns actually
    exported. A mismatch does not raise; it silently emits a blank description
    into the `.schema.md` customers use to map their fields.
    """
    df = _output_df()
    markdown = schema_markdown(df)

    for column in output_columns(df):
        assert column in COLUMN_DESCRIPTIONS, f"{column} has no description"
        description = COLUMN_DESCRIPTIONS[column]
        assert description.strip(), f"{column} has an empty description"
        assert f"| {column} | {description} |" in markdown


# --- Config is READ, not merely defaulted ------------------------------------
def test_export_config_is_actually_read_from_the_file(tmp_path: Path) -> None:
    """Every way of breaking config reading returned the defaults instead.

    The shipped config sets `default_format: csv` and `include_wide_sheet:
    false` — exactly the built-in defaults — so corrupting the open mode, the
    yaml fallback, the section key, or even inverting `if key in section` was
    invisible to the tests. Asking for the NON-default values is what makes
    the read observable. This matters: `include_wide_sheet` decides whether a
    customer's Excel workbook gets its wide sheet.
    """
    path = tmp_path / "config.yaml"
    path.write_text(
        "export:\n  default_format: excel\n  include_wide_sheet: true\n",
        encoding="utf-8",
    )
    cfg = load_export_config(path)
    assert cfg["default_format"] == "excel"
    assert cfg["include_wide_sheet"] is True


def test_export_config_falls_back_cleanly_when_the_file_is_missing(
    tmp_path: Path,
) -> None:
    cfg = load_export_config(tmp_path / "absent.yaml")
    assert cfg == {"default_format": "csv", "include_wide_sheet": False}


def test_default_config_path_points_at_the_shipped_config() -> None:
    """A wrong default path degrades silently to the built-in defaults.

    Since session 33 the path is owned by ``src.config_io`` for every loader,
    so it is asserted once, there.
    """
    from src.config_io import CONFIG_PATH

    assert CONFIG_PATH.exists(), f"{CONFIG_PATH} does not exist"
    assert CONFIG_PATH.name == "config.yaml"
    assert CONFIG_PATH.parent.name == "config"


# --- OUTPUT GATE: validation -------------------------------------------------
def test_missing_required_column_raises() -> None:
    df = _output_df().drop(columns=["adjusted_forecast"])
    with pytest.raises(KeyError):
        prepare_output(df)


def test_non_numeric_forecast_raises() -> None:
    df = _output_df()
    df["baseline_forecast"] = ["a", "b", "c"]  # wrong type
    with pytest.raises(TypeError):
        prepare_output(df)


def test_prepare_output_does_not_mutate_input() -> None:
    df = _output_df()
    snapshot = df.copy(deep=True)
    _ = prepare_output(df)
    pd.testing.assert_frame_equal(df, snapshot)


# --- CSV round-trip ----------------------------------------------------------
def test_csv_round_trip(tmp_path: Path) -> None:
    df = _output_df()
    path = export_csv(df, tmp_path / "out.csv")
    back = pd.read_csv(path)
    assert list(back.columns) == [
        "date", "sku", "channel", "region", "baseline_forecast",
        "adjusted_forecast", "best_model", "wmape", "wmape_tet",
        "wmape_nontet", "is_tet_period", "bias_flag",
    ]
    assert back["adjusted_forecast"].tolist() == [110.0, 120.0, 45.0]
    assert back["best_model"].tolist() == ["holt_winters", "holt_winters", "croston"]


# --- Excel round-trip --------------------------------------------------------
def test_excel_round_trip_sheets_and_values(tmp_path: Path) -> None:
    df = _output_df()
    path = export_excel(df, tmp_path / "out.xlsx")
    sheets = pd.read_excel(path, sheet_name=None)
    assert set(sheets.keys()) == {"forecast", "summary"}

    forecast = sheets["forecast"]
    assert list(forecast.columns)[:2] == ["date", "sku"]
    assert "adjusted_forecast" in forecast.columns
    assert forecast["adjusted_forecast"].tolist() == [110.0, 120.0, 45.0]

    summary = sheets["summary"]
    assert set(summary["sku"]) == {"A", "B"}
    assert "best_model" in summary.columns


def test_excel_optional_wide_sheet(tmp_path: Path) -> None:
    df = _output_df()
    path = export_excel(df, tmp_path / "wide.xlsx", include_wide=True)
    sheets = pd.read_excel(path, sheet_name=None)
    assert "wide" in sheets


# --- Power BI export ---------------------------------------------------------
def test_powerbi_export_writes_data_and_schema(tmp_path: Path) -> None:
    df = _output_df()
    result = export_powerbi(df, tmp_path / "pbi.csv")
    data = pd.read_csv(result["data"])
    assert list(data.columns) == [
        "date", "sku", "channel", "region", "baseline_forecast",
        "adjusted_forecast", "best_model", "wmape", "wmape_tet",
        "wmape_nontet", "is_tet_period", "bias_flag",
    ]
    schema_text = Path(result["schema"]).read_text(encoding="utf-8")
    assert OUTPUT_SCHEMA_VERSION in schema_text
    assert "adjusted_forecast" in schema_text


# --- Edge cases --------------------------------------------------------------
def test_single_sku(tmp_path: Path) -> None:
    df = _output_df(with_scope=False).iloc[:2]  # only SKU A
    path = export_csv(df, tmp_path / "one.csv")
    back = pd.read_csv(path)
    assert set(back["sku"]) == {"A"}


def test_empty_output_writes_header(tmp_path: Path) -> None:
    df = _output_df().iloc[0:0]  # no rows, schema columns present
    path = export_csv(df, tmp_path / "empty.csv")
    back = pd.read_csv(path)
    assert len(back) == 0
    assert "adjusted_forecast" in back.columns


def test_nan_values_export_cleanly(tmp_path: Path) -> None:
    df = _output_df()  # wmape_tet has a NaN for SKU B
    path = export_csv(df, tmp_path / "nan.csv")
    back = pd.read_csv(path)
    assert back["wmape_tet"].isna().sum() == 1
