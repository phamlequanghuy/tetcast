"""Tests for the data-error policy: block vs row-drop vs warn."""

import numpy as np
import pandas as pd

from src.ingestion.gate import (
    CODE_NEGATIVE_QUANTITY_BLOCK,
    CODE_NEGATIVE_QUANTITY_REMOVED,
    CODE_NON_NUMERIC_BLOCK,
)
from src.pipeline import run_forecast

_FAST = ["moving_average"]
_SCHEMA = [
    "date", "sku", "baseline_forecast", "adjusted_forecast", "best_model",
    "wmape", "wmape_tet", "wmape_nontet", "is_tet_period", "bias_flag",
]


def _raw(months: int = 60, skus=("A", "B"), start: str = "2016-01-01") -> pd.DataFrame:
    dates = pd.date_range(start, periods=months, freq="MS")
    rows = []
    for sku in skus:
        for i, d in enumerate(dates):
            q = 100.0 + (i % 5)
            rows.append({"date": d, "sku": sku, "channel": "MT", "region": "N",
                         "quantity": q, "value": q * 10})
    return pd.DataFrame(rows)


def _codes(messages) -> set:
    return {m.code for m in messages}


# --- BLOCK path --------------------------------------------------------------
def test_high_negative_ratio_blocks() -> None:
    df = _raw()  # 120 rows
    df.loc[df.index[:5], "quantity"] = -5  # 5/120 = 4.2% > 1%
    result = run_forecast(df, candidate_models=_FAST)  # must NOT raise

    assert result["blocked"] is True
    assert CODE_NEGATIVE_QUANTITY_BLOCK in {e.code for e in result["errors"]}
    assert len(result["forecast"]) == 0


def test_high_non_numeric_ratio_blocks() -> None:
    df = _raw()
    df["quantity"] = df["quantity"].astype(object)
    df.loc[df.index[:5], "quantity"] = "many"  # 4.2% > 1%
    result = run_forecast(df, candidate_models=_FAST)

    assert result["blocked"] is True
    assert CODE_NON_NUMERIC_BLOCK in {e.code for e in result["errors"]}


# --- ROW-DROP path -----------------------------------------------------------
def test_low_negative_ratio_drops_rows_not_block() -> None:
    df = _raw()
    df.loc[df.index[0], "quantity"] = -5  # 1/120 = 0.83% <= 1%
    result = run_forecast(df, candidate_models=_FAST)

    assert result["blocked"] is False
    assert CODE_NEGATIVE_QUANTITY_REMOVED in _codes(result["warnings"])
    assert len(result["forecast"]) > 0  # the rest still forecast


# --- WARNING / recoverable paths unaffected ----------------------------------
def test_clean_data_not_blocked() -> None:
    result = run_forecast(_raw(), candidate_models=_FAST)
    assert result["blocked"] is False
    assert len(result["forecast"]) > 0


def test_nat_dates_still_drop_not_block() -> None:
    df = _raw()
    df["date"] = df["date"].astype(object)
    df.loc[df.index[:3], "date"] = "not-a-date"
    result = run_forecast(df, candidate_models=_FAST)

    assert result["blocked"] is False  # bad dates are recoverable, not a block
    assert "DATE_UNPARSEABLE" in _codes(result["warnings"])
    assert len(result["forecast"]) > 0


def test_warning_level_short_history_does_not_block() -> None:
    result = run_forecast(_raw(months=18), candidate_models=_FAST)
    assert result["blocked"] is False
    assert "INSUFFICIENT_HISTORY" in _codes(result["warnings"])
    assert len(result["forecast"]) > 0


# --- Blocked result structure ------------------------------------------------
def test_blocked_result_structure_is_clean() -> None:
    df = _raw()
    df.loc[df.index[:5], "quantity"] = -5
    result = run_forecast(df, candidate_models=_FAST)

    for key in ("blocked", "errors", "forecast", "warnings", "schema_version"):
        assert key in result
    assert isinstance(result["errors"], list) and len(result["errors"]) >= 1
    # Empty but schema-valid forecast (no misleading rows).
    assert list(result["forecast"].columns) == _SCHEMA
    assert len(result["forecast"]) == 0
    # Each blocking error carries a clear, actionable message.
    assert any("blocked" in e.message.lower() for e in result["errors"])
