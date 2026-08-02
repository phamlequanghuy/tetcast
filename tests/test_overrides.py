"""Strict tests for business overrides."""

import datetime

import numpy as np
import pandas as pd
import pytest

from src.adjustment.overrides import (
    CODE_CLIPPED,
    CODE_LARGE_OVERRIDE,
    CODE_NO_MATCH,
    CODE_UNKNOWN_SCOPE,
    MANUAL_ADD,
    MANUAL_SET,
    PROMO_UPLIFT,
    Override,
    apply_overrides,
)


def _baseline_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4, freq="MS"),
            "sku": ["A", "A", "B", "B"],
            "channel": ["MT", "MT", "GT", "GT"],
            "region": ["North", "North", "South", "South"],
            "forecast": [100.0, 200.0, 50.0, 80.0],
        }
    )


def _codes(messages) -> set:
    return {m.code for m in messages}


# --- promo_uplift ------------------------------------------------------------
def test_promo_uplift_scoped_to_sku() -> None:
    df = _baseline_df()
    ov = Override(type=PROMO_UPLIFT, value=0.25, sku="A", author="trade", reason="Tet promo")
    res = apply_overrides(df, [ov])
    out = res.frame
    # SKU A uplifted by 25%, SKU B untouched.
    assert out["adjusted_forecast"].tolist() == [125.0, 250.0, 50.0, 80.0]
    # Baseline preserved exactly.
    assert out["baseline_forecast"].tolist() == [100.0, 200.0, 50.0, 80.0]
    # Applied-override tracking only on the in-scope rows.
    assert out["applied_overrides"].tolist()[:2] == [ov.identifier(0)] * 2
    assert out["applied_overrides"].tolist()[2:] == ["", ""]


# --- manual adjustments ------------------------------------------------------
def test_manual_add_and_set() -> None:
    df = _baseline_df()
    add = Override(type=MANUAL_ADD, value=30.0, sku="B")
    res = apply_overrides(df, [add])
    assert res.frame["adjusted_forecast"].tolist() == [100.0, 200.0, 80.0, 110.0]

    res2 = apply_overrides(df, [Override(type=MANUAL_SET, value=0.0, sku="A")])
    assert res2.frame["adjusted_forecast"].tolist() == [0.0, 0.0, 50.0, 80.0]


# --- baseline not overwritten / no mutation ----------------------------------
def test_baseline_is_not_overwritten_and_input_not_mutated() -> None:
    df = _baseline_df()
    snapshot = df.copy(deep=True)
    res = apply_overrides(df, [Override(type=PROMO_UPLIFT, value=0.5, sku="A")])
    # Input untouched.
    pd.testing.assert_frame_equal(df, snapshot)
    # Output baseline equals the original forecast.
    assert res.frame["baseline_forecast"].tolist() == df["forecast"].tolist()


# --- scope: date range / region ---------------------------------------------
def test_scope_by_date_range() -> None:
    df = _baseline_df()
    ov = Override(
        type=PROMO_UPLIFT, value=0.5,
        date_start=datetime.date(2024, 2, 1), date_end=datetime.date(2024, 3, 1),
    )
    out = apply_overrides(df, [ov]).frame
    # Only Feb (idx1) and Mar (idx2) are in range.
    assert out["adjusted_forecast"].tolist() == [100.0, 300.0, 75.0, 80.0]


def test_scope_by_region() -> None:
    df = _baseline_df()
    out = apply_overrides(df, [Override(type=MANUAL_ADD, value=10.0, region="South")]).frame
    assert out["adjusted_forecast"].tolist() == [100.0, 200.0, 60.0, 90.0]


# --- multiple overlapping overrides, deterministic order ---------------------
def test_multiple_overrides_apply_uplift_then_manual() -> None:
    df = _baseline_df()
    uplift = Override(type=PROMO_UPLIFT, value=0.25, sku="A")
    add = Override(type=MANUAL_ADD, value=10.0, sku="A")
    # Reversed input order must give the SAME result (uplift always first).
    res = apply_overrides(df, [add, uplift]).frame
    # A: (100*1.25)+10 = 135 ; (200*1.25)+10 = 260.
    assert res["adjusted_forecast"].tolist() == [135.0, 260.0, 50.0, 80.0]


# --- safety: warnings (not blocking) -----------------------------------------
def test_large_uplift_warns_but_still_applies() -> None:
    df = _baseline_df()
    ov = Override(type=PROMO_UPLIFT, value=3.0, sku="A", author="bigboss")  # +300%
    res = apply_overrides(df, [ov])
    assert CODE_LARGE_OVERRIDE in _codes(res.messages)
    # Applied anyway: 100*4 = 400.
    assert res.frame["adjusted_forecast"].tolist()[0] == 400.0


def test_unknown_sku_warns_and_changes_nothing() -> None:
    df = _baseline_df()
    res = apply_overrides(df, [Override(type=PROMO_UPLIFT, value=0.1, sku="ZZZ")])
    assert CODE_UNKNOWN_SCOPE in _codes(res.messages)
    assert res.frame["adjusted_forecast"].tolist() == df["forecast"].tolist()


def test_no_match_warns() -> None:
    df = _baseline_df()
    ov = Override(type=MANUAL_ADD, value=5.0, sku="A", region="South")  # A is never South
    res = apply_overrides(df, [ov])
    assert CODE_NO_MATCH in _codes(res.messages)


def test_negative_result_is_clipped_and_warns() -> None:
    df = _baseline_df()
    res = apply_overrides(df, [Override(type=MANUAL_ADD, value=-500.0, sku="A")])
    assert res.frame["adjusted_forecast"].tolist()[:2] == [0.0, 0.0]
    assert CODE_CLIPPED in _codes(res.messages)


# --- audit -------------------------------------------------------------------
def test_override_records_audit_fields() -> None:
    ov = Override(
        type=PROMO_UPLIFT, value=0.2, sku="A",
        author="trade_marketing", reason="competitor launch", timestamp="2024-01-15T10:00",
    )
    assert ov.author == "trade_marketing"
    assert ov.reason == "competitor launch"
    assert ov.type == PROMO_UPLIFT
    assert ov.sku == "A"
    assert ov.timestamp == "2024-01-15T10:00"


# --- edge cases --------------------------------------------------------------
def test_no_overrides_adjusted_equals_baseline() -> None:
    df = _baseline_df()
    out = apply_overrides(df, []).frame
    assert out["adjusted_forecast"].tolist() == out["baseline_forecast"].tolist()
    assert out["applied_overrides"].tolist() == ["", "", "", ""]


def test_empty_dataframe_does_not_crash() -> None:
    df = pd.DataFrame({"date": [], "sku": [], "forecast": []})
    res = apply_overrides(df, [Override(type=PROMO_UPLIFT, value=0.25, sku="A")])
    assert len(res.frame) == 0


def test_missing_forecast_column_raises() -> None:
    df = pd.DataFrame({"date": ["2024-01-01"], "sku": ["A"]})
    with pytest.raises(KeyError):
        apply_overrides(df, [])
