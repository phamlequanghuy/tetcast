"""End-to-end tests for the orchestration pipeline (the logic the UI calls)."""

import numpy as np
import pandas as pd

from src.adjustment.overrides import PROMO_UPLIFT, Override
from src.pipeline import run_forecast

_FAST_CANDIDATES = ["moving_average", "croston", "holt_winters"]
_EXPECTED_COLUMNS = [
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


def _raw(months: int = 40, start: str = "2016-01-01") -> pd.DataFrame:
    """Synthetic raw transactions: one trend SKU + one intermittent SKU."""
    dates = pd.date_range(start, periods=months, freq="MS")
    rows = []
    for i, d in enumerate(dates):
        rows.append(
            {"date": d, "sku": "TREND", "channel": "MT", "region": "North",
             "quantity": 100.0 + 3.0 * i, "value": (100.0 + 3.0 * i) * 10}
        )
        q = 20.0 if i % 4 == 0 else 0.0
        rows.append(
            {"date": d, "sku": "INT", "channel": "GT", "region": "South",
             "quantity": q, "value": q * 10}
        )
    return pd.DataFrame(rows)


# --- end-to-end + schema -----------------------------------------------------
def test_run_forecast_produces_output_schema() -> None:
    res = run_forecast(_raw(), freq="M", horizon=3, candidate_models=_FAST_CANDIDATES)
    fc = res["forecast"]
    assert list(fc.columns) == _EXPECTED_COLUMNS  # literal output-gate schema
    assert len(fc) == 2 * 3  # 2 SKUs x horizon 3
    assert fc["baseline_forecast"].notna().all()
    assert (fc["baseline_forecast"] >= 0).all()
    assert set(fc["sku"]) == {"TREND", "INT"}
    assert set(res["per_sku"].keys()) == {"TREND", "INT"}
    assert res["schema_version"] == "1.0.0"
    assert isinstance(res["warnings"], list)


def test_no_overrides_adjusted_equals_baseline() -> None:
    res = run_forecast(_raw(), freq="M", horizon=3, candidate_models=_FAST_CANDIDATES)
    fc = res["forecast"]
    assert fc["adjusted_forecast"].tolist() == fc["baseline_forecast"].tolist()


def test_best_model_is_from_candidates_and_not_prophet() -> None:
    res = run_forecast(_raw(), freq="M", horizon=3, candidate_models=_FAST_CANDIDATES)
    for info in res["per_sku"].values():
        assert info["best_model"] in _FAST_CANDIDATES
        assert info["best_model"] != "prophet"


# --- overrides through the pipeline ------------------------------------------
def test_override_applied_through_pipeline() -> None:
    ov = Override(type=PROMO_UPLIFT, value=0.5, sku="TREND", author="trade")
    res = run_forecast(
        _raw(), freq="M", horizon=3, candidate_models=_FAST_CANDIDATES, overrides=[ov]
    )
    fc = res["forecast"]
    trend = fc[fc["sku"] == "TREND"]
    intermittent = fc[fc["sku"] == "INT"]
    # TREND uplifted +50%, INT untouched.
    assert np.allclose(trend["adjusted_forecast"], trend["baseline_forecast"] * 1.5)
    assert np.allclose(intermittent["adjusted_forecast"], intermittent["baseline_forecast"])


# --- warnings surfaced -------------------------------------------------------
def test_insufficient_history_warning_surfaces() -> None:
    res = run_forecast(
        _raw(months=18), freq="M", horizon=3, candidate_models=_FAST_CANDIDATES
    )
    codes = {m.code for m in res["warnings"]}
    assert "INSUFFICIENT_HISTORY" in codes


# --- grouping by channel adds the scope column -------------------------------
def test_group_by_channel_adds_channel_column() -> None:
    res = run_forecast(
        _raw(), freq="M", horizon=3, group_cols=["sku", "channel"],
        candidate_models=_FAST_CANDIDATES,
    )
    assert "channel" in res["forecast"].columns
    assert list(res["forecast"].columns)[:3] == ["date", "sku", "channel"]


# --- progress callback (for the UI progress bar) -----------------------------
def test_progress_callback_called_once_per_sku() -> None:
    calls: list = []
    res = run_forecast(
        _raw(), freq="M", horizon=3, candidate_models=_FAST_CANDIDATES,
        progress_callback=lambda done, total: calls.append((done, total)),
    )
    n_sku = len(res["per_sku"])  # 2 SKUs (TREND, INT)
    assert n_sku == 2
    assert len(calls) == n_sku  # one call per SKU
    assert [c[0] for c in calls] == [1, 2]  # monotonically increasing
    assert all(c[1] == n_sku for c in calls)  # total is constant


def test_no_progress_callback_is_backward_compatible() -> None:
    res = run_forecast(_raw(), freq="M", horizon=3, candidate_models=_FAST_CANDIDATES)
    assert len(res["forecast"]) > 0  # no callback -> still works exactly as before
