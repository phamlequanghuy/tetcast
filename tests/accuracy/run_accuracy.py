"""Head-to-head: does Tet-aware forecasting actually beat Tet-blind?

The product's whole positioning is that fixed solar seasonality fails on a Tet
that moves every year. That claim appears in CLAUDE.md, the README and the
portfolio, and until now nothing measured it. This does.

THREE COMPETITORS, same data, same horizons:
  1. tet_aware  - the product (`pipeline.run_forecast`, auto-selected per SKU)
  2. tet_blind  - Holt-Winters with a fixed 12-month multiplicative season.
                  This is not a straw man: it is the standard tool, and it is
                  exactly what CLAUDE.md predicts will smear the Tet shock
                  across the wrong months.
  3. naive_ly   - same month last year. What a planner without software does.

Scored with WMAPE (the project's primary metric), reported separately for the
TET WINDOW and the rest of the year, because the Tet window is where the money
and the stock-out risk sit.

The Tet window here is derived INDEPENDENTLY of the engine (periods within a
fixed number of days of a Tet date), so the engine is not marking its own
homework.

BOTH GRANULARITIES ARE RUN, and the answer differs between them — which is the
main thing this file established:

- MONTHLY: fixed seasonality WINS. Every Tet from 2017-2025 falls between 22 Jan
  and 16 Feb, so at monthly resolution Tet is always "January or February". A
  12-month seasonal model learns that and captures most of the effect; the shift
  only redistributes demand between two months it already knows are big.
- WEEKLY: Tet-aware wins clearly. A two-to-three week shift lands in genuinely
  different WEEKS, so a fixed 52-week season smears the peak across the wrong
  ones and cannot recover.

That was a product finding, not just a test result: the default frequency was
monthly, which is exactly where the Tet advantage does not show. Session 33c
changed the default to weekly on the strength of it.

Run:  python -m tests.accuracy.run_accuracy
"""

from __future__ import annotations

import datetime
import warnings
from typing import Any

import numpy as np
import pandas as pd

from src.calendar.tet_lookup import get_supported_year_range, get_tet_date
from src.evaluation.metrics import wmape
from src.pipeline import run_forecast
from tests.accuracy.generate_market import generate_market

TET_WINDOW_DAYS = 30
TET_WINDOW_DAYS_WEEKLY = 21


def _tet_dates() -> list[datetime.date]:
    lo, hi = get_supported_year_range()
    return [get_tet_date(y) for y in range(lo, hi + 1)]


def is_tet_period(period_start: pd.Timestamp, freq: str = "M") -> bool:
    """Is this period close enough to a Tet to count as the Tet window?

    Computed from the Tet table directly rather than from engine output, so the
    comparison does not depend on the engine's own phase definitions.
    """
    start = period_start.date()
    if freq.upper().startswith("M"):
        end = (period_start + pd.offsets.MonthEnd(0)).date()
        margin = datetime.timedelta(TET_WINDOW_DAYS)
    else:
        end = (period_start + pd.Timedelta(days=6)).date()
        margin = datetime.timedelta(TET_WINDOW_DAYS_WEEKLY)
    return any(start - margin <= tet <= end + margin for tet in _tet_dates())


def is_tet_month(period_start: pd.Timestamp) -> bool:
    """Backwards-compatible monthly helper."""
    return is_tet_period(period_start, "M")


def aggregate_truth(raw: pd.DataFrame, freq: str) -> pd.DataFrame:
    """The generated demand rolled up to SKU x period — the target to beat."""
    frame = raw.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    period = "M" if freq.upper().startswith("M") else "W"
    frame["period"] = frame["date"].dt.to_period(period).dt.to_timestamp()
    return (
        frame.groupby(["sku", "period"], as_index=False)["quantity"]
        .sum()
        .rename(columns={"period": "date"})
        .sort_values(["sku", "date"])
        .reset_index(drop=True)
    )


# --- competitors --------------------------------------------------------------
def forecast_tet_aware(history: pd.DataFrame, horizon: int, freq: str = "M") -> pd.DataFrame:
    """The product under test."""
    result = run_forecast(
        history, freq=freq, horizon=horizon,
        candidate_models=["moving_average", "holt_winters", "linear_regression"],
    )
    out = result["forecast"][["date", "sku", "baseline_forecast"]].copy()
    return out.rename(columns={"baseline_forecast": "forecast"})


def forecast_tet_blind(history: pd.DataFrame, horizon: int, freq: str = "M") -> pd.DataFrame:
    """Holt-Winters with a FIXED season — the thing we claim fails.

    12 periods monthly, 52 weekly: the standard configuration a planner or an
    off-the-shelf tool would reach for.
    """
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    seasonal_periods = 12 if freq.upper().startswith("M") else 52
    pandas_freq = "MS" if freq.upper().startswith("M") else "W-MON"
    aggregated = aggregate_truth(history, freq)
    rows: list[dict] = []
    for sku, group in aggregated.groupby("sku"):
        series = group.sort_values("date")["quantity"].to_numpy(dtype=float)
        last = pd.Timestamp(group["date"].max())
        future = pd.date_range(last, periods=horizon + 1, freq=pandas_freq)[1:]

        preds: np.ndarray
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ExponentialSmoothing(
                    np.clip(series, 1e-6, None),
                    trend="add", seasonal="mul", seasonal_periods=seasonal_periods,
                    initialization_method="estimated",
                ).fit()
                preds = np.asarray(fit.forecast(horizon), dtype=float)
        except Exception:                       # noqa: BLE001 - fall back like a real tool would
            preds = np.full(horizon, float(series[-seasonal_periods:].mean()))

        for date, pred in zip(future, np.clip(preds, 0.0, None)):
            rows.append({"date": date, "sku": sku, "forecast": float(pred)})
    return pd.DataFrame(rows)


def forecast_naive_last_year(
    history: pd.DataFrame, horizon: int, freq: str = "M"
) -> pd.DataFrame:
    """Same period last year — the manual planner's method."""
    monthly = freq.upper().startswith("M")
    pandas_freq = "MS" if monthly else "W-MON"
    lookback = 12 if monthly else 52
    aggregated = aggregate_truth(history, freq)

    rows: list[dict] = []
    for sku, group in aggregated.groupby("sku"):
        indexed = group.set_index("date")["quantity"]
        last = pd.Timestamp(group["date"].max())
        future = pd.date_range(last, periods=horizon + 1, freq=pandas_freq)[1:]
        for date in future:
            prior = (
                date - pd.DateOffset(years=1) if monthly
                else date - pd.Timedelta(weeks=52)
            )
            value = indexed.get(prior)
            if value is None or not np.isfinite(value):
                value = float(indexed.iloc[-lookback:].mean())
            rows.append({"date": date, "sku": sku, "forecast": float(value)})
    return pd.DataFrame(rows)


COMPETITORS = {
    "tet_aware": forecast_tet_aware,
    "tet_blind": forecast_tet_blind,
    "naive_ly": forecast_naive_last_year,
}


# --- evaluation ---------------------------------------------------------------
def evaluate(
    raw: pd.DataFrame,
    origins: list[str],
    horizon: int = 6,
    freq: str = "M",
) -> pd.DataFrame:
    """Rolling-origin comparison across several forecast start points.

    Several origins matter: Tet lands on a different month each year, so a
    single origin could flatter or punish any method by accident.
    """
    truth = aggregate_truth(raw, freq)
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"])

    records: list[dict[str, Any]] = []
    for origin in origins:
        cutoff = pd.Timestamp(origin)
        history = raw[raw["date"] < cutoff]
        if history.empty:
            continue

        for name, fn in COMPETITORS.items():
            prediction = fn(history, horizon, freq)
            merged = prediction.merge(truth, on=["date", "sku"], how="inner")
            if merged.empty:
                continue
            merged["is_tet"] = merged["date"].map(lambda d: is_tet_period(d, freq))

            for scope, subset in (
                ("all", merged),
                ("tet", merged[merged["is_tet"]]),
                ("non_tet", merged[~merged["is_tet"]]),
            ):
                if subset.empty:
                    continue
                records.append({
                    "origin": origin,
                    "method": name,
                    "scope": scope,
                    "wmape": wmape(subset["quantity"], subset["forecast"]),
                    "periods": int(subset["date"].nunique()),
                })
    return pd.DataFrame(records)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean WMAPE per method per scope, across origins."""
    return (
        results.groupby(["method", "scope"])["wmape"].mean().unstack("scope")
        .reindex(list(COMPETITORS))
        .loc[:, ["all", "tet", "non_tet"]]
    )


def _report(raw: pd.DataFrame, origins: list[str], horizon: int, freq: str) -> None:
    label = "MONTHLY" if freq.upper().startswith("M") else "WEEKLY"
    summary = summarise(evaluate(raw, origins, horizon, freq))

    print(f"--- {label} (horizon {horizon}) ---")
    print((summary * 100).round(1).to_string())
    tet = summary["tet"]
    if tet["tet_aware"] < tet["tet_blind"]:
        gain = 1 - tet["tet_aware"] / tet["tet_blind"]
        print(f"  Tet-aware CUTS Tet-window WMAPE by {gain:.0%} vs fixed seasonality.")
    else:
        loss = tet["tet_aware"] / tet["tet_blind"] - 1
        print(f"  Tet-aware is {loss:.0%} WORSE than fixed seasonality here.")
    print()


def main() -> None:
    raw = generate_market(2017, 2025)
    origins = ["2024-01-01", "2024-07-01", "2025-01-01"]

    print("Synthetic FMCG market:", len(raw), "transactions,",
          raw["sku"].nunique(), "SKUs, 2017-2025")
    print("Rolling origins:", ", ".join(origins))
    print("Mean WMAPE, lower is better\n")

    _report(raw, origins, horizon=6, freq="M")
    _report(raw, origins, horizon=13, freq="W")

    print("READING THIS: the answer depends on granularity, and that is the")
    print("finding. Every Tet from 2017-2025 falls between 22 Jan and 16 Feb, so")
    print("at MONTHLY resolution 'the Tet month' is always January or February —")
    print("a 12-month seasonal model already captures most of it. At WEEKLY")
    print("resolution the two-to-three week shift lands in different weeks and a")
    print("fixed 52-week season cannot follow it.")
    print()
    print("The framework DEFAULTS TO WEEKLY (since session 33c) for exactly this")
    print("reason, so the shipped configuration is the one the claim holds for.")
    print()
    print("NOTE: synthetic data. Evidence the METHOD recovers a shifting Tet")
    print("effect, NOT a performance claim for a customer's real series.")


if __name__ == "__main__":
    main()
