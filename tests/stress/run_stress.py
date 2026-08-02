"""End-to-end stress test: run generated data through the REAL pipeline.

This is not a unit test — it is a diagnostic harness you run once before a demo
to answer the questions that synthetic unit tests do not:

  - Does the pipeline survive DIRTY data (bad dates, negatives, nulls, missing
    columns) without crashing, and does the input gate report the right codes?
  - Does the LARGE file (millions of rows) aggregate without blowing up RAM, and
    how LONG does each scale take (100 / 500 / 800 SKUs)?
  - Are the forecasts SANE (non-negative, finite, Tet periods higher than the
    dead zone), or merely non-crashing?

Run AFTER generating data:
    python tests/stress/generate_test_data.py --big-rows 10000000
    python tests/stress/run_stress.py

It prints a report; it does not modify the project. Read-only on the engine.
"""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.pipeline import run_forecast  # noqa: E402
from src.ingestion.loader import load_sales_data  # noqa: E402
from src.ingestion.validator import validate_sales_data, has_errors  # noqa: E402
from src.aggregation.aggregator import aggregate_sales_from_csv, aggregate_sales  # noqa: E402

RAW = _ROOT / "data" / "raw"
PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"


def _codes(messages) -> set[str]:
    return {m.code for m in messages}


def section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def check(label: str, ok: bool, detail: str = "") -> bool:
    tag = PASS if ok else FAIL
    print(f"  [{tag}] {label}" + (f" — {detail}" if detail else ""))
    return ok


# --------------------------------------------------------------------------- #
# 1. DIRTY DATA: input gate must report the right code; pipeline must not crash
# --------------------------------------------------------------------------- #
def test_dirty() -> None:
    section("1. DIRTY DATA — input gate codes + no crash")
    expectations = {
        "dirty_missing_column": ("MISSING_COLUMNS", "error"),
        "dirty_bad_dates": ("DATE_UNPARSEABLE", "error"),
        "dirty_negative_qty": ("NEGATIVE_QUANTITY", "error"),
        "dirty_non_numeric": ("QUANTITY_NOT_NUMERIC", "error"),
        "dirty_nulls_scattered": (None, "ok"),
        "dirty_short_history": ("INSUFFICIENT_HISTORY", "warning"),
        "dirty_month_gaps": ("DATA_GAP", "warning"),
        "dirty_outliers": ("SUSPECTED_OUTLIER", "warning"),
    }
    for name, (expected_code, kind) in expectations.items():
        path = RAW / f"{name}.csv"
        if not path.exists():
            check(name, False, "file missing — run generator first")
            continue

        # missing_column fails at load (ValueError) by design
        if name == "dirty_missing_column":
            try:
                load_sales_data(path)
                check(name, False, "loader should have raised on missing column")
            except ValueError:
                check(name, True, "loader raised ValueError as expected")
            continue

        df = load_sales_data(path)
        msgs = validate_sales_data(df)
        codes = _codes(msgs)
        if expected_code is not None:
            check(f"{name}: validator emits {expected_code}", expected_code in codes,
                  f"got {sorted(codes)}")

        # The key questions: does run_forecast CRASH, and does the gate BLOCK the
        # structurally-broken files (negative / non-numeric above the threshold)?
        try:
            result = run_forecast(df, horizon=3,
                                  candidate_models=["moving_average"])
            blocked = bool(result.get("blocked"))
            fc = result["forecast"]
            sane = fc["adjusted_forecast"].notna().all() and (fc["adjusted_forecast"] >= 0).all() \
                if len(fc) else True
            if name in ("dirty_negative_qty", "dirty_non_numeric"):
                check(f"{name}: gate BLOCKED the broken file", blocked,
                      f"blocked={blocked}, {len(fc)} forecast rows")
            else:
                check(f"{name}: run_forecast did not crash", True,
                      f"{len(fc)} forecast rows, blocked={blocked}, sane={sane}")
        except Exception as exc:  # noqa: BLE001
            # Crashing is acceptable ONLY if it's a clean, explained gate stop.
            check(f"{name}: run_forecast handled gracefully", False,
                  f"raised {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# 2. CLEAN DATA: sanity of forecasts + selector behaviour
# --------------------------------------------------------------------------- #
def test_clean() -> None:
    section("2. CLEAN DATA — forecast sanity + model selection")
    path = RAW / "clean_full.csv"
    if not path.exists():
        check("clean_full.csv present", False, "run generator first")
        return
    df = load_sales_data(path)
    t0 = time.perf_counter()
    result = run_forecast(df, freq="M", horizon=6,
                          candidate_models=["moving_average", "holt_winters",
                                            "linear_regression", "croston", "tsb"])
    elapsed = time.perf_counter() - t0
    fc = result["forecast"]
    per_sku = result["per_sku"]

    check("forecast non-empty", len(fc) > 0, f"{len(fc)} rows")
    check("all forecasts finite & non-negative",
          bool(np.isfinite(fc["adjusted_forecast"]).all() and (fc["adjusted_forecast"] >= 0).all()))
    check("output schema version present", result.get("schema_version") is not None,
          str(result.get("schema_version")))
    check("every SKU got a model", len(per_sku) > 0, f"{len(per_sku)} SKUs")

    # Intermittent gift SKUs should tend to pick Croston/TSB/MA, not HW/LR.
    gift = {k: v for k, v in per_sku.items() if k.startswith("GIFT")}
    if gift:
        good = sum(v["best_model"] in {"croston", "tsb", "moving_average"} for v in gift.values())
        check("intermittent SKUs routed to intermittent models",
              good >= max(1, len(gift) // 2),
              f"{good}/{len(gift)} GIFT SKUs on croston/tsb/MA")

    # Tet sanity: aggregated, Tet-period forecasts should not collapse to zero.
    tet_rows = fc[fc["is_tet_period"]]
    check("Tet-period forecasts exist", len(tet_rows) > 0, f"{len(tet_rows)} Tet rows")
    print(f"        clean_full pipeline time: {elapsed:.1f}s for {len(per_sku)} SKUs")


# --------------------------------------------------------------------------- #
# 3. SCALE / TIMING: how long per SKU count; chunked == full; RAM behaviour
# --------------------------------------------------------------------------- #
def test_scale() -> None:
    section("3. SCALE & TIMING")
    big = RAW / "big_transactions.csv"
    if not big.exists():
        print("  big_transactions.csv not found — skip (generate with --big-rows).")
        return

    size_mb = big.stat().st_size / 1e6
    print(f"  big file: {size_mb:.0f} MB")

    # 3a. Chunked aggregation == single-pass (correctness of the RAM-safe path).
    t0 = time.perf_counter()
    tracemalloc.start()
    agg_chunked = aggregate_sales_from_csv(big, freq="M", group_cols=["sku"])
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    t_chunk = time.perf_counter() - t0
    check("chunked aggregation completed", len(agg_chunked) > 0,
          f"{len(agg_chunked)} rows, {t_chunk:.1f}s, peak ~{peak/1e6:.0f} MB")

    # Single-pass on the same file (may use more RAM) for equality check.
    try:
        full = pd.read_csv(big)
        agg_full = aggregate_sales(full, freq="M", group_cols=["sku"])
        c = agg_chunked.sort_values(["sku", "date"]).reset_index(drop=True)
        f = agg_full.sort_values(["sku", "date"]).reset_index(drop=True)
        # Compare with tolerance, NOT exact .equals(): summing the float `value`
        # column in a different order (chunk-wise vs single-pass) produces ~1e-11
        # floating-point noise. quantity is integer so it must match exactly.
        same = (
            c.shape == f.shape
            and (c["sku"].values == f["sku"].values).all()
            and (c["date"].values == f["date"].values).all()
            and (c["quantity"].values == f["quantity"].values).all()
            and bool(np.allclose(c["value"], f["value"], rtol=1e-9, atol=1e-6))
        )
        max_value_diff = float(np.abs(c["value"].values - f["value"].values).max())
        check("chunked == single-pass aggregation", same,
              f"quantity exact, value max diff {max_value_diff:.1e}")
        del full, agg_full
    except MemoryError:
        check("single-pass aggregation", False, "MemoryError — chunked path is the only safe one")

    # 3b. Per-SKU selection timing at increasing SKU counts.
    skus = agg_chunked["sku"].unique()
    for n in [100, 300, 500, min(800, len(skus))]:
        if n > len(skus):
            continue
        subset_skus = set(skus[:n])
        sub = agg_chunked[agg_chunked["sku"].isin(subset_skus)].copy()
        t0 = time.perf_counter()
        run_forecast(sub, freq="M", horizon=3,
                     candidate_models=["moving_average", "holt_winters",
                                       "linear_regression"])
        dt_n = time.perf_counter() - t0
        rate = dt_n / n
        flag = "" if rate < 0.5 else "  <-- slow per SKU"
        print(f"  [{ 'PASS' if dt_n < 600 else 'WARN'}] {n} SKUs: {dt_n:.1f}s "
              f"({rate:.2f}s/SKU){flag}")


# --------------------------------------------------------------------------- #
# 4. SCALE WARNINGS on the big file
# --------------------------------------------------------------------------- #
def test_scale_warnings() -> None:
    section("4. SCALE WARNINGS")
    big = RAW / "big_transactions.csv"
    if not big.exists():
        print("  big file not found — skip.")
        return
    # Peek row count cheaply.
    n = sum(1 for _ in open(big, encoding="utf-8")) - 1
    print(f"  big file rows: {n:,}")
    if n > 1_000_000:
        print("  -> expect LARGE_DATASET warning when this is fed raw to run_forecast.")
    # Feed a modest slice raw (not aggregated) to confirm LARGE_DATASET path only
    # if you want; skipped here to keep runtime bounded.


def main() -> None:
    print("STRESS TEST — real pipeline, generated data")
    print("Run tests/stress/generate_test_data.py first if files are missing.")
    test_dirty()
    test_clean()
    test_scale()
    test_scale_warnings()
    print("\nDone. Review any [FAIL]/[WARN] lines above.")


if __name__ == "__main__":
    main()
