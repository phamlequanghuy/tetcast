"""Synthetic FMCG sales-data generator for end-to-end stress testing.

Produces multiple datasets that exercise the whole pipeline the way real
company data would: clean multi-year data with a genuine Tet shock, dirty data
that should trip specific validator codes, intermittent SKUs, and a large
raw-transaction file for scale/performance testing.

Schema matches data/templates/sales_input_template.csv exactly:
    date, sku, channel, region, quantity, value

All files are written under data/raw/ (git-ignored). Nothing is pushed.

Run:
    python tests/stress/generate_test_data.py            # standard set
    python tests/stress/generate_test_data.py --big-rows 10000000   # + 10M-row file
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

# Import the project's own Tet table so generated data aligns with the engine.
import sys

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
from src.calendar.tet_lookup import get_tet_date  # noqa: E402

OUT_DIR = _ROOT / "data" / "raw"
CHANNELS = ["MT", "GT", "Online"]      # modern trade, general trade, online
REGIONS = ["North", "Central", "South"]
RNG = np.random.default_rng(42)


def _tet_multiplier(day: dt.date) -> float:
    """A realistic Tet demand shock as a function of distance to Tet day.

    Pre-Tet buildup (rising), a sharp peak in the last ~2 weeks, then a
    post-Tet 'dead zone' collapse below baseline. Returns a multiplier on the
    baseline daily demand.
    """
    tet = get_tet_date(day.year if day.month < 6 else day.year + 1)
    delta = (tet - day).days  # >0 before Tet, <0 after
    if 14 < delta <= 42:
        return 1.0 + 1.4 * (42 - delta) / 28.0          # buildup 1.0 -> 2.4
    if 0 <= delta <= 14:
        return 2.4 + 1.6 * (14 - delta) / 14.0           # peak up to ~4.0
    if -10 <= delta < 0:
        return 0.25                                       # dead zone
    if -21 <= delta < -10:
        return 0.55
    return 1.0


def _daily_rows(skus, start, end, base_by_sku, price_by_sku, season_amp=0.15):
    """Generate one row per (sku, channel, region, day) — transaction-like."""
    days = pd.date_range(start, end, freq="D")
    records = []
    for sku in skus:
        base = base_by_sku[sku]
        price = price_by_sku[sku]
        for day in days:
            d = day.date()
            month_season = 1.0 + season_amp * np.sin(2 * np.pi * d.month / 12.0)
            mult = _tet_multiplier(d) * month_season
            for ch in CHANNELS:
                for rg in REGIONS:
                    lam = base * mult * RNG.uniform(0.6, 1.4) / (len(CHANNELS) * len(REGIONS))
                    qty = int(RNG.poisson(max(lam, 0.01)))
                    if qty == 0 and RNG.random() < 0.7:
                        continue  # most store-days have no sale of a given SKU
                    records.append((d, sku, ch, rg, qty, round(qty * price, 2)))
    df = pd.DataFrame(records, columns=["date", "sku", "channel", "region", "quantity", "value"])
    return df


def gen_clean(n_skus=12, years=4) -> pd.DataFrame:
    """Clean multi-year data with a real Tet shock — the happy path."""
    end = dt.date(2025, 12, 31)
    start = dt.date(end.year - years, 1, 1)
    skus = [f"SKU{i:03d}" for i in range(n_skus)]
    base_by_sku = {s: RNG.uniform(20, 120) for s in skus}
    price_by_sku = {s: round(RNG.uniform(5, 50), 2) for s in skus}
    return _daily_rows(skus, start, end, base_by_sku, price_by_sku)


def gen_intermittent(n_skus=6, years=4) -> pd.DataFrame:
    """Slow-moving / intermittent SKUs (gift packs sold in bursts)."""
    end = dt.date(2025, 12, 31)
    start = dt.date(end.year - years, 1, 1)
    days = pd.date_range(start, end, freq="D")
    skus = [f"GIFT{i:02d}" for i in range(n_skus)]
    price_by_sku = {s: round(RNG.uniform(80, 300), 2) for s in skus}
    records = []
    for sku in skus:
        for day in days:
            d = day.date()
            # mostly zero; bursts concentrated near Tet
            mult = _tet_multiplier(d)
            p_sale = 0.02 + (0.25 if mult > 1.5 else 0.0)
            if RNG.random() < p_sale:
                qty = int(RNG.integers(1, 8) * max(1, round(mult)))
                records.append((d, sku, "GT", RNG.choice(REGIONS), qty,
                                round(qty * price_by_sku[sku], 2)))
    return pd.DataFrame(records, columns=["date", "sku", "channel", "region", "quantity", "value"])


def gen_obsolescence(years=4) -> pd.DataFrame:
    """A SKU that sells then dies (tests TSB decay path through the pipeline)."""
    end = dt.date(2025, 12, 31)
    start = dt.date(end.year - years, 1, 1)
    cutoff = dt.date(2024, 6, 1)  # stops selling mid-2024
    days = pd.date_range(start, end, freq="D")
    records = []
    price = 19.9
    for day in days:
        d = day.date()
        if d >= cutoff:
            continue
        if RNG.random() < 0.15:
            qty = int(RNG.integers(1, 5))
            records.append((d, "DEADSKU01", "MT", "South", qty, round(qty * price, 2)))
    return pd.DataFrame(records, columns=["date", "sku", "channel", "region", "quantity", "value"])


def dirty_variants(clean: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Derive several dirty datasets, each targeting specific validator codes."""
    out: dict[str, pd.DataFrame] = {}

    # 1) Missing a required column -> MISSING_COLUMNS (error)
    out["missing_column"] = clean.drop(columns=["region"]).copy()

    # 2) Unparseable dates -> DATE_UNPARSEABLE (error)
    d = clean.copy()
    idx = RNG.choice(d.index, size=min(50, len(d)), replace=False)
    d.loc[idx, "date"] = "not-a-date"
    out["bad_dates"] = d

    # 3) Negative quantities -> NEGATIVE_QUANTITY (error). Inject ~5% of rows so
    #    the ratio is clearly above the gate's block threshold (whole-file problem).
    d = clean.copy()
    idx = RNG.choice(d.index, size=max(int(len(d) * 0.05), 1), replace=False)
    d.loc[idx, "quantity"] = -5
    out["negative_qty"] = d

    # 4) Non-numeric quantity/value -> QUANTITY_NOT_NUMERIC / VALUE_NOT_NUMERIC.
    #    Also ~5% so the ingestion gate BLOCKS (structurally broken file).
    d = clean.copy()
    d["quantity"] = d["quantity"].astype(object)
    d["value"] = d["value"].astype(object)
    idx = RNG.choice(d.index, size=max(int(len(d) * 0.05), 1), replace=False)
    d.loc[idx, "quantity"] = "many"
    d.loc[idx, "value"] = "lots"
    out["non_numeric"] = d

    # 5) Nulls scattered (quantity/value NaN) -> exercises NaN handling, not errors
    d = clean.copy()
    for col in ("quantity", "value"):
        idx = RNG.choice(d.index, size=min(80, len(d)), replace=False)
        d.loc[idx, col] = np.nan
    out["nulls_scattered"] = d

    # 6) Short history (<3 years) -> INSUFFICIENT_HISTORY (warning)
    cut = pd.Timestamp("2024-06-01")
    out["short_history"] = clean[pd.to_datetime(clean["date"], errors="coerce") >= cut].copy()

    # 7) Month gaps -> DATA_GAP (warning). Drop all rows in a few months.
    d = clean.copy()
    dd = pd.to_datetime(d["date"], errors="coerce")
    drop_mask = dd.dt.to_period("M").astype(str).isin(["2023-07", "2023-08", "2024-03"])
    out["month_gaps"] = d[~drop_mask].copy()

    # 8) Extreme outliers -> SUSPECTED_OUTLIER (warning)
    d = clean.copy()
    idx = RNG.choice(d.index, size=5, replace=False)
    d.loc[idx, "quantity"] = 999999
    out["outliers"] = d

    return out


def write(df: pd.DataFrame, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def gen_big(rows_target: int) -> Path:
    """Stream-write a large raw-transaction file ~rows_target rows.

    Many SKUs x channels x regions x days. Written incrementally so the
    generator itself never holds the whole frame in RAM.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "big_transactions.csv"
    n_skus = 800
    skus = [f"BIG{i:04d}" for i in range(n_skus)]
    price_by_sku = {s: round(RNG.uniform(5, 60), 2) for s in skus}
    base_by_sku = {s: RNG.uniform(10, 80) for s in skus}
    start = dt.date(2022, 1, 1)
    end = dt.date(2025, 12, 31)
    days = pd.date_range(start, end, freq="D")

    written = 0
    header = True
    with open(path, "w", newline="", encoding="utf-8") as fh:
        for day in days:
            d = day.date()
            mult = _tet_multiplier(d)
            recs = []
            for sku in skus:
                lam = base_by_sku[sku] * mult
                for ch in CHANNELS:
                    for rg in REGIONS:
                        q = int(RNG.poisson(max(lam / 9.0, 0.05)))
                        if q == 0:
                            continue
                        recs.append((d, sku, ch, rg, q, round(q * price_by_sku[sku], 2)))
            if recs:
                chunk = pd.DataFrame(recs, columns=["date", "sku", "channel", "region", "quantity", "value"])
                chunk.to_csv(fh, header=header, index=False)
                header = False
                written += len(chunk)
            if written >= rows_target:
                break
    return path, written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--big-rows", type=int, default=0,
                        help="Also generate a large transaction file with ~this many rows.")
    args = parser.parse_args()

    print("Generating standard datasets under data/raw/ ...")
    clean = gen_clean()
    # Combine clean + intermittent + obsolescence into one realistic 'full' file.
    full = pd.concat([clean, gen_intermittent(), gen_obsolescence()], ignore_index=True)
    print(f"  clean_full: {len(full):,} rows, {full['sku'].nunique()} SKUs -> {write(full, 'clean_full')}")
    print(f"  clean_small (12 SKU): {len(clean):,} rows -> {write(clean, 'clean_small')}")

    for name, df in dirty_variants(clean).items():
        print(f"  dirty/{name}: {len(df):,} rows -> {write(df, 'dirty_' + name)}")

    if args.big_rows > 0:
        print(f"Generating big transaction file (~{args.big_rows:,} rows). This can take a while ...")
        path, written = gen_big(args.big_rows)
        size_mb = path.stat().st_size / 1e6
        print(f"  big_transactions: {written:,} rows, {size_mb:.0f} MB -> {path}")

    print("Done.")


if __name__ == "__main__":
    main()
