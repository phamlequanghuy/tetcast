"""Aggregation + scale protection.

Companies load RAW TRANSACTIONS (potentially millions of rows: one per
invoice/store/day). Demand-planning forecasts do NOT run on raw transactions —
they run on SKU x period (weekly/monthly) series. Aggregating first is both the
industry-correct approach and a shield against blowing up RAM/time: ~10M raw
rows collapse to tens of thousands of aggregated rows and the pipeline stays
fast.

This module:
  - ``aggregate_sales(df, ...)`` rolls a transaction frame up to
    group_cols x period (sum of quantity & value), with the period normalized to
    the start of the week/month.
  - ``aggregate_sales_from_csv(path, ...)`` reads a large CSV in CHUNKS and
    aggregates incrementally, so the whole file never sits in RAM at once. The
    result is identical to reading the whole file then aggregating (sum is
    associative).
  - ``scale_warnings(...)`` estimates dataset size and raises graded warnings
    (reusing the validator's ``ValidationMessage``) when a dataset is large
    enough that aggregation is recommended or per-SKU selection may be slow.

The aggregated output schema (date + group_cols + quantity + value) is exactly
what ``add_tet_features`` / the selector / the forecasting models consume.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml

from src.ingestion.validator import LEVEL_INFO, LEVEL_WARNING, ValidationMessage

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"
_DEFAULT_AGGREGATION_CONFIG: dict[str, Any] = {
    "default_freq": "M",
    "chunk_size": 100000,
    "large_dataset_row_threshold": 1_000_000,
    "large_selection_product_threshold": 5000,
}
_VALID_FREQS = {"W", "M"}

CODE_SCALE_OVERVIEW = "SCALE_OVERVIEW"
CODE_LARGE_DATASET = "LARGE_DATASET"
CODE_SLOW_SELECTION = "SLOW_SELECTION"


def load_aggregation_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load aggregation config with safe defaults."""
    cfg = dict(_DEFAULT_AGGREGATION_CONFIG)
    config_path = Path(path) if path is not None else _CONFIG_PATH
    try:
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            section = data.get("aggregation", {}) or {}
            for key in cfg:
                if key in section:
                    cfg[key] = section[key]
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return dict(_DEFAULT_AGGREGATION_CONFIG)
    return cfg


def _normalize_freq(freq: str) -> str:
    """Validate the aggregation frequency ("W" or "M")."""
    f = str(freq).upper()[:1]
    if f not in _VALID_FREQS:
        raise ValueError(f"freq must be one of {sorted(_VALID_FREQS)}; got {freq!r}.")
    return f


# Optional demand-driver columns carried through aggregation when the source
# file provides them. They are SUMMED, like quantity and value.
#
# Sum is deliberate, not a shortcut: summing is associative, which is the only
# reason chunked aggregation can equal single-pass aggregation. A mean would
# break that invariant (a mean of chunk means is not the overall mean), and
# that equality is what makes large files safe to process. So a `promo` column
# should carry an ADDITIVE quantity — promo units, promo spend, or a 0/1 flag
# per transaction (which sums to "number of promoted transactions this
# period"). Unit price is NOT carried here: it is derived downstream as
# value / quantity, which is already the volume-weighted average price.
OPTIONAL_DRIVER_COLUMNS: list[str] = ["promo"]


def _present_drivers(df: pd.DataFrame) -> list[str]:
    """Optional driver columns actually present in ``df``."""
    return [col for col in OPTIONAL_DRIVER_COLUMNS if col in df.columns]


def _empty_result(
    group_cols: list[str], date_col: str, drivers: Optional[list[str]] = None
) -> pd.DataFrame:
    """An empty aggregated frame with the correct schema."""
    return pd.DataFrame(
        columns=[date_col, *group_cols, "quantity", "value", *(drivers or [])]
    )


def aggregate_sales(
    df: pd.DataFrame,
    freq: Optional[str] = None,
    group_cols: Optional[list[str]] = None,
    date_col: str = "date",
    config: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """Aggregate raw transactions to group_cols x period (sum quantity & value).

    Args:
        df: Raw transaction rows (must have ``date_col``, ``quantity``, ``value``
            and every column in ``group_cols``).
        freq: "W" (weekly) or "M" (monthly). Defaults to config.
        group_cols: Grouping keys, default ``["sku"]`` (add channel/region etc.).
        date_col: Name of the date column.
        config: Optional config (else from config.yaml).

    Returns:
        A new DataFrame with ``date`` (period start), the group columns, and
        summed ``quantity`` / ``value``, sorted by group then date. The input is
        never mutated.

    Raises:
        KeyError: If a required column is missing.
        ValueError: If ``freq`` is invalid.
    """
    cfg = config or load_aggregation_config()
    freq = _normalize_freq(freq if freq is not None else cfg["default_freq"])
    group_cols = list(group_cols) if group_cols else ["sku"]

    required = [date_col, "quantity", "value", *group_cols]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s): {', '.join(missing)}.")

    drivers = _present_drivers(df)
    if len(df) == 0:
        return _empty_result(group_cols, date_col, drivers)

    work = df.copy()
    # Unparseable dates (e.g. "2021-13-45") coerce to NaT instead of raising, so a
    # few broken rows never crash aggregation. This mirrors the main pipeline's
    # policy: a row with no usable date cannot be forecast, so drop it.
    parsed = pd.to_datetime(work[date_col], format="mixed", errors="coerce")
    work = work.assign(_parsed_date=parsed)
    work = work[work["_parsed_date"].notna()]
    if len(work) == 0:
        return _empty_result(group_cols, date_col, drivers)

    period = work["_parsed_date"].dt.to_period(freq).dt.to_timestamp()
    numeric = {col: pd.to_numeric(work[col], errors="coerce") for col in drivers}
    work = work.assign(
        _period=period,
        quantity=pd.to_numeric(work["quantity"], errors="coerce"),
        value=pd.to_numeric(work["value"], errors="coerce"),
        **numeric,
    )
    aggs = {"quantity": ("quantity", "sum"), "value": ("value", "sum")}
    aggs.update({col: (col, "sum") for col in drivers})
    grouped = work.groupby(
        [*group_cols, "_period"], as_index=False, dropna=False
    ).agg(**aggs)
    grouped = grouped.rename(columns={"_period": date_col})
    cols = [date_col, *group_cols, "quantity", "value", *drivers]
    return (
        grouped[cols]
        .sort_values([*group_cols, date_col])
        .reset_index(drop=True)
    )


def aggregate_sales_from_csv(
    path: str | Path,
    freq: Optional[str] = None,
    group_cols: Optional[list[str]] = None,
    date_col: str = "date",
    chunk_size: Optional[int] = None,
    config: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """Aggregate a (large) CSV by reading it in CHUNKS — RAM-safe.

    Each chunk is aggregated, then the partial aggregates are summed across chunk
    boundaries. The result is identical to ``aggregate_sales`` on the whole file
    (sum is associative), but the full file never sits in memory at once.
    """
    cfg = config or load_aggregation_config()
    freq = _normalize_freq(freq if freq is not None else cfg["default_freq"])
    group_cols = list(group_cols) if group_cols else ["sku"]
    chunk_size = int(chunk_size) if chunk_size is not None else int(cfg["chunk_size"])

    partials: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=chunk_size):
        if len(chunk) == 0:
            continue
        partials.append(aggregate_sales(chunk, freq, group_cols, date_col, config=cfg))

    if not partials:
        return _empty_result(group_cols, date_col)

    combined = pd.concat(partials, ignore_index=True)
    drivers = _present_drivers(combined)
    # Sum partials that span chunk boundaries -> same as a single-pass aggregate.
    aggs = {"quantity": ("quantity", "sum"), "value": ("value", "sum")}
    aggs.update({col: (col, "sum") for col in drivers})
    final = combined.groupby([*group_cols, date_col], as_index=False).agg(**aggs)
    cols = [date_col, *group_cols, "quantity", "value", *drivers]
    return (
        final[cols]
        .sort_values([*group_cols, date_col])
        .reset_index(drop=True)
    )


def estimate_scale(
    df: pd.DataFrame, date_col: str = "date", sku_col: str = "sku"
) -> dict[str, int]:
    """Estimate dataset scale: number of rows, SKUs and distinct periods/dates."""
    return {
        "rows": int(len(df)),
        "skus": int(df[sku_col].nunique()) if sku_col in df.columns else 0,
        "periods": int(df[date_col].nunique()) if date_col in df.columns else 0,
    }


def scale_warnings(
    df: pd.DataFrame,
    n_candidate_models: Optional[int] = None,
    date_col: str = "date",
    sku_col: str = "sku",
    config: Optional[dict[str, Any]] = None,
) -> list[ValidationMessage]:
    """Graded scale findings: an info overview plus warnings when oversized."""
    cfg = config or load_aggregation_config()
    scale = estimate_scale(df, date_col, sku_col)
    messages: list[ValidationMessage] = [
        ValidationMessage(
            LEVEL_INFO,
            CODE_SCALE_OVERVIEW,
            f"{scale['rows']} rows, {scale['skus']} SKU(s), {scale['periods']} period(s).",
            affected=scale,
        )
    ]

    if scale["rows"] > cfg["large_dataset_row_threshold"]:
        messages.append(
            ValidationMessage(
                LEVEL_WARNING,
                CODE_LARGE_DATASET,
                f"Large dataset ({scale['rows']} rows); aggregation to SKU x period "
                "is recommended before forecasting.",
                affected=scale["rows"],
            )
        )

    if n_candidate_models is not None:
        product = scale["skus"] * int(n_candidate_models)
        if product > cfg["large_selection_product_threshold"]:
            messages.append(
                ValidationMessage(
                    LEVEL_WARNING,
                    CODE_SLOW_SELECTION,
                    f"Per-SKU selection may be slow: {scale['skus']} SKUs x "
                    f"{n_candidate_models} models = {product} backtests; reduce the "
                    "candidate models or aggregate to a coarser period.",
                    affected=product,
                )
            )
    return messages
