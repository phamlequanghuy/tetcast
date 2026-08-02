"""Input gate: validate loaded sales data and emit graded warnings.

This module is the INPUT GATE. It NEVER mutates or fixes the data; it only
reports problems as a list of ``ValidationMessage`` objects graded as
info / warning / error, following the domain rules in CLAUDE.md.

Thresholds (minimum history, COVID years, outlier z-score, ...) are read
from ``config/config.yaml`` so they stay config-driven.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml

from src.ingestion.loader import REQUIRED_COLUMNS

# --- Severity levels ---------------------------------------------------------
LEVEL_INFO: str = "info"
LEVEL_WARNING: str = "warning"
LEVEL_ERROR: str = "error"

# --- Message codes -----------------------------------------------------------
CODE_MISSING_COLUMNS: str = "MISSING_COLUMNS"
CODE_DATE_UNPARSEABLE: str = "DATE_UNPARSEABLE"
CODE_QUANTITY_NOT_NUMERIC: str = "QUANTITY_NOT_NUMERIC"
CODE_VALUE_NOT_NUMERIC: str = "VALUE_NOT_NUMERIC"
CODE_NEGATIVE_QUANTITY: str = "NEGATIVE_QUANTITY"
CODE_INSUFFICIENT_HISTORY: str = "INSUFFICIENT_HISTORY"
CODE_DATA_GAP: str = "DATA_GAP"
CODE_SUSPECTED_OUTLIER: str = "SUSPECTED_OUTLIER"
CODE_NEW_SKU_SHORT_HISTORY: str = "NEW_SKU_SHORT_HISTORY"
CODE_COVID_YEAR_DATA: str = "COVID_YEAR_DATA"
CODE_DATA_OVERVIEW: str = "DATA_OVERVIEW"

# Default thresholds, used when config/config.yaml is absent or partial.
DEFAULT_VALIDATION_CONFIG: dict[str, Any] = {
    "min_years_history": 3,
    "excluded_years": [],
    "covid_years": [2021, 2022],
    "outlier_zscore_threshold": 3.0,
    "new_sku_min_months": 6,
}

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"


@dataclass
class ValidationMessage:
    """A single graded validation finding.

    Attributes:
        level: One of ``info`` / ``warning`` / ``error``.
        code: Stable machine-readable code (one of the ``CODE_*`` constants).
        message: Human-readable English description.
        affected: Optional context (a SKU, a list of dates/months, a count).
    """

    level: str
    code: str
    message: str
    affected: Optional[Any] = None


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the validation thresholds from config/config.yaml.

    Falls back to ``DEFAULT_VALIDATION_CONFIG`` for any missing key (or if the
    file is absent or unreadable), so the validator always has a complete
    config. A malformed config must not take the input gate down with it: a
    typo in the customer's YAML should degrade to defaults, not crash the run.
    """
    config_path = Path(path) if path is not None else _DEFAULT_CONFIG_PATH
    file_validation: dict[str, Any] = {}
    try:
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            file_validation = data.get("validation", {}) or {}
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        file_validation = {}
    merged = dict(DEFAULT_VALIDATION_CONFIG)
    merged.update(file_validation)
    return merged


def validate_sales_data(
    df: pd.DataFrame, config: dict[str, Any] | None = None
) -> list[ValidationMessage]:
    """Validate sales data and return a list of graded findings.

    Does not modify ``df``. If a required column is missing the function
    returns early with a single error, since downstream checks cannot run.

    Args:
        df: The (already loaded) sales DataFrame.
        config: Optional validation-threshold dict; loaded from config.yaml
            when not supplied.

    Returns:
        A list of ``ValidationMessage`` (possibly empty of errors). Always
        ends with a ``DATA_OVERVIEW`` info message when the schema is valid.
    """
    if config is None:
        config = load_config()

    messages: list[ValidationMessage] = []

    # --- Schema (error, blocking) -------------------------------------------
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        messages.append(
            ValidationMessage(
                LEVEL_ERROR,
                CODE_MISSING_COLUMNS,
                f"Missing required column(s): {', '.join(missing)}.",
                affected=missing,
            )
        )
        return messages  # cannot run content checks without the schema

    # --- Dates (error if unparseable) ---------------------------------------
    # format="mixed" parses per-element without pandas' "could not infer
    # format" warning, while still coercing unparseable values to NaT.
    # Flag ANY NaT (whether it came from a bad string or the row never had a
    # date). This must work even when the data already passed through the
    # loader, which coerces bad dates to NaT before the validator sees them —
    # a row with no usable date cannot be forecast.
    parsed_dates = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    unparseable = parsed_dates.isna()
    if unparseable.any():
        messages.append(
            ValidationMessage(
                LEVEL_ERROR,
                CODE_DATE_UNPARSEABLE,
                f"{int(unparseable.sum())} date value(s) could not be parsed.",
                affected=df.loc[unparseable, "date"].astype(str).tolist(),
            )
        )
    valid_dates = parsed_dates.dropna()

    # --- Quantity / value types and sign (error) ----------------------------
    quantity = pd.to_numeric(df["quantity"], errors="coerce")
    qty_bad = quantity.isna() & ~df["quantity"].isna()
    if qty_bad.any():
        messages.append(
            ValidationMessage(
                LEVEL_ERROR,
                CODE_QUANTITY_NOT_NUMERIC,
                f"{int(qty_bad.sum())} quantity value(s) are not numeric.",
                affected=df.index[qty_bad].tolist(),
            )
        )
    value = pd.to_numeric(df["value"], errors="coerce")
    val_bad = value.isna() & ~df["value"].isna()
    if val_bad.any():
        messages.append(
            ValidationMessage(
                LEVEL_ERROR,
                CODE_VALUE_NOT_NUMERIC,
                f"{int(val_bad.sum())} value entries are not numeric.",
                affected=df.index[val_bad].tolist(),
            )
        )
    negative = quantity < 0
    if negative.any():
        messages.append(
            ValidationMessage(
                LEVEL_ERROR,
                CODE_NEGATIVE_QUANTITY,
                f"{int(negative.sum())} row(s) have a negative quantity.",
                affected=df.index[negative].tolist(),
            )
        )

    # --- Date-dependent warnings (only if we have usable dates) -------------
    if not valid_dates.empty:
        messages.extend(_check_history(valid_dates, config))
        messages.extend(_check_gaps(valid_dates))
        messages.extend(_check_covid_years(valid_dates, config))
        messages.extend(_check_new_skus(df, parsed_dates, config))

    # --- Outliers (warning) -------------------------------------------------
    messages.extend(_check_outliers(df, quantity, config))

    # --- Overview (info) ----------------------------------------------------
    messages.append(_overview(df, valid_dates))
    return messages


def _check_history(
    valid_dates: pd.Series, config: dict[str, Any]
) -> list[ValidationMessage]:
    """Warn when the history span is shorter than the configured minimum."""
    span_years = (valid_dates.max() - valid_dates.min()).days / 365.25
    min_years = config["min_years_history"]
    if span_years < min_years:
        return [
            ValidationMessage(
                LEVEL_WARNING,
                CODE_INSUFFICIENT_HISTORY,
                f"Only {span_years:.1f} years of history (< {min_years} "
                "required); Tet pattern reliability is low.",
                affected=round(span_years, 2),
            )
        ]
    return []


def _check_gaps(valid_dates: pd.Series) -> list[ValidationMessage]:
    """Warn when calendar months are missing between the first and last date."""
    present = set(valid_dates.dt.to_period("M"))
    expected = pd.period_range(valid_dates.min(), valid_dates.max(), freq="M")
    gaps = [str(period) for period in expected if period not in present]
    if gaps:
        return [
            ValidationMessage(
                LEVEL_WARNING,
                CODE_DATA_GAP,
                f"{len(gaps)} month(s) have no data between "
                f"{valid_dates.min().date()} and {valid_dates.max().date()}.",
                affected=gaps,
            )
        ]
    return []


def _check_covid_years(
    valid_dates: pd.Series, config: dict[str, Any]
) -> list[ValidationMessage]:
    """Warn when the data includes abnormal COVID seasons."""
    covid_years = set(config["covid_years"])
    present = sorted(set(valid_dates.dt.year) & covid_years)
    if present:
        years = ", ".join(str(year) for year in present)
        return [
            ValidationMessage(
                LEVEL_WARNING,
                CODE_COVID_YEAR_DATA,
                f"Data includes COVID year(s) {years}; consider marking them "
                "as excluded_years (heavy outliers).",
                affected=present,
            )
        ]
    return []


def _check_new_skus(
    df: pd.DataFrame, parsed_dates: pd.Series, config: dict[str, Any]
) -> list[ValidationMessage]:
    """Warn for SKUs whose history is shorter than new_sku_min_months."""
    min_months = config["new_sku_min_months"]
    frame = pd.DataFrame({"sku": df["sku"].values, "date": parsed_dates.values})
    frame = frame.dropna(subset=["date"])
    short: list[Any] = []
    for sku, group in frame.groupby("sku"):
        span_months = (group["date"].max() - group["date"].min()).days / 30.44
        if span_months < min_months:
            short.append(sku)
    if short:
        return [
            ValidationMessage(
                LEVEL_WARNING,
                CODE_NEW_SKU_SHORT_HISTORY,
                f"{len(short)} SKU(s) have less than {min_months} months of "
                "history; forecasts for them are low-confidence.",
                affected=short,
            )
        ]
    return []


_MIN_POINTS_FOR_ZSCORE = 3


def _check_outliers(
    df: pd.DataFrame, quantity: pd.Series, config: dict[str, Any]
) -> list[ValidationMessage]:
    """Warn on quantities beyond the configured z-score threshold, PER SKU.

    The z-score MUST be computed within each SKU, never across the whole file.
    FMCG catalogues mix SKUs of wildly different volume (a flagship selling
    100,000 units/month next to a niche SKU selling 50). Pooling them makes the
    high-volume SKU look like an outlier on every single row, while a genuine
    spike inside a low-volume SKU disappears into the pooled standard
    deviation — the check would be both noisy and blind at the same time.

    SKUs with fewer than three usable points, or with zero variance, are
    skipped: there is nothing meaningful to measure.
    """
    threshold = config["outlier_zscore_threshold"]
    clean = quantity.dropna()
    if clean.empty:
        return []

    skus = df["sku"].reindex(clean.index)
    outlier_idx: list[Any] = []
    affected_skus: list[Any] = []
    for sku, group in clean.groupby(skus):
        if len(group) < _MIN_POINTS_FOR_ZSCORE:
            continue
        std = group.std(ddof=0)
        if std == 0:
            continue
        zscores = (group - group.mean()) / std
        hits = group.index[zscores.abs() > threshold].tolist()
        if hits:
            outlier_idx.extend(hits)
            affected_skus.append(sku)

    if outlier_idx:
        return [
            ValidationMessage(
                LEVEL_WARNING,
                CODE_SUSPECTED_OUTLIER,
                f"{len(outlier_idx)} quantity value(s) across "
                f"{len(affected_skus)} SKU(s) exceed {threshold} standard "
                "deviations within their own SKU; possible outliers.",
                affected=sorted(outlier_idx),
            )
        ]
    return []


def _overview(df: pd.DataFrame, valid_dates: pd.Series) -> ValidationMessage:
    """Build the data-overview info message."""
    if valid_dates.empty:
        date_range = "no valid dates"
    else:
        date_range = f"{valid_dates.min().date()} to {valid_dates.max().date()}"
    n_sku = int(df["sku"].nunique())
    overview = {
        "rows": int(len(df)),
        "skus": n_sku,
        "date_range": date_range,
    }
    return ValidationMessage(
        LEVEL_INFO,
        CODE_DATA_OVERVIEW,
        f"{len(df)} rows, {n_sku} SKU(s), date range {date_range}.",
        affected=overview,
    )


def has_errors(messages: list[ValidationMessage]) -> bool:
    """Return True if any message is at error level."""
    return any(msg.level == LEVEL_ERROR for msg in messages)


def messages_with_code(
    messages: list[ValidationMessage], code: str
) -> list[ValidationMessage]:
    """Return all messages matching a given code."""
    return [msg for msg in messages if msg.code == code]
