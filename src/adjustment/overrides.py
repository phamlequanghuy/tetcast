"""Business overrides — manual adjustments and promo uplift on the baseline.

This is the user-retention step. The model forecasts from the past; the planner
knows things the model cannot (an upcoming promo, a price hike, a competitor, a
board target). Without a way to apply that knowledge planners lose trust and go
back to Excel. Overrides turn the tool from an oracle into an assistant: the
model gives an objective baseline, the human layers judgement on top.

CORE PRINCIPLE — keep BOTH, separate: every result carries
``baseline_forecast`` (the untouched model output) AND ``adjusted_forecast``
(after overrides). The baseline is NEVER overwritten, so later we can compare
model vs planner vs actual and learn whose call was right.

Override types:
  - ``promo_uplift``  : multiply by (1 + value), e.g. value 0.25 = +25%.
  - ``manual_add``    : add an absolute delta (can be negative).
  - ``manual_set``    : set an absolute target value.

Each override is scoped (any of sku / channel / region / date range) and only
touches rows inside its scope. Multiple overrides are applied in a DETERMINISTIC
order: all ``promo_uplift`` first, then ``manual_add``, then ``manual_set``
(within a type, in list order). So an uplift scales the baseline and a later
manual_set can pin an absolute number on top.

Safety: the adjusted forecast is clipped to be non-negative, and graded warnings
(mirroring the validator's message shape) are raised — but NOT blocked — for
unusually large uplifts (beyond config thresholds), overrides that match no rows
(e.g. an unknown SKU or a date range outside the horizon), and values clipped at
zero. Planners may do these deliberately; we report, we do not refuse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml

# Override type constants.
PROMO_UPLIFT = "promo_uplift"
MANUAL_ADD = "manual_add"
MANUAL_SET = "manual_set"
_TYPE_ORDER = {PROMO_UPLIFT: 0, MANUAL_ADD: 1, MANUAL_SET: 2}

# Message levels / codes.
LEVEL_INFO = "info"
LEVEL_WARNING = "warning"
CODE_LARGE_OVERRIDE = "LARGE_OVERRIDE"
CODE_NO_MATCH = "OVERRIDE_NO_MATCH"
CODE_UNKNOWN_SCOPE = "OVERRIDE_UNKNOWN_SCOPE"
CODE_DATE_OUT_OF_RANGE = "OVERRIDE_DATE_OUT_OF_RANGE"
CODE_CLIPPED = "OVERRIDE_CLIPPED"

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"
_DEFAULT_ADJUSTMENT_CONFIG = {"max_uplift": 2.0, "min_uplift": -0.8}

_BASELINE_COL = "baseline_forecast"
_ADJUSTED_COL = "adjusted_forecast"
_APPLIED_COL = "applied_overrides"


def load_adjustment_config(path: str | Path | None = None) -> dict[str, float]:
    """Load override-warning thresholds from config, with safe defaults."""
    cfg = dict(_DEFAULT_ADJUSTMENT_CONFIG)
    config_path = Path(path) if path is not None else _CONFIG_PATH
    try:
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            section = data.get("adjustment", {}) or {}
            for key in cfg:
                if key in section:
                    cfg[key] = float(section[key])
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return dict(_DEFAULT_ADJUSTMENT_CONFIG)
    return cfg


@dataclass
class OverrideMessage:
    """A graded override finding (mirrors the validator's ValidationMessage)."""

    level: str
    code: str
    message: str
    affected: Optional[Any] = None


@dataclass
class Override:
    """A transparent, auditable business override.

    Attributes:
        type: ``promo_uplift`` / ``manual_add`` / ``manual_set``.
        value: uplift fraction (promo_uplift), delta (manual_add) or target
            (manual_set).
        sku / channel / region: optional scope filters (None = any).
        date_start / date_end: optional inclusive date-range scope.
        author / reason / timestamp: audit trail.
        label: optional identifier used in the ``applied_overrides`` column.
    """

    type: str
    value: float
    sku: Optional[str] = None
    channel: Optional[str] = None
    region: Optional[str] = None
    date_start: Optional[Any] = None
    date_end: Optional[Any] = None
    author: str = "unknown"
    reason: str = ""
    timestamp: Optional[str] = None
    label: Optional[str] = None

    def identifier(self, index: int) -> str:
        """A stable label for tracking which override touched which row."""
        return self.label if self.label else f"{self.type}#{index}"


@dataclass
class OverrideResult:
    """Result of applying overrides: the frame plus graded messages."""

    frame: pd.DataFrame
    messages: list[OverrideMessage] = field(default_factory=list)


def _scope_mask(
    df: pd.DataFrame, dates: Optional[pd.Series], override: Override
) -> np.ndarray:
    """Boolean mask of rows inside an override's scope (AND of all filters)."""
    mask = np.ones(len(df), dtype=bool)
    for col, value in (("sku", override.sku), ("channel", override.channel), ("region", override.region)):
        if value is not None:
            if col not in df.columns:
                return np.zeros(len(df), dtype=bool)  # cannot match a missing column
            mask &= (df[col] == value).to_numpy()
    if override.date_start is not None and dates is not None:
        mask &= (dates >= pd.Timestamp(override.date_start)).to_numpy()
    if override.date_end is not None and dates is not None:
        mask &= (dates <= pd.Timestamp(override.date_end)).to_numpy()
    return mask


def _scope_warnings(
    df: pd.DataFrame, dates: Optional[pd.Series], override: Override
) -> list[OverrideMessage]:
    """Warn on scope values that cannot exist in the data."""
    messages: list[OverrideMessage] = []
    for col, value in (("sku", override.sku), ("channel", override.channel), ("region", override.region)):
        if value is None:
            continue
        if col not in df.columns or value not in set(df[col].unique()):
            messages.append(
                OverrideMessage(
                    LEVEL_WARNING,
                    CODE_UNKNOWN_SCOPE,
                    f"Override targets {col}={value!r}, which is not present in the data.",
                    affected={col: value},
                )
            )
    if dates is not None and (override.date_start is not None or override.date_end is not None):
        lo = pd.Timestamp(override.date_start) if override.date_start is not None else dates.min()
        hi = pd.Timestamp(override.date_end) if override.date_end is not None else dates.max()
        if hi < dates.min() or lo > dates.max():
            messages.append(
                OverrideMessage(
                    LEVEL_WARNING,
                    CODE_DATE_OUT_OF_RANGE,
                    f"Override date range {lo.date()}..{hi.date()} is outside the "
                    f"forecast horizon {dates.min().date()}..{dates.max().date()}.",
                    affected={"date_start": str(override.date_start), "date_end": str(override.date_end)},
                )
            )
    return messages


def apply_overrides(
    baseline_df: pd.DataFrame,
    overrides: list[Override],
    forecast_col: str = "forecast",
    config: Optional[dict[str, float]] = None,
) -> OverrideResult:
    """Apply business overrides on top of a baseline forecast.

    Args:
        baseline_df: Rows with the baseline forecast (column ``forecast_col``)
            and any scope columns (``date`` / ``sku`` / ``channel`` / ``region``).
        overrides: The overrides to apply (see ordering note in the module doc).
        forecast_col: Name of the baseline forecast column.
        config: Optional warning-threshold config (else from config.yaml).

    Returns:
        An ``OverrideResult`` whose ``frame`` is a COPY of ``baseline_df`` with
        ``baseline_forecast`` (untouched), ``adjusted_forecast`` (clipped >= 0)
        and ``applied_overrides`` columns added, plus graded ``messages``. The
        input is never mutated.

    Raises:
        KeyError: If ``forecast_col`` is not a column in ``baseline_df``.
    """
    if forecast_col not in baseline_df.columns:
        raise KeyError(f"Forecast column {forecast_col!r} not found.")
    cfg = config or load_adjustment_config()

    result = baseline_df.copy()
    baseline = result[forecast_col].to_numpy(dtype=float)
    adjusted = baseline.copy()
    applied: list[list[str]] = [[] for _ in range(len(result))]
    messages: list[OverrideMessage] = []

    dates = (
        pd.to_datetime(result["date"], format="mixed") if "date" in result.columns else None
    )

    # Deterministic order: uplift -> add -> set; stable within a type.
    ordered = sorted(enumerate(overrides), key=lambda item: _TYPE_ORDER.get(item[1].type, 99))

    for index, override in ordered:
        scope_msgs = _scope_warnings(result, dates, override)
        messages.extend(scope_msgs)

        mask = _scope_mask(result, dates, override)
        if not mask.any():
            if not scope_msgs:
                messages.append(
                    OverrideMessage(
                        LEVEL_WARNING, CODE_NO_MATCH,
                        f"Override {override.identifier(index)!r} matched no rows.",
                        affected=override.identifier(index),
                    )
                )
            continue

        if override.type == PROMO_UPLIFT and (
            override.value > cfg["max_uplift"] or override.value < cfg["min_uplift"]
        ):
            messages.append(
                OverrideMessage(
                    LEVEL_WARNING, CODE_LARGE_OVERRIDE,
                    f"Unusually large promo uplift {override.value:+.0%} by "
                    f"{override.author!r} (applied anyway).",
                    affected=override.identifier(index),
                )
            )

        idx = np.flatnonzero(mask)
        if override.type == PROMO_UPLIFT:
            adjusted[idx] = adjusted[idx] * (1.0 + override.value)
        elif override.type == MANUAL_ADD:
            adjusted[idx] = adjusted[idx] + override.value
        elif override.type == MANUAL_SET:
            adjusted[idx] = override.value
        else:
            messages.append(
                OverrideMessage(
                    LEVEL_WARNING, CODE_UNKNOWN_SCOPE,
                    f"Unknown override type {override.type!r}; skipped.",
                    affected=override.identifier(index),
                )
            )
            continue

        label = override.identifier(index)
        for row in idx:
            applied[row].append(label)

    # Non-negative safety.
    negative = adjusted < 0
    if negative.any():
        messages.append(
            OverrideMessage(
                LEVEL_WARNING, CODE_CLIPPED,
                f"{int(negative.sum())} adjusted value(s) were negative and clipped to 0.",
                affected=np.flatnonzero(negative).tolist(),
            )
        )
    adjusted = np.clip(adjusted, 0.0, None)

    result[_BASELINE_COL] = baseline
    result[_ADJUSTED_COL] = adjusted
    result[_APPLIED_COL] = ["; ".join(items) for items in applied]
    return OverrideResult(frame=result, messages=messages)
