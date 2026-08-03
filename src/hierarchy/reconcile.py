"""Hierarchical reconciliation (Tier 3): company -> region -> SKU coherence.

WHY THIS IS NOT A FORECASTER
----------------------------
Every other Tier 1-3 entry is a model with ``fit(y)/predict(horizon)`` over ONE
series. Reconciliation is not that. It operates on a SET of series with a
parent/child structure and makes them add up. Wrapping it in ``BaseForecaster``
would have produced a class whose ``fit`` could not mean anything — so the
capability lives here, as functions over a forecast frame, and the registry
entry says plainly that it is not a per-series model.

THE PROBLEM IT SOLVES
---------------------
Forecast 400 SKUs independently and the SKU numbers will not add up to the
regional number, which will not add up to the company number. Every level is
individually defensible and the set is mutually contradictory. Supply chain
plans off SKUs, finance plans off the company total, and the two disagree —
which is how a plan loses its authority in a review.

TWO DIRECTIONS, both standard:

- BOTTOM-UP (``aggregate_hierarchy``): parents are defined as the sum of their
  children. Coherent by construction. This is the default for FMCG because the
  SKU level is where the actual data lives.
- TOP-DOWN (``allocate_top_down``): a parent total — a board target, a budget,
  a capacity limit — is split across children by their historical share. This
  is the "the board says +10%, allocate it" workflow, and it is a genuine
  planning need rather than a statistical one.

``coherence_report`` grades any mismatch, so an incoherent set is reported
rather than silently averaged away.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from src.ingestion.validator import LEVEL_INFO, LEVEL_WARNING, ValidationMessage

CODE_INCOHERENT = "HIERARCHY_INCOHERENT"
CODE_COHERENT = "HIERARCHY_COHERENT"
CODE_MISSING_SHARE = "HIERARCHY_MISSING_SHARE"

# Relative tolerance when comparing a parent to the sum of its children.
DEFAULT_TOLERANCE = 1e-6

LEVEL_COLUMN = "level"
TOTAL_LABEL = "__total__"


def _check_columns(frame: pd.DataFrame, needed: Iterable[str]) -> None:
    missing = [col for col in needed if col not in frame.columns]
    if missing:
        raise KeyError(f"Missing required column(s): {', '.join(missing)}.")


def aggregate_hierarchy(
    forecast: pd.DataFrame,
    levels: Sequence[str],
    value_col: str = "forecast",
    date_col: str = "date",
) -> pd.DataFrame:
    """Bottom-up rollup: every level of ``levels``, plus the grand total.

    Args:
        forecast: Leaf-level rows (one per date x combination of ``levels``).
        levels: Hierarchy from broadest to narrowest, e.g.
            ``["region", "sku"]`` — region is the parent of sku.
        value_col: The quantity being rolled up.
        date_col: Period column; every level is aggregated within a period.

    Returns:
        A long frame with a ``level`` column naming each tier
        (``"__total__"``, then each entry of ``levels``), the level's key
        columns, the date and the summed value. Coherent by construction: a
        parent IS the sum of its children.
    """
    _check_columns(forecast, [date_col, value_col, *levels])
    if not levels:
        raise ValueError("At least one hierarchy level is required.")

    frames: list[pd.DataFrame] = []

    total = forecast.groupby(date_col, as_index=False)[value_col].sum()
    total.insert(0, LEVEL_COLUMN, TOTAL_LABEL)
    frames.append(total)

    for depth in range(1, len(levels) + 1):
        keys = list(levels[:depth])
        rolled = forecast.groupby([date_col, *keys], as_index=False)[value_col].sum()
        rolled.insert(0, LEVEL_COLUMN, levels[depth - 1])
        frames.append(rolled)

    return pd.concat(frames, ignore_index=True)


def coherence_report(
    hierarchy: pd.DataFrame,
    levels: Sequence[str],
    value_col: str = "forecast",
    date_col: str = "date",
    tolerance: float = DEFAULT_TOLERANCE,
) -> list[ValidationMessage]:
    """Check that each level sums to the one above it.

    A rollup produced by ``aggregate_hierarchy`` is coherent by construction;
    this matters for a set assembled some other way — forecasts produced
    independently per level, or a hierarchy edited by hand after the fact.
    """
    _check_columns(hierarchy, [LEVEL_COLUMN, date_col, value_col])
    messages: list[ValidationMessage] = []

    order = [TOTAL_LABEL, *levels]
    totals = {
        name: hierarchy[hierarchy[LEVEL_COLUMN] == name]
        .groupby(date_col)[value_col].sum()
        for name in order
        if (hierarchy[LEVEL_COLUMN] == name).any()
    }
    present = list(totals)

    for parent, child in zip(present, present[1:]):
        diff = (totals[child] - totals[parent]).abs()
        scale = totals[parent].abs().clip(lower=1.0)
        breached = diff[diff / scale > tolerance]
        if not breached.empty:
            worst = float((diff / scale).max())
            messages.append(
                ValidationMessage(
                    LEVEL_WARNING,
                    CODE_INCOHERENT,
                    f"Level {child!r} does not sum to {parent!r} in "
                    f"{len(breached)} period(s); worst gap {worst:.2%}. The "
                    "levels disagree, so supply-chain and finance would plan "
                    "off different numbers.",
                    affected=[str(period) for period in breached.index[:10]],
                )
            )

    if not messages:
        messages.append(
            ValidationMessage(
                LEVEL_INFO, CODE_COHERENT,
                f"All {len(present)} hierarchy level(s) reconcile within "
                f"{tolerance:.1e} relative tolerance.",
                affected=present,
            )
        )
    return messages


def historical_shares(
    history: pd.DataFrame,
    levels: Sequence[str],
    value_col: str = "quantity",
) -> pd.Series:
    """Each leaf's share of the total, from history.

    Shares come from HISTORY, never from the forecast being allocated — a
    top-down split must not be able to justify itself with the number it is
    producing.
    """
    _check_columns(history, [value_col, *levels])
    totals = history.groupby(list(levels))[value_col].sum()
    grand = float(totals.sum())
    if grand <= 0:
        # No usable history: fall back to an equal split rather than dividing
        # by zero or silently dropping leaves.
        return pd.Series(1.0 / len(totals), index=totals.index) if len(totals) else totals
    return totals / grand


def allocate_top_down(
    totals: pd.DataFrame,
    shares: pd.Series,
    levels: Sequence[str],
    value_col: str = "forecast",
    date_col: str = "date",
) -> tuple[pd.DataFrame, list[ValidationMessage]]:
    """Split a parent total across leaves by historical share.

    The planning workflow this exists for: a board target or budget arrives at
    company level and has to become SKU numbers the supply chain can act on.

    Args:
        totals: One row per period carrying the parent total.
        shares: Leaf shares, as produced by ``historical_shares``. Renormalised
            here so they always sum to 1 — an unnormalised set would silently
            lose or invent volume.
        levels: Leaf key columns, matching the index of ``shares``.

    Returns:
        ``(allocated_frame, messages)``. The allocation is coherent by
        construction: the leaves sum back to the supplied total.
    """
    _check_columns(totals, [date_col, value_col])
    messages: list[ValidationMessage] = []

    if shares.empty:
        raise ValueError("No shares supplied; cannot allocate a total.")

    total_share = float(shares.sum())
    if not np.isclose(total_share, 1.0):
        messages.append(
            ValidationMessage(
                LEVEL_WARNING, CODE_MISSING_SHARE,
                f"Historical shares summed to {total_share:.4f}, not 1. They "
                "were renormalised; check for leaves missing from history.",
                affected=round(total_share, 6),
            )
        )
        shares = shares / total_share

    rows: list[dict[str, Any]] = []
    for _, period in totals.iterrows():
        for key, share in shares.items():
            keys = key if isinstance(key, tuple) else (key,)
            rows.append({
                date_col: period[date_col],
                **dict(zip(levels, keys)),
                value_col: float(period[value_col]) * float(share),
            })

    return pd.DataFrame(rows), messages


def reconcile(
    forecast: pd.DataFrame,
    levels: Sequence[str],
    value_col: str = "forecast",
    date_col: str = "date",
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[pd.DataFrame, list[ValidationMessage]]:
    """Bottom-up reconcile a leaf-level forecast and report on coherence.

    The one call most users want: hand it the per-SKU forecast, get back every
    level of the hierarchy with parents equal to the sum of their children.
    """
    hierarchy = aggregate_hierarchy(forecast, levels, value_col, date_col)
    messages = coherence_report(hierarchy, levels, value_col, date_col, tolerance)
    return hierarchy, messages
