"""A synthetic FMCG market with a KNOWN, documented demand process.

This exists to answer the one question the unit tests never ask: does modelling
Tet as a shifting event actually forecast better than treating it as fixed
calendar seasonality? Answering that needs data where the truth is known.

THE GENERATIVE MODEL (stated openly, because the honesty of the answer depends
on it):

    quantity(day) = base * trend(day) * tet_multiplier(days_to_tet) * noise

- `base` and `trend` are per-SKU and boring on purpose.
- `tet_multiplier` is a function of DAYS TO TET, using the real Vietnamese Tet
  dates from `src.calendar.tet_lookup`. This is the crux: Tet lands on a
  different solar date every year, so the same multiplier curve falls on
  different calendar months each season. A model that assumes a fixed 12-month
  seasonal pattern must smear it; a model that works on days_to_tet should not.
- Nothing in the generator knows about the phase WINDOWS the engine uses. The
  multiplier is a smooth curve, not the engine's step function, so the engine
  cannot simply read back its own parameterisation.

WHAT THIS CAN AND CANNOT SHOW:
- CAN show that the Tet-aware mechanism recovers a shifting seasonal effect
  that fixed-seasonality modelling cannot.
- CANNOT show real-world accuracy. Demand here is synthetic; a real series has
  promotions, stockouts, competitor moves and channel politics. Any number
  produced from this file is evidence about the METHOD, not a performance claim
  to put in front of a customer.
"""

from __future__ import annotations

import datetime
import math
from typing import Optional

import numpy as np
import pandas as pd

from src.calendar.tet_lookup import get_supported_year_range, get_tet_date


def tet_multiplier(days_to_tet: float, kind: str = "regular") -> float:
    """Demand multiplier as a smooth function of distance to Tet.

    Shaped from the domain model in CLAUDE.md: a build-up over roughly six
    weeks, a sharp peak in the last fortnight, then a collapse below normal
    while the trade digests what it bought. Deliberately a CONTINUOUS curve —
    if it used the engine's own phase windows the comparison would be rigged.
    """
    d = float(days_to_tet)
    if kind == "gift":            # Tet gift boxes: enormous spike, dead otherwise
        peak, width, collapse = 12.0, 18.0, 0.05
    elif kind in ("staple", "declining"):   # year-round staple: mild Tet lift
        peak, width, collapse = 1.35, 30.0, 0.85
    else:                         # regular confectionery (incl. fast-growing)
        peak, width, collapse = 3.2, 24.0, 0.45

    if d <= 0:                    # run-up: gaussian rise into Tet
        lift = 1.0 + (peak - 1.0) * math.exp(-((d + 7.0) ** 2) / (2 * width**2))
        return lift
    # post-Tet: drop below normal, recovering over ~5 weeks
    recovery = 1.0 - (1.0 - collapse) * math.exp(-d / 18.0)
    return max(recovery, 0.02)


def _days_to_nearest_tet(date: datetime.date) -> int:
    lo, hi = get_supported_year_range()
    best = None
    for year in (date.year - 1, date.year, date.year + 1):
        if lo <= year <= hi:
            offset = (date - get_tet_date(year)).days
            if best is None or abs(offset) < abs(best):
                best = offset
    return int(best if best is not None else 0)


SKU_KINDS = {
    "CONF001": "regular",
    "CONF002": "regular",
    "GIFT001": "gift",
    "STAPLE001": "staple",
    "STAPLE002": "staple",
}

# Annual growth by kind. `regular` / `gift` / `staple` draw a modest rate, which
# is what the accuracy tier has always used and must keep using — its numbers
# are pinned. The two shapes below are additive, for asking a question the
# original catalogue cannot: a model that CANNOT EXTRAPOLATE is only exposed by
# a series whose level leaves the range it trained on. A market of flat SKUs
# flatters trees and answers nothing.
_GROWTH_BY_KIND = {
    "growth": (1.25, 1.35),        # fast-growing launch: the hardest case
    "declining": (0.78, 0.90),     # a SKU being delisted
}

# A deliberately varied catalogue for stress-testing selection decisions.
WIDE_CATALOGUE = {
    "CONF001": "regular", "CONF002": "regular", "CONF003": "regular",
    "GIFT001": "gift", "GIFT002": "gift",
    "STAPLE001": "staple", "STAPLE002": "staple", "STAPLE003": "staple",
    "GROWTH001": "growth", "GROWTH002": "growth",
    "DECLINE001": "declining", "DECLINE002": "declining",
}


def generate_market(
    start_year: int = 2017,
    end_year: int = 2025,
    seed: int = 20260803,
    covid_years: tuple[int, ...] = (2021, 2022),
    noise: float = 0.12,
    skus: Optional[dict[str, str]] = None,
) -> pd.DataFrame:
    """Daily transactions for a small FMCG catalogue.

    Args:
        start_year / end_year: inclusive span of calendar years.
        seed: fixed so the accuracy report is reproducible run to run.
        covid_years: Tet seasons given an abnormal shape, as real 2021/2022
            were — present so the exclusion feature has something real to bite
            on, and so no model gets a suspiciously clean history.
        noise: multiplicative lognormal noise level.
        skus: {sku: kind} where kind is regular / gift / staple.

    Returns:
        A raw transaction frame in the standard input schema.
    """
    rng = np.random.default_rng(seed)
    catalogue = skus or SKU_KINDS
    dates = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31", freq="D")

    rows: list[dict] = []
    for index, (sku, kind) in enumerate(catalogue.items()):
        base = {
            "regular": 400.0, "gift": 150.0, "staple": 900.0,
            "growth": 300.0, "declining": 700.0,
        }[kind]
        base *= 1.0 + 0.25 * index
        if kind in _GROWTH_BY_KIND:
            low, high = _GROWTH_BY_KIND[kind]
            growth = rng.uniform(low, high)
        else:
            growth = 1.0 + rng.uniform(0.02, 0.08)  # modest annual growth

        for date in dates:
            day = date.date()
            offset = _days_to_nearest_tet(day)
            years_in = (date - dates[0]).days / 365.25
            level = base * (growth**years_in)

            multiplier = tet_multiplier(offset, kind)
            # COVID seasons: the Tet lift is heavily suppressed.
            tet_year = day.year if offset <= 0 else day.year
            if (day + datetime.timedelta(days=-offset)).year in covid_years:
                multiplier = 1.0 + (multiplier - 1.0) * 0.25

            quantity = level * multiplier * rng.lognormal(0.0, noise) / 30.0
            if kind == "gift" and abs(offset) > 70:
                quantity = 0.0                       # gift boxes simply absent
            quantity = max(round(float(quantity)), 0)
            if quantity == 0 and kind != "gift":
                continue

            rows.append({
                "date": day.isoformat(),
                "sku": sku,
                "channel": "MT" if index % 2 == 0 else "GT",
                "region": "North" if index % 3 else "South",
                "quantity": quantity,
                "value": quantity * (10 + index),
            })

    return pd.DataFrame(rows)


def monthly_truth(raw: pd.DataFrame) -> pd.DataFrame:
    """The generated demand rolled up to SKU x month — the target to beat."""
    frame = raw.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["period"] = frame["date"].dt.to_period("M").dt.to_timestamp()
    return (
        frame.groupby(["sku", "period"], as_index=False)["quantity"]
        .sum()
        .rename(columns={"period": "date"})
        .sort_values(["sku", "date"])
        .reset_index(drop=True)
    )
