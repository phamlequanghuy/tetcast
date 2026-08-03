"""Tests for the synthetic market the accuracy claims are measured on.

This generator is test infrastructure, but it is load-bearing test
infrastructure: every accuracy number in the README, the portfolio and
`tests/test_accuracy.py` comes out of it. Two things therefore need pinning.

1. **The default catalogue cannot drift.** Change a kind, a base level or the
   order of the random draws and every pinned accuracy figure quietly means
   something else, while the suite stays green because those tests assert
   relationships rather than absolute numbers.
2. **The shapes added for stress-testing have to be the shapes they claim.** A
   "fast-growing" SKU that does not actually grow would silently turn a hard
   test case into an easy one — and the whole point of it is to expose a model
   that cannot extrapolate.
"""

from __future__ import annotations

import pandas as pd

from tests.accuracy.generate_market import (
    SKU_KINDS,
    WIDE_CATALOGUE,
    generate_market,
    tet_multiplier,
)


def _annual_totals(raw: pd.DataFrame, sku: str) -> list[float]:
    frame = raw[raw["sku"] == sku].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    return (
        frame.set_index("date")["quantity"].resample("YE").sum().tolist()
    )


# --- 1. the pinned catalogue ----------------------------------------------------
def test_the_default_catalogue_is_exactly_what_the_accuracy_pins_assume() -> None:
    """Changing this silently redefines every published accuracy number."""
    assert SKU_KINDS == {
        "CONF001": "regular",
        "CONF002": "regular",
        "GIFT001": "gift",
        "STAPLE001": "staple",
        "STAPLE002": "staple",
    }


def test_the_default_market_is_reproducible() -> None:
    """The seed is the whole basis for comparing one measurement to another."""
    first = generate_market(2019, 2021)
    second = generate_market(2019, 2021)
    pd.testing.assert_frame_equal(first, second)


# --- 2. the stress shapes are real ----------------------------------------------
def test_a_growth_sku_leaves_the_range_it_was_trained_on() -> None:
    """The case that exposes a model which cannot extrapolate.

    Without a SKU whose level ends far above where it started, a tree looks
    fine: every test point sits inside its training range. The original
    five-SKU catalogue grows 2-8% a year, which is exactly the friendly ground
    that made Tier 3 look better than it is.
    """
    raw = generate_market(2017, 2025, skus=WIDE_CATALOGUE)
    totals = _annual_totals(raw, "GROWTH001")
    assert totals[-1] > totals[0] * 3, (
        f"GROWTH001 only went {totals[0]:.0f} -> {totals[-1]:.0f}; it is "
        "supposed to be the hard case"
    )


def test_a_declining_sku_really_declines() -> None:
    raw = generate_market(2017, 2025, skus=WIDE_CATALOGUE)
    totals = _annual_totals(raw, "DECLINE001")
    assert totals[-1] < totals[0] * 0.5


def test_the_wide_catalogue_covers_every_shape() -> None:
    assert set(WIDE_CATALOGUE.values()) == {
        "regular", "gift", "staple", "growth", "declining"
    }
    assert len(WIDE_CATALOGUE) > len(SKU_KINDS)


def test_the_new_kinds_keep_a_tet_effect() -> None:
    """A growth SKU is still an FMCG SKU: the Tet shock must survive the trend,
    or the wide catalogue would be measuring trend handling alone."""
    for kind in ("growth", "declining"):
        peak = tet_multiplier(-10, kind)
        quiet = tet_multiplier(-200, kind)
        assert peak > quiet * 1.2, f"{kind} lost its Tet lift"


def test_generating_the_wide_catalogue_does_not_change_the_default_one() -> None:
    """The two catalogues must not share state through the RNG or module data."""
    before = generate_market(2019, 2021)
    generate_market(2019, 2021, skus=WIDE_CATALOGUE)
    after = generate_market(2019, 2021)
    pd.testing.assert_frame_equal(before, after)
