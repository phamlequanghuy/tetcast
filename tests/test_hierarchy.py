"""Tests for hierarchical reconciliation (Tier 3).

The point of reconciliation is that the levels AGREE. So the tests are mostly
about coherence: parents equal the sum of their children, an allocation adds
back to the total it came from, and a set that does NOT reconcile is reported
rather than quietly tolerated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.hierarchy.reconcile import (
    CODE_COHERENT,
    CODE_INCOHERENT,
    CODE_MISSING_SHARE,
    LEVEL_COLUMN,
    TOTAL_LABEL,
    aggregate_hierarchy,
    allocate_top_down,
    coherence_report,
    historical_shares,
    reconcile,
)
from src.ingestion.validator import messages_with_code

LEVELS = ["region", "sku"]


def _forecast() -> pd.DataFrame:
    """Two regions, two SKUs each, three periods."""
    rows = []
    for period in pd.date_range("2026-01-01", periods=3, freq="MS"):
        for region, sku, value in [
            ("North", "A", 100.0), ("North", "B", 50.0),
            ("South", "C", 30.0), ("South", "D", 20.0),
        ]:
            rows.append({"date": period, "region": region, "sku": sku,
                         "forecast": value})
    return pd.DataFrame(rows)


def _history() -> pd.DataFrame:
    rows = []
    for region, sku, qty in [
        ("North", "A", 600.0), ("North", "B", 300.0),
        ("South", "C", 60.0), ("South", "D", 40.0),
    ]:
        rows.append({"region": region, "sku": sku, "quantity": qty})
    return pd.DataFrame(rows)


# --- bottom-up rollup ----------------------------------------------------------
def test_rollup_produces_every_level_plus_the_total() -> None:
    hierarchy = aggregate_hierarchy(_forecast(), LEVELS)
    assert set(hierarchy[LEVEL_COLUMN]) == {TOTAL_LABEL, "region", "sku"}


def test_parents_equal_the_sum_of_their_children() -> None:
    """Coherence by construction — the whole reason bottom-up is the default."""
    hierarchy = aggregate_hierarchy(_forecast(), LEVELS)

    for level in (TOTAL_LABEL, "region", "sku"):
        per_period = (
            hierarchy[hierarchy[LEVEL_COLUMN] == level]
            .groupby("date")["forecast"].sum()
        )
        assert np.allclose(per_period.to_numpy(), 200.0), (
            f"level {level} does not total 200 per period"
        )


def test_region_totals_are_correct() -> None:
    hierarchy = aggregate_hierarchy(_forecast(), LEVELS)
    regions = hierarchy[hierarchy[LEVEL_COLUMN] == "region"]
    first = regions[regions["date"] == regions["date"].min()].set_index("region")
    assert first.loc["North", "forecast"] == pytest.approx(150.0)
    assert first.loc["South", "forecast"] == pytest.approx(50.0)


def test_reconcile_returns_a_coherent_hierarchy_and_says_so() -> None:
    hierarchy, messages = reconcile(_forecast(), LEVELS)
    assert not hierarchy.empty
    assert messages_with_code(messages, CODE_COHERENT)
    assert not messages_with_code(messages, CODE_INCOHERENT)


def test_missing_column_raises() -> None:
    with pytest.raises(KeyError):
        aggregate_hierarchy(_forecast().drop(columns=["region"]), LEVELS)


def test_empty_levels_raises() -> None:
    with pytest.raises(ValueError):
        aggregate_hierarchy(_forecast(), [])


# --- incoherence is REPORTED, not tolerated ------------------------------------
def test_an_incoherent_set_is_flagged() -> None:
    """The case that matters: levels forecast independently and disagreeing.

    Supply chain plans off SKUs, finance off the company total. If those two
    numbers differ and nothing says so, the plan loses its authority the first
    time somebody checks.
    """
    hierarchy = aggregate_hierarchy(_forecast(), LEVELS)
    tampered = hierarchy.copy()
    mask = tampered[LEVEL_COLUMN] == TOTAL_LABEL
    tampered.loc[mask, "forecast"] = tampered.loc[mask, "forecast"] * 1.5

    warnings = messages_with_code(
        coherence_report(tampered, LEVELS), CODE_INCOHERENT
    )
    assert warnings
    assert "does not sum" in warnings[0].message


def test_tiny_float_noise_is_not_reported_as_incoherence() -> None:
    hierarchy = aggregate_hierarchy(_forecast(), LEVELS)
    jittered = hierarchy.copy()
    mask = jittered[LEVEL_COLUMN] == TOTAL_LABEL
    jittered.loc[mask, "forecast"] += 1e-9

    assert not messages_with_code(
        coherence_report(jittered, LEVELS), CODE_INCOHERENT
    )


# --- top-down allocation -------------------------------------------------------
def test_historical_shares_sum_to_one() -> None:
    shares = historical_shares(_history(), LEVELS)
    assert float(shares.sum()) == pytest.approx(1.0)
    assert shares.loc[("North", "A")] == pytest.approx(0.6)


def test_shares_come_from_history_not_from_the_forecast() -> None:
    """A top-down split must not justify itself with the number it produces."""
    import inspect

    signature = inspect.signature(historical_shares)
    assert "forecast" not in signature.parameters
    assert "history" in signature.parameters


def test_allocation_adds_back_to_the_total_it_came_from() -> None:
    """The board's number must survive the split intact."""
    totals = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=3, freq="MS"),
        "forecast": [1000.0, 1100.0, 900.0],
    })
    allocated, _ = allocate_top_down(totals, historical_shares(_history(), LEVELS), LEVELS)

    per_period = allocated.groupby("date")["forecast"].sum()
    np.testing.assert_allclose(
        per_period.to_numpy(), totals["forecast"].to_numpy(), rtol=1e-9
    )


def test_allocation_follows_the_historical_split() -> None:
    totals = pd.DataFrame({"date": [pd.Timestamp("2026-01-01")], "forecast": [1000.0]})
    allocated, _ = allocate_top_down(totals, historical_shares(_history(), LEVELS), LEVELS)
    indexed = allocated.set_index(["region", "sku"])["forecast"]

    assert indexed.loc[("North", "A")] == pytest.approx(600.0)   # 60% of 1000
    assert indexed.loc[("South", "D")] == pytest.approx(40.0)    # 4%


def test_unnormalised_shares_are_renormalised_and_reported() -> None:
    """Silently losing or inventing volume would be the worst outcome here."""
    shares = historical_shares(_history(), LEVELS) * 0.5
    totals = pd.DataFrame({"date": [pd.Timestamp("2026-01-01")], "forecast": [1000.0]})

    allocated, messages = allocate_top_down(totals, shares, LEVELS)
    assert messages_with_code(messages, CODE_MISSING_SHARE)
    assert allocated["forecast"].sum() == pytest.approx(1000.0)


def test_zero_history_falls_back_to_an_equal_split() -> None:
    history = _history().assign(quantity=0.0)
    shares = historical_shares(history, LEVELS)
    assert float(shares.sum()) == pytest.approx(1.0)
    assert len(set(np.round(shares.to_numpy(), 9))) == 1


def test_allocating_with_no_shares_raises() -> None:
    totals = pd.DataFrame({"date": [pd.Timestamp("2026-01-01")], "forecast": [10.0]})
    with pytest.raises(ValueError):
        allocate_top_down(totals, pd.Series(dtype=float), LEVELS)


# --- the registry entry is honest about what it is -----------------------------
def test_the_registered_model_refuses_and_points_at_the_real_api() -> None:
    """It is not a per-series forecaster, and it says so rather than pretending.

    A `fit` that accepted a single series here could not mean anything — the
    error names the module that does the job instead.
    """
    from src.models.registry import get_model

    model = get_model("hierarchical")()
    for call in (lambda: model.fit([1, 2, 3]), lambda: model.predict(3)):
        with pytest.raises(NotImplementedError) as excinfo:
            call()
        assert "src.hierarchy.reconcile" in str(excinfo.value)


# --- gaps found by mutation testing (session 42) --------------------------------
def test_every_adjacent_pair_of_levels_is_checked() -> None:
    """The check walks parent/child pairs. Skipping one pair — comparing the
    total against the SECOND level and never against the first — leaves a whole
    level unchecked, which is the one thing this function exists to prevent.

    The break is planted in the MIDDLE rung, and that detail is the whole test:
    breaking the DEEPEST level is still visible when comparing the total against
    it directly, so a walk that skips a rung would catch that one anyway and the
    test would prove nothing. Verified both ways before keeping it — with the
    middle level broken, the correct walk reports it and a rung-skipping walk
    does not.
    """
    hierarchy, _ = reconcile(_forecast(), LEVELS)
    broken = hierarchy.copy()
    middle = broken[LEVEL_COLUMN] == LEVELS[0]
    broken.loc[middle, "forecast"] = broken.loc[middle, "forecast"] * 1.5

    codes = {m.code for m in coherence_report(broken, LEVELS)}
    assert CODE_INCOHERENT in codes, "a level that no longer sums was reported as fine"


def test_the_breach_test_is_relative_not_absolute() -> None:
    """`tolerance` is a RELATIVE gap: a rounding-sized difference on a large
    parent is noise, the same absolute difference on a tiny parent is not.

    Multiplying by the scale instead of dividing passes every existing test,
    because they all use gaps that are obviously huge or obviously nil.
    """
    hierarchy, _ = reconcile(_forecast(), LEVELS)

    big = hierarchy.copy()
    big["forecast"] = big["forecast"] * 1_000_000
    deepest = big[LEVEL_COLUMN] == LEVELS[-1]
    big.loc[deepest, "forecast"] += 0.001            # absolutely tiny, relatively nil
    assert CODE_INCOHERENT not in {m.code for m in coherence_report(big, LEVELS)}

    small = hierarchy.copy()
    small["forecast"] = small["forecast"] / 1_000_000
    deepest = small[LEVEL_COLUMN] == LEVELS[-1]
    small.loc[deepest, "forecast"] *= 1.5            # absolutely tiny, relatively huge
    assert CODE_INCOHERENT in {m.code for m in coherence_report(small, LEVELS)}


def test_shares_that_already_sum_to_one_are_not_second_guessed() -> None:
    """The allocator warns when shares do not sum to 1, because a board target
    would then be under- or over-distributed. Warning on shares that DO sum to
    one would train a planner to ignore the message."""
    total = pd.DataFrame({"date": pd.to_datetime(["2025-01-06"]), "forecast": [1000.0]})
    shares = pd.Series([0.6, 0.4], index=pd.Index(["North", "South"], name="region"))

    _, clean = allocate_top_down(total, shares, levels=["region"])
    assert not [m for m in clean if "sum" in m.message.lower()]

    _, skewed = allocate_top_down(
        total, pd.Series([0.6, 0.1], index=shares.index), levels=["region"]
    )
    assert [m for m in skewed if "sum" in m.message.lower()]
