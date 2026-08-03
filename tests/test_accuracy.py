"""Does the Tet-aware engine actually forecast better? Pinned as a test.

The product's positioning — "fixed solar seasonality fails on a Tet that moves"
— was asserted in CLAUDE.md, the README and the portfolio for 30+ sessions
without ever being measured. These tests measure it, and pin the answer so the
advantage cannot silently erode.

The measured answer is NOT a simple yes:
- At WEEKLY resolution the claim holds clearly.
- At MONTHLY resolution it does NOT: every Tet from 2017-2025 lands between
  22 Jan and 16 Feb, so a 12-month seasonal model already knows "Jan and Feb
  are big" and the shift merely moves demand between two months it handles.

Both are asserted below, the second deliberately: an honest regression test
records what is true, not what the marketing says. If someone later makes the
monthly path beat fixed seasonality, that test fails and the docs (and the
sales claim) should be revisited — a good failure to get.

Marked slow: each case fits several models across multiple rolling origins.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.slow

from tests.accuracy.generate_market import generate_market  # noqa: E402
from tests.accuracy.run_accuracy import (  # noqa: E402
    evaluate,
    summarise,
)

ORIGINS = ["2024-01-01", "2024-07-01", "2025-01-01"]


@pytest.fixture(scope="module")
def market():
    return generate_market(2017, 2025)


@pytest.fixture(scope="module")
def weekly_summary(market):
    return summarise(evaluate(market, ORIGINS, horizon=13, freq="W"))


@pytest.fixture(scope="module")
def monthly_summary(market):
    return summarise(evaluate(market, ORIGINS, horizon=6, freq="M"))


# --- the core claim, where it holds -------------------------------------------
def test_tet_aware_beats_fixed_seasonality_on_weekly_tet_windows(weekly_summary):
    """THE product claim: a shifting Tet defeats a fixed 52-week season.

    A two-to-three week shift puts the peak in different weeks each year, which
    a fixed seasonal index cannot represent — it averages the peak across every
    week it ever landed on and under-forecasts all of them.
    """
    aware = weekly_summary.loc["tet_aware", "tet"]
    blind = weekly_summary.loc["tet_blind", "tet"]

    assert aware < blind, (
        f"Tet-aware ({aware:.1%}) no longer beats fixed seasonality "
        f"({blind:.1%}) on weekly Tet windows — the core positioning claim has "
        "regressed and the README/PORTFOLIO wording must be revisited"
    )
    # Measured ~29% relative reduction (27.5% vs 39.1%). The optional session-38
    # holdout guard reaches 26.1% but ships off. The floor stays conservative so
    # ordinary model changes do not trip this, but a real erosion does.
    assert aware < blind * 0.9


def test_tet_aware_beats_the_manual_planner_baseline(weekly_summary):
    """Same month/week last year is what a planner without software does."""
    assert weekly_summary.loc["tet_aware", "tet"] < weekly_summary.loc["naive_ly", "tet"]


# --- the honest counterpart, where it does not --------------------------------
def test_monthly_tet_advantage_is_absent_and_that_is_recorded(monthly_summary):
    """At monthly resolution fixed seasonality is competitive — by construction.

    Tet 2017-2025 spans 22 Jan to 16 Feb, so "the Tet month" is always January
    or February. This is pinned so the limitation stays visible: the framework
    defaults to monthly, and the Tet advantage does not show there.

    If this test ever fails because tet_aware won, that is GOOD NEWS — update
    it, and update the claim in README/PORTFOLIO to match.
    """
    aware = monthly_summary.loc["tet_aware", "tet"]
    blind = monthly_summary.loc["tet_blind", "tet"]

    assert aware > blind, (
        f"Monthly Tet-aware ({aware:.1%}) now beats fixed seasonality "
        f"({blind:.1%}). The documented limitation is out of date — revisit "
        "tests/accuracy and the monthly-vs-weekly guidance in the README."
    )


def test_non_tet_accuracy_is_not_sacrificed(weekly_summary):
    """Buying Tet accuracy by wrecking the rest of the year is not a win."""
    aware = weekly_summary.loc["tet_aware", "non_tet"]
    blind = weekly_summary.loc["tet_blind", "non_tet"]
    assert aware < blind * 1.25, (
        f"non-Tet WMAPE {aware:.1%} is far worse than fixed seasonality "
        f"({blind:.1%}); the Tet gain is coming out of the rest of the year"
    )
