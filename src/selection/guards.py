"""Guards against SELECTION overfitting — picking the model that flatters itself.

THE PROBLEM THIS EXISTS FOR (measured in session 34)
----------------------------------------------------
Per-SKU auto-selection scores every candidate on a rolling-origin backtest and
keeps the winner. That is sound when the backtest folds resemble the future.
For a model that cannot EXTRAPOLATE, they do not.

A boosted tree scored BETTER than Holt-Winters on the folds (0.219 vs 0.179 on
one SKU) and then forecast WORSE out of sample, moving the shipped Tet-window
WMAPE from 27.5% to 34.0%. The reason is structural: every backtest test point
sits INSIDE the range of levels the model trained on, so a tree interpolates and
looks excellent. The real future sits OUTSIDE it, where a tree can only repeat
the last level it saw, and recursive multi-step error compounds on top.

So the backtest cannot see this failure BY CONSTRUCTION, and no amount of extra
folds fixes it. The guards below are the cheap, standard devices for choosing
under exactly that uncertainty. They earn their place by measurement
(``tests/accuracy/run_selection_guard.py``), not by argument.

WHAT SHIPS, AND WHY (measured on four independently generated markets)
----------------------------------------------------------------------
**Every guard is OFF by default, and that is the measurement's verdict, not
caution.** Weekly, three rolling origins, Tet-window WMAPE:

- The holdout veto improves a Tier 3 candidate list in 4 of 4 markets —
  34.0->32.3, 27.4->22.9, 24.0->22.8, 27.4->19.3, a mean of 4.0 points. That is
  the failure this module was built for, and it is reduced but not erased: the
  worst market still ends at 32.3%, above the 27.5% the shipped Tier 1+2 list
  reaches without any guard at all.
- On the SHIPPED Tier 1+2 list the same veto is a wash on the Tet window (2
  markets better, 2 worse, mean -0.5pp) while improving overall WMAPE in 4 of 4
  (mean -1.6pp).
- The stability penalty never fixed the Tier 3 case at all.
- The one-standard-error rule made the shipped case clearly WORSE (27.5% ->
  32.7%) — a principled-sounding guard can still be wrong here, which is why
  these are measured rather than argued about.

A ~0.5pp average on synthetic data does not buy a change to what every customer
gets, especially against the KNOWN LIMITATION below. So the machinery ships,
measured and configurable, and the default stays where the evidence leaves it.

**Turn ``holdout_folds: 1`` on if you enable Tier 3 candidates.** That is where
it earns its keep, and the numbers above are the reason.

KNOWN LIMITATION OF THE HOLDOUT VETO
------------------------------------
When the held-out window contains no Tet, the veto compares candidates on
non-Tet accuracy alone while selection judged them mostly on Tet. A genuine Tet
specialist can therefore be vetoed for being exactly what ``tet_weight`` asked
for — ``tet_weight`` is a promise to the planner, and this guard can overrule
it. A selector test demonstrates the case. It did not show up as harm on real
candidate sets in the measurement above, but it is the reason this is opt-in
rather than default.

The constants below are the module's neutral "all guards off" baseline. The
shipped policy lives in ``selector._DEFAULT_SELECTION_CONFIG`` and
``config/config.yaml``, so this module keeps one meaning: what each guard DOES.

THE THREE GUARDS
----------------
1. ``holdout_folds`` — hold the LAST k folds out of scoring and use them as a
   VETO. They are the folds closest to the future, so a candidate that wins
   overall while collapsing on the most recent data is exactly the pattern we
   want to reject.

   Candidates are compared to EACH OTHER on that window. Two other rules were
   built and measured this session, and both were rejected — recorded here so
   nobody spends the day rediscovering them:

   - **Require the holdout window to be Tet-comparable** (refuse it when the
     scoring folds contain Tet and the held-out ones do not). Motivated by a
     real flaw, see the KNOWN LIMITATION below — but INERT in practice: with
     the shipped weekly fold layout Tet always falls in the first fold of the
     scored year and never the last, so the guard never fired at all.
   - **Compare each model against ITSELF** (its error on the newest window
     versus its own error on comparable earlier periods). Theoretically the
     nicest of the three, and measurably the worst: Tet-window WMAPE got WORSE
     on the shipped candidate set in 4 of 4 markets (27.5->30.8, 26.8->30.7,
     25.6->28.8, 26.6->32.9).
2. ``stability_penalty`` — add ``lambda * std`` of the per-fold scores. A model
   whose accuracy swings between folds is not "better on average", it is
   unreliable, and compounding recursive error shows up here first.
3. ``one_se_simplicity`` — the textbook one-standard-error rule: among models
   statistically indistinguishable from the best (within one standard error),
   take the SIMPLEST. A complexity prior is the honest response to a scoring
   procedure that is known to be optimistic about complex models.

None of them knows anything about trees specifically. A guard that named
``xgboost`` would be a hard-coded verdict, not a method — and would not
generalise to the next model that games the folds.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

import numpy as np

_log = logging.getLogger(__name__)

# Simplest first. Used ONLY by the one-standard-error rule, to break a
# statistical tie in favour of the model with less to overfit with. Models not
# listed are treated as most complex (a new model must earn its ranking).
DEFAULT_COMPLEXITY_ORDER = [
    "moving_average",
    "croston",
    "tsb",
    "holt_winters",
    "linear_regression",
    "sarimax",
    "prophet",
    "lightgbm",
    "xgboost",
    "ensemble",
]

# One WMAPE point. Two candidates within this of each other on the holdout are
# not meaningfully different on a single window, and a purely relative band
# around a best score near zero would veto everything.
_HOLDOUT_ABSOLUTE_FLOOR = 0.01

DEFAULT_GUARD_CONFIG: dict[str, Any] = {
    "holdout_folds": 0,
    "holdout_tolerance": 0.10,
    "stability_penalty": 0.0,
    "one_se_simplicity": False,
    "complexity_order": DEFAULT_COMPLEXITY_ORDER,
}


def _complexity_rank(name: str, order: Sequence[str]) -> int:
    """Position in the complexity order; unknown models rank as most complex."""
    try:
        return list(order).index(name)
    except ValueError:
        return len(order)


def split_folds(
    n_folds: int,
    holdout_folds: int,
    has_tet: Optional[Sequence[bool]] = None,
) -> tuple[list[int], list[int]]:
    """Decide WHICH folds are scored and which are held out, by index.

    Indices rather than scores, because the caller must pool the retained
    folds' points and score them ONCE. Averaging per-fold scores instead looks
    equivalent and is not: a fold containing no Tet contributes a pure non-Tet
    score at full weight, so the Tet/non-Tet balance ends up decided by how
    many folds happen to contain Tet rather than by ``tet_weight``. That bug
    reached a green implementation here and was caught by a selector test
    asserting that the Tet weight decides the winner.

    The holdout is taken from the END — the folds nearest the forecast origin.
    Taking it from anywhere else would defeat the purpose: the question is
    whether a candidate still works on the most recent data, not on average.

    TWO REFUSALS, each cheaper than the damage it prevents:

    1. Never leave fewer than two scoring folds. One fold is too thin a basis
       to select on.
    2. Never hold out the only fold that CONTAINS TET. The selection score is
       Tet-weighted, and with no Tet in the scored folds it silently falls back
       to plain overall WMAPE — per-SKU selection keeps running while quietly
       losing the thing it exists for (the same failure fixed in session 33c
       for the backtest shape).

    A holdout window that contains no Tet is NOT refused. Refusing those was
    tried and made the guard inert in the shipped weekly layout, where Tet
    never lands in the final fold — at the cost of the KNOWN LIMITATION in the
    module docstring.
    """
    n = int(n_folds)
    everything = list(range(n))
    k = int(holdout_folds)
    if k <= 0 or n - k < 2:
        return everything, []
    if has_tet is not None:
        flags = list(has_tet)[:n]
        if any(flags) and not any(flags[:-k]):
            return everything, []
    return everything[:-k], everything[-k:]


def _finite_mean(values: Sequence[float]) -> Optional[float]:
    finite = [v for v in values if np.isfinite(v)]
    return float(np.mean(finite)) if finite else None


def evaluate_candidates(
    measurements: dict[str, dict[str, Any]],
    config: Optional[dict[str, Any]] = None,
) -> dict[str, dict[str, Any]]:
    """Turn each candidate's measurements into the evidence the guards decide on.

    Each entry supplies what the caller measured:

    - ``overall``: the blended Tet-weighted score POOLED over every fold — the
      score the selector has always used.
    - ``scoring`` / ``holdout``: the same blend pooled over the scoring folds
      and over the held-out folds, or None when no holdout was taken.
    - ``fold_scores``: per-fold scores of the SCORING folds, for the stability
      penalty.

    With no holdout, ``overall`` stays the score. That is load-bearing: with
    every guard off this must reproduce the unguarded selector's decision
    EXACTLY, or the guards cannot be measured against it.
    """
    cfg = {**DEFAULT_GUARD_CONFIG, **(config or {})}
    evidence: dict[str, dict[str, Any]] = {}

    for name, measured in measurements.items():
        overall = float(measured["overall"])
        scoring = measured.get("scoring")
        folds = list(measured.get("fold_scores") or [])

        base = overall if scoring is None or not np.isfinite(scoring) else float(scoring)

        penalty = 0.0
        lam = float(cfg["stability_penalty"])
        if lam and len(folds) > 1:
            finite = [s for s in folds if np.isfinite(s)]
            if len(finite) > 1:
                penalty = lam * float(np.std(finite))

        holdout = measured.get("holdout")
        evidence[name] = {
            "score": base + penalty,
            "raw_score": overall,
            "fold_scores": folds,
            "holdout_score": (
                float(holdout)
                if holdout is not None and np.isfinite(holdout) else None
            ),
            "stability_penalty": penalty,
        }
    return evidence


def choose(
    evidence: dict[str, dict[str, Any]],
    config: Optional[dict[str, Any]] = None,
) -> tuple[Optional[str], str]:
    """Pick the winner from the evidence, applying whichever guards are on.

    Args:
        evidence: Per-candidate evidence from ``evaluate_candidates``.
        config: The ``selection.guards`` block.

    Returns:
        ``(winner, note)``. ``note`` is empty when no guard changed anything,
        and otherwise says what the guard did — a planner (or the next
        developer) must be able to see WHY a model was rejected, or the guard
        becomes folklore.
    """
    cfg = {**DEFAULT_GUARD_CONFIG, **(config or {})}
    usable = {
        name: ev for name, ev in evidence.items()
        if ev["score"] is not None and np.isfinite(ev["score"])
    }
    if not usable:
        return None, ""

    notes: list[str] = []
    # The decision the selector would have made with no guards at all: the
    # argmin of the RAW pooled score, before any penalty. Comparing against the
    # penalised score instead would make every guard look like it did nothing.
    unguarded = min(usable, key=lambda n: usable[n]["raw_score"])

    # --- guard 1: the holdout veto ------------------------------------------
    survivors = dict(usable)
    holdouts = {
        name: ev["holdout_score"] for name, ev in usable.items()
        if ev["holdout_score"] is not None and np.isfinite(ev["holdout_score"])
    }
    if int(cfg["holdout_folds"]) > 0 and len(holdouts) > 1:
        best_holdout = min(holdouts.values())
        tolerance = float(cfg["holdout_tolerance"])
        # Relative band around the BEST holdout score — an absolute threshold
        # would mean different things for a 5% WMAPE SKU and a 60% one — plus a
        # small absolute floor, because a relative band around a near-perfect
        # best collapses to zero width and vetoes the entire field.
        limit = best_holdout * (1.0 + tolerance) + _HOLDOUT_ABSOLUTE_FLOOR
        vetoed = [name for name, score in holdouts.items() if score > limit]
        # Never veto everything: with nothing left the guard has no opinion
        # worth acting on, and the unguarded choice stands.
        if vetoed and len(vetoed) < len(survivors):
            for name in vetoed:
                survivors.pop(name, None)
            notes.append(
                f"holdout veto dropped {sorted(vetoed)} (worse than "
                f"{best_holdout:.4f} by more than {tolerance:.0%} on the most "
                "recent folds)"
            )

    best = min(survivors, key=lambda n: survivors[n]["score"])

    # --- guard 3: one standard error, then simplicity ------------------------
    if cfg["one_se_simplicity"]:
        folds = [s for s in survivors[best]["fold_scores"] if np.isfinite(s)]
        if len(folds) > 1:
            se = float(np.std(folds)) / np.sqrt(len(folds))
            within = [
                name for name, ev in survivors.items()
                if ev["score"] <= survivors[best]["score"] + se
            ]
            order = cfg["complexity_order"]
            simplest = min(within, key=lambda n: (_complexity_rank(n, order), n))
            if simplest != best:
                notes.append(
                    f"one-SE rule preferred {simplest!r} over {best!r}: within "
                    f"{se:.4f} of the best score and simpler"
                )
                best = simplest

    if float(cfg["stability_penalty"]) and best != unguarded:
        notes.append(
            f"stability penalty moved the winner from {unguarded!r} to {best!r}"
        )

    # Report only what CHANGED. A guard that vetoed a candidate which was losing
    # anyway did nothing worth putting in front of a planner, and a reason
    # string full of no-op guard chatter is one nobody reads.
    if best == unguarded:
        return best, ""
    return best, "; ".join(notes)
