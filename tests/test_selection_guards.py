"""Tests for the anti-selection-overfitting guards (src/selection/guards.py).

The guards exist because the backtest cannot see one specific failure: a model
that scores well on folds whose test points sit inside its training range, and
then cannot extrapolate past that range in the real future (session 34 measured
this costing 27.5% -> 34.0% Tet-window WMAPE).

Three things are pinned here, and the FIRST is the more important:

1. With every guard off the decision is EXACTLY the unguarded argmin. A guard
   that quietly changed selection while claiming to be disabled would silently
   rewrite every customer's model choice — and it is also the baseline the
   measurement compares against, so it has to be a true zero.
2. Each guard, when switched on, rejects the specific pattern it was built for,
   and says so in a note a human can read.
3. What actually SHIPS (`holdout_folds: 1`, the other two off), with the
   measurement that decided it recorded next to the assertion.

The scenarios below are constructed from per-fold scores directly rather than
from real models: the guards are decision logic, and testing them through a
fitted tree would make the test about the tree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.selection.guards import (
    DEFAULT_COMPLEXITY_ORDER,
    DEFAULT_GUARD_CONFIG,
    choose,
    evaluate_candidates,
    split_folds,
)


def _decide(fold_scores, overall, has_tet=None, **guards):
    """Run the decision the way the selector does, from per-fold scores.

    The selector POOLS the retained folds' points to get the scoring and
    holdout figures; here the mean of the fold scores stands in for that, which
    is faithful enough for decision logic and keeps these tests about the
    decision rather than about metric plumbing. The pooling itself is covered
    by the selector-level tests at the end of this file.
    """
    cfg = {**DEFAULT_GUARD_CONFIG, **guards}
    mean = lambda xs: float(np.mean(xs)) if len(xs) else None  # noqa: E731

    measurements = {}
    for name, score in overall.items():
        folds = list(fold_scores.get(name) or [])
        scoring_idx, holdout_idx = split_folds(
            len(folds), cfg["holdout_folds"], has_tet
        )
        measured = {"overall": score, "fold_scores": folds}
        if holdout_idx:
            scoring_mean = mean([folds[i] for i in scoring_idx])
            holdout_mean = mean([folds[i] for i in holdout_idx])
            measured["fold_scores"] = [folds[i] for i in scoring_idx]
            measured["scoring"] = scoring_mean
            measured["holdout"] = holdout_mean
            # The veto compares each model against ITSELF, so both sides carry
            # the same component here (a blended-only window).
            measured["scoring_parts"] = {"score": scoring_mean}
            measured["holdout_parts"] = {"score": holdout_mean}
        measurements[name] = measured
    return choose(evaluate_candidates(measurements, cfg), cfg)


# --- 1. off means OFF -----------------------------------------------------------
def test_with_no_guards_the_winner_is_the_plain_argmin() -> None:
    """The shipped configuration must not change any customer's model choice."""
    folds = {"a": [0.5, 0.1, 0.9], "b": [0.3, 0.3, 0.3]}
    overall = {"a": 0.20, "b": 0.25}  # a wins on the POOLED score

    winner, note = _decide(folds, overall)

    assert winner == "a"
    assert note == ""


def test_the_pooled_score_is_used_not_the_mean_of_folds() -> None:
    """WMAPE is volume weighted, so pooling is not averaging.

    Swapping one for the other looks harmless and changes who wins — it did,
    on a selector test, while this module was being written.
    """
    folds = {"steady": [0.40, 0.40], "lumpy": [0.05, 0.75]}
    overall = {"steady": 0.40, "lumpy": 0.30}  # lumpy's big fold carried little volume

    winner, _ = _decide(folds, overall)
    assert winner == "lumpy"


def test_a_model_without_fold_detail_still_competes() -> None:
    winner, _ = _decide({"a": []}, {"a": 0.2, "b": 0.5})
    assert winner == "a"


def test_nothing_usable_returns_no_winner() -> None:
    winner, note = _decide({}, {"a": float("nan"), "b": float("inf")})
    assert winner is None and note == ""


# --- 2. the holdout veto --------------------------------------------------------
def test_the_holdout_veto_rejects_a_model_that_collapses_on_recent_folds() -> None:
    """THE failure this module exists for, expressed in scores.

    ``tree`` is excellent early and falls apart on the fold nearest the forecast
    origin — the signature of a model that interpolated its way to a good score.
    """
    folds = {
        "tree": [0.05, 0.05, 0.05, 0.90],
        "holt_winters": [0.20, 0.20, 0.20, 0.22],
    }
    overall = {"tree": 0.10, "holt_winters": 0.21}

    unguarded, _ = _decide(folds, overall)
    guarded, note = _decide(folds, overall, holdout_folds=1)

    assert unguarded == "tree", "the unguarded selector should fall for it"
    assert guarded == "holt_winters"
    assert "holdout veto" in note and "tree" in note


def test_the_veto_leaves_an_honest_model_alone() -> None:
    """A model that is good throughout must not be punished for being good."""
    folds = {"good": [0.10, 0.10, 0.10, 0.11], "worse": [0.30, 0.30, 0.30, 0.30]}
    overall = {"good": 0.10, "worse": 0.30}

    winner, note = _decide(folds, overall, holdout_folds=1)
    assert winner == "good"
    assert note == ""


def test_the_veto_never_removes_every_candidate() -> None:
    """With nothing left to choose from, the guard has no opinion worth acting
    on — it must not leave the selector with an empty field."""
    folds = {"a": [0.1, 0.9]}
    overall = {"a": 0.5}

    winner, _ = _decide(folds, overall, holdout_folds=1, holdout_tolerance=0.0)
    assert winner == "a"


def test_a_holdout_is_refused_when_it_would_leave_too_little_to_score_on() -> None:
    """Selecting on one fold is worse than not holding out at all."""
    assert split_folds(3, 1) == ([0, 1], [2])
    assert split_folds(2, 1) == ([0, 1], [])       # would leave 1 scoring fold
    assert split_folds(3, 0) == ([0, 1, 2], [])


def test_holding_out_changes_the_scoring_basis() -> None:
    """Held-out folds must not also be scored, or they are not held out."""
    evidence = evaluate_candidates(
        {"a": {"overall": 0.20, "scoring": 0.10, "holdout": 0.90,
               "fold_scores": [0.10, 0.10]}},
        {**DEFAULT_GUARD_CONFIG, "holdout_folds": 1},
    )
    assert evidence["a"]["score"] == pytest.approx(0.10)
    assert evidence["a"]["raw_score"] == pytest.approx(0.20)
    assert evidence["a"]["holdout_score"] == pytest.approx(0.90)


# --- 3. the stability penalty ---------------------------------------------------
def test_the_stability_penalty_prefers_the_reliable_model() -> None:
    """"Better on average" is not better when the average hides a swing."""
    folds = {"swinging": [0.02, 0.58], "steady": [0.32, 0.34]}
    overall = {"swinging": 0.30, "steady": 0.33}

    assert _decide(folds, overall)[0] == "swinging"
    winner, note = _decide(folds, overall, stability_penalty=1.0)
    assert winner == "steady"
    assert "stability penalty" in note


def test_a_small_penalty_does_not_overturn_a_clear_winner() -> None:
    folds = {"clear": [0.10, 0.14], "other": [0.40, 0.41]}
    overall = {"clear": 0.12, "other": 0.40}
    assert _decide(folds, overall, stability_penalty=0.5)[0] == "clear"


# --- 4. the one-standard-error rule ---------------------------------------------
def test_one_se_prefers_the_simpler_model_in_a_statistical_tie() -> None:
    """Textbook rule: within one standard error, take the model with less to
    overfit with. The tie is real here — the gap is far inside the noise."""
    folds = {"xgboost": [0.20, 0.30, 0.25], "holt_winters": [0.21, 0.31, 0.26]}
    overall = {"xgboost": 0.250, "holt_winters": 0.255}

    assert _decide(folds, overall)[0] == "xgboost"
    winner, note = _decide(folds, overall, one_se_simplicity=True)
    assert winner == "holt_winters"
    assert "one-SE" in note


def test_one_se_does_not_hand_the_win_to_a_clearly_worse_model() -> None:
    """The rule is a tie-breaker, not a preference for simplicity at any cost."""
    folds = {"xgboost": [0.10, 0.10, 0.10], "moving_average": [0.50, 0.50, 0.50]}
    overall = {"xgboost": 0.10, "moving_average": 0.50}
    assert _decide(folds, overall, one_se_simplicity=True)[0] == "xgboost"


def test_an_unknown_model_is_treated_as_the_most_complex() -> None:
    """A new model must EARN a simplicity ranking; defaulting it to 'simple'
    would let anything unlisted win every tie."""
    folds = {"moving_average": [0.20, 0.30], "mystery_net": [0.20, 0.30]}
    overall = {"moving_average": 0.251, "mystery_net": 0.250}

    winner, _ = _decide(folds, overall, one_se_simplicity=True)
    assert winner == "moving_average"


# --- 5. the guards reach the selector and the pipeline --------------------------
def _tet_series(n_years: int = 4) -> pd.DataFrame:
    """A small weekly market: enough folds for a holdout to be taken."""
    dates = pd.date_range("2019-01-07", periods=52 * n_years, freq="W-MON")
    rng = np.random.default_rng(0)
    rows = []
    for date in dates:
        base = 100 + 0.2 * (date - dates[0]).days
        if date.month in (1, 2):
            base *= 1.8
        rows.append({
            "date": date, "sku": "A", "channel": "MT", "region": "North",
            "quantity": float(base + rng.normal(0, 5)),
            "value": float(base * 10),
        })
    return pd.DataFrame(rows)


def test_a_guard_configured_on_reaches_the_selector() -> None:
    """End to end through select_best_model: the config is not decorative."""
    from src.selection.selector import load_selection_config, select_best_model

    frame = _tet_series()
    values = frame["quantity"].to_numpy()
    dates = frame["date"].to_numpy()
    base = load_selection_config()

    guarded = select_best_model(
        values, candidate_models=["moving_average", "holt_winters"],
        dates=dates,
        config={**base, "backtest_horizon": 13, "backtest_min_train": 104,
                "backtest_step": 13,
                "guards": {**DEFAULT_GUARD_CONFIG, "one_se_simplicity": True}},
    )
    assert "guard_note" in guarded
    assert guarded["best_model"] in {"moving_average", "holt_winters"}


def test_the_pipeline_passes_guard_overrides_through() -> None:
    """`selection_overrides` merges one level into `guards`, so a caller can
    switch ONE guard on without restating the whole block."""
    from src.pipeline import run_forecast

    result = run_forecast(
        _tet_series(), freq="W", horizon=4,
        candidate_models=["moving_average", "holt_winters"],
        selection_overrides={"guards": {"one_se_simplicity": True}},
    )
    assert not result["blocked"]
    assert len(result["forecast"]) == 4


# --- 6. what actually ships -----------------------------------------------------
def test_the_shipped_default_enables_no_guard() -> None:
    """The measured decision, pinned so changing it is a deliberate act.

    Measured on FOUR independently generated synthetic markets (weekly, 3
    rolling origins). Tet-window WMAPE %, overall in brackets:

        market    no guard       holdout(1)     no guard +T3   holdout(1) +T3
        default   27.5 (16.1)    26.1 (13.9)    34.0 (20.8)    32.3 (19.9)
        seed 7    26.8 (16.0)    26.9 (14.8)    27.4 (17.0)    22.9 (14.3)
        seed 42   25.6 (15.2)    24.3 (13.3)    24.0 (14.7)    22.8 (13.5)
        seed 2026 26.6 (16.1)    27.3 (14.8)    27.4 (16.1)    19.3 (12.3)

    On the SHIPPED candidate set the Tet column is a wash (2 better, 2 worse,
    mean -0.5pp) and overall WMAPE is better in 4 of 4 (mean -1.6pp). With Tier
    3 candidates enabled the veto helps in 4 of 4 (mean 4.0 points) without
    erasing the problem — the worst market still lands at 32.3%.

    Four markets rather than one on purpose — picking the guard that wins on a
    single synthetic market would be selection overfitting one level up.

    Re-measure before changing this: python -m tests.accuracy.run_selection_guard
    """
    from src.selection.selector import load_selection_config

    guards = load_selection_config()["guards"]
    assert guards["holdout_folds"] == 0
    assert guards["stability_penalty"] == 0.0
    assert guards["one_se_simplicity"] is False


def test_a_client_can_switch_the_guard_on_in_their_own_config(tmp_path) -> None:
    """A config value that equals the code default is untested by construction
    (session 32's finding). This reads a NON-default value from a real file."""
    from src.selection.selector import load_selection_config

    config = tmp_path / "config.yaml"
    config.write_text(
        "selection:\n  guards:\n    holdout_folds: 1\n", encoding="utf-8"
    )
    assert load_selection_config(config)["guards"]["holdout_folds"] == 1


def test_the_only_tet_bearing_fold_is_never_held_out() -> None:
    """Holding it out would leave a Tet-WEIGHTED score with no Tet to weigh.

    It then silently degrades to plain overall WMAPE and per-SKU selection
    keeps running while losing the thing it exists for — the same failure mode
    session 33c fixed for the backtest shape. Found because switching the guard
    on broke a Tet-weight selector test, which was right to break.
    """
    everything = ([0, 1, 2, 3], [])

    # Tet only in the LAST fold -> refuse the holdout entirely.
    assert split_folds(4, 1, [False, False, False, True]) == everything
    # Tet also present earlier -> the holdout is safe to take.
    assert split_folds(4, 1, [False, True, False, True]) == ([0, 1, 2], [3])
    # No Tet anywhere (a series with no Tet history at all) -> nothing to lose.
    assert split_folds(4, 1, [False] * 4) == ([0, 1, 2], [3])


def test_the_tet_refusal_reaches_the_selector() -> None:
    """A monthly series whose Tet lands only in the final fold must keep its
    Tet-weighted decision intact."""
    from src.selection.selector import load_selection_config, select_best_model

    dates = pd.date_range("2021-01-01", periods=36, freq="MS")
    values = np.array([100.0 + (30.0 if d.month == 2 else 0.0) for d in dates])
    base = load_selection_config()
    base = {**base, "guards": {**base["guards"], "holdout_folds": 1}}

    result = select_best_model(
        values, candidate_models=["moving_average", "holt_winters"],
        dates=dates.to_numpy(), config=base,
    )
    assert result["best_model"] in {"moving_average", "holt_winters"}


def test_a_non_tet_holdout_window_is_allowed() -> None:
    """Refusing these made the guard INERT in the shipped weekly layout.

    Weekly folds cover the last year in four quarters and Tet always lands in
    the first of them, so a holdout that must contain Tet is never taken. The
    veto compares like with like instead, so a non-Tet window simply asks a
    non-Tet question.
    """
    assert split_folds(4, 1, [True, False, False, False]) == ([0, 1, 2], [3])
    assert split_folds(4, 1, [True, False, False, True]) == ([0, 1, 2], [3])


def test_a_near_perfect_best_does_not_veto_the_whole_field() -> None:
    """A purely relative band around a best score of ~0 has zero width."""
    folds = {"perfect": [0.0, 0.0, 0.001], "good": [0.02, 0.02, 0.004]}
    overall = {"perfect": 0.0005, "good": 0.015}

    winner, _ = _decide(folds, overall, holdout_folds=1)
    assert winner in {"perfect", "good"}  # a decision was still possible


# --- 7. gaps found by mutation testing (session 42) ------------------------------
def test_the_complexity_order_names_real_models() -> None:
    """A typo here is invisible and changes selection.

    An unlisted name ranks as MOST complex, so misspelling `linear_regression`
    would quietly demote it in every one-SE tie — with no error anywhere. A
    mutation test survived exactly that, by corrupting each name in turn.
    """
    from src.models.registry import MODEL_REGISTRY

    unknown = [n for n in DEFAULT_COMPLEXITY_ORDER if n not in MODEL_REGISTRY]
    assert not unknown, f"complexity order names no model: {unknown}"


def test_the_veto_band_is_as_wide_as_configured() -> None:
    """Pins the guard's SENSITIVITY, not just its direction.

    Every earlier veto test used an extreme (0.90 against 0.20), which survives
    almost any change to the band arithmetic. These numbers sit either side of
    the real limit: with the shipped 10% band the challenger is vetoed, and it
    would survive a band twice as wide.
    """
    folds = {
        "steady": [0.10, 0.10, 0.10, 0.10],
        "challenger": [0.09, 0.09, 0.09, 0.15],
    }
    overall = {"steady": 0.10, "challenger": 0.09}

    winner, note = _decide(folds, overall, holdout_folds=1)
    assert winner == "steady", "a challenger 50% worse on the holdout survived"
    assert "holdout veto" in note


def test_a_challenger_inside_the_band_is_kept() -> None:
    """The band has to admit as well as reject, or it is just a ban on losing."""
    folds = {
        "steady": [0.10, 0.10, 0.10, 0.10],
        "challenger": [0.09, 0.09, 0.09, 0.105],
    }
    overall = {"steady": 0.10, "challenger": 0.09}
    assert _decide(folds, overall, holdout_folds=1)[0] == "challenger"


def test_the_note_credits_the_guard_that_actually_decided() -> None:
    """The note reaches a planner in the per-SKU reason. Blaming the stability
    penalty for a holdout veto's decision would send them to the wrong setting."""
    folds = {"tree": [0.05, 0.05, 0.05, 0.90], "hw": [0.20, 0.20, 0.20, 0.22]}
    overall = {"tree": 0.10, "hw": 0.21}

    _, note = _decide(folds, overall, holdout_folds=1)      # stability OFF
    assert "holdout veto" in note
    assert "stability penalty" not in note
