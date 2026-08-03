"""Do the anti-overfitting guards actually recover the accuracy Tier 3 lost?

THE QUESTION
------------
Session 34 measured Tier 3 making the shipped forecast WORSE: adding xgboost /
lightgbm / ensemble to the candidate list moved weekly Tet-window WMAPE from
27.5% to 34.0%. The mechanism is selection overfitting — a tree scores better on
backtest folds (whose test points sit inside the range it trained on) and then
cannot extrapolate past that range in the real future.

That is a defect in SELECTION, not in the trees. This harness measures whether
the guards in ``src/selection/guards.py`` fix it, and — the part that is easy to
forget — whether they COST anything on the shipped Tier 1+2 configuration where
there is nothing to guard against. A guard that rescues a configuration nobody
ships while degrading the one everybody ships is a net loss.

WHAT IT REPORTS
---------------
Mean Tet-window WMAPE (weekly, rolling origins), for each candidate set crossed
with each guard setting. The Tet window comes from the Tet table, not from
engine output, so the engine does not mark its own homework.

REPEAT IT BEFORE BELIEVING IT
-----------------------------
Picking the guard that scores best on ONE synthetic market is selection
overfitting one level up — the exact mistake this module exists to prevent.
``--seed`` regenerates the market with different noise and per-SKU draws, so a
guard has to win repeatedly to earn a default.

Run:  python -m tests.accuracy.run_selection_guard
      python -m tests.accuracy.run_selection_guard --quick        (one origin)
      python -m tests.accuracy.run_selection_guard --seed 7       (another market)
      python -m tests.accuracy.run_selection_guard --only none,holdout(1)
"""

from __future__ import annotations

import sys
import time
from typing import Any, Optional

import pandas as pd

from src.evaluation.metrics import wmape
from src.pipeline import run_forecast
from tests.accuracy.generate_market import generate_market
from tests.accuracy.run_accuracy import aggregate_truth, is_tet_period

FREQ = "W"
HORIZON = 13
ORIGINS = ["2024-01-01", "2024-07-01", "2025-01-01"]

TIER_1_2 = ["moving_average", "holt_winters", "linear_regression"]
WITH_TIER_3 = TIER_1_2 + ["xgboost", "lightgbm"]

# Each guard alone, so a win can be attributed. Combinations only earn a run
# once a single guard shows something.
#
# "none" states every guard EXPLICITLY. An empty dict would fall through to
# whatever config.yaml ships, so the moment a guard became a default the
# baseline row silently became a second copy of the guarded row — which is
# exactly what happened here, and the giveaway was two identical columns.
GUARD_SETTINGS: dict[str, dict[str, Any]] = {
    "none": {"holdout_folds": 0, "stability_penalty": 0.0,
             "one_se_simplicity": False},
    "holdout(1)": {"holdout_folds": 1},
    "holdout(1,tol=0)": {"holdout_folds": 1, "holdout_tolerance": 0.0},
    "stability(0.5)": {"stability_penalty": 0.5},
    "stability(1.0)": {"stability_penalty": 1.0},
    "one_se": {"one_se_simplicity": True},
}


def tet_wmape(
    raw: pd.DataFrame,
    origins: list[str],
    candidates: list[str],
    guards: dict[str, Any],
) -> tuple[float, float, dict[str, int]]:
    """(Tet-window WMAPE, overall WMAPE, how often each model was chosen)."""
    truth = aggregate_truth(raw, FREQ)
    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"])

    tet_scores: list[float] = []
    all_scores: list[float] = []
    chosen: dict[str, int] = {}

    for origin in origins:
        history = raw[raw["date"] < pd.Timestamp(origin)]
        if history.empty:
            continue

        result = run_forecast(
            history, freq=FREQ, horizon=HORIZON,
            candidate_models=candidates,
            selection_overrides={"guards": guards},
        )
        for info in result["per_sku"].values():
            name = str(info.get("best_model"))
            chosen[name] = chosen.get(name, 0) + 1

        prediction = (
            result["forecast"][["date", "sku", "baseline_forecast"]]
            .rename(columns={"baseline_forecast": "forecast"})
        )
        merged = prediction.merge(truth, on=["date", "sku"], how="inner")
        if merged.empty:
            continue
        merged["is_tet"] = merged["date"].map(lambda d: is_tet_period(d, FREQ))

        all_scores.append(wmape(merged["quantity"], merged["forecast"]))
        tet_rows = merged[merged["is_tet"]]
        if not tet_rows.empty:
            tet_scores.append(wmape(tet_rows["quantity"], tet_rows["forecast"]))

    mean = lambda xs: float(sum(xs) / len(xs)) if xs else float("nan")  # noqa: E731
    return mean(tet_scores), mean(all_scores), chosen


def _option(argv: list[str], flag: str) -> Optional[str]:
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def main(argv: Optional[list[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    origins = ORIGINS[:1] if "--quick" in argv else ORIGINS
    seed = int(_option(argv, "--seed") or 20260803)
    only = _option(argv, "--only")
    settings = (
        {k: v for k, v in GUARD_SETTINGS.items() if k in only.split(",")}
        if only else GUARD_SETTINGS
    )

    raw = generate_market(2017, 2025, seed=seed)
    print(f"Synthetic market: {len(raw)} transactions, "
          f"{raw['sku'].nunique()} SKUs, weekly, horizon {HORIZON}, seed {seed}")
    print(f"Origins: {', '.join(origins)}")
    print("Mean Tet-window WMAPE %, lower is better\n")

    header = f"{'guard':<20}" + "".join(f"{name:>16}" for name in ("Tier 1+2", "+ Tier 3"))
    print(header)
    print("-" * len(header))

    picks: dict[tuple[str, str], dict[str, int]] = {}
    for guard_name, guards in settings.items():
        cells = []
        for set_name, candidates in (("Tier 1+2", TIER_1_2), ("+ Tier 3", WITH_TIER_3)):
            started = time.time()
            tet, overall, chosen = tet_wmape(raw, origins, candidates, guards)
            picks[(guard_name, set_name)] = chosen
            cells.append(f"{tet * 100:>10.1f} ({overall * 100:.1f})")
            print(f"  [{guard_name} / {set_name}] {time.time() - started:.0f}s",
                  file=sys.stderr)
        print(f"{guard_name:<20}" + "".join(f"{c:>16}" for c in cells))

    print("\nTet WMAPE % (overall WMAPE %). Model choices per configuration:")
    for (guard_name, set_name), chosen in picks.items():
        summary = ", ".join(f"{k}x{v}" for k, v in sorted(chosen.items()))
        print(f"  {guard_name:<18} {set_name:<10} {summary}")

    print("\nREADING THIS: a guard has to do TWO things — recover the '+ Tier 3'")
    print("column AND leave the 'Tier 1+2' column alone. Only the second matters")
    print("for what ships today, because Tier 3 is not a default candidate.")
    print("Synthetic data: evidence about the METHOD, not a customer promise.")


if __name__ == "__main__":
    main()
