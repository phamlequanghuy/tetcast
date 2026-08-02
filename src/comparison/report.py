"""Lay scenario results side by side and quantify the difference.

Three views, because three different people read them:

- LONG (``comparison_long``): the standard forecast schema plus a ``scenario``
  column. This is the Power BI / database shape — one row per scenario per
  period per SKU, so a dashboard can slice it however it likes.
- WIDE (``comparison_wide``): one column per scenario. This is the shape a
  planner reads in Excel, where the point is seeing the numbers next to each
  other on one line.
- SUMMARY (``comparison_summary``): one row per scenario with the totals and
  the difference from the baseline, split Tet vs non-Tet. This is the shape a
  decision gets made from.

The deltas are the reason the module exists. Two columns of numbers do not
answer "so what"; "+18.4% over the Tet window, +2.1% outside it" does.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from src.comparison.scenarios import COL_SCENARIO, ComparisonRun
from src.export.schema import OPTIONAL_SCOPE_COLUMNS
from src.ingestion.validator import LEVEL_INFO, LEVEL_WARNING, ValidationMessage

DEFAULT_VALUE_COLUMN = "adjusted_forecast"
_BASE_KEYS = ["date", "sku"]

CODE_SCENARIO_FAILED = "SCENARIO_FAILED"
CODE_SCENARIO_COVERAGE = "SCENARIO_COVERAGE"
CODE_NO_SCENARIOS = "NO_SCENARIOS_SUCCEEDED"
CODE_SCENARIO_FELL_BACK = "SCENARIO_MODEL_FELL_BACK"

# Summary column names.
COL_TOTAL = "total_forecast"
COL_TET = "tet_forecast"
COL_NON_TET = "non_tet_forecast"
COL_DELTA = "delta_vs_baseline"
COL_DELTA_PCT = "delta_vs_baseline_pct"
COL_TET_DELTA = "tet_delta_vs_baseline"
COL_TET_DELTA_PCT = "tet_delta_vs_baseline_pct"


def key_columns(frame: pd.DataFrame) -> list[str]:
    """The columns identifying one forecast cell (scope columns when present)."""
    keys = list(_BASE_KEYS)
    keys.extend(col for col in OPTIONAL_SCOPE_COLUMNS if col in frame.columns)
    return keys


def _first_frame(run: ComparisonRun) -> pd.DataFrame:
    for scenario_run in run.succeeded:
        if not scenario_run.forecast.empty:
            return scenario_run.forecast
    return pd.DataFrame()


def _resolve_baseline(run: ComparisonRun, baseline: Optional[str]) -> Optional[str]:
    """The scenario deltas are measured against.

    Defaults to the first scenario that succeeded — by convention the "as-is"
    case, which is the only sensible thing to compare a proposal to.
    """
    succeeded = run.succeeded
    if not succeeded:
        return None
    if baseline is None:
        return succeeded[0].name
    if run.by_name(baseline) is None:
        raise KeyError(f"Unknown baseline scenario {baseline!r}.")
    return baseline


def comparison_long(run: ComparisonRun) -> pd.DataFrame:
    """Every scenario's forecast stacked, with a ``scenario`` column."""
    parts: list[pd.DataFrame] = []
    for scenario_run in run.succeeded:
        frame = scenario_run.forecast
        if frame.empty:
            continue
        tagged = frame.copy()
        tagged.insert(0, COL_SCENARIO, scenario_run.name)
        parts.append(tagged)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def comparison_wide(
    run: ComparisonRun,
    value_col: str = DEFAULT_VALUE_COLUMN,
    baseline: Optional[str] = None,
    include_deltas: bool = True,
) -> pd.DataFrame:
    """One row per forecast cell, one column per scenario.

    Scenarios are OUTER-joined on the key columns. If they cover different SKUs
    or horizons the union is kept and the gaps stay NaN rather than being
    filled with zero — a missing forecast is not a forecast of nothing.
    ``alignment_warnings`` reports any such gap.
    """
    base = _first_frame(run)
    if base.empty:
        return pd.DataFrame()

    keys = key_columns(base)
    merged: Optional[pd.DataFrame] = None
    for scenario_run in run.succeeded:
        frame = scenario_run.forecast
        if frame.empty or value_col not in frame.columns:
            continue
        part = frame[[*keys, value_col]].rename(columns={value_col: scenario_run.name})
        merged = part if merged is None else merged.merge(part, on=keys, how="outer")

    if merged is None:
        return pd.DataFrame()
    merged = merged.sort_values(keys).reset_index(drop=True)

    reference = _resolve_baseline(run, baseline)
    scenario_cols = [col for col in merged.columns if col not in keys]
    if include_deltas and reference in scenario_cols:
        for name in scenario_cols:
            if name == reference:
                continue
            merged[f"{name}_vs_{reference}"] = merged[name] - merged[reference]
    return merged


def _totals(frame: pd.DataFrame, value_col: str) -> tuple[float, float, float]:
    """(total, Tet-period total, non-Tet total) for one scenario."""
    values = pd.to_numeric(frame[value_col], errors="coerce")
    if "is_tet_period" in frame.columns:
        is_tet = frame["is_tet_period"].astype(bool)
        return (
            float(values.sum()),
            float(values[is_tet].sum()),
            float(values[~is_tet].sum()),
        )
    return float(values.sum()), float("nan"), float("nan")


def _pct(delta: float, reference: float) -> float:
    """Percentage change, or NaN when the baseline is zero (not infinity)."""
    if reference == 0 or not np.isfinite(reference):
        return float("nan")
    return delta / reference


def comparison_summary(
    run: ComparisonRun,
    value_col: str = DEFAULT_VALUE_COLUMN,
    baseline: Optional[str] = None,
) -> pd.DataFrame:
    """One row per scenario: totals, models used, and difference from baseline.

    The Tet split is kept separate on purpose. A scenario can look modest
    overall and still move the Tet window sharply, and the Tet window is where
    the money and the stock-out risk are.

    Failed scenarios appear with NaN totals and their error text, so a reader
    can never mistake "this run produced nothing" for "this run forecast zero".
    """
    reference = _resolve_baseline(run, baseline)
    rows: list[dict[str, object]] = []

    for scenario_run in run.runs:
        frame = scenario_run.forecast
        row: dict[str, object] = {
            COL_SCENARIO: scenario_run.name,
            "description": scenario_run.scenario.description,
            "is_baseline": scenario_run.name == reference,
            "failed": scenario_run.failed,
            "error": scenario_run.error,
        }
        if scenario_run.failed or frame.empty or value_col not in frame.columns:
            row.update({
                "skus": 0, "periods": 0, "models": "",
                COL_TOTAL: float("nan"),
                COL_TET: float("nan"),
                COL_NON_TET: float("nan"),
            })
        else:
            total, tet_total, non_tet = _totals(frame, value_col)
            models = sorted(set(frame["best_model"])) if "best_model" in frame else []
            row.update({
                "skus": int(frame["sku"].nunique()),
                "periods": int(frame["date"].nunique()),
                "models": ", ".join(models),
                COL_TOTAL: total,
                COL_TET: tet_total,
                COL_NON_TET: non_tet,
            })
        rows.append(row)

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    base_rows = summary[summary[COL_SCENARIO] == reference]
    if base_rows.empty:
        summary[COL_DELTA] = float("nan")
        summary[COL_DELTA_PCT] = float("nan")
        summary[COL_TET_DELTA] = float("nan")
        summary[COL_TET_DELTA_PCT] = float("nan")
        return summary

    base_total = float(base_rows[COL_TOTAL].iloc[0])
    base_tet = float(base_rows[COL_TET].iloc[0])
    summary[COL_DELTA] = summary[COL_TOTAL] - base_total
    summary[COL_DELTA_PCT] = [_pct(delta, base_total) for delta in summary[COL_DELTA]]
    summary[COL_TET_DELTA] = summary[COL_TET] - base_tet
    summary[COL_TET_DELTA_PCT] = [
        _pct(delta, base_tet) for delta in summary[COL_TET_DELTA]
    ]
    return summary


def _fallback_warnings(run: ComparisonRun) -> list[ValidationMessage]:
    """Flag scenarios whose forecast did not come from the model they name.

    The selector is deliberately forgiving: a candidate that raises, or a
    series too short to backtest, falls back to moving average so one bad SKU
    cannot kill a run. That is right for a single forecast and actively
    misleading in a comparison — a "SARIMAX" column filled with moving-average
    numbers makes two scenarios look like they agree when one never ran.
    """
    messages: list[ValidationMessage] = []
    for scenario_run in run.succeeded:
        requested = scenario_run.scenario.params.get("candidate_models")
        if not requested or isinstance(requested, (str, bytes)):
            continue
        wanted = {name for name in requested if isinstance(name, str)}
        frame = scenario_run.forecast
        if not wanted or frame.empty or "best_model" not in frame.columns:
            continue

        actual = set(frame["best_model"].dropna().astype(str))
        unexpected = sorted(actual - wanted)
        if unexpected:
            messages.append(
                ValidationMessage(
                    LEVEL_WARNING,
                    CODE_SCENARIO_FELL_BACK,
                    f"Scenario {scenario_run.name!r} asked for "
                    f"{sorted(wanted)} but some SKUs were forecast with "
                    f"{unexpected} instead (the selector fell back). Those "
                    "numbers do not represent the requested model.",
                    affected=unexpected,
                )
            )
    return messages


def alignment_warnings(
    run: ComparisonRun, value_col: str = DEFAULT_VALUE_COLUMN
) -> list[ValidationMessage]:
    """Flag anything that would make the side-by-side misleading."""
    messages: list[ValidationMessage] = []

    for scenario_run in run.failed:
        messages.append(
            ValidationMessage(
                LEVEL_WARNING,
                CODE_SCENARIO_FAILED,
                f"Scenario {scenario_run.name!r} produced no forecast: "
                f"{scenario_run.error}",
                affected=scenario_run.name,
            )
        )

    messages.extend(_fallback_warnings(run))

    succeeded = run.succeeded
    if not succeeded:
        messages.append(
            ValidationMessage(
                LEVEL_WARNING,
                CODE_NO_SCENARIOS,
                "No scenario produced a forecast; there is nothing to compare.",
            )
        )
        return messages

    wide = comparison_wide(run, value_col, include_deltas=False)
    if wide.empty:
        return messages

    keys = key_columns(_first_frame(run))
    incomplete = {
        col: int(wide[col].isna().sum())
        for col in wide.columns
        if col not in keys and wide[col].isna().any()
    }
    if incomplete:
        detail = ", ".join(f"{name} ({count})" for name, count in incomplete.items())
        messages.append(
            ValidationMessage(
                LEVEL_WARNING,
                CODE_SCENARIO_COVERAGE,
                "Scenarios do not cover the same SKUs/periods, so some cells "
                f"are blank: {detail}. Blank means no forecast, NOT zero "
                "demand; totals for those scenarios are not like-for-like.",
                affected=incomplete,
            )
        )
    else:
        messages.append(
            ValidationMessage(
                LEVEL_INFO,
                CODE_SCENARIO_COVERAGE,
                f"All {len(succeeded)} scenarios cover the same "
                f"{len(wide)} forecast cells.",
                affected=len(wide),
            )
        )
    return messages
