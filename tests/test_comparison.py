"""Tests for multi-scenario comparison — the decision-support report.

The failure mode this feature must not have is a comparison that LOOKS
authoritative while comparing the wrong things: a scenario that quietly did not
run, a column labelled with a model that never produced it, or a blank cell
read as zero demand. Most of these tests are about exactly that.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.adjustment.overrides import PROMO_UPLIFT, Override
from src.comparison.report import (
    CODE_NO_SCENARIOS,
    CODE_SCENARIO_COVERAGE,
    CODE_SCENARIO_FAILED,
    CODE_SCENARIO_FELL_BACK,
    COL_DELTA_PCT,
    COL_TET,
    COL_TET_DELTA_PCT,
    COL_TOTAL,
    alignment_warnings,
    comparison_long,
    comparison_summary,
    comparison_wide,
    key_columns,
)
from src.comparison.scenarios import (
    COL_SCENARIO,
    Scenario,
    model_scenarios,
    run_scenarios,
    validate_scenarios,
)
from src.export.comparison_exporter import (
    export_comparison_csv,
    export_comparison_excel,
)
from src.export.schema import COMPARISON_SCHEMA_VERSION, prepare_comparison_output
from src.ingestion.validator import messages_with_code

FAST = ["moving_average", "linear_regression"]


def _history(n_years: int = 6, skus: tuple[str, ...] = ("SKU001",)) -> pd.DataFrame:
    rows = []
    for sku in skus:
        for year in range(2019, 2019 + n_years):
            for month in range(1, 13):
                qty = 100 + (40 if month in (1, 2) else 0) + month
                rows.append({
                    "date": f"{year}-{month:02d}-15", "sku": sku,
                    "channel": "MT", "region": "North",
                    "quantity": qty, "value": qty * 10,
                })
    return pd.DataFrame(rows)


def _base_and_promo() -> list[Scenario]:
    return [
        Scenario("Base", "As-is plan."),
        Scenario(
            "Promo +25%", "Tet trade deal.",
            {"overrides": [Override(type=PROMO_UPLIFT, value=0.25,
                                    author="planner", reason="Tet deal")]},
        ),
    ]


def _run(scenarios, raw=None, **kwargs):
    params = {"freq": "M", "horizon": 3, "candidate_models": FAST, **kwargs}
    return run_scenarios(raw if raw is not None else _history(), scenarios, **params)


# --- Scenario definitions are validated BEFORE any expensive work ------------
def test_empty_scenario_list_raises() -> None:
    with pytest.raises(ValueError):
        validate_scenarios([])


def test_duplicate_names_raise() -> None:
    """Two scenarios sharing a name would collapse into one report column."""
    with pytest.raises(ValueError, match="Duplicate"):
        validate_scenarios([Scenario("A"), Scenario("A")])


def test_blank_name_raises() -> None:
    with pytest.raises(ValueError):
        validate_scenarios([Scenario("   ")])


def test_name_colliding_with_a_key_column_raises() -> None:
    with pytest.raises(ValueError, match="collides"):
        validate_scenarios([Scenario("sku")], reserved_names=["date", "sku"])


def test_unknown_parameter_raises_rather_than_being_ignored() -> None:
    """A typo'd parameter would make the scenario a silent duplicate of base.

    The planner would then read "no difference" as a finding instead of a bug.
    """
    with pytest.raises(ValueError, match="unknown parameter"):
        validate_scenarios([Scenario("Typo", "", {"excluded_year": [2021]})])


def test_unknown_model_name_raises() -> None:
    """Nothing downstream would catch this: the selector falls back instead.

    A mistyped model silently yields a valid-looking forecast under the wrong
    label — fatal in a report whose purpose is comparing models.
    """
    with pytest.raises(ValueError, match="unknown model"):
        validate_scenarios([Scenario("Typo", "", {"candidate_models": ["sarimaxx"]})])


def test_known_model_names_and_factories_are_accepted() -> None:
    validate_scenarios([
        Scenario("Registry names", "", {"candidate_models": ["sarimax", "croston"]}),
        Scenario("Factories", "", {"candidate_models": {"custom": lambda: None}}),
    ])


# --- Running ------------------------------------------------------------------
def test_scenarios_run_and_differ_as_configured() -> None:
    run = _run(_base_and_promo())
    assert len(run.succeeded) == 2

    summary = comparison_summary(run)
    promo = summary[summary[COL_SCENARIO] == "Promo +25%"].iloc[0]
    assert promo[COL_DELTA_PCT] == pytest.approx(0.25, abs=1e-6)
    assert promo[COL_TET_DELTA_PCT] == pytest.approx(0.25, abs=1e-6)


def test_shared_arguments_are_overridden_by_scenario_params() -> None:
    run = _run([
        Scenario("Six periods", "", {"horizon": 6}),
        Scenario("Default horizon", ""),
    ])
    periods = {r.name: r.forecast["date"].nunique() for r in run.succeeded}
    assert periods == {"Six periods": 6, "Default horizon": 3}


def test_progress_callback_reports_each_scenario() -> None:
    seen: list[tuple[int, int, str]] = []
    _run(_base_and_promo(), progress_callback=lambda i, n, name: seen.append((i, n, name)))
    assert seen == [(1, 2, "Base"), (2, 2, "Promo +25%")]


def test_a_failing_scenario_does_not_lose_the_others() -> None:
    """One bad scenario must not destroy an otherwise valid comparison."""
    run = _run([
        Scenario("Good", ""),
        Scenario("Bad", "", {"freq": "not-a-frequency"}),
    ])
    assert [r.name for r in run.succeeded] == ["Good"]
    assert [r.name for r in run.failed] == ["Bad"]
    assert run.failed[0].error


def test_failed_scenario_is_never_reported_as_zero_demand() -> None:
    """A blank total means "no forecast", which is not the same as zero."""
    run = _run([Scenario("Good", ""), Scenario("Bad", "", {"freq": "nope"})])
    bad = comparison_summary(run).set_index(COL_SCENARIO).loc["Bad"]
    assert bool(bad["failed"]) is True
    assert pd.isna(bad[COL_TOTAL])
    assert bad["error"]


# --- The silent-mislabelling guard -------------------------------------------
def test_silent_model_fallback_is_reported() -> None:
    """A valid model can still fall back — the column would then lie.

    One year of history is too short to backtest, so the selector substitutes
    moving average. Without this warning the report shows moving-average
    numbers under a "sarimax" heading.
    """
    run = _run([Scenario("SARIMAX only", "", {"candidate_models": ["sarimax"]})],
               raw=_history(n_years=1), candidate_models=None)
    warnings = messages_with_code(alignment_warnings(run), CODE_SCENARIO_FELL_BACK)

    assert warnings, "fallback to another model was not reported"
    assert "moving_average" in warnings[0].message


def test_no_fallback_warning_when_the_requested_model_was_used() -> None:
    run = _run([Scenario("MA", "", {"candidate_models": ["moving_average"]})])
    assert not messages_with_code(alignment_warnings(run), CODE_SCENARIO_FELL_BACK)


# --- Report shapes ------------------------------------------------------------
def test_long_format_tags_every_row_with_its_scenario() -> None:
    run = _run(_base_and_promo())
    long = comparison_long(run)
    assert set(long[COL_SCENARIO]) == {"Base", "Promo +25%"}
    assert len(long) == sum(len(r.forecast) for r in run.succeeded)


def test_wide_format_puts_scenarios_side_by_side_with_deltas() -> None:
    run = _run(_base_and_promo())
    wide = comparison_wide(run)
    keys = key_columns(run.succeeded[0].forecast)

    for col in [*keys, "Base", "Promo +25%", "Promo +25%_vs_Base"]:
        assert col in wide.columns
    assert len(wide) == len(run.succeeded[0].forecast)
    row = wide.iloc[0]
    assert row["Promo +25%_vs_Base"] == pytest.approx(row["Promo +25%"] - row["Base"])


def test_deltas_can_be_switched_off() -> None:
    wide = comparison_wide(_run(_base_and_promo()), include_deltas=False)
    assert not [col for col in wide.columns if "_vs_" in col]


def test_baseline_defaults_to_the_first_scenario_and_can_be_chosen() -> None:
    run = _run(_base_and_promo())
    assert comparison_summary(run).set_index(COL_SCENARIO).loc["Base", "is_baseline"]

    chosen = comparison_summary(run, baseline="Promo +25%").set_index(COL_SCENARIO)
    assert chosen.loc["Promo +25%", "is_baseline"]
    assert chosen.loc["Promo +25%", COL_DELTA_PCT] == pytest.approx(0.0)


def test_unknown_baseline_raises() -> None:
    with pytest.raises(KeyError):
        comparison_summary(_run(_base_and_promo()), baseline="nope")


def test_summary_splits_tet_from_non_tet() -> None:
    """A scenario can look modest overall and still move the Tet window hard."""
    summary = comparison_summary(_run(_base_and_promo()))
    assert COL_TET in summary.columns
    assert (summary[COL_TET] <= summary[COL_TOTAL] + 1e-9).all()


def test_zero_baseline_gives_nan_percentage_not_infinity() -> None:
    run = _run(_base_and_promo())
    summary = comparison_summary(run)
    summary.loc[:, COL_TOTAL] = 0.0
    # Recomputing against a zero baseline must not produce inf.
    from src.comparison.report import _pct
    assert pd.isna(_pct(5.0, 0.0))


# --- Misaligned scenarios ------------------------------------------------------
def test_partial_coverage_is_warned_and_left_blank_not_zeroed() -> None:
    """Different horizons make totals non-comparable; say so, don't fill in 0."""
    run = _run([Scenario("Short", "", {"horizon": 3}),
                Scenario("Long", "", {"horizon": 6})])
    wide = comparison_wide(run)
    warnings = messages_with_code(alignment_warnings(run), CODE_SCENARIO_COVERAGE)

    assert wide["Short"].isna().any(), "missing cells were filled in"
    assert warnings and warnings[0].level == "warning"


def test_matching_coverage_reports_info() -> None:
    warnings = messages_with_code(
        alignment_warnings(_run(_base_and_promo())), CODE_SCENARIO_COVERAGE
    )
    assert warnings and warnings[0].level == "info"


def test_failed_scenario_produces_a_warning() -> None:
    run = _run([Scenario("Good", ""), Scenario("Bad", "", {"freq": "nope"})])
    assert messages_with_code(alignment_warnings(run), CODE_SCENARIO_FAILED)


def test_all_scenarios_failing_is_reported_not_crashed() -> None:
    run = _run([Scenario("Bad", "", {"freq": "nope"})])
    assert messages_with_code(alignment_warnings(run), CODE_NO_SCENARIOS)
    assert comparison_long(run).empty
    assert comparison_wide(run).empty


def test_multi_sku_comparison_keeps_scope_columns() -> None:
    run = _run(_base_and_promo(), raw=_history(skus=("SKU001", "SKU002")),
               group_cols=["sku", "channel"])
    wide = comparison_wide(run)
    assert "channel" in wide.columns
    assert set(wide["sku"]) == {"SKU001", "SKU002"}


# --- Export (OUTPUT GATE) -----------------------------------------------------
def test_comparison_output_gate_requires_the_scenario_column() -> None:
    run = _run(_base_and_promo())
    without = comparison_long(run).drop(columns=[COL_SCENARIO])
    with pytest.raises(KeyError, match="scenario"):
        prepare_comparison_output(without)


def test_comparison_schema_is_the_forecast_schema_plus_scenario() -> None:
    """Pinned with literal names: this is a customer-facing contract."""
    gated = prepare_comparison_output(comparison_long(_run(_base_and_promo())))
    assert list(gated.columns) == [
        "scenario", "date", "sku",
        "baseline_forecast", "adjusted_forecast", "best_model",
        "wmape", "wmape_tet", "wmape_nontet", "is_tet_period", "bias_flag",
    ]
    assert COMPARISON_SCHEMA_VERSION == "1.0.0"


def test_csv_export_round_trips(tmp_path: Path) -> None:
    run = _run(_base_and_promo())
    path = export_comparison_csv(run, tmp_path / "comparison.csv")
    back = pd.read_csv(path)
    assert set(back[COL_SCENARIO]) == {"Base", "Promo +25%"}
    assert len(back) == len(comparison_long(run))


def test_excel_export_leads_with_the_summary_sheet(tmp_path: Path) -> None:
    """The answer must be on the first sheet, not buried."""
    path = export_comparison_excel(_run(_base_and_promo()), tmp_path / "c.xlsx")
    sheets = pd.read_excel(path, sheet_name=None)
    assert list(sheets) == ["summary", "side_by_side", "long"]
    assert COL_SCENARIO in sheets["summary"].columns


def test_export_refuses_when_nothing_succeeded(tmp_path: Path) -> None:
    run = _run([Scenario("Bad", "", {"freq": "nope"})])
    with pytest.raises(ValueError, match="nothing to export"):
        export_comparison_csv(run, tmp_path / "empty.csv")


# --- Convenience --------------------------------------------------------------
def test_model_scenarios_builds_one_scenario_per_model() -> None:
    scenarios = model_scenarios(["moving_average", "holt_winters"])
    assert [s.name for s in scenarios] == ["moving_average", "holt_winters"]
    assert scenarios[0].params["candidate_models"] == ["moving_average"]
    validate_scenarios(scenarios)


def test_model_comparison_runs_end_to_end() -> None:
    run = _run(model_scenarios(["moving_average", "linear_regression"]),
               candidate_models=None)
    summary = comparison_summary(run)
    assert len(run.succeeded) == 2
    assert set(summary[COL_SCENARIO]) == {"moving_average", "linear_regression"}
    assert summary[COL_TOTAL].notna().all()
