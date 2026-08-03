"""Tests for the commercial licensing seam (CLAUDE.md section 5).

Two obligations pull against each other here, and both are tested:

1. The seam must be INVISIBLE by default. The open build, the test suite and
   the owner's own use must behave exactly as if licensing did not exist — a
   gate that gets in the way of building the product ends up deleted.
2. When a build DOES install a provider, the gate must actually gate, and must
   fail toward letting the customer work. A licence check that crashes a
   planning cycle costs more than an unlicensed run.

What is NOT claimed: none of this is a security boundary. STRATEGY.md section 4
already concludes the enforceable protection is legal, not technical. The tests
below pin behaviour, not tamper-resistance.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from src.comparison.scenarios import Scenario, run_scenarios
from src.export.csv_exporter import export_csv
from src.export.excel_exporter import export_excel
from src.export.powerbi_exporter import export_powerbi
from src.licensing import (
    LicenseError,
    LicenseProvider,
    LicenseStatus,
    UnrestrictedProvider,
    current_provider,
    enforce,
    licence_status,
    licensed_operation,
    reset_provider,
    set_provider,
)
from src.licensing.gate import FEATURE_FORECAST
from src.licensing.trial import TrialProvider, load_trial_from_file
from src.pipeline import run_forecast


@pytest.fixture(autouse=True)
def _unrestricted_by_default():
    """Every test starts and ends with the default provider.

    Without this, one test installing a trial licence would silently gate every
    later test in the session.
    """
    reset_provider()
    yield
    reset_provider()


def _raw(years: int = 4) -> pd.DataFrame:
    rows = []
    for year in range(2026 - years, 2026):
        for month in range(1, 13):
            for day in (5, 20):
                rows.append({
                    "date": f"{year}-{month:02d}-{day:02d}", "sku": "A",
                    "channel": "MT", "region": "North",
                    "quantity": 100 + month, "value": (100 + month) * 10,
                })
    return pd.DataFrame(rows)


# --- 1. invisible by default ---------------------------------------------------
def test_default_provider_is_unrestricted() -> None:
    assert isinstance(current_provider(), UnrestrictedProvider)
    assert licence_status().allowed is True


def test_enforce_is_a_no_op_by_default() -> None:
    for _ in range(100):
        assert enforce(FEATURE_FORECAST).allowed is True


def test_default_status_advertises_no_limits() -> None:
    """Nothing to warn the customer about, so the UI shows nothing."""
    assert licence_status().is_limited is False


def test_the_engine_runs_normally_with_no_licence_installed() -> None:
    result = run_forecast(_raw(), freq="M", horizon=3,
                          candidate_models=["moving_average"])
    assert not result["blocked"]
    assert len(result["forecast"]) == 3


# --- 2. when a provider IS installed -------------------------------------------
def test_a_denying_provider_blocks_the_run_with_its_reason() -> None:
    class Denied(LicenseProvider):
        def check(self, feature: str) -> LicenseStatus:
            return LicenseStatus(allowed=False, reason="Trial exhausted; call sales.")

    set_provider(Denied())
    with pytest.raises(LicenseError) as excinfo:
        run_forecast(_raw(), freq="M", horizon=3,
                     candidate_models=["moving_average"])

    assert "Trial exhausted" in str(excinfo.value)
    assert excinfo.value.status.allowed is False


def test_set_provider_rejects_something_that_is_not_a_provider() -> None:
    with pytest.raises(TypeError):
        set_provider(object())  # type: ignore[arg-type]


# --- 3. failing toward the customer --------------------------------------------
def test_a_crashing_provider_allows_the_run_and_says_why() -> None:
    """Design rule: our licence bug must not cost them a planning cycle."""
    class Exploding(LicenseProvider):
        def check(self, feature: str) -> LicenseStatus:
            raise RuntimeError("licence server on fire")

    set_provider(Exploding())
    status = enforce(FEATURE_FORECAST)
    assert status.allowed is True
    assert "could not complete" in status.reason


def test_a_provider_returning_junk_allows_the_run() -> None:
    class Confused(LicenseProvider):
        def check(self, feature: str):
            return "yes"  # type: ignore[return-value]

    set_provider(Confused())
    assert enforce(FEATURE_FORECAST).allowed is True


# --- 4. the trial provider ------------------------------------------------------
def test_trial_counts_runs_down_and_then_refuses(tmp_path: Path) -> None:
    trial = TrialProvider("Acme JSC", max_runs=3, state_path=tmp_path / "s.json")
    set_provider(trial)

    for expected in (2, 1, 0):
        assert enforce(FEATURE_FORECAST).runs_remaining == expected

    with pytest.raises(LicenseError) as excinfo:
        enforce(FEATURE_FORECAST)
    assert "all 3 runs" in str(excinfo.value)
    assert "Acme JSC" in str(excinfo.value)


def test_checking_the_licence_does_not_spend_a_run(tmp_path: Path) -> None:
    """The UI displays "2 of 3 remaining" — displaying must not cost one."""
    trial = TrialProvider("Acme", max_runs=3, state_path=tmp_path / "s.json")
    set_provider(trial)

    for _ in range(10):
        assert licence_status().runs_remaining == 3
    assert enforce(FEATURE_FORECAST).runs_remaining == 2


def test_expiry_is_reported_before_the_run_limit(tmp_path: Path) -> None:
    """The customer needs to know WHICH to ask about, so order matters."""
    trial = TrialProvider(
        "Acme", max_runs=99, expires_on=date.today() - timedelta(days=1),
        state_path=tmp_path / "s.json",
    )
    set_provider(trial)

    with pytest.raises(LicenseError) as excinfo:
        enforce(FEATURE_FORECAST)
    assert "expired" in str(excinfo.value)
    assert "runs" not in str(excinfo.value).split("expired")[0]


def test_an_unexpired_trial_reports_both_limits(tmp_path: Path) -> None:
    trial = TrialProvider(
        "Acme", max_runs=5, expires_on=date.today() + timedelta(days=30),
        state_path=tmp_path / "s.json",
    )
    status = trial.check(FEATURE_FORECAST)
    assert status.allowed and status.is_limited
    assert "5 of 5 runs remaining" in status.reason
    assert "valid until" in status.reason


def test_a_refused_run_does_not_consume_anything(tmp_path: Path) -> None:
    """Refusing must not keep incrementing a counter that is already spent."""
    state = tmp_path / "s.json"
    trial = TrialProvider("Acme", max_runs=1, state_path=state)

    trial.consume(FEATURE_FORECAST)
    used_after_first = json.loads(state.read_text())["runs_used"]
    trial.consume(FEATURE_FORECAST)
    trial.consume(FEATURE_FORECAST)
    assert json.loads(state.read_text())["runs_used"] == used_after_first


def test_a_corrupt_state_file_does_not_lock_the_customer_out(tmp_path: Path) -> None:
    """Bricking a planning cycle over a truncated JSON file is not acceptable."""
    state = tmp_path / "s.json"
    state.write_text("{ this is not json", encoding="utf-8")

    trial = TrialProvider("Acme", max_runs=3, state_path=state)
    assert trial.check(FEATURE_FORECAST).allowed is True


def test_unlimited_trial_has_no_run_ceiling(tmp_path: Path) -> None:
    trial = TrialProvider("Acme", max_runs=None, state_path=tmp_path / "s.json")
    set_provider(trial)
    for _ in range(20):
        assert enforce(FEATURE_FORECAST).allowed is True


def test_trial_gates_the_real_pipeline(tmp_path: Path) -> None:
    """End to end: the seam actually reaches run_forecast."""
    set_provider(TrialProvider("Acme", max_runs=1, state_path=tmp_path / "s.json"))

    first = run_forecast(_raw(), freq="M", horizon=3,
                         candidate_models=["moving_average"])
    assert not first["blocked"]

    with pytest.raises(LicenseError):
        run_forecast(_raw(), freq="M", horizon=3,
                     candidate_models=["moving_average"])


# --- 5. loading a licence file --------------------------------------------------
def test_licence_file_is_loaded(tmp_path: Path) -> None:
    path = tmp_path / "licence.json"
    path.write_text(json.dumps({
        "licensee": "Acme JSC", "max_runs": 3,
        "expires_on": "2030-01-31", "contact": "sales@example.com",
    }), encoding="utf-8")

    trial = load_trial_from_file(path)
    assert trial is not None
    assert trial.licensee == "Acme JSC"
    assert trial.max_runs == 3
    assert trial.expires_on == date(2030, 1, 31)


@pytest.mark.parametrize("content", ["not json at all", '{"max_runs": 3}'])
def test_an_unusable_licence_file_returns_none_rather_than_raising(
    tmp_path: Path, content: str
) -> None:
    """A build that cannot read its licence must not crash on start-up."""
    path = tmp_path / "licence.json"
    path.write_text(content, encoding="utf-8")
    assert load_trial_from_file(path) is None


def test_a_missing_licence_file_returns_none(tmp_path: Path) -> None:
    assert load_trial_from_file(tmp_path / "absent.json") is None


# --- 6. one customer action costs one run (session 37) --------------------------
def _counting_provider(max_runs: int, path: Path) -> TrialProvider:
    return TrialProvider("Acme", max_runs=max_runs, state_path=path)


def test_a_comparison_costs_one_run_not_one_per_scenario(tmp_path: Path) -> None:
    """The planner asked ONE question; the engine's answer took four forecasts.

    Charging per scenario would end a three-run trial inside a single click,
    and the report would come back half "failed" — the worst possible first
    impression during a free evaluation.
    """
    trial = _counting_provider(3, tmp_path / "s.json")
    set_provider(trial)

    scenarios = [
        Scenario("Auto-select", "Best model per SKU."),
        Scenario("MA", "Forced moving average.",
                 {"candidate_models": ["moving_average"]}),
        Scenario("HW", "Forced Holt-Winters.",
                 {"candidate_models": ["moving_average"]}),
    ]
    run = run_scenarios(_raw(), scenarios, freq="M", horizon=3,
                        candidate_models=["moving_average"])

    assert len(run.succeeded) == 3, [r.error for r in run.failed]
    assert json.loads((tmp_path / "s.json").read_text())["runs_used"] == 1
    assert licence_status().runs_remaining == 2


def test_an_unlicensed_comparison_refuses_before_any_scenario_runs(
    tmp_path: Path,
) -> None:
    """One clear message beats a report full of failed scenarios.

    run_scenarios catches every per-scenario exception on purpose, so a
    LicenseError raised INSIDE the loop would be swallowed into an error string
    on each row. The gate is outside the loop for exactly that reason.
    """
    state = tmp_path / "s.json"
    set_provider(_counting_provider(1, state))
    run_forecast(_raw(), freq="M", horizon=3, candidate_models=["moving_average"])

    with pytest.raises(LicenseError):
        run_scenarios(_raw(), [Scenario("Auto-select", "")], freq="M", horizon=3,
                      candidate_models=["moving_average"])


def test_work_inside_an_authorised_operation_inherits_the_decision(
    tmp_path: Path,
) -> None:
    """The boundary decides once; the work inside is not re-interrogated.

    A trial with ONE run must still deliver that run in full — including the
    output gate, which runs inside it and would otherwise see a spent counter.
    """
    state = tmp_path / "s.json"
    set_provider(_counting_provider(1, state))

    with licensed_operation(FEATURE_FORECAST):
        for _ in range(5):
            assert enforce(FEATURE_FORECAST).allowed is True
    assert json.loads(state.read_text())["runs_used"] == 1


def test_the_boundary_itself_is_still_enforced(tmp_path: Path) -> None:
    """Inheritance must not become a way in: the outer call still asks."""
    set_provider(_denying())
    with pytest.raises(LicenseError):
        with licensed_operation(FEATURE_FORECAST):
            pytest.fail("the operation body must never run")


def test_the_operation_state_is_restored_after_a_failure() -> None:
    """A crash inside an operation must not leave the thread permanently inside it.

    If it did, every later run in that Streamlit session would inherit a stale
    authorisation — the trial would silently stop counting.
    """
    with pytest.raises(ValueError):
        with licensed_operation(FEATURE_FORECAST):
            raise ValueError("scenario blew up")

    calls: list[str] = []

    class Counting(LicenseProvider):
        def check(self, feature: str) -> LicenseStatus:
            return LicenseStatus(allowed=True)

        def consume(self, feature: str) -> LicenseStatus:
            calls.append(feature)
            return LicenseStatus(allowed=True)

    set_provider(Counting())
    enforce(FEATURE_FORECAST)
    assert calls == [FEATURE_FORECAST], "depth leaked; the run was not counted"


# --- 7. export is gated, but never charged ---------------------------------------
def _denying(reason: str = "Trial exhausted; contact your vendor.") -> LicenseProvider:
    class Denied(LicenseProvider):
        def check(self, feature: str) -> LicenseStatus:
            return LicenseStatus(allowed=False, reason=reason)

    return Denied()


def _exportable() -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.to_datetime(["2026-01-01", "2026-02-01"]),
        "sku": ["A", "A"],
        "baseline_forecast": [100.0, 110.0],
        "adjusted_forecast": [100.0, 110.0],
        "best_model": ["moving_average"] * 2,
        "wmape": [0.1, 0.1], "wmape_tet": [0.2, 0.2], "wmape_nontet": [0.05, 0.05],
        "is_tet_period": [True, False], "bias_flag": [False, False],
    })


def test_exporting_does_not_spend_a_run(tmp_path: Path) -> None:
    """The forecast was already paid for; writing it to a second file format
    must not cost another run, or a 3-run trial buys one forecast and no files."""
    state = tmp_path / "s.json"
    set_provider(_counting_provider(3, state))

    for _ in range(4):
        export_csv(_exportable(), tmp_path / "out.csv")
    assert not state.exists() or json.loads(state.read_text())["runs_used"] == 0


def test_an_unlicensed_build_cannot_export(tmp_path: Path) -> None:
    """An EXPIRED licence is the case this exists for."""
    set_provider(_denying())
    with pytest.raises(LicenseError) as excinfo:
        export_csv(_exportable(), tmp_path / "out.csv")
    assert "Trial exhausted" in str(excinfo.value)


def test_every_exporter_goes_through_the_same_gate(tmp_path: Path) -> None:
    """Pins the choke point: adding an exporter that bypasses prepare_output
    would silently ship an ungated export path."""
    set_provider(_denying())
    for export in (
        lambda: export_csv(_exportable(), tmp_path / "out.csv"),
        lambda: export_excel(_exportable(), tmp_path / "out.xlsx"),
        lambda: export_powerbi(_exportable(), tmp_path / "pbi.csv"),
    ):
        with pytest.raises(LicenseError):
            export()


def test_the_open_build_exports_freely(tmp_path: Path) -> None:
    """No provider registered: the gate must be invisible."""
    assert Path(export_csv(_exportable(), tmp_path / "out.csv")).exists()


def test_export_still_works_after_the_runs_are_used_up(tmp_path: Path) -> None:
    """A trial that produced three forecasts and then refuses to write them to
    Excel has sold nothing. The run counter counts forecasts, not files."""
    state = tmp_path / "s.json"
    set_provider(_counting_provider(1, state))
    run_forecast(_raw(), freq="M", horizon=3, candidate_models=["moving_average"])

    with pytest.raises(LicenseError):  # a further FORECAST is refused
        run_forecast(_raw(), freq="M", horizon=3,
                     candidate_models=["moving_average"])

    assert Path(export_csv(_exportable(), tmp_path / "out.csv")).exists()


def test_an_expired_licence_stops_export(tmp_path: Path) -> None:
    """Expiry is the case the export gate exists for."""
    set_provider(TrialProvider(
        "Acme", max_runs=99, expires_on=date.today() - timedelta(days=1),
        state_path=tmp_path / "s.json",
    ))
    with pytest.raises(LicenseError) as excinfo:
        export_csv(_exportable(), tmp_path / "out.csv")
    assert "expired" in str(excinfo.value)
