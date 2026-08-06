"""UI tests.

The UI holds no forecasting logic, but "thin" is not the same as "cannot be
wrong". It still decides which SKU the demo opens on, how a fraction becomes a
percentage, which scenarios get built, and — the one that actually bit us in
session 26 — it aggregates the RAW, still-uncleaned upload to draw its chart,
so it meets bad data the pipeline has already cleaned out of its own path.

So the data-preparation helpers are separated from the rendering and tested
directly here, and the render path itself is covered by an end-to-end AppTest
run. Everything needs Streamlit; without it the tests skip cleanly.
"""

import importlib
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")

from src.ui import app as ui  # noqa: E402  (after importorskip)


def _raw(skus=("BIG", "small"), n_years: int = 4) -> pd.DataFrame:
    """Raw transactions where BIG outsells `small` 100x."""
    rows = []
    for sku in skus:
        scale = 100 if sku == "BIG" else 1
        for year in range(2020, 2020 + n_years):
            for month in range(1, 13):
                qty = (100 + month) * scale
                rows.append({
                    "date": f"{year}-{month:02d}-15", "sku": sku,
                    "channel": "MT", "region": "North",
                    "quantity": qty, "value": qty * 10,
                })
    return pd.DataFrame(rows)


def _forecast() -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-02-01"] * 2),
        "sku": ["BIG", "BIG", "small", "small"],
        "baseline_forecast": [100.0, 110.0, 1.0, 2.0],
        "adjusted_forecast": [120.0, 130.0, 1.0, 2.0],
        "best_model": ["moving_average"] * 4,
        "wmape": [0.1, 0.1, 0.5, 0.5],
        "wmape_tet": [0.2, 0.2, 0.6, 0.6],
        "wmape_nontet": [0.05, 0.05, 0.4, 0.4],
        "is_tet_period": [True, False, True, False],
        "bias_flag": [False, False, True, True],
    })


def _per_sku() -> dict:
    return {
        "BIG": {"best_model": "holt_winters", "wmape": 0.10, "bias_flag": False,
                "reason": "regular SKU (zero ratio 0.00): chose 'holt_winters'"},
        "small": {"best_model": "croston", "wmape": 0.50, "bias_flag": True,
                  "reason": "intermittent SKU (zero ratio 0.60): chose 'croston'"},
    }


# --- Summary metrics ----------------------------------------------------------
def test_wmape_is_weighted_by_volume_not_averaged() -> None:
    """A thousand tiny SKUs must not drown out the flagship.

    BIG (WMAPE 10%) sells ~100x `small` (WMAPE 50%). A plain mean would report
    30% and make the forecast look far worse than it is for the volume that
    matters; the volume-weighted figure sits close to BIG's 10%.
    """
    metrics = ui.summary_metrics(_forecast(), _per_sku(), _raw())
    assert metrics["volume_weighted_wmape"] < 0.15
    assert metrics["volume_weighted_wmape"] > 0.10


def test_summary_counts_bias_and_intermittent_skus() -> None:
    metrics = ui.summary_metrics(_forecast(), _per_sku(), _raw())
    assert metrics["skus"] == 2
    assert metrics["bias_flagged"] == 1
    assert metrics["intermittent"] == 1      # parsed from the selector's reason
    assert metrics["periods"] == 2


def test_summary_skips_skus_with_no_wmape() -> None:
    """A SKU whose backtest produced nothing must not poison the average."""
    per_sku = {**_per_sku(), "new": {"wmape": float("nan"), "reason": ""}}
    metrics = ui.summary_metrics(_forecast(), per_sku, _raw())
    assert metrics["volume_weighted_wmape"] == metrics["volume_weighted_wmape"]


def test_summary_reports_nan_when_nothing_is_measurable() -> None:
    metrics = ui.summary_metrics(_forecast(), {"x": {"wmape": None}}, _raw())
    assert metrics["volume_weighted_wmape"] != metrics["volume_weighted_wmape"]


def test_volume_lookup_handles_composite_scope_labels() -> None:
    """per_sku keys become 'sku|channel' when grouping by more than SKU."""
    volumes = ui._sku_volumes(_raw())
    assert ui._lookup_volume(volumes, "BIG|MT") == ui._lookup_volume(volumes, "BIG")
    assert ui._lookup_volume(volumes, "does-not-exist") == 0.0


# --- Chart data (the session-26 bug lived here) -------------------------------
def test_chart_data_joins_history_and_forecast() -> None:
    long = ui.chart_data(_raw(), "M", _forecast(), "BIG")
    assert set(long["series"]) == {"history", "baseline_forecast", "adjusted_forecast"}
    assert long["value"].notna().all()
    assert not long.empty


def test_chart_data_survives_unparseable_dates_in_the_raw_upload() -> None:
    """Regression for session 26.

    The chart aggregates the RAW upload, which has NOT been through the
    pipeline's date cleaning. A row like "2021-13-45" used to raise
    DateParseError and blow up the chart while the summary above it rendered
    fine. Bad rows must drop, and the good ones must still plot.
    """
    raw = _raw()
    raw.loc[0, "date"] = "2021-13-45"

    long = ui.chart_data(raw, "M", _forecast(), "BIG")
    assert not long.empty
    assert "history" in set(long["series"])


def test_chart_data_for_an_unknown_sku_is_empty_not_an_error() -> None:
    assert ui.chart_data(_raw(), "M", _forecast(), "no-such-sku").empty


def test_chart_defaults_to_the_highest_volume_sku() -> None:
    """Opening the demo on an alphabetically-first dead SKU shows no Tet shape."""
    skus, index = ui.default_chart_sku(_forecast(), _raw())
    assert skus[index] == "BIG"
    assert skus == sorted(skus), "the picker list should stay alphabetical"


def test_chart_default_is_safe_with_no_forecast() -> None:
    assert ui.default_chart_sku(pd.DataFrame({"sku": []}), _raw()) == [[], 0]


# --- Display formatting --------------------------------------------------------
def test_display_table_scales_wmape_to_percent_without_touching_forecasts() -> None:
    forecast = _forecast()
    display = ui.display_table(forecast)

    assert display["wmape"].iloc[0] == pytest.approx(10.0)      # 0.1 -> 10%
    assert display["baseline_forecast"].iloc[0] == pytest.approx(100.0)
    # The engine's own numbers must be left alone for export.
    pd.testing.assert_frame_equal(forecast, _forecast())


# --- Scenario building ----------------------------------------------------------
def test_scenarios_lead_with_auto_select_as_the_baseline() -> None:
    """Deltas should read as "versus what the tool would do on its own"."""
    scenarios = ui.build_scenarios(["sarimax"])
    assert scenarios[0].name == "Auto-select"
    assert scenarios[1].params["candidate_models"] == ["sarimax"]


def test_scenario_builder_adds_optional_cases_only_when_asked() -> None:
    assert [s.name for s in ui.build_scenarios([])] == ["Auto-select"]

    names = [s.name for s in ui.build_scenarios([], uplift=0.25, drop_covid=True)]
    assert names == ["Auto-select", "Promo +25%", "Excl. COVID"]


def test_built_scenarios_pass_the_engine_validator() -> None:
    """The UI must not be able to construct a scenario the engine rejects."""
    from src.comparison.scenarios import validate_scenarios

    validate_scenarios(ui.build_scenarios(ui._COMPARISON_MODELS, 0.3, True))


# --- Season picker ---------------------------------------------------------------
def test_season_choices_lists_the_tet_seasons_present() -> None:
    seasons = ui._season_choices(_raw())
    assert seasons == sorted(seasons)
    assert 2021 in seasons


def test_season_choices_degrade_quietly_on_unusable_input() -> None:
    assert ui._season_choices(pd.DataFrame({"other": [1]})) == []


# --- Smoke / boot ----------------------------------------------------------------
def test_ui_app_imports() -> None:
    """In-process import (project root already on sys.path)."""
    module = importlib.import_module("src.ui.app")
    # The app exposes a main() entry point and does not run it on import.
    assert hasattr(module, "main")
    assert callable(module.main)


def test_ui_app_imports_under_streamlit_path_layout() -> None:
    """Reproduce `streamlit run`'s sys.path: the script's own directory is on the
    path but the project root is NOT, so `from src...` fails unless app.py adds
    the project root itself. This catches the ModuleNotFoundError that the
    in-process test above cannot (pytest already has the project root on path).
    """
    app_dir = Path(__file__).resolve().parents[1] / "src" / "ui"
    proc = subprocess.run(
        [sys.executable, "-c", "import app"],  # imports app.py, does not run main()
        cwd=str(app_dir),  # so cwd (src/ui) is on path, project root is not
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "ModuleNotFoundError" not in proc.stderr, proc.stderr
    assert proc.returncode == 0, proc.stderr


def test_ui_app_runs_clean() -> None:
    """Actually EXECUTE the app (main()) headless via Streamlit's AppTest and
    assert it renders the initial screen with no exception — catches runtime
    errors in the render path that a bare import would miss."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(_APP_PATH)).run(timeout=60)
    assert not at.exception, at.exception
    assert at.title[0].value == "TetCast"


# --- The full render path, driven end to end -----------------------------------
_APP_PATH = Path(__file__).resolve().parents[1] / "src" / "ui" / "app.py"


def _app_with_upload(raw: pd.DataFrame, timeout: int = 180):
    """Boot the app, upload a CSV and press Run forecast."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(_APP_PATH)).run(timeout=timeout)
    at.file_uploader[0].upload("sales.csv", raw.to_csv(index=False).encode(), "text/csv")
    at.run(timeout=timeout)

    run_button = next(b for b in at.button if b.label == "Run forecast")
    run_button.click().run(timeout=timeout)
    return at


def test_ui_renders_a_real_forecast_end_to_end() -> None:
    """Drive upload -> Run forecast and assert the whole page renders.

    A bare boot test only ever sees the "upload a file" screen, which is why
    the session-26 chart crash reached a live demo. This exercises the summary
    cards, the chart, the per-SKU table and the forecast table for real.
    """
    at = _app_with_upload(_raw(skus=("BIG",), n_years=5))

    assert not at.exception, at.exception
    headers = [h.value for h in at.subheader]
    for section in ("Summary", "Forecast chart", "Per-SKU model selection"):
        assert section in headers
    assert at.metric, "summary metric cards did not render"
    assert at.dataframe, "no tables rendered"


def test_ui_survives_a_dirty_upload_end_to_end() -> None:
    """The pipeline blocks or cleans bad data — the PAGE must still render.

    Every past UI bug has been of this shape: the engine handled the bad row
    correctly and a display path fell over on it anyway.
    """
    raw = _raw(skus=("BIG",), n_years=5)
    raw["quantity"] = raw["quantity"].astype(object)  # allow a non-numeric cell
    raw.loc[0, "date"] = "2021-13-45"                 # unparseable
    raw.loc[1, "quantity"] = "not-a-number"           # non-numeric

    at = _app_with_upload(raw)
    assert not at.exception, at.exception


# --- Licence display and refusal (session 37) ----------------------------------
from datetime import date, timedelta  # noqa: E402

from src.licensing import LicenseStatus, reset_provider, set_provider  # noqa: E402
from src.licensing.trial import TrialProvider  # noqa: E402


@pytest.fixture()
def _open_build():
    """Restore the unrestricted default however the test ends."""
    yield
    reset_provider()


def test_an_open_build_shows_no_licensing_furniture() -> None:
    """The seam must be invisible when nothing is licensed — otherwise the
    owner's own use, and every demo, carries a panel about a licence that does
    not exist."""
    assert ui.licence_banner(LicenseStatus()) is None


def test_the_banner_states_the_terms_while_they_still_hold() -> None:
    """Visible BEFORE it bites, not at the moment it does."""
    expiry = date(2026, 9, 14)
    level, text = ui.licence_banner(LicenseStatus(
        allowed=True, licensee="Acme JSC", runs_remaining=3, expires_on=expiry,
    ))
    assert level == "info"
    assert "Acme JSC" in text and "3 runs remaining" in text
    assert "2026-09-14" in text


def test_the_last_run_is_a_warning_not_a_footnote() -> None:
    """A planner needs to know it is their last one BEFORE clicking Run."""
    level, text = ui.licence_banner(
        LicenseStatus(allowed=True, licensee="Acme", runs_remaining=1)
    )
    assert level == "warning"
    assert "1 run remaining" in text  # singular — it is read by a human


def test_a_refusal_is_shown_as_the_reason_the_engine_gave() -> None:
    """The reason says what to DO; paraphrasing it in the UI would lose that."""
    level, text = ui.licence_banner(LicenseStatus(
        allowed=False, licensee="Acme",
        reason="The trial licence for Acme has used all 3 runs; call sales.",
    ))
    assert level == "error"
    assert "call sales" in text


def test_an_exhausted_licence_reaches_the_user_as_a_message(tmp_path, _open_build) -> None:
    """END TO END, and the whole point of the session: a locked-out customer
    must see the reason, not a Streamlit traceback."""
    set_provider(TrialProvider(
        "Acme JSC", max_runs=0, state_path=tmp_path / "trial.json",
        contact="email sales@example.com",
    ))

    at = _app_with_upload(_raw(skus=("BIG",), n_years=4), timeout=120)

    assert not at.exception, at.exception
    messages = [e.value for e in at.error]
    assert any("Acme JSC" in msg for msg in messages), messages
    assert any("sales@example.com" in msg for msg in messages), messages


def test_showing_the_licence_does_not_spend_a_run(tmp_path, _open_build) -> None:
    """Booting the app renders the panel; rendering must not cost a run."""
    state = tmp_path / "trial.json"
    set_provider(TrialProvider("Acme JSC", max_runs=3, state_path=state))

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(_APP_PATH)).run(timeout=60)
    at.run(timeout=60)

    assert not at.exception, at.exception
    assert any("Acme JSC" in msg.value for msg in at.info), "licence panel missing"
    assert not state.exists(), "displaying the licence consumed a run"


def test_the_chart_drops_a_partial_final_period() -> None:
    """The artefact fixed for the PDF report in session 40 lived here too.

    Uploaded sales almost never end on a period boundary, so the last weekly
    bucket held a day or two and plotted as demand collapsing right before the
    forecast starts — on the screen a planner demos from. Same engine helper as
    the report, so the two cannot diverge on what "history" means.
    """
    raw = _raw(skus=("BIG",), n_years=3)
    raw = raw[raw["date"] <= "2022-12-28"]          # ends mid-week, on a Wednesday

    long = ui.chart_data(raw, "W", _forecast(), "BIG")
    history = long[long["series"] == "history"].sort_values("date")

    assert len(history) > 10
    last, previous = history["value"].iloc[-1], history["value"].iloc[-2]
    # Without the fix the stub bucket holds 3 days of a 7-day week and comes out
    # at 43% of the previous one; with it, complete buckets match exactly. A
    # tight tolerance is what makes this test able to tell those apart.
    assert last == pytest.approx(previous, rel=0.15), (
        f"final bucket {last:.0f} against {previous:.0f} — the stub period is "
        "still being plotted as a demand collapse"
    )
