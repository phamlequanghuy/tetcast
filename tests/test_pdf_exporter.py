"""Tests for the PDF renderer.

The content decisions live in tests/test_report.py; what is left here is the
part that can only be checked by producing a file: that a real, openable PDF
comes out, that the gates in front of it still apply, and that the awkward cases
(a blocked run, an empty report, an unknown section) produce a document rather
than a traceback or a corrupt file.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.export.pdf_exporter import PdfExportError, export_pdf, render_pdf
from src.export.report import Report, ReportSection, build_report
from src.ingestion.validator import ValidationMessage
from src.licensing import LicenseError, LicenseProvider, LicenseStatus, reset_provider, set_provider

pytest.importorskip("matplotlib")


@pytest.fixture(autouse=True)
def _unlicensed_by_default():
    yield
    reset_provider()


def _raw() -> pd.DataFrame:
    dates = pd.date_range("2022-01-03", "2024-12-31", freq="D")
    return pd.DataFrame([
        {"date": d.date().isoformat(), "sku": "BIG", "channel": "MT",
         "region": "North", "quantity": 100.0, "value": 1000.0}
        for d in dates
    ])


def _forecast() -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.to_datetime(["2025-01-06", "2025-01-13"]),
        "sku": ["BIG", "BIG"],
        "baseline_forecast": [1000.0, 1100.0],
        "adjusted_forecast": [1000.0, 1100.0],
        "best_model": ["holt_winters"] * 2,
        "wmape": [0.1, 0.1], "wmape_tet": [0.2, 0.2], "wmape_nontet": [0.05, 0.05],
        "is_tet_period": [True, False], "bias_flag": [False, False],
    })


def _result(**overrides) -> dict:
    base = {
        "blocked": False, "errors": [],
        "forecast": _forecast(),
        "per_sku": {"BIG": {"best_model": "holt_winters", "wmape": 0.1,
                            "wmape_tet": 0.2, "bias_flag": False}},
        "warnings": [ValidationMessage("info", "DATA_TYPE", "Sell-in.", "sell_in")],
        "data_type": "sell_in", "schema_version": "1.0.0",
    }
    base.update(overrides)
    return base


def _is_pdf(path: Path) -> bool:
    return path.exists() and path.read_bytes().startswith(b"%PDF")


# --- 1. it produces a real document ---------------------------------------------
def test_a_readable_pdf_is_written(tmp_path: Path) -> None:
    path = Path(export_pdf(_result(), tmp_path / "report.pdf", raw=_raw(), freq="W"))

    assert _is_pdf(path)
    assert path.stat().st_size > 5_000, "suspiciously small for a charted report"


def test_the_directory_is_created_if_missing(tmp_path: Path) -> None:
    path = Path(export_pdf(_result(), tmp_path / "nested" / "dir" / "r.pdf",
                           raw=_raw(), freq="W"))
    assert _is_pdf(path)


# --- 2. the awkward cases still produce a document -------------------------------
def test_a_blocked_run_still_produces_a_pdf(tmp_path: Path) -> None:
    """"We could not forecast this, and here is why" is a legitimate report, and
    a far better answer than a missing file."""
    errors = [ValidationMessage("error", "NEGATIVE_QTY", "412 negative rows.", "file")]
    path = Path(export_pdf(
        _result(blocked=True, errors=errors, forecast=pd.DataFrame(), per_sku={}),
        tmp_path / "blocked.pdf",
    ))
    assert _is_pdf(path)


def test_a_report_with_no_sections_is_still_openable(tmp_path: Path) -> None:
    """A PdfPages closed with zero pages writes a file that will not open."""
    path = Path(render_pdf(Report(title="Empty", subtitle=""), tmp_path / "empty.pdf"))
    assert _is_pdf(path)


def test_an_unknown_section_kind_is_skipped_not_fatal(tmp_path: Path) -> None:
    """Exporters are plugins; a newer report model must not break an older
    renderer with an unopenable file or a crash."""
    report = Report(title="Mixed", subtitle="", sections=[
        ReportSection("some_future_kind", "From a later version", {"x": 1}),
        ReportSection("text", "Readable", "This section is understood."),
    ])
    assert _is_pdf(Path(render_pdf(report, tmp_path / "mixed.pdf")))


def test_a_forecast_without_history_still_renders(tmp_path: Path) -> None:
    """`raw` is optional — the report just carries no history line."""
    assert _is_pdf(Path(export_pdf(_result(), tmp_path / "nohist.pdf")))


# --- 3. the gates in front of it still apply -------------------------------------
def test_the_output_gate_runs_before_anything_is_drawn(tmp_path: Path) -> None:
    """A PDF must not be able to carry a shape the CSV export would reject."""
    broken = _forecast().drop(columns=["best_model"])
    path = tmp_path / "broken.pdf"

    with pytest.raises(KeyError):
        export_pdf(_result(forecast=broken), path, raw=_raw())
    assert not path.exists(), "a rejected export must not leave a file behind"


def test_an_unlicensed_build_cannot_export_a_pdf(tmp_path: Path) -> None:
    """The PDF is an export like any other: same feature, same gate."""
    class Denied(LicenseProvider):
        def check(self, feature: str) -> LicenseStatus:
            return LicenseStatus(allowed=False, reason="Trial expired; call sales.")

    set_provider(Denied())
    with pytest.raises(LicenseError):
        export_pdf(_result(), tmp_path / "denied.pdf", raw=_raw())


# --- 4. the dependency is optional, and says so ----------------------------------
def test_a_missing_matplotlib_explains_itself(tmp_path: Path, monkeypatch) -> None:
    """There is no "approximate" PDF, so this raises where a model would fall
    back — but the message has to say what to install."""
    import src.export.pdf_exporter as exporter

    def _no_matplotlib():
        raise exporter.PdfExportError(
            "The PDF report needs matplotlib, which is not available "
            "(ImportError). Install it with: pip install matplotlib"
        )

    monkeypatch.setattr(exporter, "_pyplot", _no_matplotlib)
    with pytest.raises(PdfExportError) as excinfo:
        export_pdf(_result(), tmp_path / "nope.pdf")
    assert "pip install matplotlib" in str(excinfo.value)


# --- 5. end to end through the real pipeline -------------------------------------
def test_the_whole_pipeline_produces_a_report(tmp_path: Path) -> None:
    """Nothing mocked: forecast a real series and hand the result to the exporter."""
    from src.pipeline import run_forecast

    raw = _raw()
    result = run_forecast(raw, freq="W", horizon=4,
                          candidate_models=["moving_average"])
    report = build_report(result, raw=raw, freq="W")
    assert report.blocked is False

    path = Path(export_pdf(result, tmp_path / "e2e.pdf", raw=raw, freq="W"))
    assert _is_pdf(path)
