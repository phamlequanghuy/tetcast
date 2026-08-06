"""Verification for the two privacy claims STRATEGY.md would not let us make.

Section 2 of STRATEGY.md forbids saying "your data is never stored" and "your
data is never sent to us" until they are true AND verified. These tests are that
verification, and they are written to FAIL if the property is lost:

1. **Nothing is written to disk** except files the customer explicitly asked
   for. Checked by snapshotting the working directory and the OS temp folder
   around a full forecast and every in-memory export, and failing on any new
   file. This is not hypothetical — the audit that prompted this work found the
   Streamlit download buttons writing the forecast into a temp directory, so
   every download put a customer's demand plan on disk.

2. **Nothing is sent over the network.** Checked by making the socket layer
   itself raise, then running the whole pipeline. If any code path opened a
   connection, the run fails.

WHAT THESE TESTS DO NOT COVER, stated so the claim stays honest:
- Whatever the customer's own Python/OS does (page files, antivirus, backups).
- Streamlit's upload buffering, which belongs to Streamlit, not to this code.
- The licence state file, which is a deliberate write and is asserted below to
  contain no customer data.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pandas as pd
import pytest

from src.export.in_memory import (
    forecast_csv_bytes,
    forecast_excel_bytes,
    powerbi_bytes,
    report_pdf_bytes,
)
from src.pipeline import run_forecast


def _raw() -> pd.DataFrame:
    """A small but real market: four years of two SKUs."""
    dates = pd.date_range("2021-01-04", "2024-12-30", freq="D")
    rows = []
    for sku, scale in (("CONFIDENTIAL_SKU_A", 100.0), ("CONFIDENTIAL_SKU_B", 7.0)):
        for date in dates:
            lift = 2.5 if date.month in (1, 2) else 1.0
            rows.append({
                "date": date.date().isoformat(), "sku": sku, "channel": "MT",
                "region": "North", "quantity": scale * lift,
                "value": scale * lift * 10,
            })
    return pd.DataFrame(rows)


def _snapshot(*roots: Path) -> set[Path]:
    """Every file under the given roots, right now."""
    found: set[Path] = set()
    for root in roots:
        if root.exists():
            found |= {p for p in root.rglob("*") if p.is_file()}
    return found


def _forecast_and_export(raw: pd.DataFrame) -> dict:
    """A full run plus every in-memory export — the whole customer journey."""
    result = run_forecast(raw, freq="W", horizon=6,
                          candidate_models=["moving_average", "holt_winters"])
    assert not result["blocked"]

    assert forecast_csv_bytes(result["forecast"]).startswith(b"date,")
    assert forecast_excel_bytes(result["forecast"])[:2] == b"PK"    # xlsx is a zip
    assert powerbi_bytes(result["forecast"])["data"]
    assert report_pdf_bytes(result, raw=raw, freq="W").startswith(b"%PDF")
    return result


# --- 1. nothing is written to disk ----------------------------------------------
def test_a_full_run_and_every_export_write_no_files(tmp_path: Path, monkeypatch) -> None:
    """THE claim: process in memory, leave nothing behind.

    The working directory and the temp folder are both redirected into the test
    sandbox, so a stray write anywhere lands where this test can see it.
    """
    work = tmp_path / "work"
    temp = tmp_path / "temp"
    work.mkdir()
    temp.mkdir()

    monkeypatch.chdir(work)
    for var in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(var, str(temp))
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(temp))

    before = _snapshot(work, temp)
    _forecast_and_export(_raw())
    after = _snapshot(work, temp)

    created = sorted(str(p) for p in after - before)
    assert not created, f"these files were written during a run: {created}"


def test_an_explicit_export_is_the_only_thing_that_writes(tmp_path: Path) -> None:
    """The file exporters still write — that is what they are FOR.

    The claim is "nothing incidental", not "nothing ever". A customer asking for
    a CSV gets a CSV, in the place they named.
    """
    from src.export.csv_exporter import export_csv

    result = run_forecast(_raw(), freq="W", horizon=4,
                          candidate_models=["moving_average"])
    target = tmp_path / "asked_for" / "forecast.csv"
    export_csv(result["forecast"], target)

    written = _snapshot(tmp_path)
    assert written == {target}, "an export wrote more than the file requested"


def test_the_licence_state_file_holds_no_customer_data(tmp_path: Path) -> None:
    """The one deliberate incidental write. It must be bookkeeping only."""
    import json

    from src.licensing import reset_provider, set_provider
    from src.licensing.trial import TrialProvider

    state = tmp_path / "trial.json"
    set_provider(TrialProvider("Acme JSC", max_runs=3, state_path=state))
    try:
        run_forecast(_raw(), freq="W", horizon=4,
                     candidate_models=["moving_average"])
    finally:
        reset_provider()

    written = json.loads(state.read_text(encoding="utf-8"))
    assert set(written) <= {"licensee", "runs_used"}
    assert "CONFIDENTIAL_SKU" not in state.read_text(encoding="utf-8")


# --- 2. nothing is sent over the network ----------------------------------------
class _NetworkBlocked(AssertionError):
    """Raised INSTEAD of opening a socket, so any attempt fails the test."""


@pytest.fixture()
def _no_network(monkeypatch):
    """Make the socket layer itself refuse. Nothing subtle survives this."""
    def _refuse(*args, **kwargs):
        raise _NetworkBlocked(
            "the engine attempted a network connection; the on-premise claim "
            "in STRATEGY.md section 2 depends on this never happening"
        )

    monkeypatch.setattr(socket, "socket", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)
    monkeypatch.setattr(socket, "getaddrinfo", _refuse)
    return _refuse


def test_a_full_run_and_every_export_make_no_network_calls(_no_network) -> None:
    """No telemetry, no licence server, no model download, no update check."""
    _forecast_and_export(_raw())


def test_the_guard_itself_works(_no_network) -> None:
    """A test that cannot fail proves nothing — check the trap is armed."""
    with pytest.raises(_NetworkBlocked):
        socket.create_connection(("example.com", 80))


# --- 3. the in-memory exports are not a second implementation --------------------
def test_in_memory_bytes_match_the_file_exporters(tmp_path: Path) -> None:
    """A privacy improvement must not quietly change what a customer receives."""
    from src.export.csv_exporter import export_csv
    from src.export.powerbi_exporter import export_powerbi

    result = run_forecast(_raw(), freq="W", horizon=4,
                          candidate_models=["moving_average"])
    forecast = result["forecast"]

    csv_path = Path(export_csv(forecast, tmp_path / "f.csv"))
    assert csv_path.read_bytes().replace(b"\r\n", b"\n") == \
        forecast_csv_bytes(forecast).replace(b"\r\n", b"\n")

    exported = export_powerbi(forecast, tmp_path / "p.csv")
    in_memory = powerbi_bytes(forecast)
    assert Path(exported["data"]).read_bytes().replace(b"\r\n", b"\n") == \
        in_memory["data"].replace(b"\r\n", b"\n")
    assert Path(exported["schema"]).read_text(encoding="utf-8") == \
        in_memory["schema"].decode("utf-8")


def test_the_pdf_built_in_memory_is_a_real_document() -> None:
    """Charts are where a renderer is most tempted to use a scratch file."""
    result = run_forecast(_raw(), freq="W", horizon=4,
                          candidate_models=["moving_average"])
    pdf = report_pdf_bytes(result, raw=_raw(), freq="W")

    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 5_000, "suspiciously small for a charted report"


# --- the in-memory exports ARE the exports (session 42 mutation gaps) ------------
# Only CSV and Power BI were compared byte-for-byte against the file exporters.
# Excel, the comparison exports and the PDF were merely smelled ("starts with PK",
# "starts with %PDF"), so almost any mutation inside those functions survived —
# 30 of 46, the worst score in the codebase. These close that: whatever the
# customer downloads must be what the file exporter would have written.
def _workbook(data: bytes) -> dict:
    """Sheet name -> rows, so two workbooks can be compared by CONTENT.

    Not by raw bytes: an xlsx embeds a creation timestamp, so identical
    spreadsheets differ as files. Content equality is the property that matters
    and the one a mutation would break.
    """
    import io as _io

    from openpyxl import load_workbook

    book = load_workbook(_io.BytesIO(data))
    return {
        name: [tuple(row) for row in book[name].iter_rows(values_only=True)]
        for name in book.sheetnames
    }


def test_the_in_memory_workbook_matches_the_file_exporter(tmp_path: Path) -> None:
    from src.export.excel_exporter import export_excel

    result = run_forecast(_raw(), freq="W", horizon=4,
                          candidate_models=["moving_average"])
    forecast = result["forecast"]

    on_disk = Path(export_excel(forecast, tmp_path / "f.xlsx"))
    assert _workbook(on_disk.read_bytes()) == _workbook(forecast_excel_bytes(forecast))


def test_the_in_memory_comparison_exports_match_the_file_exporters(tmp_path: Path) -> None:
    from src.comparison.scenarios import Scenario, run_scenarios
    from src.export.comparison_exporter import (
        export_comparison_csv,
        export_comparison_excel,
    )
    from src.export.in_memory import comparison_csv_bytes, comparison_excel_bytes

    run = run_scenarios(
        _raw(),
        [Scenario("Base", "As-is."), Scenario("MA", "Forced moving average.",
                                              {"candidate_models": ["moving_average"]})],
        freq="W", horizon=4, candidate_models=["moving_average"],
    )

    csv_path = Path(export_comparison_csv(run, tmp_path / "c.csv"))
    assert csv_path.read_bytes().replace(b"\r\n", b"\n") == \
        comparison_csv_bytes(run).replace(b"\r\n", b"\n")

    xlsx_path = Path(export_comparison_excel(run, tmp_path / "c.xlsx"))
    assert _workbook(xlsx_path.read_bytes()) == _workbook(comparison_excel_bytes(run))


def test_the_in_memory_pdf_is_the_same_document_as_the_file_one(tmp_path: Path) -> None:
    """A PDF embeds a creation date, so the bytes cannot match exactly. Size is
    the discriminating property available without a PDF parser: dropping a
    section or a chart changes it by kilobytes, while the timestamp differs by
    a handful of bytes."""
    from src.export.pdf_exporter import export_pdf

    raw = _raw()
    result = run_forecast(raw, freq="W", horizon=4,
                          candidate_models=["moving_average"])

    on_disk = Path(export_pdf(result, tmp_path / "r.pdf", raw=raw, freq="W"))
    in_memory = report_pdf_bytes(result, raw=raw, freq="W")

    assert in_memory.startswith(b"%PDF")
    file_size = on_disk.stat().st_size
    assert abs(len(in_memory) - file_size) < file_size * 0.02, (
        f"in-memory PDF is {len(in_memory)} bytes against {file_size} on disk — "
        "the two paths are producing different documents"
    )


def test_the_in_memory_workbook_carries_the_wide_sheet_when_asked(tmp_path: Path) -> None:
    """The optional wide sheet ships OFF, so nothing exercised that branch and
    every mutation inside it survived. A client who turns it on gets it from the
    download button, not only from a written file."""
    from src.export.excel_exporter import export_excel

    result = run_forecast(_raw(), freq="W", horizon=4,
                          candidate_models=["moving_average"])
    forecast = result["forecast"]

    on_disk = _workbook(
        Path(export_excel(forecast, tmp_path / "w.xlsx", include_wide=True)).read_bytes()
    )
    in_memory = _workbook(forecast_excel_bytes(forecast, include_wide=True))

    assert "wide" in in_memory, "the wide sheet was requested and is missing"
    assert in_memory == on_disk

    # And via CONFIG rather than the argument, which is how a client turns it on.
    # Passing include_wide=True explicitly skips the config read entirely, so on
    # its own the check above cannot tell a working read from a broken one.
    from_config = _workbook(
        forecast_excel_bytes(forecast, config={"include_wide_sheet": True})
    )
    assert "wide" in from_config, "the config key no longer reaches the workbook"


def test_the_in_memory_pdf_is_gated_like_every_other_export() -> None:
    """`report_pdf_bytes` runs the forecast through prepare_output purely for the
    side effect — the output gate AND the licence check. Lose that call and the
    UI's PDF download becomes the one export that escapes both, because
    build_report will happily produce the document regardless.

    The existing licence test covers export_pdf, the FILE path. This covers the
    one the download button actually uses.
    """
    from src.licensing import (
        LicenseError,
        LicenseProvider,
        LicenseStatus,
        reset_provider,
        set_provider,
    )

    class Denied(LicenseProvider):
        def check(self, feature: str) -> LicenseStatus:
            return LicenseStatus(allowed=False, reason="Trial expired; call sales.")

    raw = _raw()
    result = run_forecast(raw, freq="W", horizon=4,
                          candidate_models=["moving_average"])

    set_provider(Denied())
    try:
        with pytest.raises(LicenseError):
            report_pdf_bytes(result, raw=raw, freq="W")
    finally:
        reset_provider()


def test_the_in_memory_pdf_refuses_a_forecast_the_output_gate_would_reject() -> None:
    """Same call, other half of its job: a PDF must not carry a shape the CSV
    export would have rejected."""
    raw = _raw()
    result = run_forecast(raw, freq="W", horizon=4,
                          candidate_models=["moving_average"])
    result["forecast"] = result["forecast"].drop(columns=["best_model"])

    with pytest.raises(KeyError):
        report_pdf_bytes(result, raw=raw, freq="W")


def test_the_in_memory_pdf_renders_a_run_that_produced_no_rows() -> None:
    """An unblocked run can still come back empty. The gate is skipped for it on
    purpose — prepare_output on a frame with no columns would raise — and the
    document should say "no SKUs", not fail.

    This is also what distinguishes the guard from a weaker one: `and` skips the
    gate for an empty frame, `or` would push it through and crash here. The frame
    has to be empty of COLUMNS as well as rows — a zero-row slice keeps its
    columns, so prepare_output accepts it and both versions behave identically.
    """
    raw = _raw()
    result = run_forecast(raw, freq="W", horizon=4,
                          candidate_models=["moving_average"])
    result["forecast"] = pd.DataFrame()          # no rows AND no columns

    pdf = report_pdf_bytes(result, raw=raw, freq="W")
    assert pdf.startswith(b"%PDF")
