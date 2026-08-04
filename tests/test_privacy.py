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
