"""A reference provider for the free-test programme (STRATEGY.md section 3B).

Implements what that programme actually needs: a licence issued to a named
company, valid until a date, good for a limited number of runs.

READ THIS BEFORE RELYING ON IT
------------------------------
**This is an operational control, not a security mechanism.** The state lives
in a JSON file next to the install. Anyone who wants to reset the counter can
delete that file, and anyone who wants to remove the check can edit the source.
That is not a flaw to be fixed here — STRATEGY.md section 4 already concludes
that no technical measure protects code running on someone else's machine, and
that the enforceable protection is the contract.

What it IS good for:

- An honest customer stops when the trial ends, which is the normal case.
- It makes the trial's terms VISIBLE — "2 of 3 runs used, expires 14 Sep" —
  which is a courtesy, not a threat.
- Compiled or obfuscated (PyInstaller / Nuitka / PyArmor, STRATEGY.md section
  4), this becomes the single thing that needs protecting rather than logic
  scattered through the engine.

Design choices worth knowing:

- **Expiry is checked before the run counter.** An expired licence should say
  "expired", not "no runs left" — the customer needs to know which to ask about.
- **The run counter counts FORECASTS, not everything.** Exporting is gated by
  the licence being alive, never by the run count: a trial that produced three
  forecasts and then refuses to write them to Excel has sold nothing. Expiry
  still stops export, which is the case the gate exists for.
- **A corrupt or missing state file does NOT lock the customer out.** It is
  treated as a fresh trial and logged. Bricking a client's planning cycle
  because a JSON file got truncated would cost more than the run.
- **Clock skew is not defended against.** A customer who moves their system
  clock back gets more time. Detecting that reliably needs a server, which
  STRATEGY.md rules out for the on-premise model.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

from src.licensing.gate import (
    FEATURE_COMPARISON,
    FEATURE_FORECAST,
    LicenseProvider,
    LicenseStatus,
)

_log = logging.getLogger(__name__)

DEFAULT_STATE_FILENAME = ".fmcg_trial.json"

# Features that spend a run. Everything else (export, and anything added later
# that merely re-presents work already done) is gated by expiry alone.
RUN_LIMITED_FEATURES = frozenset({FEATURE_FORECAST, FEATURE_COMPARISON})


@dataclass
class TrialProvider(LicenseProvider):
    """A run-limited, optionally date-limited trial licence.

    Args:
        licensee: Company the trial is issued to, shown in the UI.
        max_runs: How many forecast runs the trial allows. None = unlimited.
        expires_on: Last day the trial is valid. None = no expiry.
        state_path: Where the run count is persisted. Defaults to a dotfile in
            the working directory.
        contact: What to tell the customer when the trial ends.
    """

    licensee: str
    max_runs: Optional[int] = 3
    expires_on: Optional[date] = None
    state_path: Optional[Path] = None
    contact: str = "contact your vendor to continue"

    def __post_init__(self) -> None:
        self.state_path = Path(self.state_path or DEFAULT_STATE_FILENAME)

    # --- state ----------------------------------------------------------------
    def _read_state(self) -> dict[str, Any]:
        """Runs used so far. A broken file is treated as a fresh trial."""
        try:
            if not self.state_path.exists():
                return {"runs_used": 0}
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            runs = int(data.get("runs_used", 0))
            return {"runs_used": max(runs, 0)}
        except (OSError, ValueError, TypeError) as exc:
            _log.warning(
                "Trial state at %s unreadable (%r); treating as a fresh trial. "
                "A damaged counter must not block a customer's planning cycle.",
                self.state_path, exc,
            )
            return {"runs_used": 0}

    def _write_state(self, runs_used: int) -> None:
        try:
            self.state_path.write_text(
                json.dumps({"licensee": self.licensee, "runs_used": runs_used}),
                encoding="utf-8",
            )
        except OSError as exc:  # noqa: BLE001 - never fail a run over bookkeeping
            _log.warning("Could not persist trial state to %s: %r",
                         self.state_path, exc)

    # --- contract -------------------------------------------------------------
    def _status(
        self,
        runs_used: int,
        today: Optional[date] = None,
        run_limited: bool = True,
    ) -> LicenseStatus:
        today = today or date.today()

        # Expiry first: "expired" and "out of runs" need different answers.
        if self.expires_on is not None and today > self.expires_on:
            return LicenseStatus(
                allowed=False,
                reason=(
                    f"The trial licence for {self.licensee} expired on "
                    f"{self.expires_on.isoformat()}; {self.contact}."
                ),
                licensee=self.licensee,
                expires_on=self.expires_on,
                runs_remaining=0,
            )

        remaining = (
            None if self.max_runs is None else max(self.max_runs - runs_used, 0)
        )
        if run_limited and remaining is not None and remaining <= 0:
            return LicenseStatus(
                allowed=False,
                reason=(
                    f"The trial licence for {self.licensee} has used all "
                    f"{self.max_runs} runs; {self.contact}."
                ),
                licensee=self.licensee,
                expires_on=self.expires_on,
                runs_remaining=0,
            )

        parts = []
        if remaining is not None:
            parts.append(f"{remaining} of {self.max_runs} runs remaining")
        if self.expires_on is not None:
            parts.append(f"valid until {self.expires_on.isoformat()}")
        return LicenseStatus(
            allowed=True,
            reason=f"Trial licence for {self.licensee}"
                   + (f" — {'; '.join(parts)}." if parts else "."),
            licensee=self.licensee,
            expires_on=self.expires_on,
            runs_remaining=remaining,
            details={"runs_used": runs_used},
        )

    def check(self, feature: str) -> LicenseStatus:
        """Inspect without spending a run — this is what the UI displays."""
        return self._status(
            self._read_state()["runs_used"],
            run_limited=feature in RUN_LIMITED_FEATURES,
        )

    def consume(self, feature: str) -> LicenseStatus:
        """Spend a run, but only if the trial would have allowed it."""
        if feature not in RUN_LIMITED_FEATURES:
            return self.check(feature)

        runs_used = self._read_state()["runs_used"]
        before = self._status(runs_used)
        if not before.allowed:
            return before

        self._write_state(runs_used + 1)
        after = self._status(runs_used + 1)
        if after.allowed:
            return after

        # The verdict belongs to `before`: this run WAS within the licence.
        # `after` only refuses because the counter it just spent is now empty,
        # and returning that verbatim would sell a 3-run trial and deliver 2.
        # The wording still tells the customer this was the last one.
        return replace(
            after,
            allowed=True,
            reason=(
                f"Trial licence for {self.licensee} — final run used "
                f"({self.max_runs} of {self.max_runs}); {self.contact}."
            ),
        )


def load_trial_from_file(path: str | Path) -> Optional[TrialProvider]:
    """Build a TrialProvider from a JSON licence file, or None if unusable.

    Expected shape::

        {"licensee": "Acme JSC", "max_runs": 3, "expires_on": "2026-09-14"}

    Returns None rather than raising: a build that cannot read its licence
    should fall back to whatever the caller decides, not crash on start-up.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        expires = data.get("expires_on")
        return TrialProvider(
            licensee=str(data["licensee"]),
            max_runs=data.get("max_runs"),
            expires_on=datetime.fromisoformat(expires).date() if expires else None,
            state_path=path.with_suffix(".state.json"),
            contact=data.get("contact", "contact your vendor to continue"),
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _log.warning("Licence file %s unusable: %r", path, exc)
        return None
