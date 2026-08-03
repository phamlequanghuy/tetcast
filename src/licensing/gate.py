"""The licensing contract: one status object, one provider, one call site.

Deliberately small. Everything commercial-specific — how a licence is stored,
signed, counted or expired — lives behind ``LicenseProvider``, so the engine
never grows a second reason to care.

DESIGN RULES, each with a reason:

1. **Default is unrestricted.** No provider registered means everything is
   allowed and nothing is recorded. A gate that inconveniences the people
   building the product gets deleted by them.
2. **A provider failure never blocks the run.** If a licence file is corrupt or
   a clock is wrong, the customer gets a WARNING and their forecast. Losing a
   planning cycle because our licence check crashed would do more commercial
   damage than an unlicensed run.
3. **Denial is explicit and explains itself.** ``LicenseError`` carries the
   reason, so the UI can say "trial exhausted, contact ..." rather than a
   traceback.
4. **The engine calls this once, at the entry point.** Not per SKU, not per
   model — one check per run, so the seam stays a seam.
5. **One customer action costs one run.** A scenario comparison runs the engine
   six times to answer ONE question; charging a six-run trial for it would end
   the trial inside a single click. ``licensed_operation`` makes the outer
   action the thing that counts, and nested checks verify without spending.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Iterator, Optional

_log = logging.getLogger(__name__)

FEATURE_FORECAST = "forecast"
FEATURE_EXPORT = "export"
FEATURE_COMPARISON = "comparison"


class LicenseError(RuntimeError):
    """Raised when a provider refuses a feature. Carries the reason."""

    def __init__(self, status: "LicenseStatus") -> None:
        super().__init__(status.reason or "Not licensed.")
        self.status = status


@dataclass(frozen=True)
class LicenseStatus:
    """The answer to "may this run proceed, and what should we tell them?".

    Attributes:
        allowed: Whether the feature may run.
        reason: Human-readable explanation — shown to the customer, so it
            should say what to DO, not just that something failed.
        licensee: Who the licence is issued to, when known.
        expires_on: Expiry date, when the licence has one.
        runs_remaining: Runs left, when the licence is run-limited.
        details: Anything else a provider wants to surface.
    """

    allowed: bool = True
    reason: str = ""
    licensee: Optional[str] = None
    expires_on: Optional[date] = None
    runs_remaining: Optional[int] = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_limited(self) -> bool:
        """True when there is anything worth warning the customer about."""
        return self.expires_on is not None or self.runs_remaining is not None


class LicenseProvider:
    """What a commercial build implements. The core only knows this shape."""

    def check(self, feature: str) -> LicenseStatus:
        """Return the status for ``feature`` WITHOUT consuming anything."""
        raise NotImplementedError

    def consume(self, feature: str) -> LicenseStatus:
        """Record that ``feature`` ran, and return the resulting status.

        Separate from ``check`` on purpose: the UI wants to DISPLAY remaining
        runs without spending one.
        """
        return self.check(feature)


class UnrestrictedProvider(LicenseProvider):
    """The default: everything allowed, nothing recorded, nothing to expire."""

    def check(self, feature: str) -> LicenseStatus:
        return LicenseStatus(allowed=True)


_lock = threading.Lock()
_provider: LicenseProvider = UnrestrictedProvider()

# How deep inside a licensed operation this thread currently is. Thread-local
# because the provider is global but "am I inside a comparison right now?" is
# not — two Streamlit sessions must not see each other's nesting.
_active = threading.local()


def set_provider(provider: LicenseProvider) -> None:
    """Install a licence provider. A commercial build calls this at start-up."""
    global _provider
    if not isinstance(provider, LicenseProvider):
        raise TypeError("provider must implement LicenseProvider.")
    with _lock:
        _provider = provider


def reset_provider() -> None:
    """Restore the unrestricted default (used by tests and by the open build)."""
    global _provider
    with _lock:
        _provider = UnrestrictedProvider()


def current_provider() -> LicenseProvider:
    """The provider in force."""
    return _provider


def _safe(call, feature: str) -> LicenseStatus:
    """Run a provider call; never let its failure become the customer's."""
    try:
        status = call(feature)
    except Exception as exc:  # noqa: BLE001 - see design rule 2
        _log.warning("Licence provider failed for %r: %r; allowing.", feature, exc)
        return LicenseStatus(
            allowed=True,
            reason=f"Licence check could not complete ({type(exc).__name__}); "
                   "proceeding. Report this — the licence may need reissuing.",
        )
    if not isinstance(status, LicenseStatus):
        _log.warning("Licence provider returned %r, not a LicenseStatus; allowing.",
                     type(status).__name__)
        return LicenseStatus(allowed=True)
    return status


def licence_status(feature: str = FEATURE_FORECAST) -> LicenseStatus:
    """Inspect the licence WITHOUT consuming a run. Safe to call for display."""
    return _safe(current_provider().check, feature)


def _inherited() -> Optional[LicenseStatus]:
    """The decision of the licensed operation this thread is inside, if any."""
    return getattr(_active, "status", None)


def enforce(feature: str = FEATURE_FORECAST, consume: bool = True) -> LicenseStatus:
    """Gate a feature. Returns the status, or raises ``LicenseError``.

    THE BOUNDARY DECIDES. Inside an authorised operation, nested calls inherit
    that decision instead of asking again. Two things go wrong otherwise, and
    both were found by test rather than by reasoning:

    - The output gate runs INSIDE ``run_forecast``, so on a trial's final run
      the export check would refuse a forecast the same trial had just granted —
      the customer gets numbers they cannot save.
    - A comparison consumes its run first, so every scenario inside it would
      then see an exhausted licence and fail individually.

    Args:
        feature: What is being attempted.
        consume: Whether this counts as a use. False for a dry-run check.

    Raises:
        LicenseError: If the provider refuses. The status (and its reason) is
            attached for the UI to display.
    """
    inherited = _inherited()
    if inherited is not None:
        return inherited

    provider = current_provider()
    status = _safe(provider.consume if consume else provider.check, feature)
    if not status.allowed:
        raise LicenseError(status)
    return status


@contextmanager
def licensed_operation(feature: str = FEATURE_FORECAST) -> Iterator[LicenseStatus]:
    """Charge ONE run for a whole customer action, however many engine calls it makes.

    Enter it around the outer action — a forecast run, a scenario comparison.
    Everything inside inherits the decision made here, so the count follows what
    the customer ASKED FOR rather than how the engine chose to answer it.

    Raises:
        LicenseError: If the operation is not licensed — before any work starts,
            rather than partway through a report.
    """
    status = enforce(feature)
    previous = _inherited()
    _active.status = status
    try:
        yield status
    finally:
        # Restore rather than clear: nesting an operation inside another must
        # not end the outer one early. A leak here would silently stop a trial
        # counting for the rest of the session.
        _active.status = previous
