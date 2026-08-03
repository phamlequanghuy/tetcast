"""Commercial licensing extension point (CLAUDE.md section 5).

WHAT THIS IS, AND WHAT IT IS NOT
--------------------------------
This is a SEAM, not a security boundary. STRATEGY.md section 4 is blunt about
why: Python is interpreted, anything shipped to a customer's machine can be
read, and the enforceable protection is legal — contract, NDA, commercial
licence — not code. A licence check in source is removable by anyone who wants
to remove it.

What a seam is still worth:

- It makes the free-test programme OPERABLE. "Three runs, then it locks" needs
  somewhere to count runs, and STRATEGY.md section 3 option B is built on that.
- It gives a compiled or obfuscated build ONE place to protect instead of
  logic sprinkled through the engine.
- It keeps the engine honest: the core never learns about licensing, so the
  open build and the commercial build run identical forecasting code.

DEFAULT BEHAVIOUR: UNRESTRICTED
-------------------------------
With nothing registered, ``UnrestrictedProvider`` allows everything and records
nothing. Development, tests and the owner's own use are untouched — a licensing
layer that got in the way of building the product would simply be removed.

A commercial build registers a provider at start-up and changes nothing else:

    from src.licensing import set_provider
    from src.licensing.trial import TrialProvider

    set_provider(TrialProvider(licensee="Acme JSC", max_runs=3))

See ``gate`` for the contract and ``trial`` for a reference implementation.
"""

from src.licensing.gate import (  # noqa: F401
    FEATURE_COMPARISON,
    FEATURE_EXPORT,
    FEATURE_FORECAST,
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

__all__ = [
    "FEATURE_COMPARISON",
    "FEATURE_EXPORT",
    "FEATURE_FORECAST",
    "LicenseError",
    "LicenseProvider",
    "LicenseStatus",
    "UnrestrictedProvider",
    "current_provider",
    "enforce",
    "licence_status",
    "licensed_operation",
    "reset_provider",
    "set_provider",
]
