"""Hierarchical reconciliation (Tier 3) — NOT a per-series forecaster.

The capability is implemented, in ``src.hierarchy.reconcile``. It is not here,
and it is not a ``BaseForecaster``, because it genuinely is not one.

Every other model in this registry forecasts ONE series: ``fit(y)`` learns from
a history, ``predict(horizon)`` extends it. Reconciliation takes a SET of
series arranged in a parent/child hierarchy and makes them add up. There is no
single ``y`` to fit and no single series to extend, so implementing the
interface would mean writing a ``fit`` that cannot mean anything — a class that
type-checks and lies.

This class therefore stays registered (so tooling that enumerates Tier 3 sees
it) but refuses to pretend, raising a message that points at the real API:

    from src.hierarchy.reconcile import reconcile, allocate_top_down

    hierarchy, messages = reconcile(forecast, levels=["region", "sku"])

See ``src/hierarchy/reconcile.py`` for bottom-up rollup, top-down allocation
from a board target, and coherence checking.
"""

from __future__ import annotations

from typing import Any, Optional

from src.models.base import BaseForecaster

_NOT_A_FORECASTER = (
    "hierarchical reconciliation is not a per-series forecaster: it operates "
    "on a SET of series with a parent/child structure, so it has no single "
    "series to fit or extend. Use src.hierarchy.reconcile instead — "
    "reconcile(forecast, levels=['region', 'sku']) for bottom-up coherence, or "
    "allocate_top_down(...) to split a company target down to SKUs."
)


class HierarchicalForecaster(BaseForecaster):
    """Registered placeholder that redirects to the real reconciliation API."""

    name = "hierarchical"
    tier = 3
    requires_exog = False

    def fit(self, y: Any, X: Optional[Any] = None) -> "HierarchicalForecaster":
        raise NotImplementedError(_NOT_A_FORECASTER)

    def predict(self, horizon: int, X: Optional[Any] = None) -> Any:
        raise NotImplementedError(_NOT_A_FORECASTER)
