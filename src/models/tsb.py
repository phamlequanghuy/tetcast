"""TSB (Teunter-Syntetos-Babai) forecaster (Tier 2) — implemented.

TSB is for INTERMITTENT demand, like Croston, but it fixes Croston's fatal flaw
for OBSOLESCENCE. Croston only updates its estimate ON a sale, so once a SKU
stops selling Croston freezes at its last level forever — it keeps predicting
"will sell" for a dead product, causing dead stock. TSB instead tracks the
PROBABILITY of a sale and updates it EVERY period (including zero periods), so
when a SKU goes quiet the probability — and the forecast — DECAYS toward zero.
This is exactly right for Tet goods that become obsolete or get replaced year to
year.

Two states, both smoothed:
  - p: probability of a demand occurring. Updated every period — towards 1 on a
       sale period, decaying towards 0 on a zero period.
  - z: average demand size. Updated only on sale periods.
Forecast = p * z (flat per-period demand).

Two smoothing constants (``alpha_prob`` for the probability, ``alpha_size`` for
the size), both defaulting to 0.1 — a low value keeps the estimate stable on
sparse, noisy data while still letting the probability bleed down over a long
zero tail. Croston (stable intermittent) and TSB (decaying intermittent)
complement each other.

Tet note: like Croston, TSB has no natural exog slot, so ``requires_exog`` is
False and Tet is left to other models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from src.models.base import BaseForecaster

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"
_DEFAULT_TSB_CONFIG = {"alpha_prob": 0.1, "alpha_size": 0.1}


def _load_tsb_config() -> dict[str, float]:
    """Read the TSB smoothing constants from config, with safe defaults."""
    cfg = dict(_DEFAULT_TSB_CONFIG)
    try:
        if _CONFIG_PATH.exists():
            with open(_CONFIG_PATH, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            section = (data.get("models", {}) or {}).get("tsb", {}) or {}
            for key in cfg:
                if key in section:
                    cfg[key] = float(section[key])
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return dict(_DEFAULT_TSB_CONFIG)
    return cfg


def _tsb_forecast(values: np.ndarray, alpha_prob: float, alpha_size: float) -> float:
    """TSB per-period demand = smoothed_probability * smoothed_size.

    The probability is updated on EVERY period (it decays over zero periods),
    which is what lets the forecast fade to ~0 for an obsolescent SKU. Returns
    0.0 for an all-zero series.
    """
    nonzero_idx = np.flatnonzero(values != 0)
    if nonzero_idx.size == 0:
        return 0.0

    n = values.size
    z = float(values[nonzero_idx[0]])  # initial size = first observed sale
    p = nonzero_idx.size / n           # initial probability = overall sale rate

    for t in range(n):
        demand = float(values[t])
        if demand != 0.0:
            p = p + alpha_prob * (1.0 - p)
            z = z + alpha_size * (demand - z)
        else:
            p = p + alpha_prob * (0.0 - p)  # decay towards 0 on quiet periods

    return max(p * z, 0.0)


class TSBForecaster(BaseForecaster):
    """TSB forecaster — intermittent demand with obsolescence decay."""

    name = "tsb"
    tier = 2
    requires_exog = False

    def __init__(
        self,
        alpha_prob: Optional[float] = None,
        alpha_size: Optional[float] = None,
    ) -> None:
        super().__init__()
        cfg = _load_tsb_config()
        self.alpha_prob = (
            float(alpha_prob) if alpha_prob is not None else cfg["alpha_prob"]
        )
        self.alpha_size = (
            float(alpha_size) if alpha_size is not None else cfg["alpha_size"]
        )
        for name, value in (("alpha_prob", self.alpha_prob), ("alpha_size", self.alpha_size)):
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1].")
        self._forecast_value: float = 0.0

    def fit(self, y: Any, X: Optional[Any] = None) -> "TSBForecaster":
        """Estimate per-period demand. ``X`` is ignored (no exogenous needs)."""
        arr = np.asarray(y, dtype=float).ravel()
        if arr.size == 0:
            raise ValueError("Cannot fit on an empty series.")
        arr = np.nan_to_num(arr, nan=0.0)  # missing periods -> no-sale
        self._forecast_value = _tsb_forecast(arr, self.alpha_prob, self.alpha_size)
        self._is_fitted = True
        return self

    def predict(self, horizon: int, X: Optional[Any] = None) -> np.ndarray:
        """Return a flat, non-negative per-period demand forecast."""
        self._check_is_fitted()
        if horizon < 1:
            raise ValueError("horizon must be >= 1.")
        value = max(self._forecast_value, 0.0)
        return np.full(horizon, value, dtype=float)
