"""SARIMAX forecaster (Tier 2) — implemented.

How Tet is handled (IMPORTANT): the SEASONAL part (P,D,Q,s) is NOT used to learn
Tet, because Lunar New Year shifts across the solar calendar and a fixed period
would smear the shock onto the wrong months. Instead Tet enters through the
EXOGENOUS regressor (the "X" in SARIMAX), built from Tet features (tet_phase
one-hot with the "normal" reference dropped, plus days_to_tet). SARIMAX models
the series' own AR/I/MA dynamics; Tet is injected as an external driver — the
same separation-of-concerns used for Holt-Winters.

Order selection: defaults to a safe (1,1,1) non-seasonal order for monthly data
(seasonal_order (0,0,0,0) — Tet already handled via exog), overridable in
config. If ``use_auto_arima`` is set AND pmdarima is installed, the order is
auto-selected; pmdarima is optional (it is awkward on Windows) and its absence
silently falls back to the configured order.

ROBUSTNESS (hard requirement): if SARIMAX fails to converge, raises, or the
history is too short, the model DEGRADES to a simple mean forecast instead of
crashing — one bad SKU must never bring the app down. The fallback reason is
logged (via ``logging``, which does not trip ``-W error``).
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml

from src.models.base import BaseForecaster
from src.models.exog import build_tet_exog

_log = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"
_DEFAULT_SARIMAX_CONFIG = {
    "order": (1, 1, 1),
    "seasonal_order": (0, 0, 0, 0),
    "use_auto_arima": False,
}
# Below this many observations a SARIMAX fit is unreliable -> use the fallback.
_MIN_OBS = 10


def _load_sarimax_config() -> dict[str, Any]:
    """Read SARIMAX options from config, with safe defaults."""
    cfg = dict(_DEFAULT_SARIMAX_CONFIG)
    try:
        if _CONFIG_PATH.exists():
            with open(_CONFIG_PATH, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            section = (data.get("models", {}) or {}).get("sarimax", {}) or {}
            if "order" in section:
                cfg["order"] = tuple(section["order"])
            if "seasonal_order" in section:
                cfg["seasonal_order"] = tuple(section["seasonal_order"])
            if "use_auto_arima" in section:
                cfg["use_auto_arima"] = bool(section["use_auto_arima"])
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return dict(_DEFAULT_SARIMAX_CONFIG)
    return cfg


class SarimaxForecaster(BaseForecaster):
    """SARIMAX with Tet injected as an exogenous regressor (no solar seasonality)."""

    name = "sarimax"
    tier = 2
    requires_exog = True

    def __init__(
        self,
        order: Optional[tuple] = None,
        seasonal_order: Optional[tuple] = None,
        use_auto_arima: Optional[bool] = None,
    ) -> None:
        super().__init__()
        cfg = _load_sarimax_config()
        self.order = tuple(order) if order is not None else cfg["order"]
        self.seasonal_order = (
            tuple(seasonal_order) if seasonal_order is not None else cfg["seasonal_order"]
        )
        self.use_auto_arima = (
            bool(use_auto_arima) if use_auto_arima is not None else cfg["use_auto_arima"]
        )
        self._result: Any = None
        self._exog_columns: list[str] = []
        self._fallback_value: float = 0.0
        self.used_fallback: bool = False

    def _enter_fallback(self, reason: str) -> None:
        """Switch to the simple mean fallback and log why."""
        self.used_fallback = True
        self._result = None
        _log.warning("SARIMAX (%s) fell back to mean forecast: %s", self.name, reason)

    def fit(self, y: Any, X: Optional[Any] = None) -> "SarimaxForecaster":
        """Fit SARIMAX with a Tet exog; degrade to a mean fallback on any failure."""
        series = pd.Series(np.asarray(y, dtype=float).ravel())
        if series.size == 0:
            raise ValueError("Cannot fit on an empty series.")
        values = series.interpolate(limit_direction="both").fillna(0.0).to_numpy()
        n = values.size

        mean_level = float(np.nanmean(values))
        self._fallback_value = mean_level if np.isfinite(mean_level) else 0.0

        exog_df = build_tet_exog(X, n)
        self._exog_columns = list(exog_df.columns)
        exog = exog_df.to_numpy(dtype=float) if self._exog_columns else None

        self.used_fallback = False
        self._result = None
        if n < _MIN_OBS:
            self._enter_fallback(f"history too short ({n} < {_MIN_OBS})")
            self._is_fitted = True
            return self

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                order = self._resolve_order(values, exog)
                from statsmodels.tsa.statespace.sarimax import SARIMAX

                model = SARIMAX(
                    values,
                    exog=exog,
                    order=order,
                    seasonal_order=self.seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                self._result = model.fit(disp=False)
        except Exception as exc:  # noqa: BLE001 - robustness is the whole point
            self._enter_fallback(f"fit failed: {exc!r}")

        self._is_fitted = True
        return self

    def _resolve_order(self, values: np.ndarray, exog: Optional[np.ndarray]) -> tuple:
        """Pick the ARIMA order — auto_arima if available/enabled, else config."""
        if not self.use_auto_arima:
            return self.order
        try:
            import pmdarima as pm

            auto = pm.auto_arima(
                values,
                exogenous=exog,
                seasonal=False,
                suppress_warnings=True,
                error_action="ignore",
            )
            return tuple(auto.order)
        except Exception:  # noqa: BLE001 - pmdarima optional / may fail
            return self.order

    def predict(self, horizon: int, X: Optional[Any] = None) -> np.ndarray:
        """Forecast ``horizon`` points (Tet exog built from future periods)."""
        self._check_is_fitted()
        if horizon < 1:
            raise ValueError("horizon must be >= 1.")

        if self._result is None:  # fallback path
            return np.clip(
                np.full(horizon, self._fallback_value, dtype=float), 0.0, None
            )

        exog = None
        if self._exog_columns:
            future = (
                build_tet_exog(X, horizon)
                .reindex(columns=self._exog_columns, fill_value=0.0)
                .fillna(0.0)
            )
            exog = future.to_numpy(dtype=float)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                forecast = self._result.get_forecast(steps=horizon, exog=exog)
                predicted = np.asarray(forecast.predicted_mean, dtype=float)
        except Exception as exc:  # noqa: BLE001 - never crash on a forecast
            _log.warning("SARIMAX forecast failed (%s); using mean: %r", self.name, exc)
            predicted = np.full(horizon, self._fallback_value, dtype=float)

        return np.clip(predicted, 0.0, None)
