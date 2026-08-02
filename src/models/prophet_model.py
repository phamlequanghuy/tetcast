"""Prophet forecaster (Tier 2) — implemented.

How Tet is handled: Prophet (Meta) has a built-in holiday mechanism, which is
the most natural way to model Tet. We declare mung 1 Tet for every supported
year as a CUSTOM HOLIDAY (dates straight from the hardcoded ``tet_lookup``
table) with a window (``lower_window`` / ``upper_window``) so Prophet learns the
pre-Tet buildup and post-Tet collapse around the shifting holiday. This differs
from SARIMAX (Tet injected via exog): here Tet IS a holiday and Prophet learns
its effect across the moving calendar dates itself.

Because Prophet is calendar-based, it needs real dates: supply them via an X
DataFrame/dict with a ``date`` column (or a y Series with a DatetimeIndex).
Optional ``promo`` / ``price`` columns are added as extra regressors.

ROBUSTNESS (hard requirement, same as SARIMAX): if Prophet is not installed,
fails to converge, raises, has no usable dates, or the history is too short, the
model DEGRADES to a simple mean forecast (``used_fallback`` flag, logged) — it
never crashes. Prophet is imported LAZILY inside fit, so an environment without
Prophet still loads this module and simply runs in fallback mode.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml

from src.calendar.tet_lookup import get_supported_year_range, get_tet_date
from src.models.base import BaseForecaster

_log = logging.getLogger(__name__)
# Prophet / cmdstanpy are very chatty on stderr; quiet them (these are logging
# records, not Python warnings, so this is unrelated to -W error).
for _noisy in ("prophet", "cmdstanpy"):
    logging.getLogger(_noisy).setLevel(logging.CRITICAL)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"
_DEFAULT_PROPHET_CONFIG: dict[str, Any] = {
    "lower_window": -42,
    "upper_window": 21,
    "yearly_seasonality": "auto",
    "weekly_seasonality": False,
    "daily_seasonality": False,
}
_MIN_OBS = 6


def _load_prophet_config() -> dict[str, Any]:
    """Read Prophet options from config, with safe defaults."""
    cfg = dict(_DEFAULT_PROPHET_CONFIG)
    try:
        if _CONFIG_PATH.exists():
            with open(_CONFIG_PATH, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            section = (data.get("models", {}) or {}).get("prophet", {}) or {}
            for key in cfg:
                if key in section:
                    cfg[key] = section[key]
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return dict(_DEFAULT_PROPHET_CONFIG)
    return cfg


def _build_tet_holidays(lower_window: int, upper_window: int) -> pd.DataFrame:
    """Holiday frame: mung 1 Tet for every supported year, with a window."""
    min_year, max_year = get_supported_year_range()
    rows = [
        {
            "holiday": "tet",
            "ds": pd.Timestamp(get_tet_date(year)),
            "lower_window": lower_window,
            "upper_window": upper_window,
        }
        for year in range(min_year, max_year + 1)
    ]
    return pd.DataFrame(rows)


def _as_xframe(X: Optional[Any]) -> Optional[pd.DataFrame]:
    """Coerce X (dict/DataFrame) to a DataFrame, or None."""
    if isinstance(X, dict):
        return pd.DataFrame(X)
    if isinstance(X, pd.DataFrame):
        return X.reset_index(drop=True)
    return None


class ProphetForecaster(BaseForecaster):
    """Prophet with Tet declared as a custom holiday (with buildup/collapse window)."""

    name = "prophet"
    tier = 2
    requires_exog = True  # needs calendar dates (and optional promo/price)

    def __init__(
        self,
        lower_window: Optional[int] = None,
        upper_window: Optional[int] = None,
    ) -> None:
        super().__init__()
        cfg = _load_prophet_config()
        self.lower_window = (
            int(lower_window) if lower_window is not None else int(cfg["lower_window"])
        )
        self.upper_window = (
            int(upper_window) if upper_window is not None else int(cfg["upper_window"])
        )
        self._cfg = cfg
        self._model: Any = None
        self._freq: Optional[str] = None
        self._regressors: list[str] = []
        self._fallback_value: float = 0.0
        self.used_fallback: bool = False

    def _enter_fallback(self, reason: str) -> None:
        self.used_fallback = True
        self._model = None
        _log.warning("Prophet (%s) fell back to mean forecast: %s", self.name, reason)

    def _extract_dates(
        self, original_y: Any, X: Optional[Any], n: int
    ) -> Optional[pd.DatetimeIndex]:
        """Find calendar dates from X['date'] or a y DatetimeIndex (else None)."""
        xframe = _as_xframe(X)
        if xframe is not None and "date" in xframe.columns:
            ds = pd.to_datetime(xframe["date"], format="mixed")
            return pd.DatetimeIndex(ds) if len(ds) == n else None
        if (
            isinstance(original_y, pd.Series)
            and isinstance(original_y.index, pd.DatetimeIndex)
            and len(original_y.index) == n
        ):
            return original_y.index
        return None

    def fit(self, y: Any, X: Optional[Any] = None) -> "ProphetForecaster":
        """Fit Prophet with Tet holidays; degrade to a mean fallback on any failure."""
        series = pd.Series(np.asarray(y, dtype=float).ravel())
        if series.size == 0:
            raise ValueError("Cannot fit on an empty series.")
        values = series.interpolate(limit_direction="both").fillna(0.0).to_numpy()
        n = values.size

        mean_level = float(np.nanmean(values))
        self._fallback_value = mean_level if np.isfinite(mean_level) else 0.0
        self.used_fallback = False
        self._model = None
        self._regressors = []

        dates = self._extract_dates(y, X, n)
        if dates is None:
            self._enter_fallback("no calendar dates available for Prophet")
            self._is_fitted = True
            return self
        if n < _MIN_OBS:
            self._enter_fallback(f"history too short ({n} < {_MIN_OBS})")
            self._is_fitted = True
            return self

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from prophet import Prophet

                frame = pd.DataFrame({"ds": dates, "y": values})
                self._freq = pd.infer_freq(frame["ds"]) or "MS"
                holidays = _build_tet_holidays(self.lower_window, self.upper_window)
                model = Prophet(
                    holidays=holidays,
                    yearly_seasonality=self._cfg["yearly_seasonality"],
                    weekly_seasonality=self._cfg["weekly_seasonality"],
                    daily_seasonality=self._cfg["daily_seasonality"],
                )
                xframe = _as_xframe(X)
                if xframe is not None:
                    for col in ("promo", "price"):
                        if col in xframe.columns:
                            frame[col] = (
                                pd.to_numeric(xframe[col], errors="coerce")
                                .fillna(0.0)
                                .to_numpy()
                            )
                            model.add_regressor(col)
                            self._regressors.append(col)
                model.fit(frame)
                self._model = model
        except Exception as exc:  # noqa: BLE001 - robustness is the whole point
            self._enter_fallback(f"fit failed: {exc!r}")

        self._is_fitted = True
        return self

    def _future_frame(self, X: Optional[Any], horizon: int) -> pd.DataFrame:
        """Build the future dataframe (ds + any regressors) for the horizon."""
        xframe = _as_xframe(X)
        future_ds: Optional[pd.DatetimeIndex] = None
        if xframe is not None and "date" in xframe.columns:
            ds = pd.to_datetime(xframe["date"], format="mixed")
            if len(ds) == horizon:
                future_ds = pd.DatetimeIndex(ds)
        if future_ds is None:
            extended = self._model.make_future_dataframe(
                periods=horizon, freq=self._freq or "MS", include_history=False
            )
            future_ds = pd.DatetimeIndex(extended["ds"])[-horizon:]

        frame = pd.DataFrame({"ds": future_ds})
        for col in self._regressors:
            col_values = np.zeros(horizon, dtype=float)
            if xframe is not None and col in xframe.columns:
                col_values = (
                    pd.to_numeric(xframe[col], errors="coerce").fillna(0.0).to_numpy()
                )
            frame[col] = col_values
        return frame

    def predict(self, horizon: int, X: Optional[Any] = None) -> np.ndarray:
        """Forecast ``horizon`` points (Tet holidays applied to future dates)."""
        self._check_is_fitted()
        if horizon < 1:
            raise ValueError("horizon must be >= 1.")
        if self._model is None:  # fallback path
            return np.clip(
                np.full(horizon, self._fallback_value, dtype=float), 0.0, None
            )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                future = self._future_frame(X, horizon)
                forecast = self._model.predict(future)
                yhat = np.asarray(forecast["yhat"].to_numpy(), dtype=float)[:horizon]
        except Exception as exc:  # noqa: BLE001 - never crash on a forecast
            _log.warning("Prophet forecast failed (%s); using mean: %r", self.name, exc)
            yhat = np.full(horizon, self._fallback_value, dtype=float)

        return np.clip(yhat, 0.0, None)
