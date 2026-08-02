"""Linear Regression forecaster (Tier 1) — implemented.

This is the EXPLAINABLE model. Unlike Moving Average / Holt-Winters (which only
look at the past target series), linear regression learns from explanatory
features — Tet phase, days-to-Tet, promotions, price, calendar month — so a
planner can read off HOW MUCH each driver moves demand. The learned
coefficients are exposed via ``get_coefficients()`` precisely so the UI/report
can answer "what is pushing sales?" — this model must not be a black box.

Feature engineering (built inside the model from X):
- ``tet_phase`` -> one-hot. The "normal" phase is DROPPED as the reference
  category to avoid the dummy-variable trap: with an intercept present, keeping
  a dummy for every phase makes the columns perfectly collinear (they sum to 1),
  which is rank-deficient and makes coefficients unidentifiable. Each remaining
  phase coefficient then reads as the demand uplift RELATIVE to a normal period.
- ``days_to_tet`` -> numeric. Optional squared term (config) to capture the
  curved run-up/run-down around Tet; off by default because with short history
  extra terms overfit.
- ``promo`` / ``price`` -> used as features when present; the model still runs
  on Tet features alone when they are absent (graceful degradation).
- calendar ``month`` -> optional one-hot (config), again dropping one reference
  month, for ordinary seasonality.

Leakage note: future Tet features are legitimately known ahead of time. Future
promo/price are NOT invented — they must be supplied by the caller in X for the
forecast horizon; if absent those features are simply 0 for the horizon.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml

from src.models.base import BaseForecaster
from src.models.exog import build_tet_frame, tet_phase_onehot

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"
_DEFAULT_LR_CONFIG = {"use_month_dummies": False, "days_to_tet_squared": False}


def _load_lr_config() -> dict[str, bool]:
    """Read linear-regression options from config, with safe defaults."""
    cfg = dict(_DEFAULT_LR_CONFIG)
    try:
        if _CONFIG_PATH.exists():
            with open(_CONFIG_PATH, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            lr = (data.get("models", {}) or {}).get("linear_regression", {}) or {}
            cfg["use_month_dummies"] = bool(
                lr.get("use_month_dummies", cfg["use_month_dummies"])
            )
            cfg["days_to_tet_squared"] = bool(
                lr.get("days_to_tet_squared", cfg["days_to_tet_squared"])
            )
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return dict(_DEFAULT_LR_CONFIG)
    return cfg


class LinearRegressionForecaster(BaseForecaster):
    """Explainable linear model over Tet / promo / price / month features."""

    name = "linear_regression"
    tier = 1
    requires_exog = True

    def __init__(
        self,
        use_month_dummies: Optional[bool] = None,
        days_to_tet_squared: Optional[bool] = None,
    ) -> None:
        super().__init__()
        cfg = _load_lr_config()
        self._use_month_dummies = (
            cfg["use_month_dummies"]
            if use_month_dummies is None
            else bool(use_month_dummies)
        )
        self._use_days_squared = (
            cfg["days_to_tet_squared"]
            if days_to_tet_squared is None
            else bool(days_to_tet_squared)
        )
        self._model: Any = None
        self._feature_names: list[str] = []
        self._coefficients: dict[str, float] = {}
        self._intercept: float = 0.0
        self._fallback_value: float = 0.0

    # --- feature engineering (shared Tet-exog builder) -----------------------
    def _base_frame(self, X: Optional[Any], n: int) -> pd.DataFrame:
        """Parse X into a raw feature frame (delegates to the shared builder)."""
        return build_tet_frame(X, n)

    def _encode(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Turn the raw frame into a numeric design matrix (reference-dropped)."""
        parts: list[pd.DataFrame] = []

        if "tet_phase" in frame.columns:
            # Shared one-hot encoder (drops the "normal" reference).
            parts.append(tet_phase_onehot(frame["tet_phase"]))

        if "days_to_tet" in frame.columns:
            days = pd.to_numeric(frame["days_to_tet"], errors="coerce").fillna(0.0)
            parts.append(pd.DataFrame({"days_to_tet": days.to_numpy()}))
            if self._use_days_squared:
                parts.append(
                    pd.DataFrame({"days_to_tet_sq": days.to_numpy() ** 2})
                )

        if "month" in frame.columns and self._use_month_dummies:
            mdum = pd.get_dummies(frame["month"].astype(int), prefix="month")
            if mdum.shape[1] > 0:
                ref_month = sorted(mdum.columns)[0]  # drop one reference month
                mdum = mdum.drop(columns=[ref_month])
            parts.append(mdum.astype(float))

        for col in ("promo", "price"):
            if col in frame.columns:
                parts.append(pd.DataFrame({col: frame[col].to_numpy(dtype=float)}))

        if not parts:
            return pd.DataFrame(index=frame.index)
        design = pd.concat(parts, axis=1)
        design.index = frame.index
        return design

    # --- fit / predict -------------------------------------------------------
    def fit(self, y: Any, X: Optional[Any] = None) -> "LinearRegressionForecaster":
        """Fit the linear model and store feature names + coefficients."""
        series = pd.Series(np.asarray(y, dtype=float).ravel())
        if series.size == 0:
            raise ValueError("Cannot fit on an empty series.")
        values = series.interpolate(limit_direction="both").fillna(0.0).to_numpy()
        n = values.size

        design = self._encode(self._base_frame(X, n))
        self._feature_names = list(design.columns)

        mean_level = float(np.nanmean(values))
        self._fallback_value = mean_level if np.isfinite(mean_level) else 0.0

        # Overfit / identifiability guard: need more rows than features (+ the
        # intercept). If not, fall back to a plain mean so we never fit a
        # rank-deficient or degenerate design.
        if design.shape[1] == 0 or n < design.shape[1] + 1:
            self._model = None
            self._coefficients = {}
            self._intercept = self._fallback_value
            self._is_fitted = True
            return self

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from sklearn.linear_model import LinearRegression

            model = LinearRegression().fit(design.to_numpy(dtype=float), values)
        self._model = model
        self._coefficients = {
            name: float(coef)
            for name, coef in zip(self._feature_names, model.coef_)
        }
        self._intercept = float(model.intercept_)
        self._is_fitted = True
        return self

    def predict(self, horizon: int, X: Optional[Any] = None) -> np.ndarray:
        """Forecast ``horizon`` points from the horizon's features in X."""
        self._check_is_fitted()
        if horizon < 1:
            raise ValueError("horizon must be >= 1.")
        if self._model is None:
            return np.clip(
                np.full(horizon, self._fallback_value, dtype=float), 0.0, None
            )
        design = (
            self._encode(self._base_frame(X, horizon))
            .reindex(columns=self._feature_names, fill_value=0.0)
            .fillna(0.0)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            preds = self._model.predict(design.to_numpy(dtype=float))
        return np.clip(np.asarray(preds, dtype=float), 0.0, None)

    # --- explainability ------------------------------------------------------
    def get_coefficients(self) -> dict[str, float]:
        """Return {feature_name: coefficient} for planner-facing explanation."""
        self._check_is_fitted()
        return dict(self._coefficients)

    @property
    def intercept_(self) -> float:
        """The fitted intercept (baseline demand with all features at 0)."""
        self._check_is_fitted()
        return self._intercept
