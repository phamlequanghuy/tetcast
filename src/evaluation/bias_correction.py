"""Bias control: measure, correct, and warn on systematic forecast bias.

Bias is a ONE-SIDED systematic error (a model that consistently over- or
under-forecasts), which is different from error magnitude (WMAPE). It matters
commercially in opposite directions: sustained positive bias (over-forecast)
piles up dead stock; negative bias (under-forecast) causes stock-outs and lost
Tet revenue.

CORE PRINCIPLE: bias is measured and corrected SEPARATELY for the Tet period
and non-Tet periods. A model can be balanced on ordinary days yet consistently
miss the Tet peak — exactly when the error is most expensive — so the two must
never be lumped together.

Method (deliberately simple and transparent, not a black box): the correction
is a per-region MULTIPLICATIVE factor = mean(actual) / mean(forecast) learned
from historical backtest folds. A factor of 1.25 reads plainly as "this model
under-forecasts this region by ~20%, so scale its forecast up by 25%." A
planner can read and trust it.

NO-LEAKAGE: the correction is learned only from PAST backtest data and then
applied to FUTURE forecasts. ``apply_correction`` never receives future
actuals, so it structurally cannot peek at what it is about to correct.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import yaml

from src.calendar.features import PHASE_NORMAL
from src.evaluation.metrics import bias

# Region keys.
REGION_OVERALL: str = "overall"
REGION_TET: str = "tet"
REGION_NON_TET: str = "non_tet"

# Message levels.
LEVEL_INFO: str = "info"
LEVEL_WARNING: str = "warning"

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"
_DEFAULT_BIAS_CONFIG = {"enabled": True, "threshold": 0.10}

_REGION_LABEL = {
    REGION_OVERALL: "overall",
    REGION_TET: "the Tet period",
    REGION_NON_TET: "non-Tet periods",
}


def load_bias_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the bias-correction config (threshold, enabled) with safe defaults."""
    cfg = dict(_DEFAULT_BIAS_CONFIG)
    config_path = Path(path) if path is not None else _CONFIG_PATH
    try:
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            section = data.get("bias_correction", {}) or {}
            if "threshold" in section:
                cfg["threshold"] = float(section["threshold"])
            if "enabled" in section:
                cfg["enabled"] = bool(section["enabled"])
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return dict(_DEFAULT_BIAS_CONFIG)
    return cfg


@dataclass
class BiasCorrection:
    """Learned multiplicative bias-correction factors.

    Attributes:
        factor_overall: Factor applied when no Tet region info is available.
        factor_tet: Factor for Tet-period points.
        factor_non_tet: Factor for non-Tet points.
        has_regions: Whether region-specific factors were learned.
    """

    factor_overall: float = 1.0
    factor_tet: float = 1.0
    factor_non_tet: float = 1.0
    has_regions: bool = False


@dataclass
class BiasMessage:
    """A graded bias finding (mirrors the validator's ValidationMessage shape)."""

    level: str
    code: str
    message: str
    region: str
    bias: float


def _as_float_array(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=float).ravel()


def _tet_mask(tet_features: Sequence[Any], n: int) -> np.ndarray:
    """Boolean mask: True where the point is in a Tet phase (!= normal)."""
    phases = np.asarray(tet_features, dtype=object).ravel()
    if phases.shape[0] != n:
        raise ValueError(
            f"tet_features length {phases.shape[0]} does not match {n}."
        )
    return phases != PHASE_NORMAL


def _factor(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Multiplicative correction factor = mean(actual)/mean(forecast).

    Returns 1.0 (no correction) when the region is empty, the mean forecast is
    zero, or the ratio is not a usable positive finite number.
    """
    if actual.size == 0:
        return 1.0
    mean_forecast = float(np.mean(forecast))
    if mean_forecast == 0.0:
        return 1.0
    factor = float(np.mean(actual)) / mean_forecast
    if not np.isfinite(factor) or factor <= 0.0:
        return 1.0
    return factor


def _region_bias(actual: np.ndarray, forecast: np.ndarray, threshold: float) -> dict:
    """Bias of one region plus its threshold flag."""
    value = bias(actual, forecast)
    return {
        "bias": value,
        "n": int(actual.size),
        "exceeds_threshold": abs(value) > threshold,
    }


def measure_bias(
    actual: Any,
    forecast: Any,
    tet_features: Optional[Sequence[Any]] = None,
    threshold: Optional[float] = None,
) -> dict[str, Any]:
    """Measure forecast bias overall and, when possible, per Tet region.

    Reuses ``metrics.bias`` (positive = over-forecast, negative = under).

    Args:
        actual: Observed values.
        forecast: Predicted values.
        tet_features: Optional per-point Tet phase labels; any phase other than
            "normal" counts as the Tet region.
        threshold: |relative bias| above which a region is flagged. Defaults to
            ``config/config.yaml`` (``bias_correction.threshold``).

    Returns:
        A dict with ``threshold`` and an ``overall`` sub-dict (``bias``, ``n``,
        ``exceeds_threshold``); plus ``tet`` and ``non_tet`` sub-dicts when Tet
        features are supplied and the region is non-empty.
    """
    a = _as_float_array(actual)
    f = _as_float_array(forecast)
    if a.shape != f.shape:
        raise ValueError("actual and forecast must have the same shape.")
    if a.size == 0:
        raise ValueError("actual and forecast must not be empty.")
    if threshold is None:
        threshold = load_bias_config()["threshold"]

    result: dict[str, Any] = {"threshold": threshold}
    result[REGION_OVERALL] = _region_bias(a, f, threshold)

    if tet_features is not None:
        is_tet = _tet_mask(tet_features, a.size)
        if is_tet.any():
            result[REGION_TET] = _region_bias(a[is_tet], f[is_tet], threshold)
        if (~is_tet).any():
            result[REGION_NON_TET] = _region_bias(a[~is_tet], f[~is_tet], threshold)
    return result


def learn_bias_correction(
    backtest_results: Any,
    tet_features: Optional[Sequence[Any]] = None,
) -> BiasCorrection:
    """Learn correction factors from PAST backtest results (no leakage).

    Args:
        backtest_results: Either a ``rolling_origin_backtest`` result dict (with
            ``actual`` / ``forecast`` arrays) or an ``(actual, forecast)`` pair.
        tet_features: Optional Tet phase labels aligned to the backtest's
            concatenated test points; enables region-specific factors.

    Returns:
        A ``BiasCorrection`` holding the learned factors. It depends only on the
        historical data passed in here — it is later applied to future
        forecasts via ``apply_correction``, which never sees future actuals.
    """
    if isinstance(backtest_results, dict):
        actual = _as_float_array(backtest_results["actual"])
        forecast = _as_float_array(backtest_results["forecast"])
    else:
        actual_raw, forecast_raw = backtest_results
        actual = _as_float_array(actual_raw)
        forecast = _as_float_array(forecast_raw)

    correction = BiasCorrection(factor_overall=_factor(actual, forecast))

    if tet_features is not None:
        is_tet = _tet_mask(tet_features, actual.size)
        correction.factor_tet = (
            _factor(actual[is_tet], forecast[is_tet]) if is_tet.any() else 1.0
        )
        correction.factor_non_tet = (
            _factor(actual[~is_tet], forecast[~is_tet]) if (~is_tet).any() else 1.0
        )
        correction.has_regions = True
    return correction


def apply_correction(
    forecast: Any,
    tet_features: Optional[Sequence[Any]],
    correction: BiasCorrection,
) -> np.ndarray:
    """Apply a learned correction to a future forecast (clipped non-negative).

    Each point is scaled by its region's factor (Tet vs non-Tet when region
    factors were learned and Tet features are supplied, otherwise the overall
    factor). The input is never mutated; a new array is returned.
    """
    f = _as_float_array(forecast)
    if tet_features is not None and correction.has_regions:
        is_tet = _tet_mask(tet_features, f.size)
        corrected = np.where(
            is_tet, f * correction.factor_tet, f * correction.factor_non_tet
        )
    else:
        corrected = f * correction.factor_overall
    return np.clip(corrected, 0.0, None)


def bias_warnings(
    bias_result: dict[str, Any], model_name: str = "model"
) -> list[BiasMessage]:
    """Build graded warnings for any region whose bias exceeds the threshold.

    Returns a (possibly empty) list of ``BiasMessage`` — empty when every
    region's bias is within the threshold.
    """
    messages: list[BiasMessage] = []
    for region in (REGION_OVERALL, REGION_TET, REGION_NON_TET):
        region_result = bias_result.get(region)
        if region_result is None or not region_result["exceeds_threshold"]:
            continue
        value = region_result["bias"]
        direction = "over" if value > 0 else "under"
        percent = abs(value) * 100
        messages.append(
            BiasMessage(
                level=LEVEL_WARNING,
                code=f"BIAS_{region.upper()}",
                message=(
                    f"{model_name} tends to {direction}-forecast "
                    f"{_REGION_LABEL[region]} by ~{percent:.0f}%."
                ),
                region=region,
                bias=value,
            )
        )
    return messages
