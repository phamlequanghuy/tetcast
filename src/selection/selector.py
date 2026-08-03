"""Per-SKU automatic model selection — the product's central feature.

Client companies have no data-science team, so the framework picks the best
model FOR EACH SKU automatically: it backtests several candidate models with
rolling-origin (reusing ``evaluation.backtest``), scores them with WMAPE
(reusing ``evaluation.metrics``), and keeps the best one per SKU.

Two design points that matter:

1. TET-WEIGHTED scoring. The selection score is a weighted blend of the
   Tet-period WMAPE and the non-Tet WMAPE, with MORE weight on Tet
   (``tet_weight``, default 0.7). Tet is when a forecast error is most
   expensive (stock-outs or dead stock around the make-or-break season), so a
   model that is merely average year-round but nails the Tet peak should win
   over one that is the reverse. If the SKU has no Tet history, the score falls
   back to the overall WMAPE.

2. CANDIDATE FILTERING by SKU type. Intermittent SKUs (a high ratio of zero
   periods — e.g. burst-selling Tet gift boxes) only sensibly take Croston /
   TSB / Moving Average; smoothly-selling SKUs take Holt-Winters / Linear
   Regression / SARIMAX / Moving Average (Prophet optional, off by default
   because it is slow). Filtering is both faster and more sensible.

Robustness: a model that raises on a given SKU is skipped (logged), not fatal;
the best of the survivors is chosen. If every candidate fails (or history is
too short to backtest) the selector falls back to Moving Average — it never
crashes a whole run because of one bad SKU.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from src.calendar.features import (
    add_tet_features,
    add_tet_period_features,
    tet_phase,
)
from src.evaluation.backtest import rolling_origin_backtest
from src.evaluation.bias_correction import learn_bias_correction
from src.models.moving_average import MovingAverageForecaster
from src.models.registry import get_model
from src.config_io import load_section_config

_log = logging.getLogger(__name__)

_DEFAULT_SELECTION_CONFIG: dict[str, Any] = {
    "tet_weight": 0.7,
    "intermittent_zero_ratio_threshold": 0.3,
    "prophet_in_selection": False,
    "apply_bias_correction": False,
    "backtest_horizon": 3,
    "backtest_min_train": 12,
    "backtest_step": 3,
    "intermittent_candidates": ["croston", "tsb", "moving_average"],
    "regular_candidates": ["holt_winters", "linear_regression", "sarimax", "moving_average"],
    # Per-frequency overrides for the backtest shape (see config.yaml).
    "weekly": {},
}

# Backtest keys that a frequency block may override.
_FREQUENCY_TUNED_KEYS = ("backtest_horizon", "backtest_min_train", "backtest_step")


def apply_frequency(config: dict[str, Any], freq: str) -> dict[str, Any]:
    """Return ``config`` with any frequency-specific backtest overrides applied.

    The backtest shape is expressed in PERIODS, so it cannot be frequency
    neutral. The monthly defaults (horizon 3, 4 folds) would score only the
    last ~12 weeks of a weekly series — usually a window with no Tet in it at
    all. The Tet-weighted score would then have nothing to weigh and silently
    degrade to plain overall WMAPE, which defeats per-SKU selection.
    """
    if not str(freq).upper().startswith("W"):
        return dict(config)
    overrides = config.get("weekly") or {}
    tuned = dict(config)
    for key in _FREQUENCY_TUNED_KEYS:
        if key in overrides:
            tuned[key] = overrides[key]
    return tuned
_FALLBACK_MODEL = "moving_average"


def load_selection_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load selection config with safe defaults for any missing key."""
    return load_section_config("selection", _DEFAULT_SELECTION_CONFIG, path)



def default_candidates(series: Any, config: Optional[dict[str, Any]] = None) -> list[str]:
    """Return the candidate model names for a series, based on its SKU type."""
    cfg = config or load_selection_config()
    values = np.asarray(series, dtype=float).ravel()
    if values.size == 0:
        return list(cfg["regular_candidates"])
    zero_ratio = float(np.mean(values == 0))
    if zero_ratio > cfg["intermittent_zero_ratio_threshold"]:
        return list(cfg["intermittent_candidates"])
    names = list(cfg["regular_candidates"])
    if cfg["prophet_in_selection"] and "prophet" not in names:
        names.append("prophet")
    return names


def _normalize_candidates(
    candidate_models: Any,
) -> dict[str, Callable[[], Any]]:
    """Normalize candidates to a {name: factory} mapping.

    Accepts a dict {name: factory}, or an iterable of registry names.
    """
    if isinstance(candidate_models, dict):
        return dict(candidate_models)
    return {name: (lambda n=name: get_model(n)()) for name in candidate_models}


def _backtest_params(n: int, cfg: dict[str, Any]) -> Optional[tuple[int, int, int]]:
    """Pick (initial_train_size, horizon, step), or None if history is too short."""
    horizon = int(cfg["backtest_horizon"])
    min_train = int(cfg["backtest_min_train"])
    step = max(int(cfg["backtest_step"]), 1)
    if n < min_train + horizon:
        return None
    # Aim for a handful of folds (cap at ~4) to keep scoring fast.
    initial = max(min_train, n - horizon * 4)
    initial = min(initial, n - horizon)
    return initial, horizon, step


def _build_exog(
    dates: Optional[Sequence[Any]],
    tet_features: Optional[Sequence[Any]],
    n: int,
) -> Optional[pd.DataFrame]:
    """Unified exog frame (date + tet_phase) every Tet-aware model can consume."""
    if dates is None:
        return None
    ds = pd.to_datetime(pd.Series(list(dates)))
    if tet_features is not None:
        phases = list(tet_features)
    else:
        phases = [tet_phase(d.date()) for d in ds]
    return pd.DataFrame({"date": ds.values, "tet_phase": phases})


def _score_from_metrics(metrics: dict[str, Any], tet_weight: float) -> tuple[float, dict]:
    """Blend Tet and non-Tet WMAPE into a single selection score (lower better)."""
    overall = float(metrics["wmape"])
    wmape_tet = metrics.get("tet", {}).get("wmape")
    wmape_non_tet = metrics.get("non_tet", {}).get("wmape")

    if wmape_tet is not None and wmape_non_tet is not None:
        score = tet_weight * wmape_tet + (1.0 - tet_weight) * wmape_non_tet
    elif wmape_tet is not None:
        score = float(wmape_tet)
    elif wmape_non_tet is not None:
        score = float(wmape_non_tet)
    else:
        score = overall
    parts = {
        "score": score,
        "wmape": overall,
        "wmape_tet": wmape_tet,
        "wmape_non_tet": wmape_non_tet,
    }
    return score, parts


def _test_tet_features(
    backtest_result: dict[str, Any],
    dates: Optional[Sequence[Any]],
    tet_features: Optional[Sequence[Any]],
) -> Optional[np.ndarray]:
    """Tet phase labels for the backtest's concatenated test points (for bias)."""
    if dates is None:
        return None
    if tet_features is not None:
        phases_all = np.asarray(list(tet_features), dtype=object)
    else:
        ds = pd.to_datetime(pd.Series(list(dates)))
        phases_all = np.array([tet_phase(d.date()) for d in ds], dtype=object)
    idx = np.concatenate([fold["test_index"] for fold in backtest_result["folds"]])
    return phases_all[idx]


def _fallback_result(
    candidates: list[str],
    is_intermittent: bool,
    zero_ratio: float,
    reason: str,
    scores: Optional[dict] = None,
    details: Optional[dict] = None,
) -> dict[str, Any]:
    """Build a result that defaults to Moving Average without crashing."""
    return {
        "best_model": _FALLBACK_MODEL,
        "scores": scores if scores is not None else {},
        "details": details if details is not None else {},
        "reason": f"Fallback to {_FALLBACK_MODEL}: {reason}.",
        "candidates": candidates,
        "is_intermittent": is_intermittent,
        "zero_ratio": zero_ratio,
        "bias_correction": None,
        "best_backtest": None,
    }


def select_best_model(
    series: Any,
    candidate_models: Optional[Any] = None,
    dates: Optional[Sequence[Any]] = None,
    tet_features: Optional[Sequence[Any]] = None,
    config: Optional[dict[str, Any]] = None,
    exog: Optional[pd.DataFrame] = None,
) -> dict[str, Any]:
    """Select the best forecasting model for a single SKU's series.

    Args:
        series: The SKU's historical demand (1-D).
        candidate_models: Optional override — a list of registry names or a dict
            {name: factory}. When None, candidates are chosen by SKU type.
        dates: Optional calendar dates aligned to ``series`` (enable Tet-aware
            scoring and Tet-aware models).
        tet_features: Optional precomputed Tet phase labels aligned to ``series``.
        config: Optional selection config (else loaded from config.yaml).
        exog: Optional ready-made exogenous frame aligned to ``series``. Pass
            this when the caller will fit the winner on a richer feature set
            (period phase shares, promo/price) than this module would rebuild:
            scoring a model on features it will not receive makes the whole
            comparison meaningless. When None, a date + tet_phase frame is
            derived from ``dates`` / ``tet_features``.

    Returns:
        A dict with ``best_model``, ``scores`` (every candidate's blended score,
        or None if it failed — for transparency), ``details`` (per-model WMAPE
        breakdown), ``reason``, ``candidates``, ``is_intermittent``,
        ``zero_ratio`` and an optional learned ``bias_correction``.
    """
    cfg = config or load_selection_config()
    values = np.asarray(series, dtype=float).ravel()
    if values.size == 0:
        raise ValueError("series must not be empty.")
    n = values.size

    zero_ratio = float(np.mean(values == 0))
    is_intermittent = zero_ratio > cfg["intermittent_zero_ratio_threshold"]

    if candidate_models is None:
        names = default_candidates(values, cfg)
        candidates = _normalize_candidates(names)
    else:
        candidates = _normalize_candidates(candidate_models)
    candidate_names = list(candidates.keys())

    params = _backtest_params(n, cfg)
    if params is None:
        return _fallback_result(
            candidate_names, is_intermittent, zero_ratio,
            "insufficient history to backtest",
        )

    initial, horizon, step = params
    if exog is None:
        exog = _build_exog(dates, tet_features, n)
    elif len(exog) != n:
        raise ValueError(f"exog has {len(exog)} rows; expected {n}.")
    tet_weight = float(cfg["tet_weight"])

    scores: dict[str, Optional[float]] = {}
    details: dict[str, dict] = {}
    backtests: dict[str, dict] = {}
    for name, factory in candidates.items():
        try:
            model = factory()
            result = rolling_origin_backtest(
                values, model, initial, horizon, step, dates=dates, exog=exog
            )
            score, parts = _score_from_metrics(result["metrics"], tet_weight)
            scores[name] = score
            details[name] = parts
            backtests[name] = result
        except Exception as exc:  # noqa: BLE001 - one bad model must not break selection
            _log.warning("Model %r failed during selection: %r", name, exc)
            scores[name] = None

    finite = {k: v for k, v in scores.items() if v is not None and np.isfinite(v)}
    if not finite:
        return _fallback_result(
            candidate_names, is_intermittent, zero_ratio,
            "all candidate models failed", scores=scores, details=details,
        )

    best = min(finite, key=lambda k: finite[k])

    correction = None
    if cfg["apply_bias_correction"] and best in backtests:
        try:
            tf = _test_tet_features(backtests[best], dates, tet_features)
            correction = learn_bias_correction(backtests[best], tet_features=tf)
        except Exception as exc:  # noqa: BLE001 - bias correction is optional
            _log.warning("Bias correction failed for %r: %r", best, exc)

    sku_kind = "intermittent" if is_intermittent else "regular"
    reason = (
        f"{sku_kind} SKU (zero ratio {zero_ratio:.2f}): chose {best!r} with the "
        f"best Tet-weighted WMAPE {finite[best]:.4f} among "
        f"{sorted(finite)} (Tet weight {tet_weight})."
    )

    return {
        "best_model": best,
        "scores": scores,
        "details": details,
        "reason": reason,
        "candidates": candidate_names,
        "is_intermittent": is_intermittent,
        "zero_ratio": zero_ratio,
        "bias_correction": correction,
        "best_backtest": backtests.get(best),
    }


def select_for_all_skus(
    df: pd.DataFrame,
    value_col: str = "quantity",
    date_col: str = "date",
    sku_col: str = "sku",
    candidate_models: Optional[Any] = None,
    config: Optional[dict[str, Any]] = None,
    windows: Optional[Any] = None,
    freq: Optional[str] = None,
) -> dict[str, dict[str, Any]]:
    """Select the best model per SKU across a multi-SKU dataset.

    Derives Tet phases, then runs ``select_best_model`` for each SKU's
    time-ordered series.

    Args:
        windows: Optional Tet phase-window profile (or a ``sell_in`` /
            ``sell_out`` data-type string). Sell-in peaks earlier than
            sell-out, so scoring must use the same profile the forecast will.
        freq: Pass ``"M"`` / ``"W"`` when ``df`` is already AGGREGATED, so each
            date is read as a whole period and its Tet phase reflects the
            period's day mix rather than its first day. Left as None, dates are
            treated as point-in-time — correct for transaction-level data, and
            the historical default.

    Returns:
        A dict mapping each SKU to its ``select_best_model`` result.
    """
    for col in (value_col, date_col, sku_col):
        if col not in df.columns:
            raise KeyError(f"Column {col!r} not found in DataFrame.")

    if freq is None:
        enriched = add_tet_features(df, date_col, windows)
    else:
        enriched = add_tet_period_features(df, date_col, freq, windows)
    enriched = enriched.sort_values(date_col)
    results: dict[str, dict[str, Any]] = {}
    for sku, group in enriched.groupby(sku_col):
        series = group[value_col].to_numpy(dtype=float)
        dates = group[date_col].to_numpy()
        phases = group["tet_phase"].to_numpy()
        results[str(sku)] = select_best_model(
            series,
            candidate_models=candidate_models,
            dates=dates,
            tet_features=phases,
            config=config,
        )
    return results
