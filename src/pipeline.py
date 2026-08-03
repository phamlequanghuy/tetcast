"""End-to-end orchestration — one call the UI (or a script) can make.

This module does NOT contain forecasting logic; it only WIRES the already-tested
engine pieces together so a caller gets everything in one shot:

    load -> validate (input gate) -> scale check -> aggregate (raw -> SKU x
    period) -> Tet features -> per-SKU model selection (Tet-weighted backtest) ->
    fit the winner and forecast the future horizon -> optional bias correction ->
    apply business overrides -> validate output schema (output gate).

Keeping this here (with its own tests) means the Streamlit UI can stay a thin
display layer that just calls ``run_forecast`` and shows the result.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from src.adjustment.overrides import Override, apply_overrides
from src.aggregation.aggregator import (
    aggregate_sales,
    load_aggregation_config,
    scale_warnings,
)
from src.calendar.features import (
    PHASE_NORMAL,
    add_tet_period_features,
    load_phase_windows,
)
from src.evaluation.bias_correction import (
    apply_correction,
    bias_warnings,
    measure_bias,
)
from src.export.schema import OUTPUT_SCHEMA_VERSION, prepare_output
from src.ingestion.data_type import data_type_messages, load_data_type, normalize_data_type
from src.ingestion.exclusion import filter_excluded_years
from src.ingestion.gate import apply_ingestion_gate, load_gate_config
from src.ingestion.loader import load_sales_data
from src.ingestion.validator import (
    CODE_DATE_UNPARSEABLE,
    LEVEL_ERROR,
    ValidationMessage,
    validate_sales_data,
)
from src.licensing import enforce
from src.licensing.gate import FEATURE_FORECAST
from src.models.registry import get_model
from src.selection.selector import (
    apply_frequency,
    load_selection_config,
    select_best_model,
)

_DEFAULT_HORIZON = 6
# Demand drivers a model may use as exogenous features, when — and only when —
# the caller can supply them for the forecast horizon too.
_DRIVER_COLUMNS = ("promo", "price")
_OUTPUT_COLUMNS = [
    "date", "sku", "baseline_forecast", "adjusted_forecast", "best_model",
    "wmape", "wmape_tet", "wmape_nontet", "is_tet_period", "bias_flag",
]


def _as_key(key: Any) -> tuple:
    """Normalize a pandas groupby key to a tuple (it may be a bare scalar)."""
    return key if isinstance(key, tuple) else (key,)


def _num(value: Any) -> float:
    """Coerce None / missing to NaN so numeric output columns never carry None."""
    return float("nan") if value is None else value


def _empty_forecast() -> pd.DataFrame:
    """An empty, schema-valid forecast frame."""
    return pd.DataFrame(columns=_OUTPUT_COLUMNS)


def _blocked_result(errors: list, warnings: list, data_type: str) -> dict[str, Any]:
    """Structured result when the ingestion gate blocks (no forecast, no raise)."""
    return {
        "blocked": True,
        "errors": errors,
        "forecast": _empty_forecast(),
        "per_sku": {},
        "warnings": warnings,
        "data_type": data_type,
        "schema_version": OUTPUT_SCHEMA_VERSION,
    }


def _load_raw(raw: Any) -> pd.DataFrame:
    """Accept a DataFrame or a CSV path; return a DataFrame."""
    if isinstance(raw, pd.DataFrame):
        return raw
    if isinstance(raw, (str, Path)):
        return load_sales_data(raw)
    raise TypeError("raw must be a DataFrame or a path to a CSV file.")


def _future_dates(last_date: Any, freq: str, horizon: int) -> pd.DatetimeIndex:
    """The next ``horizon`` period-start dates after ``last_date``."""
    pandas_freq = "MS" if freq.upper().startswith("M") else "W-MON"
    return pd.date_range(pd.Timestamp(last_date), periods=horizon + 1, freq=pandas_freq)[1:]


def _exog_frame(
    dates: Any,
    windows: Any = None,
    drivers: Optional[pd.DataFrame] = None,
    freq: str = "M",
) -> pd.DataFrame:
    """The exog frame every Tet-aware model consumes.

    Dates here are PERIOD STARTS from aggregation, so Tet exposure is computed
    across each period's days (``add_tet_period_features``) rather than from
    the first day alone. ``drivers`` optionally adds promo / price, on date.
    """
    ds = pd.to_datetime(pd.Series(list(dates)))
    frame = add_tet_period_features(
        pd.DataFrame({"date": ds.values}), "date", freq, windows
    )
    if drivers is None or drivers.empty:
        return frame
    cols = [col for col in _DRIVER_COLUMNS if col in drivers.columns]
    if not cols:
        return frame
    lookup = drivers[["date", *cols]].copy()
    lookup["date"] = pd.to_datetime(lookup["date"])
    return frame.merge(lookup.drop_duplicates("date"), on="date", how="left")


def _history_drivers(group: pd.DataFrame) -> pd.DataFrame:
    """Observed demand drivers for one group's history.

    ``promo`` is carried by the aggregator; ``price`` is DERIVED as
    value / quantity, which is exactly the volume-weighted average unit price
    for the period — no separate column and no extra aggregation needed.
    """
    frame = pd.DataFrame({"date": pd.to_datetime(group["date"]).to_numpy()})
    if "promo" in group.columns:
        frame["promo"] = pd.to_numeric(group["promo"], errors="coerce").to_numpy()
    if {"value", "quantity"}.issubset(group.columns):
        quantity = pd.to_numeric(group["quantity"], errors="coerce").to_numpy()
        value = pd.to_numeric(group["value"], errors="coerce").to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            price = np.where(quantity > 0, value / quantity, np.nan)
        if np.isfinite(price).any():
            frame["price"] = price
    return frame


def _scoped_future_drivers(
    future_drivers: Optional[pd.DataFrame], scope: dict[str, Any]
) -> Optional[pd.DataFrame]:
    """The caller's planned drivers, narrowed to one group."""
    if future_drivers is None or future_drivers.empty:
        return None
    frame = future_drivers
    for col, value in scope.items():
        if col in frame.columns:
            frame = frame[frame[col].astype(str) == str(value)]
    return frame if not frame.empty else None


def _usable_drivers(
    hist: pd.DataFrame, future: Optional[pd.DataFrame], future_dates: Any
) -> list[str]:
    """Driver columns usable WITHOUT inventing the future.

    A driver may enter the model only if it is complete in history AND the
    caller supplied a value for every future period. Training on promo/price
    and then guessing them at predict time would be a self-inflicted
    distribution shift: the model would attribute the Tet lift to a promo
    flag it can no longer see, and the forecast would silently drift. So an
    incompletely-planned driver is dropped from BOTH sides rather than
    filled in.
    """
    if future is None:
        return []
    wanted = pd.to_datetime(pd.Series(list(future_dates)))
    usable: list[str] = []
    for col in _DRIVER_COLUMNS:
        if col not in hist.columns or col not in future.columns:
            continue
        if pd.to_numeric(hist[col], errors="coerce").isna().any():
            continue
        planned = future[["date", col]].copy()
        planned["date"] = pd.to_datetime(planned["date"])
        planned = planned.drop_duplicates("date").set_index("date")[col]
        aligned = pd.to_numeric(planned.reindex(wanted), errors="coerce")
        if aligned.isna().any():
            continue
        usable.append(col)
    return usable


def _build_exog_pair(
    hist_dates: Any,
    future_dates: Any,
    freq: str,
    windows: Any = None,
    hist_drivers: Optional[pd.DataFrame] = None,
    future_drivers: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """History and future exog frames built from the SAME feature recipe.

    Building both here matters: the model that wins selection is scored on the
    history frame and then fit for the forecast on it too. If the two frames
    were assembled separately they could drift apart (different Tet encoding,
    a driver present on one side only) and the chosen model would be scored on
    features it never actually gets — so a driver that is unusable for the
    future is excluded from BOTH sides, not just the future one.
    """
    usable = (
        _usable_drivers(hist_drivers, future_drivers, future_dates)
        if hist_drivers is not None
        else []
    )
    hist_sub = hist_drivers[["date", *usable]] if usable else None
    future_sub = future_drivers[["date", *usable]] if usable else None
    return (
        _exog_frame(hist_dates, windows, hist_sub, freq),
        _exog_frame(future_dates, windows, future_sub, freq),
    )


def _fit_and_forecast(
    model_name: str,
    series: np.ndarray,
    hist_exog: pd.DataFrame,
    future_exog: pd.DataFrame,
    horizon: int,
) -> np.ndarray:
    """Fit the chosen model on full history and forecast the horizon."""
    model = get_model(model_name)()
    model.fit(series, X=hist_exog)
    return np.asarray(model.predict(horizon, X=future_exog), dtype=float)


def _bias_for_winner(selection: dict[str, Any]) -> tuple[bool, list]:
    """Flag (and explain) systematic bias of the winning model's backtest."""
    backtest = selection.get("best_backtest")
    if backtest is None or len(backtest.get("actual", [])) == 0:
        return False, []
    result = measure_bias(backtest["actual"], backtest["forecast"])
    messages = bias_warnings(result, model_name=selection["best_model"])
    return (len(messages) > 0), messages


def run_forecast(
    raw: Any,
    freq: Optional[str] = None,
    group_cols: Optional[list[str]] = None,
    horizon: int = _DEFAULT_HORIZON,
    tet_weight: Optional[float] = None,
    prophet_in_selection: Optional[bool] = None,
    candidate_models: Optional[Any] = None,
    overrides: Optional[list[Override]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    data_type: Optional[str] = None,
    excluded_years: Optional[list[int]] = None,
    future_drivers: Optional[pd.DataFrame] = None,
    selection_overrides: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run the whole forecast pipeline and return output + diagnostics.

    Args:
        raw: Raw transaction DataFrame or a path to a sales CSV.
        freq: Aggregation period, "M" (default from config) or "W".
        group_cols: Grouping keys (default ``["sku"]``).
        horizon: Number of future periods to forecast per group.
        tet_weight: Override the Tet-vs-non-Tet selection weight.
        prophet_in_selection: Include Prophet as a candidate (slow).
        candidate_models: Optional explicit candidate override (names or factories).
        overrides: Optional list of business ``Override`` objects.
        progress_callback: Called once per group with ``(done, total)``.
        data_type: ``sell_in`` / ``sell_out``; selects the Tet phase-window
            profile and the accompanying interpretation warnings. Defaults to
            the ``data_type`` key in config.
        excluded_years: Tet seasons to drop before modeling (e.g. COVID
            2021/2022). Defaults to ``validation.excluded_years`` in config.
        future_drivers: Optional planned promo / price for the forecast
            horizon (columns ``date`` plus ``promo`` and/or ``price``, and
            optionally the group columns to scope them). A driver is used
            only when it is fully specified for the horizon — the pipeline
            never invents one.
        selection_overrides: Optional selection-config overrides, e.g.
            ``{"guards": {"holdout_folds": 1}}``. Scenario comparison passes
            these through, so a planner can run "with the guard on" beside
            "without" and see the difference rather than take it on trust.

    Returns:
        A dict with ``forecast`` (schema-validated long DataFrame),
        ``per_sku`` (winning model + WMAPE per group), ``warnings`` (graded
        messages from validation + scale + bias + overrides), ``blocked`` and
        ``errors`` from the ingestion gate, the resolved ``data_type``, and
        the output ``schema_version``.
    """
    # Commercial licensing seam (CLAUDE.md sec 5). Unrestricted unless a build
    # registers a provider, so the open build and the commercial build run the
    # same forecasting code. ONE call, at the entry point — the engine below
    # this line knows nothing about licensing. (The other two gates live at the
    # other two entry points: run_scenarios and the export gate. Never deeper.)
    enforce(FEATURE_FORECAST)

    sel_cfg = load_selection_config()
    if tet_weight is not None:
        sel_cfg = {**sel_cfg, "tet_weight": float(tet_weight)}
    if prophet_in_selection is not None:
        sel_cfg = {**sel_cfg, "prophet_in_selection": bool(prophet_in_selection)}
    if selection_overrides:
        # Shallow merge, except `guards`, which is merged one level deeper so a
        # caller can switch ONE guard on without restating the whole block.
        guards = {**(sel_cfg.get("guards") or {}),
                  **(selection_overrides.get("guards") or {})}
        sel_cfg = {**sel_cfg, **selection_overrides, "guards": guards}

    # The DEFAULT frequency comes from config, not from a literal here. It used
    # to be hardcoded "M", which meant `aggregation.default_freq` had no effect
    # on the main entry point at all — a config key that did nothing.
    freq = (freq or load_aggregation_config()["default_freq"]).upper()[:1]
    group_cols = list(group_cols) if group_cols else ["sku"]

    # The backtest shape is expressed in periods, so it must follow the
    # frequency (see selector.apply_frequency).
    sel_cfg = apply_frequency(sel_cfg, freq)

    # Sell-in and sell-out peak at different times, so the data type decides
    # which Tet phase-window profile every downstream step uses.
    resolved_data_type = (
        normalize_data_type(data_type)[0] if data_type is not None else load_data_type()
    )
    windows = load_phase_windows(resolved_data_type)

    raw_df = _load_raw(raw).copy()
    raw_df["date"] = pd.to_datetime(raw_df["date"], format="mixed", errors="coerce")

    warnings: list[Any] = []
    warnings.extend(data_type_messages(data_type))
    warnings.extend(validate_sales_data(raw_df))
    warnings.extend(
        scale_warnings(raw_df, n_candidate_models=len(sel_cfg["regular_candidates"]))
    )

    # A row with no usable date cannot be forecast: drop it (the validator already
    # flagged DATE_UNPARSEABLE) and report how many were dropped — never crash.
    n_bad_dates = int(raw_df["date"].isna().sum())
    if n_bad_dates:
        raw_df = raw_df[raw_df["date"].notna()].copy()
        warnings.append(
            ValidationMessage(
                LEVEL_ERROR,
                CODE_DATE_UNPARSEABLE,
                f"Dropped {n_bad_dates} row(s) with unparseable dates before forecasting.",
                affected=n_bad_dates,
            )
        )

    # Ingestion severity gate: BLOCK on broken data (negative / non-numeric above
    # a ratio) or ROW-DROP a few stray bad rows. Returns a structured blocked
    # result instead of forecasting nonsense — never raises.
    gate = apply_ingestion_gate(raw_df, config=load_gate_config())
    warnings.extend(gate.errors)
    warnings.extend(gate.warnings)
    if gate.blocked:
        return _blocked_result(gate.errors, warnings, resolved_data_type)
    raw_df = gate.frame

    aggregated = aggregate_sales(raw_df, freq=freq, group_cols=group_cols)
    # Period-aware, not point-in-time: each aggregated row covers a whole month
    # or week, so its Tet exposure is measured across the period's days.
    enriched = add_tet_period_features(aggregated, "date", freq, windows)

    # The real end of history per group, captured BEFORE any exclusion: the
    # forecast window must not shift just because a season was dropped from
    # training. Keyed by a normalized tuple so the lookup does not depend on
    # whether pandas yields scalar or tuple keys.
    origins = {
        _as_key(key): group["date"].max()
        for key, group in enriched.groupby(group_cols)
    }

    # Drop abnormal Tet seasons (e.g. COVID 2021/2022) the planner marked in
    # config. Done AFTER add_tet_features so the season is the already-computed
    # tet_year, and BEFORE selection so no model ever trains on them.
    exclusion = filter_excluded_years(enriched, excluded_years)
    warnings.extend(exclusion.messages)
    enriched = exclusion.frame

    rows: list[dict[str, Any]] = []
    per_sku: dict[str, dict[str, Any]] = {}
    grouped = enriched.groupby(group_cols)
    total_groups = grouped.ngroups
    done_groups = 0
    for key, group in grouped:
        keyvals = _as_key(key)
        scope = dict(zip(group_cols, keyvals))
        ordered = group.sort_values("date")
        series = ordered["quantity"].to_numpy(dtype=float)
        dates = ordered["date"].to_numpy()
        phases = ordered["tet_phase"].to_numpy()

        future_dates = _future_dates(
            origins.get(keyvals, max(dates)), freq, horizon
        )
        hist_exog, future_exog = _build_exog_pair(
            dates,
            future_dates,
            freq,
            windows=windows,
            hist_drivers=_history_drivers(ordered),
            future_drivers=_scoped_future_drivers(future_drivers, scope),
        )
        future_phases = future_exog["tet_phase"].to_numpy()

        # Score candidates on exactly the features the winner will be fit on.
        selection = select_best_model(
            series,
            candidate_models=candidate_models,
            dates=dates,
            tet_features=phases,
            config=sel_cfg,
            exog=hist_exog,
        )
        best = selection["best_model"]
        preds = _fit_and_forecast(best, series, hist_exog, future_exog, horizon)

        if selection.get("bias_correction") is not None:
            preds = apply_correction(preds, future_phases, selection["bias_correction"])
        bias_flag, bias_msgs = _bias_for_winner(selection)
        warnings.extend(bias_msgs)

        detail = selection["details"].get(best, {})
        sku_label = "|".join(str(v) for v in keyvals)
        for date, pred, phase in zip(future_dates, preds, future_phases):
            rows.append(
                {
                    **scope,
                    "date": date,
                    "forecast": max(float(pred), 0.0),
                    "best_model": best,
                    "wmape": _num(detail.get("wmape")),
                    "wmape_tet": _num(detail.get("wmape_tet")),
                    "wmape_nontet": _num(detail.get("wmape_non_tet")),
                    "is_tet_period": bool(phase != PHASE_NORMAL),
                    "bias_flag": bias_flag,
                }
            )
        per_sku[sku_label] = {
            "best_model": best,
            "wmape": _num(detail.get("wmape")),
            "wmape_tet": _num(detail.get("wmape_tet")),
            "wmape_nontet": _num(detail.get("wmape_non_tet")),
            "bias_flag": bias_flag,
            "reason": selection["reason"],
        }

        done_groups += 1
        if progress_callback is not None:
            progress_callback(done_groups, total_groups)

    if not rows:
        return {
            "blocked": False,
            "errors": [],
            "forecast": _empty_forecast(),
            "per_sku": per_sku,
            "warnings": warnings,
            "data_type": resolved_data_type,
            "schema_version": OUTPUT_SCHEMA_VERSION,
        }

    intermediate = pd.DataFrame(rows)
    override_result = apply_overrides(intermediate, overrides or [], forecast_col="forecast")
    warnings.extend(override_result.messages)

    forecast = prepare_output(override_result.frame)
    return {
        "blocked": False,
        "errors": [],
        "forecast": forecast,
        "per_sku": per_sku,
        "warnings": warnings,
        "data_type": resolved_data_type,
        "schema_version": OUTPUT_SCHEMA_VERSION,
    }
