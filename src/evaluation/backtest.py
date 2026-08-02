"""Rolling-origin (walk-forward) backtest harness.

Time series must be evaluated WITHOUT random splits: a random split can put a
future point in the training set and leak information. This harness always
trains on a contiguous past window and tests on the immediately following
horizon, expanding the origin step by step. The no-leakage guarantee (every
training index is strictly before every test index) is the property the unit
tests must pin down.

The model only needs the shared BaseForecaster interface: ``fit(y, X=None)``
and ``predict(horizon, X=None)``. Optional exogenous features are sliced to the
train/test windows per fold; models that ignore them still work, so the harness
is model-agnostic.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate


def _extract_values_and_dates(
    series: Any, dates: Optional[Sequence[Any]]
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Pull target values and (optional) aligned dates from the input series."""
    if isinstance(series, pd.Series):
        values = np.asarray(series.to_numpy(), dtype=float)
        if dates is None and isinstance(series.index, pd.DatetimeIndex):
            dates = list(series.index)
    else:
        values = np.asarray(series, dtype=float).ravel()
    date_array = np.asarray(dates, dtype=object) if dates is not None else None
    return values, date_array


def rolling_origin_backtest(
    series: Any,
    model: Any,
    initial_train_size: int,
    horizon: int,
    step: int = 1,
    dates: Optional[Sequence[Any]] = None,
    exog: Optional[Any] = None,
) -> dict[str, Any]:
    """Run a rolling-origin backtest of ``model`` over ``series``.

    For each fold the model is fit on positions ``[0, train_end)`` and asked to
    predict the next ``horizon`` positions ``[train_end, train_end + horizon)``.
    The origin advances by ``step`` until the horizon no longer fits.

    Args:
        series: 1-D target values (pandas Series or array-like). A Series with a
            DatetimeIndex contributes dates for Tet-split metrics automatically.
        model: Object implementing ``fit(y, X=None)`` and ``predict(horizon, X=None)``.
        initial_train_size: Number of points in the first training window.
        horizon: Number of future points predicted per fold.
        step: How far the origin advances between folds.
        dates: Optional dates aligned to ``series`` (overrides Series index).
        exog: Optional exogenous feature rows aligned to ``series``; sliced to
            the train/test window of each fold and passed to the model.

    Returns:
        A dict with:
            - ``folds``: list of per-fold dicts (``train_index``, ``test_index``,
              ``actual``, ``forecast``).
            - ``actual`` / ``forecast``: concatenated arrays across folds.
            - ``metrics``: aggregate ``metrics.evaluate`` over all folds.
            - ``n_folds``: number of folds run.

    Raises:
        ValueError: For non-positive parameters or when not even one fold fits.
    """
    if initial_train_size < 1:
        raise ValueError("initial_train_size must be >= 1.")
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if step < 1:
        raise ValueError("step must be >= 1.")

    values, date_array = _extract_values_and_dates(series, dates)
    # Keep a DataFrame exog as a DataFrame (preserve column names for feature
    # engineering); otherwise treat it as a row-indexable array.
    exog_is_df = isinstance(exog, pd.DataFrame)
    exog_array = (
        np.asarray(exog) if (exog is not None and not exog_is_df) else None
    )
    n = values.shape[0]
    if initial_train_size + horizon > n:
        raise ValueError(
            f"Not enough data for one fold: need at least "
            f"{initial_train_size + horizon} points, got {n}."
        )

    folds: list[dict[str, Any]] = []
    all_actual: list[float] = []
    all_forecast: list[float] = []
    all_dates: list[Any] = []

    train_end = initial_train_size
    while train_end + horizon <= n:
        train_index = np.arange(0, train_end)
        test_index = np.arange(train_end, train_end + horizon)

        # No-leakage by construction: train window is strictly before the test.
        if exog is None:
            train_exog = test_exog = None
        elif exog_is_df:
            train_exog = exog.iloc[train_index].reset_index(drop=True)
            test_exog = exog.iloc[test_index].reset_index(drop=True)
        else:
            train_exog = exog_array[train_index]
            test_exog = exog_array[test_index]
        model.fit(values[train_index], X=train_exog)
        prediction = np.asarray(
            model.predict(horizon, X=test_exog), dtype=float
        ).ravel()
        if prediction.shape[0] != horizon:
            raise ValueError(
                f"Model predicted {prediction.shape[0]} points; expected "
                f"{horizon} (the horizon)."
            )

        actual = values[test_index]
        folds.append(
            {
                "train_index": train_index,
                "test_index": test_index,
                "actual": actual,
                "forecast": prediction,
            }
        )
        all_actual.extend(actual.tolist())
        all_forecast.extend(prediction.tolist())
        if date_array is not None:
            all_dates.extend(date_array[test_index].tolist())

        train_end += step

    eval_dates = all_dates if date_array is not None else None
    metrics = evaluate(
        np.asarray(all_actual, dtype=float),
        np.asarray(all_forecast, dtype=float),
        dates=eval_dates,
    )

    return {
        "folds": folds,
        "actual": np.asarray(all_actual, dtype=float),
        "forecast": np.asarray(all_forecast, dtype=float),
        "metrics": metrics,
        "n_folds": len(folds),
    }
