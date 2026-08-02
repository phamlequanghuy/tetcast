"""Shared Tet exogenous-feature construction for forecasting models.

Centralizes how raw model input ``X`` (dates / Tet features / promo / price) is
parsed into model-ready features, so every model that consumes Tet as an
EXTERNAL regressor (linear_regression, sarimax, ...) shares one implementation
instead of duplicating it. The Tet-phase one-hot drops the "normal" reference
category to avoid the dummy-variable trap.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from src.calendar.features import (
    PHASE_NORMAL,
    PHASE_SHARE_COLUMNS,
    days_to_tet,
    phase_share_column,
    tet_phase,
)


def build_tet_frame(X: Optional[Any], n: int) -> pd.DataFrame:
    """Parse ``X`` into a raw feature frame aligned to ``n`` rows (no encoding).

    Accepts a dict or DataFrame carrying either a ``date`` column (from which
    ``days_to_tet`` / ``tet_phase`` / ``month`` are derived) or ready-made
    ``days_to_tet`` / ``tet_phase`` / ``month`` columns, plus optional
    ``promo`` / ``price``. Unsupported / missing input degrades to an empty
    frame (no features), so models still run.
    """
    frame = pd.DataFrame(index=range(n))
    if X is None:
        return frame
    if isinstance(X, dict):
        df = pd.DataFrame(X)
    elif isinstance(X, pd.DataFrame):
        df = X.reset_index(drop=True)
    else:
        return frame  # unsupported type -> degrade to no features
    if len(df) != n:
        raise ValueError(f"X has {len(df)} rows; expected {n}.")

    # PRECEDENCE: an explicitly supplied feature always wins over one derived
    # from ``date``. The caller may have computed it under a different Tet
    # phase-window profile (sell-in leads sell-out), or from the whole period
    # rather than a single day. Re-deriving here would silently discard that
    # and hand the model a differently-labelled series than the one that was
    # scored — so ``date`` only fills the gaps.
    if "days_to_tet" in df.columns:
        frame["days_to_tet"] = pd.to_numeric(
            df["days_to_tet"], errors="coerce"
        ).to_numpy()
    if "tet_phase" in df.columns:
        frame["tet_phase"] = df["tet_phase"].astype(str).to_numpy()
    if "month" in df.columns:
        frame["month"] = (
            pd.to_numeric(df["month"], errors="coerce")
            .fillna(0)
            .astype(int)
            .to_numpy()
        )

    if "date" in df.columns:
        dts = pd.to_datetime(df["date"], format="mixed")
        if "days_to_tet" not in frame.columns:
            frame["days_to_tet"] = [days_to_tet(t.date()) for t in dts]
        if "tet_phase" not in frame.columns:
            frame["tet_phase"] = [tet_phase(t.date()) for t in dts]
        if "month" not in frame.columns:
            frame["month"] = dts.dt.month.to_numpy()
    for col in PHASE_SHARE_COLUMNS:
        if col in df.columns:
            frame[col] = (
                pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy()
            )

    for col in ("promo", "price"):
        if col in df.columns:
            frame[col] = (
                pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy()
            )
    return frame


def tet_phase_onehot(phase_values: Any, prefix: str = "phase") -> pd.DataFrame:
    """One-hot encode tet_phase, DROPPING the "normal" reference category.

    Dropping a reference avoids the dummy-variable trap (perfect collinearity
    with an intercept). Each remaining column is the effect relative to a
    normal period.
    """
    dummies = pd.get_dummies(pd.Series(phase_values).astype(str), prefix=prefix)
    ref = f"{prefix}_{PHASE_NORMAL}"
    dummies = dummies.drop(columns=[c for c in [ref] if c in dummies.columns])
    return dummies.astype(float)


def build_tet_exog(X: Optional[Any], n: int) -> pd.DataFrame:
    """Build a model-ready Tet exogenous design matrix.

    Tet exposure is encoded ONE of two ways, best available first:

    1. PHASE SHARES, when the caller supplies ``tet_share_*`` columns. Each is
       the fraction of the period's days spent in that phase, so a January that
       is half buildup and half peak is represented as exactly that instead of
       being forced into a single bucket. The "normal" share is dropped as the
       reference category: the shares sum to 1, so keeping all of them
       alongside an intercept would be perfectly collinear.
    2. A one-hot of ``tet_phase``, likewise dropping "normal".

    The two are never combined — the one-hot is a lossy summary of the shares,
    so including both would add collinearity for no extra information.

    Plus numeric ``days_to_tet`` + ``promo`` / ``price`` when present. Returns
    an ``n``-row DataFrame, possibly with zero columns when ``X`` carries no
    usable Tet info.
    """
    frame = build_tet_frame(X, n)
    parts: list[pd.DataFrame] = []

    share_cols = [col for col in PHASE_SHARE_COLUMNS if col in frame.columns]
    reference = phase_share_column(PHASE_NORMAL)
    modelled_shares = [col for col in share_cols if col != reference]
    if modelled_shares:
        parts.append(frame[modelled_shares].astype(float))
    elif "tet_phase" in frame.columns:
        dummies = tet_phase_onehot(frame["tet_phase"])
        dummies.index = frame.index
        parts.append(dummies)

    if "days_to_tet" in frame.columns:
        days = pd.to_numeric(frame["days_to_tet"], errors="coerce").fillna(0.0)
        parts.append(pd.DataFrame({"days_to_tet": days.to_numpy()}, index=frame.index))

    for col in ("promo", "price"):
        if col in frame.columns:
            parts.append(
                pd.DataFrame({col: frame[col].to_numpy(dtype=float)}, index=frame.index)
            )

    if not parts:
        return pd.DataFrame(index=frame.index)
    design = pd.concat(parts, axis=1)
    design.index = frame.index
    return design
