"""Ingestion severity gate — the data-error policy (block vs clean vs warn).

Three severity tiers:
- BLOCK: structurally broken data where a forecast would be meaningless. The
  pipeline STOPS and returns a clear error so the user can fix the source.
  Applies to negative quantity or non-numeric quantity/value ABOVE a configured
  ratio (a whole-file problem, not a few typos).
- ROW-DROP + warning (recoverable): the same errors BELOW the ratio (a handful
  of stray rows) -> drop them and forecast the rest, with a strong warning.
  (Unparseable/NaT dates are also row-dropped, handled in the pipeline.)
- WARNING only: short history, gaps, outliers, COVID years, new SKUs -> always
  proceed (handled by the validator).

This module only DECIDES and CLEANS; it never raises. The pipeline turns a BLOCK
decision into a structured result (no exception, no crash).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml

from src.ingestion.validator import LEVEL_ERROR, LEVEL_WARNING, ValidationMessage

CODE_NEGATIVE_QUANTITY_BLOCK = "NEGATIVE_QUANTITY_BLOCK"
CODE_NEGATIVE_QUANTITY_REMOVED = "NEGATIVE_QUANTITY_REMOVED"
CODE_NON_NUMERIC_BLOCK = "NON_NUMERIC_BLOCK"
CODE_NON_NUMERIC_REMOVED = "NON_NUMERIC_REMOVED"

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"
_DEFAULT_GATE_CONFIG = {
    "negative_quantity_block_ratio": 0.01,
    "non_numeric_block_ratio": 0.01,
}


def load_gate_config(path: str | Path | None = None) -> dict[str, float]:
    """Load the ingestion-gate block ratios, with safe defaults."""
    cfg = dict(_DEFAULT_GATE_CONFIG)
    config_path = Path(path) if path is not None else _CONFIG_PATH
    try:
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            section = data.get("ingestion_gate", {}) or {}
            for key in cfg:
                if key in section:
                    cfg[key] = float(section[key])
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return dict(_DEFAULT_GATE_CONFIG)
    return cfg


@dataclass
class GateResult:
    """Outcome of the ingestion gate."""

    blocked: bool
    errors: list[ValidationMessage] = field(default_factory=list)
    warnings: list[ValidationMessage] = field(default_factory=list)
    frame: Optional[pd.DataFrame] = None


def apply_ingestion_gate(
    df: pd.DataFrame, config: Optional[dict[str, float]] = None
) -> GateResult:
    """Decide BLOCK vs ROW-DROP for negative / non-numeric quantity & value.

    Returns a ``GateResult``: if ``blocked`` the caller must stop and surface
    ``errors``; otherwise ``frame`` is a cleaned copy with the offending (but
    below-threshold) rows removed and ``warnings`` explaining what was dropped.
    Never raises.
    """
    cfg = config or load_gate_config()
    n = len(df)
    errors: list[ValidationMessage] = []
    warnings: list[ValidationMessage] = []
    if n == 0 or "quantity" not in df.columns:
        return GateResult(blocked=False, frame=df)

    quantity = pd.to_numeric(df["quantity"], errors="coerce")
    qty_bad = quantity.isna() & ~df["quantity"].isna()
    if "value" in df.columns:
        value = pd.to_numeric(df["value"], errors="coerce")
        val_bad = value.isna() & ~df["value"].isna()
    else:
        val_bad = pd.Series(False, index=df.index)
    non_numeric_mask = qty_bad | val_bad
    negative_mask = quantity < 0  # NaN < 0 is False, so non-numeric is not double-counted

    drop_mask = pd.Series(False, index=df.index)

    n_non_numeric = int(non_numeric_mask.sum())
    if n_non_numeric:
        ratio = n_non_numeric / n
        if ratio > cfg["non_numeric_block_ratio"]:
            errors.append(
                ValidationMessage(
                    LEVEL_ERROR, CODE_NON_NUMERIC_BLOCK,
                    f"{n_non_numeric} rows ({ratio:.1%}) have non-numeric "
                    f"quantity/value — above the {cfg['non_numeric_block_ratio']:.0%} "
                    "block threshold. The file looks structurally broken; forecast "
                    "blocked. Fix the source data and re-upload.",
                    affected=n_non_numeric,
                )
            )
        else:
            drop_mask = drop_mask | non_numeric_mask
            warnings.append(
                ValidationMessage(
                    LEVEL_WARNING, CODE_NON_NUMERIC_REMOVED,
                    f"Removed {n_non_numeric} rows ({ratio:.2%}) with non-numeric "
                    "quantity/value; review your source.",
                    affected=n_non_numeric,
                )
            )

    n_negative = int(negative_mask.sum())
    if n_negative:
        ratio = n_negative / n
        if ratio > cfg["negative_quantity_block_ratio"]:
            errors.append(
                ValidationMessage(
                    LEVEL_ERROR, CODE_NEGATIVE_QUANTITY_BLOCK,
                    f"{n_negative} rows ({ratio:.1%}) have negative quantity — "
                    f"above the {cfg['negative_quantity_block_ratio']:.0%} block "
                    "threshold. Sales cannot be negative; the file looks wrong. "
                    "Forecast blocked. Fix the source data and re-upload.",
                    affected=n_negative,
                )
            )
        else:
            drop_mask = drop_mask | negative_mask
            warnings.append(
                ValidationMessage(
                    LEVEL_WARNING, CODE_NEGATIVE_QUANTITY_REMOVED,
                    f"Removed {n_negative} rows ({ratio:.2%}) with negative "
                    "quantity; review your source.",
                    affected=n_negative,
                )
            )

    blocked = len(errors) > 0
    frame = df if blocked else df[~drop_mask].copy()
    return GateResult(blocked=blocked, errors=errors, warnings=warnings, frame=frame)
