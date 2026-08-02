"""Sell-in vs sell-out semantics — what the loaded numbers actually mean.

Sell-in is shipments to distributors; sell-out is sales to end consumers. The
same SKU produces two very different Tet series, and treating one as the other
is a classic FMCG planning error:

- Sell-in peaks EARLIER. Distributors buy their Tet stock weeks before shoppers
  do, so the sell-in peak leads the sell-out peak (see ``tet_phase_windows`` in
  config/config.yaml, applied via ``calendar.features.load_phase_windows``).
- Sell-in over-states the peak and over-states the crash. A pre-Tet sell-in
  spike is partly CHANNEL STOCKING — inventory pushed into distributors, not
  demand from shoppers — and it is paid back by a deeper, longer post-Tet
  trough while the channel drains. Forecasting sell-in as if it were consumer
  demand builds that distortion into next year's plan and compounds it.

This module resolves the configured data type and turns it into graded
messages, so the distortion is stated on the dashboard instead of being
silently baked into the forecast.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml

from src.ingestion.validator import LEVEL_INFO, LEVEL_WARNING, ValidationMessage

SELL_IN = "sell_in"
SELL_OUT = "sell_out"
VALID_DATA_TYPES = (SELL_IN, SELL_OUT)
DEFAULT_DATA_TYPE = SELL_IN

CODE_DATA_TYPE = "DATA_TYPE"
CODE_CHANNEL_STOCKING = "CHANNEL_STOCKING_DISTORTION"
CODE_UNKNOWN_DATA_TYPE = "UNKNOWN_DATA_TYPE"

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"


def load_data_type(path: str | Path | None = None) -> str:
    """Read the top-level ``data_type`` from config, defaulting to sell-in."""
    config_path = Path(path) if path is not None else _CONFIG_PATH
    try:
        if not config_path.exists():
            return DEFAULT_DATA_TYPE
        with open(config_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        value = data.get("data_type", DEFAULT_DATA_TYPE)
        return normalize_data_type(value)[0]
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return DEFAULT_DATA_TYPE


def normalize_data_type(value: Any) -> tuple[str, bool]:
    """Normalize a data-type value.

    Returns:
        ``(data_type, recognized)``. Unrecognized input falls back to the
        default and reports ``recognized=False`` so the caller can warn
        rather than silently mislabel the forecast.
    """
    text = str(value).strip().lower().replace("-", "_") if value is not None else ""
    if text in VALID_DATA_TYPES:
        return text, True
    return DEFAULT_DATA_TYPE, False


def data_type_messages(data_type: Optional[str] = None) -> list[ValidationMessage]:
    """Describe the data type and, for sell-in, its channel-stocking caveat.

    Args:
        data_type: The resolved data type. Loaded from config when None.

    Returns:
        Graded messages: always an info line stating which semantics are in
        force, plus a sell-in warning about channel stocking.
    """
    messages: list[ValidationMessage] = []
    if data_type is None:
        resolved, recognized = load_data_type(), True
    else:
        resolved, recognized = normalize_data_type(data_type)
        if not recognized:
            messages.append(
                ValidationMessage(
                    LEVEL_WARNING,
                    CODE_UNKNOWN_DATA_TYPE,
                    f"Unrecognized data_type {data_type!r}; falling back to "
                    f"{DEFAULT_DATA_TYPE!r}. Valid values: "
                    f"{', '.join(VALID_DATA_TYPES)}.",
                    affected=data_type,
                )
            )

    label = "sell-in (shipments to distributors)" if resolved == SELL_IN else (
        "sell-out (sales to end consumers)"
    )
    messages.append(
        ValidationMessage(
            LEVEL_INFO,
            CODE_DATA_TYPE,
            f"Forecasting {label}; Tet phase windows for {resolved!r} are in use.",
            affected=resolved,
        )
    )

    if resolved == SELL_IN:
        messages.append(
            ValidationMessage(
                LEVEL_WARNING,
                CODE_CHANNEL_STOCKING,
                "Sell-in data carries channel stocking: part of the pre-Tet "
                "peak is inventory pushed to distributors rather than consumer "
                "demand, and it is paid back by a deeper, longer post-Tet "
                "trough. Read the Tet peak as a shipment plan, not as demand, "
                "and cross-check against sell-out where available.",
                affected=resolved,
            )
        )
    return messages
