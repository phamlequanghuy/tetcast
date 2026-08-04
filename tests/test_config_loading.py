"""Every config loader must actually READ the file.

CLAUDE.md makes "config-driven, no company-specific logic hardcoded" an
architectural principle. That principle is only real if the loaders honour the
file — and until now nothing proved they did.

Mutation testing exposed why the existing tests could not tell. `config.yaml`
ships values IDENTICAL to each module's built-in defaults, so every way of
breaking a loader — inverting `config_path.exists()`, corrupting the open mode,
`or {}` -> `and {}`, a wrong section key, even inverting `if key in section` —
returned the defaults and looked correct. An audit found 24 of 24 keys across
all six loaders were unobservable this way.

The fix is structural: ask each loader for a value that is NOT its default.
Every case below asserts that too, so none of these tests can quietly become
vacuous if a default changes later.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest
import yaml

from src.adjustment.overrides import load_adjustment_config
from src.aggregation.aggregator import load_aggregation_config
from src.evaluation.bias_correction import load_bias_config
from src.ingestion.gate import load_gate_config
from src.ingestion.validator import load_config as load_validation_config
from src.selection.selector import load_selection_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = PROJECT_ROOT / "config" / "config.yaml"

# (loader, config section, non-default values to write and read back)
CASES: list[tuple[str, Callable[..., dict], str, dict[str, Any]]] = [
    (
        "selection",
        load_selection_config,
        "selection",
        {
            "tet_weight": 0.42,
            "intermittent_zero_ratio_threshold": 0.55,
            "prophet_in_selection": True,
            "apply_bias_correction": True,
            "backtest_horizon": 7,
            "backtest_min_train": 21,
            "backtest_step": 4,
            "intermittent_candidates": ["tsb"],
            "regular_candidates": ["moving_average"],
        },
    ),
    (
        "aggregation",
        load_aggregation_config,
        "aggregation",
        {
            "default_freq": "W",
            "chunk_size": 123,
            "large_dataset_row_threshold": 999,
            "large_selection_product_threshold": 77,
        },
    ),
    (
        "ingestion_gate",
        load_gate_config,
        "ingestion_gate",
        {"negative_quantity_block_ratio": 0.33, "non_numeric_block_ratio": 0.44},
    ),
    (
        "adjustment",
        load_adjustment_config,
        "adjustment",
        {"max_uplift": 9.5, "min_uplift": -0.25},
    ),
    (
        "bias_correction",
        load_bias_config,
        "bias_correction",
        {"enabled": False, "threshold": 0.37},
    ),
    (
        "validation",
        load_validation_config,
        "validation",
        {
            "min_years_history": 9,
            "excluded_years": [2019],
            "covid_years": [2020],
            "outlier_zscore_threshold": 4.5,
            "new_sku_min_months": 11,
        },
    ),
]

IDS = [case[0] for case in CASES]


def _write(tmp_path: Path, section: str, values: dict[str, Any]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({section: values}), encoding="utf-8")
    return path


@pytest.mark.parametrize("name,loader,section,values", CASES, ids=IDS)
def test_loader_reads_non_default_values_from_the_file(
    name: str, loader: Callable[..., dict], section: str, values: dict[str, Any],
    tmp_path: Path,
) -> None:
    """The file must decide the answer, not merely fail to override it."""
    defaults = loader(tmp_path / "does-not-exist.yaml")
    for key, value in values.items():
        assert value != defaults.get(key), (
            f"{name}.{key} test value equals the default — this case proves "
            "nothing; choose a different value"
        )

    loaded = loader(_write(tmp_path, section, values))
    for key, value in values.items():
        assert loaded[key] == value, f"{name}.{key} was not read from the file"


@pytest.mark.parametrize("name,loader,section,values", CASES, ids=IDS)
def test_loader_falls_back_to_defaults_when_the_file_is_absent(
    name: str, loader: Callable[..., dict], section: str, values: dict[str, Any],
    tmp_path: Path,
) -> None:
    """A missing config must degrade to defaults, never crash."""
    defaults = loader(tmp_path / "absent.yaml")
    assert isinstance(defaults, dict) and defaults


@pytest.mark.parametrize("name,loader,section,values", CASES, ids=IDS)
def test_loader_keeps_defaults_for_keys_the_file_omits(
    name: str, loader: Callable[..., dict], section: str, values: dict[str, Any],
    tmp_path: Path,
) -> None:
    """A partial section must not blank out the keys it does not mention."""
    first_key = next(iter(values))
    defaults = loader(tmp_path / "absent.yaml")

    loaded = loader(_write(tmp_path, section, {first_key: values[first_key]}))
    assert loaded[first_key] == values[first_key]
    for key, default in defaults.items():
        if key != first_key:
            assert loaded[key] == default, f"{name}.{key} lost its default"


@pytest.mark.parametrize("name,loader,section,values", CASES, ids=IDS)
def test_loader_survives_a_malformed_file(
    name: str, loader: Callable[..., dict], section: str, values: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Broken YAML must not take the engine down."""
    path = tmp_path / "config.yaml"
    path.write_text("export: [unclosed\n  ::: nonsense", encoding="utf-8")
    try:
        loaded = loader(path)
    except yaml.YAMLError:
        pytest.fail(f"{name} let a YAML error escape instead of falling back")
    assert isinstance(loaded, dict) and loaded


@pytest.mark.parametrize("name,loader,section,values", CASES, ids=IDS)
def test_shipped_config_loads_through_every_loader(
    name: str, loader: Callable[..., dict], section: str, values: dict[str, Any],
) -> None:
    """The config we actually ship must parse cleanly for every consumer."""
    assert SHIPPED_CONFIG.exists()
    loaded = loader(SHIPPED_CONFIG)
    assert isinstance(loaded, dict) and loaded
    for key in values:
        assert key in loaded, f"{name}.{key} missing after loading the real config"


# --- gaps found by mutation testing (session 42) --------------------------------
def test_omitting_one_key_does_not_drop_the_ones_after_it(tmp_path) -> None:
    """A client config that sets only some keys must get ALL of them right.

    The merge walks the DEFAULTS in order and skips keys the file omits. Turning
    that skip into a stop looks harmless and is not: the first omitted key would
    silently discard every later one, so a config setting only its last key
    would appear to have no effect at all. Nothing caught that.
    """
    from src.config_io import load_section_config

    config = tmp_path / "config.yaml"
    config.write_text("demo:\n  third: 300\n", encoding="utf-8")

    merged = load_section_config(
        "demo", {"first": 1, "second": 2, "third": 3}, config
    )
    assert merged == {"first": 1, "second": 2, "third": 300}


def test_the_shipped_config_file_is_actually_read() -> None:
    """Pins that the default path resolves to the real file.

    If CONFIG_PATH broke, every loader would fall back to its CODE defaults and
    the suite would stay green — except that the code default for the
    aggregation frequency is monthly while the shipped config says weekly, so
    the product would silently revert to the one setting where session 33
    measured the Tet advantage does not exist.
    """
    from src.aggregation.aggregator import (
        _DEFAULT_AGGREGATION_CONFIG,
        load_aggregation_config,
    )
    from src.config_io import CONFIG_PATH

    assert CONFIG_PATH.exists(), f"shipped config not found at {CONFIG_PATH}"
    assert load_aggregation_config()["default_freq"] == "W"
    assert _DEFAULT_AGGREGATION_CONFIG["default_freq"] == "M", (
        "the code default now equals the shipped value, which makes this test "
        "unable to tell a working config read from a broken one"
    )
