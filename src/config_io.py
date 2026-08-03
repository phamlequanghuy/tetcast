"""Reading `config/config.yaml` — in one place.

Fifteen modules used to carry their own copy of the same twelve lines: resolve
the path, check it exists, open it, parse it, dig out a section, fall back to
defaults on any problem. The duplication was not harmless. When it turned out
that none of them caught `yaml.YAMLError` — so a customer's YAML typo crashed
the run instead of falling back — the fix had to be applied in sixteen places,
and missing one would have left a live bug.

This module owns the risky part: file access and parsing, with a single defined
failure policy. What each caller does with the section (which keys it wants,
how it coerces them) stays with the caller, because that part genuinely differs.

FAILURE POLICY, deliberately uniform: a config that is absent, unreadable, or
malformed yields an EMPTY result, so every caller falls back to its own
defaults. Config is meant to tune the engine, not to be able to stop it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

# The one place that decides what "unreadable config" means.
_RECOVERABLE = (OSError, ValueError, TypeError, yaml.YAMLError)


def read_config(path: str | Path | None = None) -> dict[str, Any]:
    """The whole config file as a dict; ``{}`` if it cannot be read.

    Args:
        path: Config file to read. Defaults to ``config/config.yaml``.
    """
    config_path = Path(path) if path is not None else CONFIG_PATH
    try:
        if not config_path.exists():
            return {}
        with open(config_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        return data if isinstance(data, dict) else {}
    except _RECOVERABLE:
        return {}


def read_section(
    *keys: str, path: str | Path | None = None, data: Optional[Mapping[str, Any]] = None
) -> dict[str, Any]:
    """A nested section of the config, or ``{}`` if any level is missing.

    ``read_section("models", "sarimax")`` returns the sarimax block. Pass
    ``data`` to reuse an already-loaded config instead of re-reading the file.
    """
    node: Any = read_config(path) if data is None else data
    for key in keys:
        if not isinstance(node, Mapping):
            return {}
        node = node.get(key)
        if node is None:
            return {}
    return dict(node) if isinstance(node, Mapping) else {}


def merge_defaults(
    defaults: Mapping[str, Any],
    section: Mapping[str, Any],
    cast: Optional[Callable[[Any], Any]] = None,
) -> dict[str, Any]:
    """Defaults overlaid with the keys the section actually provides.

    Only keys already present in ``defaults`` are taken, so an unrecognised key
    in the customer's config cannot inject anything the module does not expect.
    A key whose value fails ``cast`` keeps its default rather than propagating a
    broken value.
    """
    merged = dict(defaults)
    for key in merged:
        if key not in section:
            continue
        value = section[key]
        if cast is None:
            merged[key] = value
            continue
        try:
            merged[key] = cast(value)
        except (TypeError, ValueError):
            pass  # keep the default; a malformed value must not propagate
    return merged


def load_section_config(
    section: str | tuple[str, ...],
    defaults: Mapping[str, Any],
    path: str | Path | None = None,
    cast: Optional[Callable[[Any], Any]] = None,
) -> dict[str, Any]:
    """The whole common pattern: read a section and merge it over defaults."""
    keys = (section,) if isinstance(section, str) else tuple(section)
    return merge_defaults(defaults, read_section(*keys, path=path), cast=cast)
