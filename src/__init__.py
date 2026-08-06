"""TetCast — an FMCG Tet demand forecast framework.

A pluggable, config-driven demand-forecasting engine for Vietnamese FMCG,
specialized for the shifting Lunar New Year (Tet) demand shock.

Versioning follows semantic versioning (MAJOR.MINOR.PATCH):
- MAJOR: a breaking change to a public contract — the engine API
  (``pipeline.run_forecast``), the model interface (``models.base``), or the
  config schema.
- MINOR: new capability existing callers can ignore (a new model, a new
  optional parameter, a new config key with a safe default).
- PATCH: bug fixes and internal changes with no contract impact.

The EXPORT schema carries its own independent version
(``export.schema.OUTPUT_SCHEMA_VERSION``): customers build Power BI reports
against it, so it must be free to stay stable across engine releases.

See CHANGELOG.md for the release history.
"""

__version__ = "0.2.0"
