# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Version policy and the distinction between the engine version and the export
schema version are described in `src/__init__.py`.

## [Unreleased]

## [0.1.0] - 2026-08-02

First tagged release. The engine runs end-to-end, is scale-validated on a
10M-row file, and ships a thin Streamlit UI over a fully headless core.

### Added

**Calendar**
- Hardcoded Tet date table for 2015-2035 with no runtime lunar computation and
  no external lunar-calendar dependency.
- `days_to_tet` / `tet_phase` / `tet_year` features on a Tet-normalized time
  axis, so Tet is never modeled as fixed solar seasonality.
- Tet phase windows are config-driven per data type via `TetPhaseWindows`.
- Period-aware Tet exposure: an aggregated month or week carries a
  `tet_share_<phase>` column per phase — the fraction of that period's days in
  each phase — rather than a single label taken from its first day. Tet moves
  every year, so which part of a month is affected moves too; a January that is
  half pre-Tet buildup and half pre-Tet peak reaches the model as exactly that.
  `tet_phase` reports the period's dominant phase, ties resolving toward the
  pre-Tet peak. Shares are a pure calendar property, so they are equally
  available for future periods.

**Ingestion (input gate)**
- Strict-schema, lenient-content loader plus a validator emitting graded
  info / warning / error findings (history length, gaps, outliers, COVID
  years, new SKUs, schema and type errors).
- Severity gate: block a structurally broken file, row-drop a few stray bad
  rows, or warn and proceed — decided by configurable ratios.
- Sell-in vs sell-out semantics: selects the Tet phase-window profile and
  raises the channel-stocking caveat on sell-in data.
- Exclusion of abnormal Tet seasons (e.g. COVID 2021/2022) via
  `validation.excluded_years`, applied by Tet season rather than calendar year.

**Aggregation**
- Raw transactions rolled up to group x period, with a chunked reader that is
  numerically identical to single-pass aggregation, so large files never load
  into memory at once.
- Scale warnings for oversized datasets and slow selection runs.
- Optional `promo` driver column carried through aggregation.

**Models** — all plugins behind one `fit` / `predict` interface
- Tier 1: Moving Average, Holt-Winters (Tet as an external regressor on a
  deseasonalized series), Linear Regression (explainable, with coefficients).
- Tier 2: SARIMAX (Tet as exogenous), Prophet (Tet as a custom holiday),
  Croston, TSB (with obsolescence decay).
- Tier 3/4 registered as scaffolds raising `NotImplementedError("planned")`.

**Evaluation and selection**
- Rolling-origin backtest with no temporal leakage; WMAPE as the primary
  metric, reported separately for Tet and non-Tet periods, plus bias.
- Per-SKU automatic model selection scored by Tet-weighted WMAPE, with
  candidate filtering by SKU type and a fallback that never fails a whole run.
  Candidates are scored on exactly the feature frame the winner is then fit on.
- Bias measurement and a transparent, leakage-free bias correction.

**Planning and output**
- Business overrides (promo uplift, manual add, manual set) that keep the
  baseline forecast intact and warn rather than block.
- Demand drivers (promo, price) usable as model features, but only when the
  caller supplies them for the full forecast horizon — the engine never
  invents a future promo. Price is derived as volume-weighted `value/quantity`.
- Multi-scenario comparison: run the engine several ways over the same data
  (different models, a promo case, excluded seasons) and report them side by
  side, with the difference from a baseline scenario split Tet vs non-Tet.
  Long, wide and summary views; Excel (summary sheet first) and CSV exporters
  under a separately versioned `COMPARISON_SCHEMA_VERSION`.
  The report is built not to mislead: unknown models or parameters are rejected
  before anything runs, a failed scenario reports blank rather than zero,
  scenarios with different coverage leave blanks and warn instead of filling
  them, and a scenario whose model silently fell back to another is flagged.
- Stable, versioned output schema (`OUTPUT_SCHEMA_VERSION` 1.0.0) guarded by an
  output gate, with CSV, Excel and Power BI exporters.
- `pipeline.run_forecast` wiring the whole flow into one headless call.
- Streamlit UI as a thin display layer with no business logic.

**Quality**
- 423 fast tests plus 5 slow Prophet tests, warning-clean under `-W error`,
  at 91% line coverage.
- Property-based tests (hypothesis), a mutation-testing audit, and coverage
  measurement.
- The Streamlit layer's data preparation is separated from its rendering
  (`summary_metrics`, `chart_data`, `default_chart_sku`, `display_table`,
  `build_scenarios`), so the parts that can be wrong are unit-testable, and the
  full upload-to-forecast path is exercised end to end.

### Fixed
- **Tet 2030 was wrong by one day.** The table held `2030-02-03`, which is the
  Chinese (UTC+8) date; Vietnam observes `2030-02-02`. This silently shifted
  the entire `days_to_tet` axis for the 2030 season. All 21 entries are now
  verified against the Vietnamese lunar algorithm at UTC+7 and pinned by test.
- **Outlier detection pooled every SKU into one z-score.** In a catalogue
  mixing high- and low-volume SKUs this flagged the largest SKU on every row
  while hiding genuine spikes inside small SKUs. The z-score is now computed
  within each SKU.
- Unparseable dates no longer crash aggregation or the UI forecast chart; such
  rows are dropped and reported.
- Missing metrics reaching the output gate as `None` no longer raise.
- Excluding a season no longer rewinds the forecast window: the horizon is
  anchored to the true end of history, not the end of the filtered history.
- `streamlit run src/ui/app.py` no longer fails to import the `src` package.
- Numeric overflow in WMAPE on extreme inputs (found by a property test).
