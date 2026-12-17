# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Version policy and the distinction between the engine version and the export
schema version are described in `src/__init__.py`.

## [Unreleased]

### Changed
- Licence: TetCast is now free and open source under the MIT License (2026-12-17).
  The previous proprietary licence no longer applies.

## [0.2.0] - 2026-08-04

The commercial and reporting release. The engine gained a licensing seam, a
report a planner can hand to a director, verified privacy properties, and — the
theme of the release — several defaults that were CHANGED OR KEPT on the
strength of measurement rather than argument.

### Added

- Weekly aggregation as the default (`aggregation.default_freq: W`), with a
  frequency-aware backtest shape so per-SKU selection still scores a window
  containing Tet. Measured: Tet-window WMAPE 28.9% -> 27.5%.
- Tier 3 models — ensemble, XGBoost, LightGBM — and hierarchical reconciliation
  (bottom-up rollup, top-down allocation, coherence report). Registered and
  configurable but deliberately NOT default candidates: measured to make the
  forecast worse through selection overfitting.
- `calendar/fit_windows.py`: fit Tet phase windows from a client's own sales
  history instead of using the shipped estimate, with a config block to paste and
  a comparison against the profile in use. Refuses to fit on one season or a
  series with no Tet peak.
- Commercial licensing extension point (`src/licensing/`): a `LicenseProvider`
  contract checked at three entry points — forecast, comparison and export —
  unrestricted unless a build registers a provider, plus a reference
  `TrialProvider` (run-limited, optionally date-limited). A provider failure
  never blocks a customer's run. A whole customer action costs one run however
  many times the engine runs internally, and the run counter applies to
  forecasts, not to exporting work already produced.
- Licence visibility in the UI: the sidebar shows the licensee, runs remaining
  and expiry (displaying never spends a run), and a refusal is rendered as the
  reason the licence gave instead of raising. Nothing is shown at all in a build
  with no licence installed.
- `LICENSE`: proprietary, all rights reserved. Use requires a separate written
  agreement; the technical licence check is stated to be an operational
  convenience, not the grant of permission.
- `selection.guards` (`src/selection/guards.py`): optional guards against
  selection overfitting — hold the most recent backtest fold out of scoring and
  use it as a veto, penalise fold-to-fold instability, or apply the
  one-standard-error rule. All OFF by default; measured on four synthetic
  markets. The holdout veto improves Tet-window WMAPE by a mean of 4.0 points
  when Tier 3 candidates are enabled, which is the configuration it is
  recommended for — though Tier 3 itself remains off by default, and is worse
  than the shipped candidate list on SKUs with a strong trend.
- PDF report exporter (`src/export/pdf_exporter.py`), the last item in the
  planned export set: headline KPIs including the Tet-window share, a
  history-and-forecast chart per top SKU with the Tet window shaded, a per-SKU
  table ranked by historical volume that flags overrides and bias, the
  data-quality warnings and a plain-language method note. Configurable under
  `export.report`. Content is decided in `src/export/report.py` and rendered
  separately, so what the document says is unit-tested without drawing it. A
  blocked run still produces a report stating the block.
- In-memory exports (`src/export/in_memory.py`): every export available as
  bytes, so serving a download never writes customer data to disk.
- Verified privacy properties (`tests/test_privacy.py`): a full run plus every
  export writes no file and opens no network connection, checked by filesystem
  snapshot and by disabling the socket layer.
- `run_forecast(selection_overrides=...)`, so a guard (or any selection setting)
  can be switched on per run and compared as a scenario rather than taken on
  trust.

### Changed

- Volume ranking and volume-weighted WMAPE moved out of the Streamlit layer into
  `src/export/report.py`, where the PDF report and the UI both read them.
- Config loading consolidated into `src/config_io`; `yaml.safe_load` now appears
  in exactly one place in `src/` instead of fifteen.

### Fixed

- The UI download buttons wrote the forecast to a temporary directory and read
  it back, putting a customer's demand plan on disk on every download. Downloads
  are now built in memory.
- `export_csv`, `export_excel` and `export_powerbi` raised when the target
  directory did not exist, while the PDF and comparison exporters created it —
  so exporting to `reports/2026/forecast.csv` worked or failed depending on the
  format chosen.
- Trial licences refused their own final run: the run was authorised from the
  count before increment but the returned status came from the count after it,
  so a 3-run trial delivered 2 and a 1-run licence refused everything.
- The output gate runs inside a forecast, so on a trial's final run the export
  check saw a counter that run had just spent and refused a forecast the licence
  had already granted — the customer received numbers they could not save.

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
