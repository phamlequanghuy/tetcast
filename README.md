# TetCast

*Tet-aware demand forecasting for Vietnamese FMCG.*

A pluggable, config-driven demand-forecasting framework for Vietnamese FMCG,
specialized for the hardest part of the year — the shifting **Lunar New Year
(Tet)** demand shock. Companies load their own sales data, the framework
auto-selects the best model per SKU, planners layer business overrides on top,
and the results export cleanly to Excel / CSV / Power BI.

The forecasting **engine is headless** (importable, zero UI dependency); the
Streamlit app is a thin display layer on top, so the UI can later move to a web
SaaS without touching the core.

## Why it's different
- **Tet-aware by design**: a normalized `days_to_tet` axis and Tet modeled as an
  external regressor / custom holiday — never as fixed solar-calendar seasonality
  (which breaks because Tet moves every year). Captures pre-Tet buildup, the
  peak, and the post-Tet collapse.

  **Weekly aggregation is the default, because that is where the benefit is.**
  Measured on a synthetic market (`tests/accuracy/`), Tet-aware modelling cuts
  Tet-window WMAPE by ~26% against a fixed 52-week seasonal model. At MONTHLY
  aggregation it does not help: every Tet from 2017-2035 falls between 22 Jan
  and 16 Feb, so "the Tet month" is always January or February and an ordinary
  12-month seasonal model already captures most of the effect.

  Set `aggregation.default_freq: "M"` (or pass `freq="M"`) if you plan monthly
  or your data is too sparse for weekly buckets — the rest of the framework
  works identically either way. The backtest shape follows the frequency
  automatically (`selection.weekly` in config), so weekly runs still score a
  full year and always see a Tet season.
- **Aggregation doesn't blur the Tet signal**: monthly and weekly periods carry
  the *share* of their days in each Tet phase, not a single label taken from
  the first day. A January that is half buildup and half peak reaches the model
  as exactly that — and because Tet shifts, which part of the month is affected
  shifts too.
- **Per-SKU best model**: auto-selected via rolling-origin backtest scored with
  **WMAPE weighted toward the Tet period** (where errors cost most) — and
  with optional guards against the backtest's own blind spot: hold the most
  recent fold out of scoring and use it as a veto, so a model that wins on
  average while collapsing on the data closest to the forecast is rejected.
  Measured, and OFF by default — worth enabling if you turn on Tier 3
  candidates. See `selection.guards` in `config/config.yaml`.
- **Sell-in vs sell-out aware**: the two are not the same series. Distributors
  stock up before consumers buy, so sell-in gets its own (earlier) Tet phase
  windows and an explicit channel-stocking caveat — a sell-in peak is a
  shipment plan, not consumer demand.
- **Intermittent-demand models** (Croston / TSB, including obsolescence decay),
  **bias control**, **business overrides**, and **scale protection** (chunked
  aggregation of millions of raw transactions).
- **Abnormal seasons excluded on request**: mark COVID Tets (or any bad year)
  and they are dropped from training — by Tet *season*, so the run-up in the
  previous December goes with them.

## Pipeline
```
ingest -> validate (input gate) -> severity gate (block / row-drop / warn) ->
aggregate (raw txns -> SKU x period) -> Tet features -> exclude bad seasons ->
per-SKU model selection (Tet-weighted backtest) -> forecast ->
bias correction -> business overrides -> export (output gate)
```
All of this is wired into a single call: `src/pipeline.py::run_forecast`.

## Input data
`data/templates/sales_input_template.csv` is the contract. Required columns:
`date, sku, channel, region, quantity, value`. An optional `promo` column is
carried through to the models.

**Promo and price never get invented.** They are used as model features only
when you also supply them for the forecast horizon, via `future_drivers` (see
`data/templates/promo_plan_template.csv`). Supply a partial plan and the driver
is dropped from the model entirely rather than guessed — training on a signal
that is missing at predict time would quietly bias the forecast. Price needs no
column: it is derived as volume-weighted `value / quantity`.

## Models
- **Tier 1**: Moving Average, Holt-Winters (Tet exog), Linear Regression (Tet
  dummies + promo/price).
- **Tier 2**: SARIMAX (exogenous Tet), Prophet (Tet as custom holiday), Croston,
  TSB.
- **Tier 3**: XGBoost, LightGBM, Ensemble, and hierarchical reconciliation
  (`src/hierarchy/reconcile.py` — bottom-up rollup, top-down allocation from a
  board target, coherence checking).
  Tier 3 models are registered and configurable but deliberately NOT default
  candidates: measured on `tests/accuracy/`, adding them made the Tet-window
  forecast worse (27.5% -> 34.0% WMAPE), because a boosted tree wins the
  selection backtest and then generalises poorly. Enable them per client only
  when their data justifies it.
- Tier 4 (deep learning) remains scaffolded.

## Install
```bash
python -m pip install -r requirements.txt
```
Notes:
- Python 3.11+.
- `prophet`, `xgboost` and `lightgbm` are optional. Every model that needs one
  imports it lazily and falls back to a mean forecast if it is absent, so a
  missing dependency costs accuracy rather than breaking a run.
- `prophet` is slow on native Windows (it compiles cmdstan). The
  framework degrades gracefully if it is unavailable.

## Run the app
```bash
streamlit run src/ui/app.py
```
Then: upload a sales CSV (see `data/templates/sales_input_template.csv` for the
expected columns), review warnings, choose the aggregation period / Tet weight /
horizon, click **Run forecast**, apply overrides, and export.

## Use the engine directly (headless)
```python
import pandas as pd
from src.pipeline import run_forecast

raw = pd.read_csv("my_sales.csv")
result = run_forecast(
    raw,
    freq="M",
    horizon=6,
    data_type="sell_in",        # or "sell_out" — picks the Tet phase windows
    excluded_years=[2021, 2022],  # skip the COVID Tet seasons
)
result["forecast"]     # long-format output (stable schema)
result["per_sku"]      # winning model + WMAPE per SKU
result["warnings"]     # graded validation / scale / bias / override messages
result["blocked"]      # True if the input gate refused the file
result["errors"]       # the blocking errors, if any
result["data_type"]    # the semantics the forecast was produced under
```

## Comparing scenarios
A plan is a decision, so the engine can run several versions of it over the same
data and report the difference:

```python
from src.comparison.report import comparison_summary, comparison_wide
from src.comparison.scenarios import Scenario, run_scenarios
from src.adjustment.overrides import Override, PROMO_UPLIFT

run = run_scenarios(raw, [
    Scenario("Base", "As-is plan."),
    Scenario("Tet promo", "Trade deal across the Tet window.",
             {"overrides": [Override(type=PROMO_UPLIFT, value=0.25,
                                     author="planner", reason="Tet deal")]}),
    Scenario("Excl. COVID", "Drop the 2021/2022 Tet seasons.",
             {"excluded_years": [2021, 2022]}),
], freq="M", horizon=6)

comparison_summary(run)   # totals + delta vs baseline, split Tet / non-Tet
comparison_wide(run)      # one column per scenario, plus per-cell deltas
```
`src.comparison.scenarios.model_scenarios([...])` builds a "what would each
model have said?" comparison. Export with
`src.export.comparison_exporter.export_comparison_excel` (summary sheet first)
or `export_comparison_csv` (long format, for Power BI).

The report is built to refuse to mislead: a scenario naming an unknown model or
parameter is rejected before anything runs, a scenario that fails shows blank
totals rather than zero, scenarios covering different SKUs or horizons leave
blanks and warn instead of filling them, and a column whose model silently fell
back to another is flagged.

## Output schema (Power BI contract)
The export schema is stable and versioned (`OUTPUT_SCHEMA_VERSION`). Columns:
`date, sku, [channel], [region], baseline_forecast, adjusted_forecast,
best_model, wmape, wmape_tet, wmape_nontet, is_tet_period, bias_flag`. Power BI
connects directly to the exported file; the tool never embeds Power BI.

## Testing
```bash
pytest -m "not slow"     # fast tier
pytest                   # full suite (adds slow Prophet/cmdstan tests)
pytest -W error          # strict: the suite is warning-clean
```
The project keeps a strict test gate, property-based tests (hypothesis), and a
mutation-tested core.

## Versioning
The engine follows semantic versioning (`src.__version__`); see `CHANGELOG.md`.
The export schema is versioned separately (`OUTPUT_SCHEMA_VERSION`) so Power BI
reports built against it stay stable across engine releases.

## Licensing
TetCast is free and open source under the MIT License (see `LICENSE`).
Anyone may use, copy, modify and distribute it, including for commercial work.

The engine ships with **no restrictions**: with no licence provider registered,
`src/licensing` allows everything and records nothing, so the open build and a
commercial build run identical forecasting code. A commercial build registers a
provider at start-up and changes nothing else:

```python
from src.licensing import set_provider
from src.licensing.trial import TrialProvider

set_provider(TrialProvider(licensee="Acme JSC", max_runs=3))
```

Three features are gated — forecast, comparison and export. A whole customer
action costs one run however many times the engine runs internally, and the run
counter applies to producing forecasts, not to exporting ones already produced.
A provider that fails allows the run and warns: a licence bug must not cost a
customer their planning cycle.

This is a seam, not a security boundary. Code that runs on someone else's
machine can be read; the enforceable protection is the contract.

## The PDF report
```python
from src.export.pdf_exporter import export_pdf

export_pdf(result, "tet_plan.pdf", raw=raw, freq="W")
```
A landscape document: headline KPIs (including the Tet-window share of the
plan), a history-and-forecast chart per top SKU with the Tet window shaded, a
per-SKU table ranked by historical volume that flags overrides and bias, the
data-quality warnings, and a plain-language note on how to read it. Sections and
titles are configurable under `export.report`.

The content is decided in `src/export/report.py` and drawn in
`src/export/pdf_exporter.py`, so what the document SAYS is unit-tested without
rendering anything. A blocked run still produces a report — one that states the
block and lists the errors, because an empty table would read as "no demand".

## Privacy: what the engine does and does not do
Runs entirely on your machine. Beyond that, two properties are **tested rather
than promised** (`tests/test_privacy.py`):

- **It writes no file you did not ask for.** A full forecast and every export
  run with the working directory and temp folder redirected into a sandbox; the
  test fails if a single file appears. Downloads in the UI are built in memory
  (`src/export/in_memory.py`) and served as bytes, so a demand plan never lands
  in the OS temp folder on its way to the browser.
- **It opens no network connection.** The same run is repeated with the socket
  layer made to raise. No telemetry, no licence server, no model download.

Scope, stated so the claim stays honest: this covers THIS software. It cannot
speak for your operating system, page file, antivirus or backups, nor for
Streamlit's own upload buffering. The one deliberate incidental write is the
licence trial counter, which holds a licensee name and a run count and is
asserted to contain no customer data.

## Not built yet
Tier 4 models (LSTM, GRU, N-BEATS, TFT) are registered scaffolds that raise
`NotImplementedError`. Everything in CLAUDE.md section 8 now exists: CSV, Excel,
Power BI and the PDF report. Tier 3 (XGBoost, LightGBM, ensemble, hierarchical
reconciliation) IS implemented, but is deliberately excluded from the default
candidate list: measured on the accuracy harness it made the Tet-window forecast
worse, through selection overfitting. Enable it via config only with your own
backtest evidence. The PDF report exporter is also not implemented.
