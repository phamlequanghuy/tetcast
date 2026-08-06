# CLAUDE.md — TetCast (FMCG Tet demand forecast framework)

> Working language note: All project artifacts (code, file names, comments, docstrings,
> commit messages, UI text, README, docs, variable names) MUST be in **English only**.
> Conversations with the human owner happen in Vietnamese for clarity, but NOTHING in the
> repository is written in Vietnamese.

## 1. Project goal
A **pluggable, config-driven framework** for FMCG demand planning & forecasting in Vietnam,
specialized for the Lunar New Year (Tet) period. Client companies load their own sales data,
choose forecasting methods, view a dashboard, and export reports. This is a FRAMEWORK, not a
hardcoded model for one company. Everything must be modular and configurable.

The project may become a **commercial product** later. Build with strict discipline:
clean architecture, versioning, tests, and clear extension points so new features never
break existing ones.

## 2. Commit rules (MANDATORY)
- Do NOT add Claude as co-author. Do NOT add a `Co-Authored-By: Claude` line.
- Do NOT add a `Generated with Claude Code` footer.
- The human owner is the sole author of every commit.
- Commit messages in English, concise, conventional commits style (feat:, fix:, test:, refactor:, docs:, chore:).
- Do NOT run any git command unless the human explicitly asks. The human controls git.

## 3. Deployment target (Phase 1)
- **Streamlit local app.** The client installs Python and runs the app locally; data never
  leaves their machine (FMCG sales data is highly sensitive).
- Architecture MUST keep the **core engine fully decoupled from the UI** so that a future
  migration to Docker or a web SaaS only swaps the UI/serving layer, not the core.

## 4. Domain knowledge (MUST remember)

### Tet is a demand shock, NOT fixed seasonality
- Tet (Lunar New Year) shifts every year on the solar calendar (late Jan to mid Feb).
- NEVER forecast on raw solar months. Use a normalized time axis `days_to_tet`
  (days before/after Lunar New Year Day).
- Three phases the model must capture:
  1. Pre-Tet buildup: ~4-6 weeks before, demand rises.
  2. Peak: ~1-2 weeks before Tet.
  3. Post-Tet collapse: ~1-3 weeks after, the "dead zone", near-zero sales.
- Fixed-seasonality Holt-Winters WILL FAIL on shifting Tet. Model Tet as an external
  regressor / holiday effect, not as solar-calendar seasonality.

### Sell-in vs Sell-out
- Sell-in = sales to distributors; Sell-out = sales to end consumers.
- Distributors stock up (channel stocking) before Tet, which distorts sell-in heavily.
- Always flag the data type in config. Sell-in and sell-out forecasts differ.

### Data traps
- Need at least 3-4 years of history to learn Tet patterns. If < 3 years, WARN the user
  that reliability is low.
- COVID years (Tet 2021, 2022) are heavy outliers; support marking/excluding abnormal
  years via config `excluded_years`.
- Lunar months with a leap month make the gap between two solar Tets vary ~354-384 days.
  Calendar mapping must be exact to the day.

### Metrics
- Primary metric is **WMAPE** (weighted by volume), NOT plain MAPE (low-volume SKUs inflate MAPE).
- Evaluate Tet period and non-Tet period SEPARATELY.
- Track bias (over/under forecast), not just error magnitude.

### Bias-control mechanism (PLANNED — build AFTER Tier 1 is complete)
- New module `src/evaluation/bias_correction.py`.
- Backtest must report bias PER MODEL, split Tet vs non-Tet (already produced by
  `metrics.evaluate`).
- Learn a bias-correction factor from backtest history (e.g. a per-model,
  per-period multiplicative/additive adjustment estimated from past folds) and
  apply it to future forecasts.
- The dashboard must WARN when measured bias exceeds a configurable threshold
  (config-driven, like the validator thresholds).
- STATUS: DONE (2026-06-21) — implemented in src/evaluation/bias_correction.py.

### Model selection & business override
- FMCG has thousands of SKUs with different patterns (Tet-specific confectionery vs
  year-round goods). Do NOT pick one model for everything. Auto-select the best model
  per SKU via rolling-origin backtest.
- Must support business override (manual adjustment / promo uplift) on top of the baseline
  forecast. Without it, planners abandon the tool after one season.

## 5. Architecture principles (commercial-grade discipline)
- **Decouple core engine from UI.** The forecasting engine must run headless (importable as a
  library) with zero Streamlit dependency. UI is a thin layer on top.
- **Every model is a self-contained package/plugin** under `src/models/`, each in its own
  module with its own logic and config. Editing one model must never touch another model or
  the UI. All models share one interface (`fit` / `predict`) defined in `src/models/base.py`.
- **Pluggable exporters and validators** follow the same plugin pattern.
- **Config-driven**: no company-specific logic hardcoded. Model choice, params, thresholds,
  excluded_years, data type (sell-in/sell-out) all live in `config/`.
- **Semantic versioning** + a CHANGELOG. Keep a clear extension point for a future
  licensing/commercial layer, isolated from the core.
- **Test gate (STRICT): no moving to the next step while tests are red.** Calendar mapping
  and backtest logic are "silently wrong" risks — they MUST have strict unit tests. Input
  gate (company data validation), per-model logic, and output gate (export schema) all need
  tests. Forecasting errors are costly: test strictly.

## 6. Forecasting models to scaffold (FOUNDATION)
Scaffold ALL models below as independent, non-interfering plugins sharing the `base.py`
interface. IMPLEMENT in tier order; later tiers may start as scaffolds marked
`NotImplementedError("planned")` so the structure exists without unstable code.

- **Tier 1 (implement first, MVP, end-to-end):**
  - Moving Average
  - Holt-Winters (with Tet handled as external regressor, not solar seasonality)
  - Linear Regression with Tet dummy + promo/price features
- **Tier 2:**
  - SARIMAX (exogenous Tet regressor)
  - Prophet (Tet as custom holiday)
  - Croston / TSB (intermittent / slow-moving SKUs)
- **Tier 3:**
  - XGBoost / LightGBM
  - Ensemble (combine multiple models)
  - Hierarchical forecasting (company -> region -> SKU reconciliation)
- **Tier 4 (later, when data is sufficient):**
  - LSTM / GRU
  - N-BEATS, Temporal Fusion Transformer (TFT)

## 7. Warnings & data quality
A `validation/` module surfaces graded warnings (info / warning / error) on the dashboard:
- Insufficient history (< 3 years -> low reliability)
- Data gaps (missing months/weeks)
- Suspected outliers (abnormal sales, COVID years)
- New SKUs without enough history to forecast
- Schema errors on data load

## 8. Output / reporting
- A `export/` module with multiple pluggable exporters:
  - Excel / CSV exporter
  - Power BI dataset exporter (clean, stable schema written to file or DB that Power BI
    connects to; do NOT embed Power BI inside the app)
  - PDF/template report exporter (later)
- **Multi-report comparison**: users can run several models/scenarios and export side-by-side
  comparison reports to support business decisions.

## 9. Build order (do the "silently wrong" parts first; respect the test gate)
1. `src/calendar/tet_lookup.py` + `tests/test_tet_lookup.py` — lunar-solar mapping, unit tested.
2. `src/calendar/features.py` — generate `days_to_tet`, `tet_phase`.
3. `src/ingestion/` — loader + validator + CSV template (INPUT GATE + tests).
4. `src/evaluation/backtest.py` + `metrics.py` — backtest harness (tested before adding models).
5. `src/models/` — scaffold all; implement Tier 1 first, each with its own tests.
6. `src/adjustment/overrides.py` — manual adjustment / promo uplift.
7. `src/export/` — exporters + OUTPUT GATE tests.
8. `src/ui/` — Streamlit app (thin layer over the headless engine).

## 10. Local-only progress & marketing files (NEVER push)
- `PROGRESS.md` — Claude Code updates this after every work session: what is done, in
  progress, not started, blockers, and next step. The human copies it to share status.
  Update it at the end of each session.
- `PORTFOLIO.md` — project portfolio for marketing: strengths, operating logic, selling
  points, for advertising the project once public.
- Both files are listed in `.gitignore` and MUST NOT be committed or pushed.

## 10b. Test registry & regression safety (local-only)
- `TEST_REGISTRY.md` (local-only, in `.gitignore`) tracks what each module/model is tested
  for, how many tests, and pass/fail status. Update it after every session.
- **Regression policy (MANDATORY):** every session runs the FULL pytest suite, not just new
  tests, so a new model cannot silently break an existing one.
- Every model MUST pass a standard test battery (interface conformance, shape contract,
  deterministic baseline on synthetic data, Tet awareness where applicable, edge cases,
  no future-data leakage, regression inclusion). See TEST_REGISTRY.md for the battery.

## 10c. Test-quality milestone (PLANNED — run AFTER Tier 1 is complete)
An independent "patrol team" that audits whether the tests themselves are any good,
beyond just being green:
- **Mutation testing (mutmut):** mutate the source and confirm the suite catches it
  (kills the mutant). Surviving mutants = tests that do not actually assert behavior.
- **Property-based testing (hypothesis):** generate random inputs to find edge cases
  hand-written examples miss (e.g. random series for metrics/calendar invariants).
- **Coverage measurement:** track line/branch coverage as a guardrail (coverage is
  necessary, not sufficient — pair it with the two above).
- STATUS: DONE (2026-06-21) — coverage 91%, mutmut audit (58.5%->65.8%),
  property tests in tests/test_properties.py. See TEST_REGISTRY.md audit section.

## 11. Tech stack
- Python 3.11+
- pandas, numpy, statsmodels (Holt-Winters, SARIMAX), scikit-learn (linear, RF),
  prophet, xgboost / lightgbm
- Streamlit for the UI
- openpyxl for Excel export
- pytest for tests
