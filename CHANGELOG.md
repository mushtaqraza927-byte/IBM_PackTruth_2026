# CHANGELOG.md – PackTruth

All notable changes to PackTruth are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [5.0.0] – Part 5: Final Integration & Production Deployment

### Added

- **Part 5 test suite** (`packtruth/tests/test_part5.py`) — 110+ tests covering:
  - Scenarios A–H: complete end-to-end user journeys
  - File handling, processing, database, and ML failure recovery
  - SQLite database integrity validation (schema, FK, WAL, idempotency)
  - Security tests: SQL injection, table-name whitelist, file-type restrictions
  - Performance benchmarks for 1,000, 7,680, and 50,000 row datasets
  - Regression tests verifying Parts 1–4 API and behaviour are unchanged
  - Deployment configuration tests (Dockerfile, env vars, module importability)
  - Report generation tests for all downloadable CSV reports

- **`Dockerfile`** — production-ready single-stage Docker image based on `python:3.11-slim`
  - Non-root user (`packtruth`) for security
  - Health-check endpoint
  - Configurable via environment variables

- **`.dockerignore`** — excludes test artifacts, cache, dev files, and database files from image

- **`.env.example`** — documented environment variable template; never contains real secrets

- **`DEPLOYMENT.md`** — full deployment guide (local, Docker, Streamlit Cloud)

- **`TESTING.md`** — complete testing guide with commands, categories, and troubleshooting

- **`SECURITY.md`** — security review: implemented controls, known limitations, recommendations

- **`CHANGELOG.md`** — this file

- **Environment variable support** in `storage.py`:
  - `PACKTRUTH_DB_PATH` overrides the default SQLite path
  - Enables Docker volume mounting and cloud deployments without code changes

- **`python-dotenv`** added to `requirements.txt` for `.env` file loading

### Changed

- `storage.py`: `DB_PATH` now resolves from `PACKTRUTH_DB_PATH` environment variable
  with automatic fallback to the previous default path (backward compatible)

- `requirements.txt`: added `python-dotenv>=1.0`

### Fixed

- No new defects identified in Parts 1–4 during Part 5 integration testing

---

## [4.0.0] – Part 4: AI-Powered Intelligence

### Added

- `anomaly_detector.py` — Isolation Forest, Robust Z-Score (MAD), Store Divergence detection
- `forecasting_engine.py` — ETS, ARIMA, SMA forecasting with strict chronological splits
- `model_evaluator.py` — MAE, RMSE, MAPE metrics; confusion matrix when labels available
- `alert_engine.py` — severity-ranked early-warning alerts (HISTORICAL / ANOMALY / FORECAST)
- `ai_insights.py` — template-based explainable AI insights with supporting evidence
- `model_manager.py` — `run_part4()` orchestrator; `store_part4_results()` persistence
- 92 Part 4 tests (290 total); 89% combined coverage
- Part 4 dashboard tabs: Anomaly Detection, Price Forecasting, Early Warnings, AI Insights,
  Model Evaluation, About Part 4

### Fixed

5 defects:
1. `anomaly_detector.py`: `pd.concat([])` raised `ValueError` when all detectors empty
2. `storage.py`: Part 4 tables missing from `_ALLOWED_TABLES_P3` whitelist
3. `test_part3.py`: regex mismatch after storage refactor
4. `test_part4.py`: import alias syntax error
5. `test_part4.py`: FK violation in storage round-trip test

---

## [3.0.0] – Part 3: Advanced Analytics

### Added

- `product_intelligence.py` — timelines, period comparison, price volatility
- `brand_category_analytics.py` — brand rankings, category quartile distributions
- `store_benchmarking.py` — multi-store comparison, cheapest-store finder
- `consumer_impact.py` — equivalent-quantity cost calculation
- `trend_analysis.py` — monthly/quarterly trends with gap detection
- `insight_engine.py` — structured insights with evidence fields
- `report_generator.py` — downloadable CSV reports for all sections
- `advanced_analytics.py` — `run_part3()` orchestrator
- 94 Part 3 tests (198 total); 90% combined coverage

### Fixed

3 defects:
1. `storage.py`: Part 3 tables missing from `_ALLOWED_TABLES`
2. `report_generator.py`: header returned instead of empty message when no SF events
3. `consumer_impact.py`: `old_price` derived from wrong column (always 0% delta)

---

## [2.0.0] – Part 2: Reliability & Testing

### Added

- 104 automated tests with 89% code coverage
- Ground-truth evaluation: Precision=1.000, Recall=1.000, F1=1.000
- SQL injection protection via table-name whitelist
- Performance tests: 7,680 and 50,000 rows verified

### Fixed

23 defects across file parser, column mapper, data cleaner, unit price engine,
shrinkflation detector, and storage layer.

---

## [1.0.0] – Part 1: Core Data Processing

### Added

- CSV, XLSX, XLS, JSON file parsing with auto-encoding and delimiter detection
- Automatic column mapping via keyword matching and fuzzy similarity
- Data profiling and quality scoring
- Data cleaning pipeline with full audit log
- Unit standardisation (kg→g, L→mL, etc.)
- Unit-price calculation (price per standardised quantity)
- Period-over-period change detection
- Shrinkflation detection with 8 event categories
- Brand, store, and category analytics
- SQLite persistence layer (original data never overwritten)
- Streamlit dashboard (10 tabs)
