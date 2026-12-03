# PackTruth – Part 1: Hidden Inflation Detector

> **Upload your retail dataset → Automatically detect shrinkflation, hidden price increases, and unit-price inflation.**

PackTruth Part 1 is a fully automated data pipeline and Streamlit dashboard that:

1. Accepts any retail dataset (CSV / Excel / JSON) with arbitrary column names
2. Automatically maps columns to a standard schema
3. Cleans and standardises the data with a full audit trail
4. Calculates unit prices for fair comparison across pack sizes
5. Detects period-over-period changes in quantity, price, and unit price
6. Classifies each change event (shrinkflation, price increase, etc.)
7. Generates brand-, store-, and category-level analytics
8. Produces human-readable insights traceable to the uploaded data
9. Persists everything to SQLite — original data is never overwritten

---

## Project Structure

```
IBM Miniproject/
├── requirements.txt
├── packtruth_master_analytics-v3.csv    ← existing synthetic dataset
│
└── packtruth/
    ├── app.py                           ← Streamlit dashboard (entry point)
    ├── data/
    │   ├── packtruth.db                 ← SQLite database (auto-created)
    │   ├── packtruth_test_dataset.csv   ← generated test data (clean)
    │   ├── packtruth_test_dataset.xlsx
    │   ├── packtruth_test_dataset.json
    │   └── packtruth_test_messy.csv     ← test data with messy columns
    ├── core/
    │   ├── __init__.py
    │   ├── file_parser.py              ← CSV / Excel / JSON parser
    │   ├── column_mapper.py            ← automatic column name mapping
    │   ├── data_profiler.py            ← data quality scoring
    │   ├── data_cleaner.py             ← cleaning pipeline + audit log
    │   ├── unit_price_engine.py        ← unit-price calculation + change detection
    │   ├── shrinkflation_detector.py   ← event classification
    │   ├── analytics.py                ← brand / store / category analytics
    │   ├── storage.py                  ← SQLite persistence layer
    │   └── pipeline.py                 ← full pipeline orchestrator
    └── tests/
        ├── __init__.py
        └── generate_test_data.py       ← synthetic dataset generator
```

---

## Quick Start

### 1. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Generate test datasets (optional)

```bash
python packtruth/tests/generate_test_data.py
```

This creates:
- `packtruth/data/packtruth_test_dataset.csv` — 720-row clean dataset
- `packtruth/data/packtruth_test_dataset.xlsx` — same, Excel format
- `packtruth/data/packtruth_test_dataset.json` — same, JSON format
- `packtruth/data/packtruth_test_messy.csv` — messy variant with different column names, currency symbols, and unit spelling variants

### 3. Launch the dashboard

```bash
streamlit run packtruth/app.py
```

Open http://localhost:8501 in your browser.

---

## Using the Dashboard

### Upload a dataset

1. Use the **sidebar file uploader** to upload your CSV, XLSX, or JSON file.
2. PackTruth will immediately process it — no column renaming needed.
3. All results update automatically.

**Alternatively**, check **"Use sample synthetic dataset"** in the sidebar to load the included sample.

### Adjust detection thresholds

Use the sidebar sliders to configure:

| Threshold | Default | Meaning |
|-----------|---------|---------|
| Min quantity decrease (%) | 1.0% | Below this, a quantity change is ignored |
| Price change tolerance (%) | 2.0% | Within ±this, price is considered "unchanged" |
| Min unit-price increase (%) | 2.0% | Below this, a unit-price change is not flagged |

### Dashboard tabs

| Tab | Contents |
|-----|---------|
| 📊 Overview | Key metrics, event distribution pie chart |
| 🗂️ Data Quality | Quality score, missing values, data types |
| 💡 Insights | Auto-generated plain-language insights |
| 📉 Shrinkflation | Shrinkflation timeline, unit-price histogram, flagged products |
| 🏷️ Products | Per-product price/quantity/unit-price drill-down |
| 🏢 Brands & Categories | Comparative brand and category analytics |
| 🏪 Stores | Store price comparison |
| 📋 Data Explorer | Browse original / cleaned / analysed data with download |
| 🔧 Column Mapping | Shows how your columns were mapped to the schema |
| 📜 Audit Log | Every transformation applied, downloadable |

---

## Supported Dataset Formats

### CSV

- UTF-8, Latin-1, or CP1252 encoding detected automatically
- Comma, semicolon, tab, or pipe delimiters auto-detected
- Currency symbols (`₹`, `$`, `€`) stripped from price columns
- Numeric strings like `"500gm"` split into quantity + unit

### Excel (.xlsx / .xls)

- First non-empty sheet used automatically
- All standard cell formats supported

### JSON

- List of records (most common): `[{"Product": "...", "Price": 20}, ...]`
- Pandas-style split/index/columns orient also supported

---

## Column Mapping

PackTruth automatically maps your column names to its standard schema using keyword matching and fuzzy string similarity.

### Standard schema

| Field | Required | Description |
|-------|----------|-------------|
| `product_name` | ✅ | Product name or description |
| `brand_name` | ✅ | Brand or manufacturer |
| `observation_date` | ✅ | Date of observation |
| `net_quantity` | ✅ | Package quantity (numeric) |
| `selling_price_inr` | ✅ | Selling / transaction price |
| `displayed_price_inr` | — | Shelf / displayed price |
| `mrp_inr` | — | Maximum Retail Price |
| `quantity_unit` | — | Unit of net_quantity |
| `category` | — | Product category |
| `subcategory` | — | Sub-category |
| `store_name` | — | Store name |
| `store_type` | — | Store format |
| `city` | — | City / location |
| `promotion_flag` | — | Whether a promotion was active |
| `product_id` | — | Unique product ID |
| `store_id` | — | Unique store ID |

**Examples of automatically recognised column names:**

| Your column | Mapped to |
|-------------|-----------|
| `Product Name` | `product_name` |
| `Brand` | `brand_name` |
| `Pack Size` | `net_quantity` |
| `Price` | `selling_price_inr` |
| `MRP` | `mrp_inr` |
| `Date` | `observation_date` |
| `Store` | `store_name` |

---

## Shrinkflation Classification

| Event | Condition |
|-------|-----------|
| `SHRINKFLATION_PRICE_UNCHANGED` | Qty ↓ + price ≈ unchanged + unit price ↑ |
| `SHRINKFLATION_AND_PRICE_INCREASE` | Qty ↓ + price ↑ + unit price ↑ |
| `PRICE_INCREASE_ONLY` | Qty unchanged + price ↑ + unit price ↑ |
| `PACKAGE_REDUCTION_NO_UNIT_INCREASE` | Qty ↓ but unit price did not meaningfully increase |
| `QUANTITY_INCREASE` | Qty ↑ |
| `PRICE_DECREASE` | Price ↓ |
| `NO_MATERIAL_CHANGE` | No significant change |
| `INSUFFICIENT_DATA` | Only one observation; no comparison possible |

---

## Unit Standardisation

PackTruth normalises units automatically:

| Input | Stored as |
|-------|-----------|
| `kg`, `kgs`, `kilogram` | `g` (×1000) |
| `l`, `litre`, `liter` | `ml` (×1000) |
| `gm`, `gms`, `grams` | `g` |
| `pcs`, `pieces`, `nos` | `count` |

**Incompatible units are never mixed:** grams and millilitres are kept separate. No cross-dimension conversions are made without an explicit rule.

---

## Running with the Python API

```python
from packtruth.core.pipeline import run_pipeline
from packtruth.core.shrinkflation_detector import DetectionConfig

# Run the full pipeline
result = run_pipeline(
    source="my_retail_data.csv",
    detection_config=DetectionConfig(
        qty_decrease_threshold_pct=2.0,
        price_change_tolerance_pct=3.0,
        unit_price_increase_min_pct=3.0,
    ),
    persist=True,   # save to SQLite
)

# Access results
print(result.dashboard_metrics.shrinkflation_cases)
print(result.insights)
result.analysis_df.to_csv("analysed.csv", index=False)
result.cleaned_df.to_csv("cleaned.csv", index=False)
result.audit_log.to_dataframe().to_csv("audit.csv", index=False)
```

---

## Data Integrity Guarantees

- The **original uploaded file** is stored in SQLite as-is and never modified.
- The **cleaned DataFrame** is a separate copy; every change is recorded in the audit log.
- If PackTruth cannot calculate a metric (insufficient data), it says so explicitly — it never invents statistics.
- Impossible values (negative prices, zero quantities, prices > ₹1,000,000) are set to `NaN` and logged.

---

## Extending to Parts 2–5

Part 1 is designed as a clean foundation. The pipeline returns a `PipelineResult` dataclass with:

- `analysis_df` — fully processed DataFrame ready for further modelling
- `product_summary_df` — product-level event summary
- `dashboard_metrics` — scalar KPIs
- `brand_analytics`, `store_analytics`, `category_analytics` — aggregated tables
- `audit_log` — transformation audit trail
- `session_id` — SQLite session key for retrieving stored data

Parts 2–5 can import from `packtruth.core` and call `run_pipeline()` or individual modules without rewriting any Part 1 logic.

---

## Troubleshooting

| Problem | Solution |
|---------|---------|
| `ModuleNotFoundError` | Run `python -m pip install -r requirements.txt` |
| `streamlit: command not found` | Use `python -m streamlit run packtruth/app.py` |
| Column not detected correctly | Use the **Column Mapping** tab to review; future versions will allow manual override via the UI |
| Date column not parsed | Ensure dates are in ISO format (`YYYY-MM-DD`) or `YYYY-MM`; other formats are attempted but may fail |
| All prices missing after upload | Check that price column contains only numeric values after removing currency symbols |

---

## Part 2 – Testing & Quality Assurance

### Running the Test Suite

```bash
# Install test dependencies
python -m pip install -r requirements.txt

# Run all 104 tests with coverage
py -m pytest packtruth/tests/test_packtruth.py -v --tb=short --cov=packtruth/core --cov-report=term-missing
```

### Test Categories

| Category | Tests | Description |
|----------|-------|-------------|
| A. File Parser | 20 | CSV/XLSX/JSON parsing, errors, edge cases |
| B. Column Mapper | 8 | Auto-detection, overrides, fallbacks |
| C. Data Cleaner | 17 | Cleaning, units, dates, audit log |
| D. Unit Price Engine | 12 | Calculations, zero-division, incompatible units |
| E. Shrinkflation Detector | 12 | All 7 event categories, thresholds, edge cases |
| F. Analytics | 8 | Empty data, missing columns, insights |
| G. SQLite Storage | 9 | CRUD, transactions, injection guard |
| H. Pipeline Integration | 10 | End-to-end, all formats, regression |
| I. Performance | 5 | 7,680 / 50,000 rows, determinism |
| J. Ground-Truth | 3 | Precision=1.0, Recall=1.0, F1=1.0 |

### Results Summary (last run)

- **104/104 tests pass** (100%)
- **89% code coverage**
- **Ground-truth: Precision=1.000, Recall=1.000, F1=1.000**
- **50,000 rows processed in < 20 seconds**

See [`test_results.md`](test_results.md) for the full detailed report.

### Part 2 Defects Fixed

23 confirmed defects were identified and fixed:

1. **File parser**: file-size limit, empty-file detection, duplicate column deduplication
2. **Column mapper**: required fields prioritised first; multi-word keyword matching fixed
3. **Data cleaner**: pandas 2.x `StringDtype` compatibility; vectorised unit conversion; CoW-safe negative price handling
4. **Unit price engine**: O(N²) price-column lookup eliminated; vectorised change detection via `groupby().shift()`
5. **Shrinkflation detector**: `price_down + qty_down + UP_up` misclassification fixed → `REQUIRES_REVIEW`; added `REQUIRES_REVIEW` state
6. **Storage**: `with conn:` transaction safety; SQL injection guard via table whitelist; `finally` connection close


---

## Part 3 – Advanced Analytics & Decision Intelligence

Part 3 extends Part 1 with deeper analytical modules accessible via 9 additional dashboard tabs.

### New Modules

| Module | Purpose |
|--------|---------|
| `product_intelligence.py` | Per-product timelines, period comparisons, price volatility scoring |
| `brand_category_analytics.py` | Brand rankings, category quartile distributions, inflation severity |
| `store_benchmarking.py` | Multi-store price comparison, cheapest-store finder |
| `consumer_impact.py` | Equivalent-quantity cost calculation, additional cost per purchase |
| `trend_analysis.py` | Monthly/quarterly trends, gap detection, date-range filtering |
| `insight_engine.py` | Structured `Insight` dataclass, 6 insight generators with evidence fields |
| `report_generator.py` | Downloadable CSV reports for all Part 3 sections |
| `advanced_analytics.py` | `run_part3()` orchestrator — wires all Part 3 modules together |

### Running the Full Pipeline with Part 3

```python
from packtruth.core.pipeline import run_pipeline

result = run_pipeline(
    source="my_data.csv",
    persist=True,
    run_part3_analytics=True,  # enables Part 3 (default: True)
)

# Part 3 results
p3 = result.part3
print(p3.brand_intel)           # brand-level DataFrame
print(p3.category_intel)        # category-level DataFrame
print(p3.consumer_impact)       # consumer financial impact
print(p3.insights)              # list of Insight dicts
```

To skip Part 3 (faster for Part 1-only use):

```python
result = run_pipeline(source="my_data.csv", run_part3_analytics=False)
```

### Part 3 Dashboard Tabs

| Tab | Contents |
|-----|---------|
| 🔍 Product Intelligence | Timelines, period comparison, price volatility |
| 🏷️ Brand Intelligence | Rankings, avg unit-price increase, shrinkflation frequency |
| 📦 Category Intelligence | Quartile distribution, most-affected categories |
| 🏪 Store Benchmarking | Cheapest / most expensive store per product |
| 💰 Consumer Impact | Equivalent-quantity cost, additional cost per purchase |
| 📈 Trend Analysis | Monthly/quarterly trends, gap detection |
| 💡 Advanced Insights | Structured insights with evidence, severity, comparison period |
| 📄 Reports | Download all analytical sections as CSV |
| ℹ️ About Part 3 | Architecture notes and disclaimers |

### Consumer Impact Disclaimer

The `equivalent_qty_cost` field is a **theoretical cost** — it represents what a consumer would need to spend to obtain the same quantity as before at the new unit price. It is NOT actual expenditure unless transaction-level sales volumes are provided. This disclaimer is included in every consumer impact report.

### Running Part 3 Tests

```bash
# Part 3 tests only
py -m pytest packtruth/tests/test_part3.py -v --tb=short

# Full suite (Parts 1 + 2 + 3)
py -m pytest packtruth/tests/ -v --tb=short --cov=packtruth/core --cov-report=term-missing
```

### Part 3 Results Summary (last run)

- **94/94 Part 3 tests pass** (100%)
- **198/198 total tests pass** (100%)
- **90% combined code coverage**
- 3 defects fixed (storage allowlist, report empty-state, consumer impact price derivation)

See [`part3_test_results.md`](part3_test_results.md) for the full detailed report.

### Part 3 Defects Fixed

| # | File | Defect | Fix |
|---|------|--------|-----|
| 1 | `storage.py` | `_ALLOWED_TABLES` missing Part 3 table names; `store_part3_df` raised `ValueError` for valid Part 3 tables | Added `part3_brand_intel`, `part3_category_intel`, `part3_consumer_impact` to `_ALLOWED_TABLES` |
| 2 | `report_generator.py` | Returned header + empty CSV instead of "No shrinkflation events detected" when SF column existed but no rows matched | Added `if sf.empty: return b"No shrinkflation events detected.\n"` |
| 3 | `consumer_impact.py` | `old_price` was read from the same price column as `new_price`, making price-delta always 0%; `PRICE_DECREASE` label never assigned | Refactored to always derive `old_price = new_price ÷ (1 + price_chg_pct/100)` |

---

---

## Part 4 – AI-Powered Intelligence, Anomaly Detection & Predictive Analytics

Part 4 transforms PackTruth into an intelligent retail analytics platform with machine-learning capabilities.

### New Modules

| Module | Purpose |
|--------|---------|
| `anomaly_detector.py` | Isolation Forest, Z-score (MAD-based), Store Divergence — 3 independent detectors |
| `forecasting_engine.py` | ETS, ARIMA, SMA forecasting with strict chronological splits |
| `model_evaluator.py` | MAE/RMSE/MAPE metrics; confusion matrix when benchmark labels available |
| `alert_engine.py` | Early-warning alerts from historical, anomaly, and forecast sources |
| `ai_insights.py` | Explainable narrative insights with supporting evidence |
| `model_manager.py` | `run_part4()` orchestrator wiring all Part 4 modules |

### Running the Full Pipeline with Part 4

```python
from packtruth.core.pipeline import run_pipeline

result = run_pipeline(
    source="my_data.csv",
    persist=True,
    run_part3_analytics=True,
    run_part4_analytics=True,   # enables Part 4 (default: True)
)

# Part 4 results
p4 = result.part4
print(p4.anomaly.anomalies_df)       # detected anomalies
print(p4.forecast.product_forecasts) # list of ForecastSeries
print(p4.alerts.alerts_df)           # early-warning alerts
print(p4.ai_insights.insights)       # explainable AI insights
print(p4.evaluation.summary)         # model evaluation summary
```

Disable Part 4 for faster Part 1-only use:

```python
result = run_pipeline(source="my_data.csv", run_part4_analytics=False)
```

### Part 4 Dashboard Tabs

| Tab | Contents |
|-----|---------|
| 🤖 Anomaly Detection | Anomaly timeline, severity filter, detection method breakdown |
| 📈 Price Forecasting | Historical + forecast chart with CI band, category forecasts |
| 🚨 Early Warnings | Alert table with source/severity filter, pie & bar charts |
| 🧠 AI Insights | Expandable insights with evidence, severity filter, download |
| 📐 Model Evaluation | Anomaly metrics, forecast MAE/RMSE/MAPE, beat-baseline table |
| ℹ️ About Part 4 | Architecture, design rules, limitations |

### Anomaly Detection Design

Three independent detectors are run per measurement-unit group:

1. **Robust Z-Score (MAD-based):** flags observations deviating ≥ 3σ from the product median.
2. **Isolation Forest:** multi-feature density-based outlier detection (requires ≥ 10 samples per unit group).
3. **Store Divergence:** flags stores where a product's unit price diverges ≥ 30% from the median across all stores.

**Critical distinction:** An anomaly is NOT automatically shrinkflation. `is_shrinkflation` is always `False` in anomaly output.

### Forecasting Design

- **Minimum observations:** 6 monthly observations per product.
- **Validation split:** last 25% of history held out (chronological order strictly enforced).
- **Model selection:** ETS or ARIMA is chosen only if validation RMSE beats the SMA baseline.
- **ARIMA:** requires ≥ 12 observations; shorter series use ETS or SMA.
- **Forecasts are predictions:** all forecast outputs are labelled `[PREDICTION]`.
- **Confidence intervals:** approximated from residual std for ETS; from ARIMA model for ARIMA.

### Alert Severity Levels

| Severity | Meaning |
|---|---|
| `HIGH_RISK` | Unit-price increase ≥ 25% or package drop ≥ 15% |
| `WARNING` | Unit-price increase ≥ 10% or package drop ≥ 5% |
| `REQUIRES_VERIFICATION` | Anomaly in a change-percentage feature |
| `INFORMATIONAL` | Below warning threshold; forecast-based alerts |

### Model Evaluation

```bash
# To run evaluation with benchmark labels (optional):
from packtruth.core.model_evaluator import run_model_evaluation
labels = pd.DataFrame({
    "product_name": [...],
    "observation_date": [...],
    "is_anomaly": [True, False, ...],
})
report = run_model_evaluation(analysis_df, anomaly_result=anom, benchmark_labels=labels)
```

### Running Part 4 Tests

```bash
# Part 4 tests only
py -m pytest packtruth/tests/test_part4.py -v --tb=short

# Full suite (Parts 1–4)
py -m pytest packtruth/tests/ -v --tb=short --cov=packtruth/core --cov-report=term-missing
```

### Part 4 Results Summary (last run)

- **92/92 Part 4 tests pass** (100%)
- **290/290 total tests pass** (100%)
- **89% combined code coverage**
- 5 defects found and fixed
- Performance: anomaly detection < 60s, alerts < 30s, forecasting < 120s on 7,680 rows

See [`part4_test_results.md`](part4_test_results.md) for the full detailed report.

### Part 4 Defects Fixed

| # | File | Defect | Fix |
|---|---|---|---|
| 1 | `anomaly_detector.py` | `pd.concat([])` raised `ValueError` when all detectors returned empty DataFrames | Guard with `non_empty = [df for df in all_anomalies if not df.empty]` |
| 2 | `storage.py` | `_ALLOWED_TABLES_P3` missing Part 4 table names; `store_part3_df` raised `ValueError` | Added Part 4 tables to `_ALLOWED_TABLES_P3` |
| 3 | `test_part3.py` | Test matched exact message "Invalid Part 3 table" which changed when storage was refactored | Updated regex to `"Invalid"` |
| 4 | `test_part4.py` | `import pandas as pd as _pd` syntax error | Removed erroneous alias import |
| 5 | `test_part4.py` | Missing session row caused SQLite FK violation in storage round-trip test | Added `create_session(...)` before storing |

---

---

## Part 5 – Final Integration, Security & Production Deployment

Part 5 completes PackTruth as an integrated, hardened and deployment-ready analytics platform.

### What Was Done

| Area | Deliverable |
|------|------------|
| Integration testing | Scenarios A–H covering the complete user workflow |
| Failure & recovery | 30+ failure condition tests (file, processing, database, ML) |
| Database integrity | Schema validation, FK enforcement, WAL mode, idempotency tests |
| Security review | SQL injection, table whitelist, file-type restrictions, session isolation |
| Performance benchmarks | 1K, 7,680, 50,000 rows measured and verified |
| Regression tests | Full Parts 1–4 API and behavioural regression suite |
| Deployment | `Dockerfile`, `.dockerignore`, `.env.example` |
| Documentation | `DEPLOYMENT.md`, `TESTING.md`, `SECURITY.md`, `CHANGELOG.md` |
| Environment config | `PACKTRUTH_DB_PATH` env var for configurable database path |

### Part 5 New Files

| File | Purpose |
|------|---------|
| `packtruth/tests/test_part5.py` | Complete Part 5 test suite |
| `Dockerfile` | Production Docker image |
| `.dockerignore` | Docker build exclusions |
| `.env.example` | Environment variable template |
| `DEPLOYMENT.md` | Deployment guide (local, Docker, Streamlit Cloud) |
| `TESTING.md` | Testing guide with commands and coverage info |
| `SECURITY.md` | Security review and deployment recommendations |
| `CHANGELOG.md` | Full version history |

### Running Part 5 Tests

```bash
# Part 5 only
py -m pytest packtruth/tests/test_part5.py -v --tb=short

# Full suite (Parts 1–5)
py -m pytest packtruth/tests/ -v --tb=short --cov=packtruth/core --cov-report=term-missing
```

### Part 5 Results Summary

See [`part5_test_results.md`](part5_test_results.md) for the actual execution results.

### Deployment

```bash
# Local
py -m streamlit run packtruth/app.py

# Docker
docker build -t packtruth:latest .
docker run -p 8501:8501 -v packtruth_data:/app/packtruth/data packtruth:latest
```

See [`DEPLOYMENT.md`](DEPLOYMENT.md) for the complete deployment guide.

### Authentication Limitation

PackTruth does **not** implement user authentication. For public deployments, place it
behind a reverse proxy with authentication (Nginx + Basic Auth, Cloudflare Access, etc.).
See [`SECURITY.md`](SECURITY.md) for the full security review.

---
