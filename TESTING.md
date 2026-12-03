# TESTING.md – PackTruth Testing Guide

## Test Suite Overview

PackTruth has a comprehensive multi-part test suite with four test files:

| File | Parts | Description |
|------|-------|-------------|
| `test_packtruth.py` | 1 & 2 | Core pipeline, file parsing, cleaning, storage, SQL injection, performance |
| `test_part3.py` | 3 | Advanced analytics modules |
| `test_part4.py` | 4 | AI/ML modules: anomaly detection, forecasting, alerts, evaluation |
| `test_part5.py` | 5 | End-to-end integration, failure recovery, security, deployment |

---

## Quick Start

### Run all tests

```bash
# From the workspace root (IBM Miniproject/)
py -m pytest packtruth/tests/ -v --tb=short
```

### Run with coverage report

```bash
py -m pytest packtruth/tests/ -v --tb=short \
   --cov=packtruth/core --cov-report=term-missing
```

### Run a single part

```bash
# Part 1 & 2 only
py -m pytest packtruth/tests/test_packtruth.py -v --tb=short

# Part 3 only
py -m pytest packtruth/tests/test_part3.py -v --tb=short

# Part 4 only
py -m pytest packtruth/tests/test_part4.py -v --tb=short

# Part 5 only
py -m pytest packtruth/tests/test_part5.py -v --tb=short
```

### Run a specific test class or function

```bash
py -m pytest packtruth/tests/test_part5.py::TestScenarioA_SuccessfulUpload -v
py -m pytest packtruth/tests/test_part5.py::TestSecurity::test_sql_injection_in_table_name_blocked -v
```

---

## Test Categories (Part 5)

| Class | Category | Tests |
|-------|----------|-------|
| `TestScenarioA_SuccessfulUpload` | End-to-end: valid upload | 11 |
| `TestScenarioB_MessyDataset` | End-to-end: messy data | 6 |
| `TestScenarioC_MultipleFileFormats` | End-to-end: CSV/XLSX/JSON | 5 |
| `TestScenarioD_LargeDatasets` | Performance | 3 |
| `TestScenarioE_InsufficientHistory` | Forecasting edge cases | 3 |
| `TestScenarioF_MissingAnalyticalInfo` | Missing fields | 4 |
| `TestScenarioG_RepeatedUploads` | Session isolation | 3 |
| `TestScenarioH_ReportGeneration` | Download reports | 6 |
| `TestFileHandlingFailures` | Failure recovery | 8 |
| `TestProcessingFailures` | Processing edge cases | 7 |
| `TestDatabaseFailures` | Database integrity | 8 |
| `TestMLFailures` | ML robustness | 8 |
| `TestDatabaseIntegrity` | Schema validation | 7 |
| `TestSecurity` | Security tests | 7 |
| `TestPerformance` | Benchmarks | 5 |
| `TestRegression` | Parts 1–4 regression | 8 |
| `TestDeploymentConfiguration` | Deployment readiness | 10 |
| `TestReportGeneration` | Report generation | 5 |

---

## Coverage Configuration

Coverage is measured with `pytest-cov`. The minimum acceptable coverage is **89%** (combined Parts 1–4 baseline).

```bash
# Generate HTML coverage report
py -m pytest packtruth/tests/ \
   --cov=packtruth/core \
   --cov-report=html:htmlcov \
   --cov-report=term-missing
```

Open `htmlcov/index.html` in a browser for a line-by-line breakdown.

---

## Test Data Files

| File | Purpose |
|------|---------|
| `packtruth/data/packtruth_test_dataset.csv` | 720-row clean dataset |
| `packtruth/data/packtruth_test_dataset.xlsx` | Same data, Excel format |
| `packtruth/data/packtruth_test_dataset.json` | Same data, JSON format |
| `packtruth/data/packtruth_test_messy.csv` | Messy variant: mixed columns, currency symbols |

Regenerate test datasets:

```bash
py packtruth/tests/generate_test_data.py
```

---

## Ground-Truth Evaluation

Part 1/2 tests include an injected ground-truth scenario (Section J of `test_packtruth.py`) where known shrinkflation events are verified to achieve:

- **Precision = 1.000** (no false positives on clean ground-truth)
- **Recall = 1.000** (all injected events detected)
- **F1 = 1.000**

This validates the core detection logic, not production performance on unknown data.

---

## Important Testing Rules

1. **Never fabricate test results.** All pass/fail results must come from actual execution.
2. **Never weaken existing tests** to make failures disappear. Fix the underlying code.
3. **Ground-truth labels must not enter ML training.** The `is_shrinkflation` column must
   not be used as a feature in anomaly detection or forecasting models.
4. **Forecasts are always predictions.** No forecast test should assert that a forecast
   equals an actual future price.
5. **Database tests use temporary databases.** Tests that write to SQLite use `tmp_path`
   fixtures, not the production database.

---

## Troubleshooting Tests

| Symptom | Solution |
|---------|---------|
| `TIMEOUT` on large-dataset tests | Tests are marked with `@pytest.mark.timeout` — ensure `pytest-timeout` is installed or increase the CI timeout |
| `SKIP` on XLSX/JSON scenarios | Generate test datasets first: `py packtruth/tests/generate_test_data.py` |
| Coverage < 89% | Run `--cov-report=term-missing` to identify uncovered lines |
| `ImportError` in tests | Ensure `py -m pytest` (not bare `pytest`) to use the correct Python environment |
