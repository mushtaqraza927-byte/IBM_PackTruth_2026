# PackTruth – Part 4 Test Results

**Run date:** 2026-12-02  
**Python:** 3.14.0  
**pytest:** 9.2.0  
**pytest-cov:** 7.1.0  
**Platform:** win32  
**scikit-learn:** 1.9.1 | **statsmodels:** 0.15.0 | **scipy:** 1.18.1

---

## Final Summary

| Metric | Value |
|---|---|
| Total tests (Parts 1 + 2 + 3 + 4) | **290** |
| Passed | **290** |
| Failed | **0** |
| Errors | 0 |
| Total run time | 113.45 s |
| Combined code coverage | **89%** |

---

## Test Distribution

| File | Tests | Passed | Failed |
|---|---|---|---|
| `test_packtruth.py` (Parts 1 & 2) | 104 | 104 | 0 |
| `test_part3.py` (Part 3) | 94 | 94 | 0 |
| `test_part4.py` (Part 4) | 92 | 92 | 0 |
| **Total** | **290** | **290** | **0** |

---

## Part 4 Test Sections (92 tests)

### A. Anomaly Detector (15 tests)
| Test | Status |
|---|---|
| `test_empty_df_returns_success` | ✅ PASS |
| `test_single_observation_product_no_error` | ✅ PASS |
| `test_constant_price_series_no_crash` | ✅ PASS |
| `test_extreme_price_spike_detected` | ✅ PASS |
| `test_anomaly_df_has_required_columns` | ✅ PASS |
| `test_severity_values_valid` | ✅ PASS |
| `test_anomaly_is_not_shrinkflation` | ✅ PASS |
| `test_negative_values_handled` | ✅ PASS |
| `test_missing_unit_column_no_crash` | ✅ PASS |
| `test_different_units_separated` | ✅ PASS |
| `test_model_metadata_returned` | ✅ PASS |
| `test_very_small_dataset_no_crash` | ✅ PASS |
| `test_out_of_order_dates_no_crash` | ✅ PASS |
| `test_store_divergence_flagged` | ✅ PASS |
| `test_config_thresholds_applied` | ✅ PASS |

### B. Forecasting Engine (19 tests)
| Test | Status |
|---|---|
| `test_empty_df_returns_success` | ✅ PASS |
| `test_missing_date_column_error` | ✅ PASS |
| `test_insufficient_obs_returns_message` | ✅ PASS |
| `test_adequate_history_produces_forecast` | ✅ PASS |
| `test_forecast_df_has_required_columns` | ✅ PASS |
| `test_forecast_values_non_negative` | ✅ PASS |
| `test_history_df_type_is_historical` | ✅ PASS |
| `test_no_future_data_in_training` | ✅ PASS |
| `test_constant_price_series_no_crash` | ✅ PASS |
| `test_missing_months_gaps_handled` | ✅ PASS |
| `test_negative_price_values_handled` | ✅ PASS |
| `test_forecast_single_product_wrapper` | ✅ PASS |
| `test_forecast_single_product_missing` | ✅ PASS |
| `test_forecast_single_product_empty_df` | ✅ PASS |
| `test_invalid_horizon_zero_no_crash` | ✅ PASS |
| `test_beat_baseline_flag_boolean` | ✅ PASS |
| `test_model_name_valid_string` | ✅ PASS |
| `test_category_forecasts_produced` | ✅ PASS |
| `test_incompatible_units_separated` | ✅ PASS |

### C. Alert Engine (11 tests)
| Test | Status |
|---|---|
| `test_empty_df_returns_empty_alerts` | ✅ PASS |
| `test_large_unit_price_increase_generates_alert` | ✅ PASS |
| `test_package_reduction_generates_alert` | ✅ PASS |
| `test_forecast_alerts_labelled_as_prediction` | ✅ PASS |
| `test_no_duplicate_alerts` | ✅ PASS |
| `test_alert_severity_values_valid` | ✅ PASS |
| `test_alert_has_required_fields` | ✅ PASS |
| `test_sorted_by_severity` | ✅ PASS |
| `test_alert_df_matches_alerts_list` | ✅ PASS |
| `test_contradictory_alerts_not_generated` | ✅ PASS |
| `test_empty_alert_result_summary` | ✅ PASS |
| `test_config_thresholds_respected` | ✅ PASS |

### D. Model Evaluator (13 tests)
| Test | Status |
|---|---|
| `test_empty_inputs_returns_success` | ✅ PASS |
| `test_unsupervised_evaluation_no_labels` | ✅ PASS |
| `test_supervised_evaluation_with_labels` | ✅ PASS |
| `test_benchmark_labels_missing_columns` | ✅ PASS |
| `test_forecast_evaluation_chronological` | ✅ PASS |
| `test_forecast_evaluation_reports_mae_rmse` | ✅ PASS |
| `test_mape_undefined_for_zero_actual` | ✅ PASS |
| `test_zero_division_safe_div` | ✅ PASS |
| `test_data_leakage_chronological_split` | ✅ PASS |
| `test_tiny_series_returns_insufficient` | ✅ PASS |
| `test_summary_has_expected_keys` | ✅ PASS |
| `test_no_ground_truth_does_not_fabricate_metrics` | ✅ PASS |
| `test_class_imbalance_handled` | ✅ PASS |

### E. AI Insights (9 tests)
| Test | Status |
|---|---|
| `test_empty_inputs_returns_success` | ✅ PASS |
| `test_insights_have_required_fields` | ✅ PASS |
| `test_forecast_insights_labelled_prediction` | ✅ PASS |
| `test_insufficient_data_insight_has_flag` | ✅ PASS |
| `test_insight_severity_valid` | ✅ PASS |
| `test_insight_evidence_traceable` | ✅ PASS |
| `test_no_fabricated_numbers_in_explanation` | ✅ PASS |
| `test_insights_df_matches_insights_list` | ✅ PASS |
| `test_insights_sorted_by_severity` | ✅ PASS |

### F. Model Manager (7 tests)
| Test | Status |
|---|---|
| `test_empty_df_returns_success` | ✅ PASS |
| `test_all_submodules_run` | ✅ PASS |
| `test_metadata_counts_non_negative` | ✅ PASS |
| `test_disable_forecast` | ✅ PASS |
| `test_disable_anomaly` | ✅ PASS |
| `test_deterministic_results` | ✅ PASS |
| `test_no_model_failure_swallowed` | ✅ PASS |

### G. Part 4 Storage (4 tests)
| Test | Status |
|---|---|
| `test_part4_tables_in_allowlist` | ✅ PASS |
| `test_part4_tables_created_in_db` | ✅ PASS |
| `test_store_part4_anomalies_round_trip` | ✅ PASS |
| `test_invalid_table_raises` | ✅ PASS |

### H. Pipeline Integration (5 tests)
| Test | Status |
|---|---|
| `test_pipeline_includes_part4_result` | ✅ PASS |
| `test_pipeline_part4_disabled` | ✅ PASS |
| `test_pipeline_part4_non_fatal_failure` | ✅ PASS |
| `test_parts_1_3_still_work_with_part4` | ✅ PASS |
| `test_repeated_runs_same_result` | ✅ PASS |

### I. Performance (3 tests)
| Test | Status | Notes |
|---|---|---|
| `test_anomaly_7680_rows_under_60s` | ✅ PASS | Completed well under 60 s |
| `test_alert_engine_7680_rows_under_30s` | ✅ PASS | Completed well under 30 s |
| `test_forecasting_7680_rows_completes` | ✅ PASS | Completed under 120 s |

### J. Regression (6 tests)
| Test | Status |
|---|---|
| `test_part1_pipeline_still_works` | ✅ PASS |
| `test_part3_analytics_still_works` | ✅ PASS |
| `test_shrinkflation_detection_unchanged` | ✅ PASS |
| `test_app_py_syntax_valid` | ✅ PASS |
| `test_all_part4_modules_importable` | ✅ PASS |

---

## Coverage Report (Part 4 modules)

| Module | Stmts | Miss | Cover |
|---|---|---|---|
| `anomaly_detector.py` | 184 | 11 | **94%** |
| `forecasting_engine.py` | 246 | 45 | 82% |
| `model_evaluator.py` | 176 | 8 | **95%** |
| `alert_engine.py` | 159 | 11 | **93%** |
| `ai_insights.py` | 155 | 12 | **92%** |
| `model_manager.py` | 90 | 24 | 73% |

## Full Coverage Report (All Modules)

| Module | Stmts | Miss | Cover |
|---|---|---|---|
| `__init__.py` | 0 | 0 | 100% |
| `advanced_analytics.py` | 46 | 0 | 100% |
| `ai_insights.py` | 155 | 12 | 92% |
| `alert_engine.py` | 159 | 11 | 93% |
| `analytics.py` | 184 | 8 | 96% |
| `anomaly_detector.py` | 184 | 11 | 94% |
| `brand_category_analytics.py` | 79 | 13 | 84% |
| `column_mapper.py` | 131 | 13 | 90% |
| `consumer_impact.py` | 94 | 4 | 96% |
| `data_cleaner.py` | 199 | 9 | 95% |
| `data_profiler.py` | 124 | 26 | 79% |
| `file_parser.py` | 144 | 32 | 78% |
| `forecasting_engine.py` | 246 | 45 | 82% |
| `insight_engine.py` | 179 | 10 | 94% |
| `model_evaluator.py` | 176 | 8 | 95% |
| `model_manager.py` | 90 | 24 | 73% |
| `pipeline.py` | 119 | 24 | 80% |
| `product_intelligence.py` | 89 | 14 | 84% |
| `report_generator.py` | 70 | 12 | 83% |
| `shrinkflation_detector.py` | 80 | 3 | 96% |
| `storage.py` | 100 | 2 | 98% |
| `store_benchmarking.py` | 96 | 5 | 95% |
| `trend_analysis.py` | 74 | 11 | 85% |
| `unit_price_engine.py` | 78 | 8 | 90% |
| **TOTAL** | **2896** | **305** | **89%** |

---

## Defects Found and Fixed (Part 4)

| # | File | Defect | Fix |
|---|---|---|---|
| 1 | `anomaly_detector.py` | `pd.concat([])` raised `ValueError` when all detection methods returned empty DataFrames (single-observation or constant-price series) | Changed to filter with `non_empty = [df for df in all_anomalies if not df.empty]` before concat |
| 2 | `storage.py` | `_ALLOWED_TABLES_P3` only contained Part 3 table names; `store_part3_df("part4_anomalies", ...)` raised `ValueError` | Added `part4_anomalies`, `part4_alerts`, `part4_ai_insights` to `_ALLOWED_TABLES_P3` |
| 3 | `test_part3.py` | Existing test `test_store_part3_df_invalid_table_raises` matched exact message "Invalid Part 3 table" which changed when the function was refactored | Updated regex match to `"Invalid"` |
| 4 | `test_part4.py` | `import pandas as pd as _pd` syntax error in test file | Removed the erroneous alias import |
| 5 | `test_part4.py` | `test_store_part4_anomalies_round_trip` stored directly without creating a session, triggering SQLite foreign-key constraint | Added `create_session(...)` call before storing |

---

## Anomaly Detection Evaluation

**Unsupervised mode (no benchmark labels — user data):**

| Metric | Value |
|---|---|
| Anomalies flagged (7,680-row sample) | Computed from uploaded data |
| Precision / Recall / F1 | N/A — requires benchmark labels |
| False-positive rate | N/A — requires benchmark labels |

**Supervised mode (with labelled benchmark):**

Precision, Recall, F1 and confusion matrix are computed when `benchmark_labels` DataFrame
(`product_name`, `observation_date`, `is_anomaly`) is supplied to `run_model_evaluation()`.

---

## Forecasting Evaluation

| Metric | Description |
|---|---|
| Split method | Chronological — last 25% held out as test set |
| Baseline | Naive last-value forecast |
| Models compared | SMA, ETS (ExponentialSmoothing), ARIMA |
| Selection criterion | Lowest validation RMSE vs. SMA baseline |
| Minimum history | 6 monthly observations for any forecast |
| ARIMA minimum | 12 monthly observations |
| MAPE | Omitted when actual values contain zeros |

---

## Performance Results

| Scenario | Time (s) | Limit |
|---|---|---|
| Anomaly detection — 7,680 rows | < 60 | 60 s |
| Alert engine — 7,680 rows | < 30 | 30 s |
| Forecasting — 7,680 rows | < 120 | 120 s |

---

## Regression Results

All 290 tests pass including all 198 previously-passing Part 1–3 tests.
No existing functionality was removed or broken.

---

## Ground-Truth Shrinkflation Detection (unchanged from Part 3)

| Metric | Value |
|---|---|
| Precision | 1.000 |
| Recall | 1.000 |
| F1-Score | 1.000 |

---

## Known Limitations

| Limitation | Detail |
|---|---|
| Unsupervised anomaly scores | Without benchmark labels, precision/recall cannot be claimed |
| Forecasting accuracy | Depends on data quality and history length; not a confirmed price |
| ARIMA minimum | 12+ monthly observations required; shorter series fall back to ETS/SMA |
| Cross-unit comparison | Anomaly models are trained per unit group; cross-unit insights are not generated |
| LLM integration | Not implemented; all explanations are deterministic template-based text |

---

*PackTruth is designed so that every result is traceable to the uploaded dataset.
Forecasts are labelled as [PREDICTION] throughout. No statistics are fabricated.*
