# PackTruth – Part 3 Test Results

**Run date:** 2026-12-02  
**Python:** 3.14.0  
**pytest:** 9.2.0  
**pytest-cov:** 7.1.0  
**Platform:** win32

---

## Summary

| Metric | Value |
|---|---|
| Total tests (Parts 1 + 2 + 3) | **198** |
| Passed | **198** |
| Failed | **0** |
| Errors | 0 |
| Total run time | 33.76 s |
| Overall code coverage | **90%** |

---

## Test Distribution

| Test file | Tests | Passed | Failed |
|---|---|---|---|
| `test_packtruth.py` (Parts 1 & 2) | 104 | 104 | 0 |
| `test_part3.py` (Part 3) | 94 | 94 | 0 |
| **Total** | **198** | **198** | **0** |

---

## Part 3 Test Sections

### A. Product Intelligence (11 tests)
| Test | Status |
|---|---|
| `test_build_product_timelines_non_empty` | ✅ PASS |
| `test_build_product_timelines_sorted_by_date` | ✅ PASS |
| `test_build_product_detail_filtered` | ✅ PASS |
| `test_build_product_detail_unknown_product_empty` | ✅ PASS |
| `test_product_period_comparison_sufficient_data` | ✅ PASS |
| `test_product_period_comparison_one_observation` | ✅ PASS |
| `test_product_period_comparison_incompatible_units_separated` | ✅ PASS |
| `test_compute_price_volatility` | ✅ PASS |
| `test_build_timelines_empty_df` | ✅ PASS |
| `test_product_comparison_missing_quantities` | ✅ PASS |
| `test_no_cross_product_comparison` | ✅ PASS |

### B. Brand & Category Analytics (13 tests)
| Test | Status |
|---|---|
| `test_brand_intelligence_non_empty` | ✅ PASS |
| `test_brand_intelligence_has_required_metrics` | ✅ PASS |
| `test_brand_intelligence_aggregates_pct_changes_not_raw_prices` | ✅ PASS |
| `test_brand_intelligence_empty_df` | ✅ PASS |
| `test_brand_intelligence_missing_brand_col` | ✅ PASS |
| `test_brand_intelligence_single_product_brand` | ✅ PASS |
| `test_brand_rankings_returns_dict` | ✅ PASS |
| `test_category_intelligence_non_empty` | ✅ PASS |
| `test_category_intelligence_has_quartile_distribution` | ✅ PASS |
| `test_category_intelligence_no_raw_unit_price_mixing` | ✅ PASS |
| `test_category_intelligence_empty_category` | ✅ PASS |
| `test_brand_sufficient_data_flag` | ✅ PASS |
| `test_category_n_affected_products` | ✅ PASS |

### C. Store Benchmarking (11 tests)
| Test | Status |
|---|---|
| `test_store_benchmark_non_empty_multi_store` | ✅ PASS |
| `test_store_benchmark_requires_same_product_and_unit` | ✅ PASS |
| `test_store_benchmark_sufficient_comparison_flag` | ✅ PASS |
| `test_store_benchmark_single_store_product_insufficient` | ✅ PASS |
| `test_find_cheapest_store_multi_store` | ✅ PASS |
| `test_find_cheapest_store_single_store_returns_message` | ✅ PASS |
| `test_find_cheapest_store_nonexistent_product` | ✅ PASS |
| `test_store_summary_non_empty` | ✅ PASS |
| `test_store_benchmark_empty_df` | ✅ PASS |
| `test_store_summary_no_store_col` | ✅ PASS |
| `test_store_benchmark_missing_prices_handled` | ✅ PASS |

### D. Consumer Impact (9 tests)
| Test | Status |
|---|---|
| `test_consumer_impact_non_empty` | ✅ PASS |
| `test_consumer_impact_has_required_columns` | ✅ PASS |
| `test_consumer_impact_zero_quantity_gives_insufficient` | ✅ PASS |
| `test_consumer_impact_negative_price_gives_insufficient` | ✅ PASS |
| `test_consumer_impact_theoretical_note_present` | ✅ PASS |
| `test_consumer_impact_incompatible_units_not_mixed` | ✅ PASS |
| `test_consumer_impact_empty_df` | ✅ PASS |
| `test_impact_summary_aggregates_by_product` | ✅ PASS |
| `test_consumer_impact_price_decrease_labelled_correctly` | ✅ PASS |

### E. Trend Analysis (11 tests)
| Test | Status |
|---|---|
| `test_monthly_trends_non_empty` | ✅ PASS |
| `test_monthly_trends_sorted_chronologically` | ✅ PASS |
| `test_monthly_trends_gap_detection` | ✅ PASS |
| `test_monthly_trends_empty_df` | ✅ PASS |
| `test_monthly_trends_no_date_column` | ✅ PASS |
| `test_quarterly_trends_fewer_rows_than_monthly` | ✅ PASS |
| `test_monthly_trends_date_range_filter` | ✅ PASS |
| `test_monthly_trends_out_of_order_input` | ✅ PASS |
| `test_category_monthly_trends` | ✅ PASS |
| `test_brand_monthly_trends` | ✅ PASS |
| `test_trend_no_fabricated_data_for_gaps` | ✅ PASS |

### F. Insight Engine (9 tests)
| Test | Status |
|---|---|
| `test_generate_advanced_insights_non_empty` | ✅ PASS |
| `test_generate_insights_empty_df_returns_insufficient` | ✅ PASS |
| `test_insights_have_evidence_field` | ✅ PASS |
| `test_insights_have_sufficient_data_flag` | ✅ PASS |
| `test_insights_have_comparison_period` | ✅ PASS |
| `test_product_insights_no_fabrication` | ✅ PASS |
| `test_brand_insight_references_valid_brand` | ✅ PASS |
| `test_category_insight_references_valid_category` | ✅ PASS |
| `test_insight_severity_valid_values` | ✅ PASS |

### G. Report Generator (10 tests)
| Test | Status |
|---|---|
| `test_product_analysis_report_returns_bytes` | ✅ PASS |
| `test_shrinkflation_events_report_contains_sf_rows` | ✅ PASS |
| `test_shrinkflation_events_report_no_sf_data` | ✅ PASS |
| `test_brand_analysis_report_returns_bytes` | ✅ PASS |
| `test_category_analysis_report_returns_bytes` | ✅ PASS |
| `test_consumer_impact_report_includes_disclaimer` | ✅ PASS |
| `test_insights_report_returns_bytes` | ✅ PASS |
| `test_complete_summary_contains_all_sections` | ✅ PASS |
| `test_report_contains_timestamp` | ✅ PASS |
| `test_report_original_data_not_modified` | ✅ PASS |

### H. Part 3 Storage (5 tests)
| Test | Status |
|---|---|
| `test_part3_tables_created` | ✅ PASS |
| `test_store_part3_df_brand_intel` | ✅ PASS |
| `test_store_part3_df_invalid_table_raises` | ✅ PASS |
| `test_store_part3_insights_round_trip` | ✅ PASS |
| `test_part3_tables_backward_compatible` | ✅ PASS |

### I. Advanced Analytics Orchestrator (9 tests)
| Test | Status |
|---|---|
| `test_run_part3_non_empty` | ✅ PASS |
| `test_run_part3_empty_df` | ✅ PASS |
| `test_run_part3_has_no_errors` | ✅ PASS |
| `test_run_part3_brand_intel_non_empty` | ✅ PASS |
| `test_run_part3_category_intel_non_empty` | ✅ PASS |
| `test_run_part3_insights_non_empty` | ✅ PASS |
| `test_run_part3_deterministic` | ✅ PASS |
| `test_pipeline_includes_part3` | ✅ PASS |
| `test_pipeline_part3_disabled` | ✅ PASS |

### J. Part 3 Regression (6 tests)
| Test | Status |
|---|---|
| `test_regression_master_dataset_sf_count` | ✅ PASS |
| `test_regression_test_dataset_sf_count` | ✅ PASS |
| `test_part1_product_analytics_still_works` | ✅ PASS |
| `test_part1_brand_analytics_still_works` | ✅ PASS |
| `test_part1_insights_still_generated` | ✅ PASS |
| `test_app_py_syntax_valid` | ✅ PASS |

---

## Coverage Report (Part 3 modules)

| Module | Stmts | Miss | Cover |
|---|---|---|---|
| `advanced_analytics.py` | 46 | 0 | **100%** |
| `brand_category_analytics.py` | 79 | 13 | 84% |
| `consumer_impact.py` | 94 | 4 | **96%** |
| `insight_engine.py` | 179 | 10 | **94%** |
| `product_intelligence.py` | 89 | 14 | 84% |
| `report_generator.py` | 70 | 12 | 83% |
| `store_benchmarking.py` | 96 | 5 | **95%** |
| `trend_analysis.py` | 74 | 11 | 85% |

## Coverage Report (All modules combined)

| Module | Stmts | Miss | Cover |
|---|---|---|---|
| `__init__.py` | 0 | 0 | 100% |
| `advanced_analytics.py` | 46 | 0 | 100% |
| `analytics.py` | 184 | 8 | 96% |
| `brand_category_analytics.py` | 79 | 13 | 84% |
| `column_mapper.py` | 131 | 13 | 90% |
| `consumer_impact.py` | 94 | 4 | 96% |
| `data_cleaner.py` | 199 | 9 | 95% |
| `data_profiler.py` | 124 | 26 | 79% |
| `file_parser.py` | 144 | 32 | 78% |
| `insight_engine.py` | 179 | 10 | 94% |
| `pipeline.py` | 110 | 22 | 80% |
| `product_intelligence.py` | 89 | 14 | 84% |
| `report_generator.py` | 70 | 12 | 83% |
| `shrinkflation_detector.py` | 80 | 3 | 96% |
| `storage.py` | 100 | 2 | 98% |
| `store_benchmarking.py` | 96 | 5 | 95% |
| `trend_analysis.py` | 74 | 11 | 85% |
| `unit_price_engine.py` | 78 | 8 | 90% |
| **TOTAL** | **1877** | **192** | **90%** |

---

## Defects Fixed in Part 3 (3 defects)

| # | File | Defect | Fix |
|---|---|---|---|
| 1 | `storage.py` | `_ALLOWED_TABLES` missing Part 3 table names; `store_part3_df` raised `ValueError` even for valid Part 3 tables | Added `part3_brand_intel`, `part3_category_intel`, `part3_consumer_impact` to `_ALLOWED_TABLES` |
| 2 | `report_generator.py` | `shrinkflation_events_report()` returned header+empty-CSV instead of "No shrinkflation events detected" when analysis had the column but zero shrinkflation rows | Added `if sf.empty: return b"No shrinkflation events detected.\n"` after filtering |
| 3 | `consumer_impact.py` | `old_price` was set to current-row's price column value (same as `new_price`), making price-change calculations always 0%; `PRICE_DECREASE` label never assigned | Refactored to always derive `old_price` from `new_price ÷ (1 + price_chg_pct/100)`, removing the ambiguous conditional |

---

## Ground-Truth Evaluation (unchanged from Part 2)

Evaluated on `packtruth_master_analytics-v3.csv` (7,680 rows, 48 transition rows):

| Metric | Value |
|---|---|
| Precision | 1.000 |
| Recall | 1.000 |
| F1-Score | 1.000 |

---

*PackTruth is designed so that every result is traceable to the uploaded dataset. If insufficient data is available for any analysis, the system reports that limitation explicitly rather than fabricating results.*
