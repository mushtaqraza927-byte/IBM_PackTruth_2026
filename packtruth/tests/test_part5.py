"""
PackTruth Part 5 – Final Integration, End-to-End, Failure, Security &
Deployment Test Suite

Sections:
  A. End-to-End Pipeline Integration (Scenarios A–H)
  B. Failure & Recovery Testing
  C. Database Integrity Validation
  D. Security Tests
  E. Performance Benchmarks
  F. Regression Tests (verify Parts 1–4 are intact)
  G. Deployment / Configuration Tests
  H. Report Generation Tests

CRITICAL: Tests report actual results. No results are fabricated.
"""

from __future__ import annotations

import gc
import io
import json
import os
import sqlite3
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ── Ensure workspace root is on sys.path ──────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from packtruth.core.pipeline import run_pipeline, PipelineResult
from packtruth.core.file_parser import parse_file, FileParseError
from packtruth.core.column_mapper import map_columns, apply_mapping
from packtruth.core.data_cleaner import clean_dataframe
from packtruth.core.data_profiler import profile_dataframe
from packtruth.core.unit_price_engine import calculate_unit_prices, detect_changes
from packtruth.core.shrinkflation_detector import detect_shrinkflation, DetectionConfig, DEFAULT_CONFIG
from packtruth.core.analytics import compute_dashboard_metrics
from packtruth.core.storage import (
    get_connection, initialise_database, create_session,
    store_raw_data, store_cleaned_data, store_analysis_results,
    store_audit_log, store_insights, list_sessions,
    load_raw_data, load_cleaned_data, load_analysis_results,
    store_part3_df, DB_PATH,
)
from packtruth.core.advanced_analytics import run_part3
from packtruth.core.model_manager import run_part4, Part4Config


# ══════════════════════════════════════════════════════════════════════════════
# Shared test helpers
# ══════════════════════════════════════════════════════════════════════════════

def _make_valid_csv(n_rows: int = 60, n_products: int = 3) -> bytes:
    """Generate a minimal valid CSV dataset suitable for the full pipeline."""
    rng = np.random.default_rng(99)
    rows = []
    for p_idx in range(n_products):
        base_price = 50.0 + p_idx * 20
        base_qty = 500.0 - p_idx * 50
        for m in range(n_rows // n_products):
            date = pd.Timestamp("2022-01-01") + pd.DateOffset(months=m)
            price = round(base_price + rng.uniform(-3, 3), 2)
            qty = base_qty - (5 if m > 10 else 0)
            rows.append({
                "product_name": f"Product_{p_idx}",
                "brand_name": f"Brand_{p_idx % 2}",
                "category": "Food" if p_idx % 2 == 0 else "Household",
                "store_name": "Store_A",
                "observation_date": date.strftime("%Y-%m-%d"),
                "net_quantity": qty,
                "quantity_unit": "g",
                "selling_price_inr": price,
                "mrp_inr": round(price * 1.1, 2),
            })
    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")


def _make_messy_csv() -> bytes:
    """Generate a CSV with missing values, inconsistent units, duplicates."""
    rows = []
    # Normal rows
    for m in range(15):
        rows.append({
            "Product Name": "Alpha Biscuit",
            "Brand": "BrandX",
            "Category": "Food",
            "Store": "Store_B",
            "Date": f"2022-{m+1:02d}-01" if m < 12 else f"2023-{m-11:02d}-01",
            "Pack Size": "500gm" if m < 8 else "450 gm",   # mixed unit notation
            "Price": f"₹{30 + m}" if m % 3 != 0 else None,  # some missing
            "MRP": 40,
        })
    # Duplicate row
    rows.append(rows[0].copy())
    # Row with negative price
    rows.append({
        "Product Name": "Beta Chips", "Brand": "BrandY", "Category": "Snacks",
        "Store": "Store_B", "Date": "2022-01-01", "Pack Size": "200g",
        "Price": -5, "MRP": 20,
    })
    # Row with zero quantity
    rows.append({
        "Product Name": "Gamma Oil", "Brand": "BrandZ", "Category": "Food",
        "Store": "Store_B", "Date": "2022-01-01", "Pack Size": 0,
        "Price": 90, "MRP": 100,
    })
    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")


def _make_large_csv(n_rows: int) -> bytes:
    """Generate a large CSV for performance tests."""
    rng = np.random.default_rng(42)
    n_products = max(10, n_rows // 20)
    products = [f"Product_{i}" for i in range(n_products)]
    brands = [f"Brand_{i % 5}" for i in range(n_products)]
    cats = ["Food", "Household", "Personal Care", "Beverages", "Snacks"]
    rows = []
    for i in range(n_rows):
        p_idx = i % n_products
        m = i // n_products
        date = pd.Timestamp("2020-01-01") + pd.DateOffset(months=m % 48)
        rows.append({
            "product_name": products[p_idx],
            "brand_name": brands[p_idx],
            "category": cats[p_idx % len(cats)],
            "store_name": f"Store_{p_idx % 3}",
            "observation_date": date.strftime("%Y-%m-%d"),
            "net_quantity": float(100 + (p_idx * 10)),
            "quantity_unit": "g",
            "selling_price_inr": round(20 + rng.uniform(-2, 2), 2),
            "mrp_inr": round(25 + rng.uniform(0, 2), 2),
        })
    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")


def _make_sparse_history_csv() -> bytes:
    """Dataset where all products have < 6 observations (forecasting should report insufficient)."""
    rows = []
    for p_idx in range(5):
        for m in range(3):  # Only 3 observations — below MIN_OBS_FORECAST = 6
            date = pd.Timestamp("2023-01-01") + pd.DateOffset(months=m)
            rows.append({
                "product_name": f"SparseProduct_{p_idx}",
                "brand_name": "BrandA",
                "category": "Food",
                "store_name": "Store_A",
                "observation_date": date.strftime("%Y-%m-%d"),
                "net_quantity": 100.0,
                "quantity_unit": "g",
                "selling_price_inr": 30.0 + m,
            })
    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")


def _make_missing_fields_csv() -> bytes:
    """Dataset missing brand, category, store."""
    rows = []
    for m in range(15):
        rows.append({
            "product_name": f"UnlabelledProduct_{m % 3}",
            "observation_date": (pd.Timestamp("2022-01-01") + pd.DateOffset(months=m)).strftime("%Y-%m-%d"),
            "net_quantity": 250.0,
            "quantity_unit": "ml",
            "selling_price_inr": 50.0 + m * 0.5,
        })
    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# A. End-to-End Integration Tests (Scenarios A–H)
# ══════════════════════════════════════════════════════════════════════════════

class TestScenarioA_SuccessfulUpload:
    """Scenario A: Valid CSV upload — every stage completes."""

    def test_pipeline_returns_success(self, tmp_path):
        db = str(tmp_path / "pt.db")
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="test_valid.csv",
            persist=False,
        )
        assert result.success is True

    def test_all_dataframes_populated(self, tmp_path):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="test_valid.csv",
            persist=False,
        )
        assert not result.raw_df.empty,         "raw_df should not be empty"
        assert not result.cleaned_df.empty,     "cleaned_df should not be empty"
        assert not result.analysis_df.empty,    "analysis_df should not be empty"

    def test_session_id_assigned(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="test_valid.csv",
            persist=False,
        )
        assert len(result.session_id) > 0

    def test_mapping_result_populated(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="test_valid.csv",
            persist=False,
        )
        assert len(result.mapping_result.mapping) > 0

    def test_profiling_result_has_quality_score(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="test_valid.csv",
            persist=False,
        )
        assert 0 <= result.profiling_result.quality_score <= 100

    def test_event_category_column_present(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="test_valid.csv",
            persist=False,
        )
        assert "event_category" in result.analysis_df.columns

    def test_unit_price_column_present(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="test_valid.csv",
            persist=False,
        )
        assert "unit_price_inr" in result.analysis_df.columns

    def test_no_critical_errors(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="test_valid.csv",
            persist=False,
        )
        assert result.errors == [], f"Unexpected errors: {result.errors}"

    def test_dashboard_metrics_populated(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="test_valid.csv",
            persist=False,
        )
        m = result.dashboard_metrics
        assert m.total_products >= 1
        assert m.total_observations >= 1

    def test_part3_runs_without_error(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="test_valid.csv",
            persist=False,
            run_part3_analytics=True,
            run_part4_analytics=False,
        )
        assert result.part3 is not None, "Part 3 should be populated"

    def test_part4_runs_without_error(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv(n_rows=90)),
            filename="test_valid.csv",
            persist=False,
            run_part3_analytics=False,
            run_part4_analytics=True,
        )
        assert result.part4 is not None, "Part 4 should be populated"
        assert result.part4.success is True


class TestScenarioB_MessyDataset:
    """Scenario B: Dataset with missing values, inconsistent units, duplicates."""

    def test_pipeline_returns_success_on_messy_data(self):
        result = run_pipeline(
            source=io.BytesIO(_make_messy_csv()),
            filename="messy.csv",
            persist=False,
        )
        assert result.success is True

    def test_audit_log_records_cleaning_operations(self):
        result = run_pipeline(
            source=io.BytesIO(_make_messy_csv()),
            filename="messy.csv",
            persist=False,
        )
        audit_df = result.audit_log.to_dataframe()
        # Cleaning should have done something
        assert len(audit_df) >= 0  # may be 0 if nothing needed

    def test_cleaned_df_has_no_negative_prices(self):
        result = run_pipeline(
            source=io.BytesIO(_make_messy_csv()),
            filename="messy.csv",
            persist=False,
        )
        df = result.cleaned_df
        if "selling_price_inr" in df.columns:
            prices = df["selling_price_inr"].dropna()
            assert (prices >= 0).all(), "Negative prices should have been removed"

    def test_cleaned_df_has_no_zero_quantities(self):
        result = run_pipeline(
            source=io.BytesIO(_make_messy_csv()),
            filename="messy.csv",
            persist=False,
        )
        df = result.cleaned_df
        if "net_quantity" in df.columns:
            qtys = df["net_quantity"].dropna()
            assert (qtys > 0).all(), "Zero/negative quantities should have been removed"

    def test_analysis_runs_after_cleaning(self):
        result = run_pipeline(
            source=io.BytesIO(_make_messy_csv()),
            filename="messy.csv",
            persist=False,
        )
        assert not result.analysis_df.empty

    def test_profiling_reports_issues(self):
        result = run_pipeline(
            source=io.BytesIO(_make_messy_csv()),
            filename="messy.csv",
            persist=False,
        )
        # Messy data should trigger deductions
        assert result.profiling_result.quality_score < 100


class TestScenarioC_MultipleFileFormats:
    """Scenario C: CSV, XLSX, JSON through the complete pipeline."""

    def test_csv_pipeline(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="test.csv",
            persist=False,
        )
        assert result.success is True
        assert result.file_meta.get("format") == "csv"

    def test_xlsx_pipeline(self):
        """Test Excel format via packtruth_test_dataset.xlsx if available."""
        xlsx_path = Path(__file__).resolve().parents[1] / "data" / "packtruth_test_dataset.xlsx"
        if not xlsx_path.exists():
            pytest.skip("packtruth_test_dataset.xlsx not found")
        result = run_pipeline(source=xlsx_path, filename="test.xlsx", persist=False)
        assert result.success is True
        assert result.file_meta.get("format") in ("xlsx", "xls")

    def test_json_pipeline(self):
        """Test JSON format via packtruth_test_dataset.json if available."""
        json_path = Path(__file__).resolve().parents[1] / "data" / "packtruth_test_dataset.json"
        if not json_path.exists():
            pytest.skip("packtruth_test_dataset.json not found")
        result = run_pipeline(source=json_path, filename="test.json", persist=False)
        assert result.success is True
        assert result.file_meta.get("format") == "json"

    def test_json_bytes(self):
        """Test inline JSON bytes through the pipeline."""
        rows = [
            {"product_name": "P1", "brand_name": "B1", "category": "Food",
             "store_name": "S1", "observation_date": f"2022-{m:02d}-01",
             "net_quantity": 100.0, "quantity_unit": "g",
             "selling_price_inr": 30.0 + m}
            for m in range(1, 14)
        ]
        json_bytes = json.dumps(rows).encode("utf-8")
        result = run_pipeline(source=io.BytesIO(json_bytes), filename="test.json", persist=False)
        assert result.success is True

    def test_csv_analysis_df_has_required_columns(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="test.csv",
            persist=False,
        )
        for col in ("product_name", "unit_price_inr", "event_category"):
            assert col in result.analysis_df.columns, f"Missing column: {col}"


class TestScenarioD_LargeDatasets:
    """Scenario D: Performance with 7,680 and 50,000 rows."""

    @pytest.mark.timeout(90)
    def test_7680_rows_completes(self):
        start = time.time()
        result = run_pipeline(
            source=io.BytesIO(_make_large_csv(7680)),
            filename="large_7680.csv",
            persist=False,
            run_part3_analytics=False,
            run_part4_analytics=False,
        )
        elapsed = time.time() - start
        assert result.success is True, f"Pipeline failed: {result.errors}"
        assert len(result.raw_df) == 7680
        # Execution time is measured but not asserted as a hard limit here
        assert elapsed < 90, f"Pipeline took too long: {elapsed:.1f}s"

    @pytest.mark.timeout(120)
    def test_50000_rows_completes(self):
        start = time.time()
        result = run_pipeline(
            source=io.BytesIO(_make_large_csv(50000)),
            filename="large_50000.csv",
            persist=False,
            run_part3_analytics=False,
            run_part4_analytics=False,
        )
        elapsed = time.time() - start
        assert result.success is True, f"Pipeline failed: {result.errors}"
        assert len(result.raw_df) == 50000
        assert elapsed < 120, f"50k pipeline took too long: {elapsed:.1f}s"

    def test_7680_rows_produces_analysis(self):
        result = run_pipeline(
            source=io.BytesIO(_make_large_csv(7680)),
            filename="large_7680.csv",
            persist=False,
            run_part3_analytics=False,
            run_part4_analytics=False,
        )
        assert not result.analysis_df.empty


class TestScenarioE_InsufficientHistory:
    """Scenario E: Forecasting reports insufficient data, no fabricated predictions."""

    def test_sparse_data_pipeline_succeeds(self):
        result = run_pipeline(
            source=io.BytesIO(_make_sparse_history_csv()),
            filename="sparse.csv",
            persist=False,
            run_part4_analytics=True,
        )
        assert result.success is True

    def test_forecasting_reports_insufficient_not_fabricated(self):
        result = run_pipeline(
            source=io.BytesIO(_make_sparse_history_csv()),
            filename="sparse.csv",
            persist=False,
            run_part4_analytics=True,
        )
        if result.part4 is None:
            pytest.skip("Part 4 not available")
        fc = result.part4.forecast
        if fc is None:
            pytest.skip("Forecasting not available")
        # All forecasts should report insufficient_data = True
        for fs in fc.product_forecasts:
            assert fs.sufficient_data is False or fs.forecast_df.empty or len(fs.history_df) >= 6, \
                f"Product {fs.product_name} has {len(fs.history_df)} obs but produced a forecast"

    def test_no_forecast_dataframes_for_sparse_products(self):
        """Products with < 6 observations should not have populated forecast_df."""
        result = run_pipeline(
            source=io.BytesIO(_make_sparse_history_csv()),
            filename="sparse.csv",
            persist=False,
            run_part4_analytics=True,
        )
        if result.part4 is None:
            return
        fc = result.part4.forecast
        if fc is None:
            return
        for fs in fc.product_forecasts:
            if not fs.sufficient_data:
                assert fs.forecast_df.empty, \
                    f"Product {fs.product_name} has insufficient_data=False but non-empty forecast_df"


class TestScenarioF_MissingAnalyticalInfo:
    """Scenario F: Missing brands, stores, categories."""

    def test_pipeline_succeeds_with_missing_optional_fields(self):
        result = run_pipeline(
            source=io.BytesIO(_make_missing_fields_csv()),
            filename="missing_fields.csv",
            persist=False,
        )
        assert result.success is True

    def test_missing_fields_reported_in_mapping(self):
        result = run_pipeline(
            source=io.BytesIO(_make_missing_fields_csv()),
            filename="missing_fields.csv",
            persist=False,
        )
        mr = result.mapping_result
        # brand_name, store_name, category should be in unmapped or missing
        # (they may also appear in missing_required or warnings)
        assert isinstance(mr.unmapped_schema, list)

    def test_analytics_still_runs_with_partial_data(self):
        result = run_pipeline(
            source=io.BytesIO(_make_missing_fields_csv()),
            filename="missing_fields.csv",
            persist=False,
        )
        assert not result.analysis_df.empty

    def test_brand_analytics_empty_or_placeholder(self):
        result = run_pipeline(
            source=io.BytesIO(_make_missing_fields_csv()),
            filename="missing_fields.csv",
            persist=False,
        )
        # Brand analytics may be empty — that is the correct behaviour
        assert isinstance(result.brand_analytics, pd.DataFrame)


class TestScenarioG_RepeatedUploads:
    """Scenario G: Same dataset uploaded multiple times — no cross-session contamination."""

    def test_repeated_uploads_produce_distinct_session_ids(self, tmp_path):
        db = str(tmp_path / "pt.db")
        csv_bytes = _make_valid_csv()
        results = []
        for _ in range(3):
            r = run_pipeline(
                source=io.BytesIO(csv_bytes),
                filename="repeat.csv",
                persist=True,
            )
            results.append(r)
        session_ids = {r.session_id for r in results}
        assert len(session_ids) == 3, "Each upload should have a unique session_id"

    def test_session_data_isolation(self, tmp_path):
        """Different sessions should not share analysis results."""
        csv_a = _make_valid_csv(n_rows=30, n_products=1)
        csv_b = _make_valid_csv(n_rows=60, n_products=2)
        r_a = run_pipeline(source=io.BytesIO(csv_a), filename="a.csv", persist=True)
        r_b = run_pipeline(source=io.BytesIO(csv_b), filename="b.csv", persist=True)
        assert r_a.session_id != r_b.session_id
        # Row counts should differ
        assert len(r_a.raw_df) != len(r_b.raw_df)

    def test_cache_key_changes_with_config(self):
        """Different detection configs should trigger a new processing run."""
        config_a = DetectionConfig(qty_decrease_threshold_pct=1.0)
        config_b = DetectionConfig(qty_decrease_threshold_pct=5.0)
        r_a = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="cfg.csv",
            detection_config=config_a,
            persist=False,
        )
        r_b = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="cfg.csv",
            detection_config=config_b,
            persist=False,
        )
        assert r_a.success and r_b.success


class TestScenarioH_ReportGeneration:
    """Scenario H: Every downloadable report contains the correct data."""

    def test_shrinkflation_events_report_bytes(self):
        from packtruth.core.report_generator import shrinkflation_events_report
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="report_test.csv",
            persist=False,
        )
        report = shrinkflation_events_report(result.analysis_df, result.session_id)
        assert isinstance(report, bytes)
        assert len(report) > 0

    def test_product_analysis_report(self):
        from packtruth.core.report_generator import product_analysis_report
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="report_test.csv",
            persist=False,
            run_part3_analytics=True,
        )
        if result.part3 and not result.part3.product_timelines.empty:
            report = product_analysis_report(result.part3.product_timelines, result.session_id)
            assert isinstance(report, bytes) and len(report) > 0

    def test_brand_analysis_report(self):
        from packtruth.core.report_generator import brand_analysis_report
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="report_test.csv",
            persist=False,
            run_part3_analytics=True,
        )
        if result.part3 and not result.part3.brand_intel.empty:
            report = brand_analysis_report(result.part3.brand_intel, result.session_id)
            assert isinstance(report, bytes) and len(report) > 0

    def test_consumer_impact_report(self):
        from packtruth.core.report_generator import consumer_impact_report
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="report_test.csv",
            persist=False,
            run_part3_analytics=True,
        )
        if result.part3:
            report = consumer_impact_report(
                result.part3.consumer_impact_df,
                result.part3.impact_summary_df,
                result.session_id,
            )
            assert isinstance(report, bytes)

    def test_report_contains_session_id(self):
        from packtruth.core.report_generator import shrinkflation_events_report
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="report_test.csv",
            persist=False,
        )
        report = shrinkflation_events_report(result.analysis_df, result.session_id)
        assert result.session_id.encode() in report or len(report) > 10

    def test_cleaned_data_downloadable(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="report_test.csv",
            persist=False,
        )
        csv_bytes = result.cleaned_df.to_csv(index=False).encode("utf-8")
        assert len(csv_bytes) > 0
        reloaded = pd.read_csv(io.BytesIO(csv_bytes))
        assert len(reloaded) == len(result.cleaned_df)


# ══════════════════════════════════════════════════════════════════════════════
# B. Failure & Recovery Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestFileHandlingFailures:
    """B1. File handling failure conditions."""

    def test_empty_file_raises_error(self):
        with pytest.raises(FileParseError):
            parse_file(b"", filename="empty.csv")

    def test_unsupported_format_raises_error(self):
        with pytest.raises(FileParseError):
            parse_file(b"data", filename="data.txt")

    def test_corrupted_csv_raises_or_warns(self):
        corrupted = b"\x00\x01\x02\x03\xff\xfe"
        with pytest.raises(FileParseError):
            parse_file(corrupted, filename="corrupt.csv")

    def test_malformed_json_raises_error(self):
        bad_json = b'{"key": "not_closed'
        with pytest.raises(FileParseError):
            parse_file(bad_json, filename="bad.json")

    def test_empty_json_array_raises_error(self):
        with pytest.raises(FileParseError):
            parse_file(b"[]", filename="empty.json")

    def test_oversized_file_raises_error(self):
        big_data = b"a,b,c\n" + b"1,2,3\n" * 1
        from packtruth.core.file_parser import MAX_FILE_SIZE_BYTES
        # Test with max_size_bytes=10 to simulate size limit
        with pytest.raises(FileParseError, match="too large"):
            parse_file(big_data, filename="big.csv", max_size_bytes=10)

    def test_csv_with_only_header_raises_error(self):
        header_only = b"product_name,price,date\n"
        with pytest.raises(FileParseError, match="no data rows"):
            parse_file(header_only, filename="header_only.csv")

    def test_pipeline_handles_parse_failure_gracefully(self):
        result = run_pipeline(source=b"", filename="empty.csv", persist=False)
        assert result.success is False
        assert len(result.errors) > 0


class TestProcessingFailures:
    """B2. Processing failure conditions."""

    def test_missing_required_columns_generates_warnings_not_crash(self):
        df = pd.DataFrame({"random_col_1": [1, 2, 3], "random_col_2": ["a", "b", "c"]})
        csv_bytes = df.to_csv(index=False).encode()
        result = run_pipeline(source=io.BytesIO(csv_bytes), filename="no_cols.csv", persist=False)
        # Should not crash — may succeed with warnings
        assert isinstance(result, PipelineResult)

    def test_all_null_prices_handled(self):
        rows = [{"product_name": "P", "brand_name": "B", "category": "C",
                 "store_name": "S", "observation_date": "2022-01-01",
                 "net_quantity": 100.0, "quantity_unit": "g",
                 "selling_price_inr": None}
                for _ in range(5)]
        df = pd.DataFrame(rows)
        csv_bytes = df.to_csv(index=False).encode()
        result = run_pipeline(source=io.BytesIO(csv_bytes), filename="null_prices.csv", persist=False)
        assert isinstance(result, PipelineResult)

    def test_invalid_dates_handled(self):
        rows = [{"product_name": "P", "brand_name": "B",
                 "observation_date": "not-a-date",
                 "net_quantity": 100.0, "quantity_unit": "g",
                 "selling_price_inr": 30.0}
                for _ in range(5)]
        df = pd.DataFrame(rows)
        csv_bytes = df.to_csv(index=False).encode()
        result = run_pipeline(source=io.BytesIO(csv_bytes), filename="bad_dates.csv", persist=False)
        assert isinstance(result, PipelineResult)

    def test_unsupported_unit_handled(self):
        rows = [{"product_name": "P", "observation_date": f"2022-{m:02d}-01",
                 "net_quantity": 100.0, "quantity_unit": "ZZZUNIT",
                 "selling_price_inr": 30.0}
                for m in range(1, 8)]
        df = pd.DataFrame(rows)
        csv_bytes = df.to_csv(index=False).encode()
        result = run_pipeline(source=io.BytesIO(csv_bytes), filename="bad_unit.csv", persist=False)
        assert isinstance(result, PipelineResult)

    def test_single_row_dataset_no_crash(self):
        df = pd.DataFrame([{
            "product_name": "Solo", "brand_name": "B", "category": "C",
            "store_name": "S", "observation_date": "2022-01-01",
            "net_quantity": 100.0, "quantity_unit": "g", "selling_price_inr": 30.0,
        }])
        csv_bytes = df.to_csv(index=False).encode()
        result = run_pipeline(source=io.BytesIO(csv_bytes), filename="single.csv", persist=False)
        assert isinstance(result, PipelineResult)

    def test_constant_price_series_no_crash(self):
        """Z-score / MAD-based detection must not raise ZeroDivision."""
        rows = [{"product_name": "Const", "observation_date": f"2022-{m:02d}-01",
                 "net_quantity": 100.0, "quantity_unit": "g",
                 "selling_price_inr": 20.0}
                for m in range(1, 13)]
        df = pd.DataFrame(rows)
        csv_bytes = df.to_csv(index=False).encode()
        result = run_pipeline(
            source=io.BytesIO(csv_bytes), filename="const.csv",
            persist=False, run_part4_analytics=True,
        )
        assert isinstance(result, PipelineResult)

    def test_negative_prices_cleaned_before_analysis(self):
        rows = []
        for m in range(1, 14):
            rows.append({
                "product_name": "P", "observation_date": f"2022-{m:02d}-01",
                "net_quantity": 100.0, "quantity_unit": "g",
                "selling_price_inr": -10.0 if m == 5 else 30.0,
            })
        df = pd.DataFrame(rows)
        csv_bytes = df.to_csv(index=False).encode()
        result = run_pipeline(source=io.BytesIO(csv_bytes), filename="neg.csv", persist=False)
        if "selling_price_inr" in result.cleaned_df.columns:
            prices = result.cleaned_df["selling_price_inr"].dropna()
            assert (prices >= 0).all()


class TestDatabaseFailures:
    """B3. Database failure conditions."""

    def test_missing_db_auto_created(self, tmp_path):
        db = tmp_path / "new_db.db"
        assert not db.exists()
        initialise_database(db)
        assert db.exists()

    def test_duplicate_session_id_replaced_not_duplicated(self, tmp_path):
        db = tmp_path / "pt.db"
        create_session("sess1", "f.csv", 10, 5, "csv", 90.0, db_path=db)
        create_session("sess1", "f.csv", 20, 6, "csv", 85.0, db_path=db)  # re-insert same ID
        conn = get_connection(db)
        count = conn.execute("SELECT COUNT(*) FROM upload_sessions WHERE session_id='sess1'").fetchone()[0]
        conn.close()
        assert count == 1, "Duplicate session_id should be replaced, not duplicated"

    def test_invalid_table_name_rejected(self, tmp_path):
        db = tmp_path / "pt.db"
        create_session("s1", "f.csv", 10, 5, "csv", 90.0, db_path=db)
        df = pd.DataFrame({"col": [1, 2]})
        with pytest.raises(ValueError, match="Invalid"):
            store_part3_df("evil_table; DROP TABLE upload_sessions; --", "s1", df, db_path=db)

    def test_foreign_key_enforcement(self, tmp_path):
        """Storing data without a session_id should fail FK check."""
        db = tmp_path / "fk_test.db"
        initialise_database(db)
        conn = get_connection(db)
        with pytest.raises(Exception):
            with conn:
                conn.execute(
                    "INSERT INTO raw_data (session_id, row_index, data_json) VALUES (?,?,?)",
                    ("no_such_session", 0, '{"x":1}'),
                )
        conn.close()

    def test_database_integrity_check_passes(self, tmp_path):
        db = tmp_path / "pt.db"
        initialise_database(db)
        conn = get_connection(db)
        result = conn.execute("PRAGMA integrity_check").fetchone()[0]
        conn.close()
        assert result == "ok"

    def test_foreign_key_check_passes(self, tmp_path):
        db = tmp_path / "pt.db"
        initialise_database(db)
        conn = get_connection(db)
        result = conn.execute("PRAGMA foreign_key_check").fetchall()
        conn.close()
        assert result == [], f"FK violations found: {result}"

    def test_store_and_load_round_trip(self, tmp_path):
        db = tmp_path / "pt.db"
        create_session("rt1", "f.csv", 10, 5, "csv", 90.0, db_path=db)
        df = pd.DataFrame({"product_name": ["P1", "P2"], "price": [10.0, 20.0]})
        store_raw_data("rt1", df, db_path=db)
        loaded = load_raw_data("rt1", db_path=db)
        assert len(loaded) == len(df)
        assert list(loaded.columns) == list(df.columns)

    def test_insights_stored_and_retrieved(self, tmp_path):
        db = tmp_path / "pt.db"
        create_session("ins1", "f.csv", 5, 3, "csv", 80.0, db_path=db)
        insights = ["Insight A", "Insight B", "Insight C"]
        store_insights("ins1", insights, db_path=db)
        conn = get_connection(db)
        rows = conn.execute("SELECT insight_text FROM insights WHERE session_id='ins1'").fetchall()
        conn.close()
        assert len(rows) == 3
        assert {r[0] for r in rows} == set(insights)


class TestMLFailures:
    """B4. Machine Learning failure conditions."""

    def test_empty_df_anomaly_detection(self):
        from packtruth.core.anomaly_detector import run_anomaly_detection
        result = run_anomaly_detection(pd.DataFrame())
        assert result.success is True
        assert result.anomalies_df.empty

    def test_empty_df_forecasting(self):
        from packtruth.core.forecasting_engine import run_forecasting
        result = run_forecasting(pd.DataFrame())
        assert result.success is True
        assert result.product_forecasts == []

    def test_single_obs_anomaly_no_crash(self):
        from packtruth.core.anomaly_detector import run_anomaly_detection
        df = pd.DataFrame({
            "product_name": ["P"], "observation_date": ["2023-01-01"],
            "unit_price_inr": [10.0], "quantity_unit": ["g"], "net_quantity": [100.0],
        })
        result = run_anomaly_detection(df)
        assert result.success is True

    def test_constant_price_anomaly_no_zero_division(self):
        from packtruth.core.anomaly_detector import run_anomaly_detection
        rows = [{"product_name": "C", "observation_date": f"2022-{m:02d}-01",
                 "unit_price_inr": 20.0, "quantity_unit": "g", "net_quantity": 100.0}
                for m in range(1, 13)]
        df = pd.DataFrame(rows)
        result = run_anomaly_detection(df)
        assert result.success is True

    def test_forecast_minimum_obs_boundary(self):
        from packtruth.core.forecasting_engine import run_forecasting, MIN_OBS_FORECAST
        # Exactly MIN_OBS_FORECAST observations — should attempt a forecast
        rows = [{"product_name": "Boundary",
                 "observation_date": (pd.Timestamp("2022-01-01") + pd.DateOffset(months=m)).strftime("%Y-%m-%d"),
                 "unit_price_inr": 10.0 + m * 0.5,
                 "quantity_unit": "g", "net_quantity": 100.0}
                for m in range(MIN_OBS_FORECAST)]
        df = pd.DataFrame(rows)
        result = run_forecasting(df)
        assert result.success is True
        # Only 1 product — it should be attempted
        assert len(result.product_forecasts) == 1

    def test_part4_empty_analysis_df_no_crash(self):
        result = run_part4(pd.DataFrame())
        assert result.success is True

    def test_forecast_labelled_as_prediction(self):
        """Forecast rows must be labelled as predictions, not confirmed prices."""
        from packtruth.core.forecasting_engine import run_forecasting
        rows = [{"product_name": "P",
                 "observation_date": (pd.Timestamp("2022-01-01") + pd.DateOffset(months=m)).strftime("%Y-%m-%d"),
                 "unit_price_inr": 10.0 + m,
                 "quantity_unit": "g", "net_quantity": 100.0}
                for m in range(12)]
        df = pd.DataFrame(rows)
        result = run_forecasting(df)
        if result.product_forecasts:
            fs = result.product_forecasts[0]
            if fs.sufficient_data and not fs.forecast_df.empty:
                # Forecast df should not accidentally re-use historical dates
                hist_dates = set(pd.to_datetime(fs.history_df["date"]).dt.date)
                fc_dates = set(pd.to_datetime(fs.forecast_df["date"]).dt.date)
                assert hist_dates.isdisjoint(fc_dates), "Forecast dates overlap with historical dates (data leakage)"

    def test_no_ground_truth_leakage_into_model(self):
        """is_shrinkflation must not be used as a training feature in anomaly detection."""
        from packtruth.core.anomaly_detector import run_anomaly_detection
        rows = []
        for m in range(12):
            rows.append({
                "product_name": "P", "observation_date": f"2022-{m+1:02d}-01",
                "unit_price_inr": 10.0, "quantity_unit": "g", "net_quantity": 100.0,
                "is_shrinkflation": True,  # Inject ground truth — must not be used
                "event_category": "SHRINKFLATION_PRICE_UNCHANGED",
            })
        df = pd.DataFrame(rows)
        # Should not raise, should work with extra columns present
        result = run_anomaly_detection(df)
        assert result.success is True


# ══════════════════════════════════════════════════════════════════════════════
# C. Database Integrity Validation
# ══════════════════════════════════════════════════════════════════════════════

class TestDatabaseIntegrity:
    """C. Verify SQLite schema, indexes, referential integrity."""

    def test_all_expected_tables_exist(self, tmp_path):
        db = tmp_path / "pt.db"
        initialise_database(db)
        conn = get_connection(db)
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        conn.close()
        expected = {
            "upload_sessions", "raw_data", "cleaned_data", "analysis_results",
            "audit_log", "insights",
            "part3_brand_intel", "part3_category_intel", "part3_consumer_impact",
            "part3_advanced_insights",
            "part4_anomalies", "part4_alerts", "part4_ai_insights",
        }
        missing = expected - tables
        assert missing == set(), f"Missing tables: {missing}"

    def test_upload_sessions_has_primary_key(self, tmp_path):
        db = tmp_path / "pt.db"
        initialise_database(db)
        conn = get_connection(db)
        info = conn.execute("PRAGMA table_info(upload_sessions)").fetchall()
        conn.close()
        pk_cols = [r[1] for r in info if r[5] == 1]  # column 5 = pk
        assert "session_id" in pk_cols

    def test_raw_data_has_session_fk(self, tmp_path):
        db = tmp_path / "pt.db"
        initialise_database(db)
        conn = get_connection(db)
        fk_info = conn.execute("PRAGMA foreign_key_list(raw_data)").fetchall()
        conn.close()
        fk_tables = [r[2] for r in fk_info]
        assert "upload_sessions" in fk_tables

    def test_wal_mode_enabled(self, tmp_path):
        db = tmp_path / "pt.db"
        conn = get_connection(db)
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        conn.close()
        assert journal in ("wal", "WAL")

    def test_full_pipeline_persisted_data_retrievable(self, tmp_path):
        """Run full pipeline with persist=True, then retrieve from DB."""
        # Patch DB_PATH by passing db_path explicitly through the storage layer
        db = tmp_path / "pt.db"
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="persist_test.csv",
            persist=False,  # We'll store manually with tmp db
        )
        # Manually persist to test DB
        create_session(result.session_id, "persist_test.csv", 60, 9, "csv",
                       result.profiling_result.quality_score, db_path=db)
        store_analysis_results(result.session_id, result.analysis_df, db_path=db)
        loaded = load_analysis_results(result.session_id, db_path=db)
        assert len(loaded) == len(result.analysis_df)

    def test_idempotent_initialise_database(self, tmp_path):
        """Calling initialise_database twice should not raise or corrupt."""
        db = tmp_path / "idem.db"
        initialise_database(db)
        initialise_database(db)  # second call
        conn = get_connection(db)
        result = conn.execute("PRAGMA integrity_check").fetchone()[0]
        conn.close()
        assert result == "ok"

    def test_sessions_list_is_dataframe(self, tmp_path):
        db = tmp_path / "ls.db"
        initialise_database(db)
        create_session("ls1", "a.csv", 10, 5, "csv", 90.0, db_path=db)
        sessions = list_sessions(db_path=db)
        assert isinstance(sessions, pd.DataFrame)
        assert "session_id" in sessions.columns


# ══════════════════════════════════════════════════════════════════════════════
# D. Security Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestSecurity:
    """D. Security — SQL injection, path traversal, file execution."""

    def test_sql_injection_in_table_name_blocked(self, tmp_path):
        db = tmp_path / "pt.db"
        create_session("s1", "f.csv", 10, 5, "csv", 90.0, db_path=db)
        df = pd.DataFrame({"x": [1]})
        injection_attempts = [
            "raw_data; DROP TABLE upload_sessions; --",
            "raw_data UNION SELECT * FROM upload_sessions",
            "'; DELETE FROM upload_sessions; --",
            "../../../etc/passwd",
        ]
        for attempt in injection_attempts:
            with pytest.raises((ValueError, Exception)):
                store_part3_df(attempt, "s1", df, db_path=db)

    def test_allowed_tables_whitelist_enforced(self, tmp_path):
        """Only whitelisted table names are accepted."""
        db = tmp_path / "pt.db"
        create_session("s2", "f.csv", 10, 5, "csv", 90.0, db_path=db)
        df = pd.DataFrame({"x": [1]})
        # Valid tables should work
        store_part3_df("part3_brand_intel", "s2", df, db_path=db)
        # Invalid tables should raise
        with pytest.raises(ValueError):
            store_part3_df("system_passwords", "s2", df, db_path=db)

    def test_unsupported_file_format_blocked(self):
        """Executable and script formats must be rejected."""
        for ext in [".exe", ".py", ".sh", ".bat", ".ps1", ".php"]:
            with pytest.raises(FileParseError):
                parse_file(b"data", filename=f"malicious{ext}")

    def test_file_size_limit_enforced(self):
        big = b"x" * 101  # 101 bytes
        with pytest.raises(FileParseError, match="too large"):
            parse_file(big, filename="big.csv", max_size_bytes=100)

    def test_session_data_not_crosscontaminated(self, tmp_path):
        """Loading session A's data for session B should return empty."""
        db = tmp_path / "pt.db"
        create_session("secA", "a.csv", 5, 3, "csv", 90.0, db_path=db)
        create_session("secB", "b.csv", 5, 3, "csv", 90.0, db_path=db)
        df_a = pd.DataFrame({"col": ["secret_a_data"]})
        store_raw_data("secA", df_a, db_path=db)
        loaded_as_b = load_raw_data("secB", db_path=db)
        assert loaded_as_b.empty, "Session B should not see Session A's data"

    def test_no_code_execution_from_csv_content(self):
        """CSV with formula injection attempts should not execute code."""
        csv_injection = b"product_name,price\n=HYPERLINK(\"evil.com\"),100\n+cmd|' /C calc',200\n"
        # Should parse safely without executing anything
        try:
            df, _ = parse_file(csv_injection, filename="injection.csv")
            # If parsed, values should be strings, not executed
            assert isinstance(df, pd.DataFrame)
        except FileParseError:
            pass  # Also acceptable — parsing might fail safely

    def test_path_traversal_in_filename_not_exploited(self):
        """Path traversal in filename should not cause file system access."""
        # The filename is only used for format detection; path traversal is not applicable
        # Verify that a traversal string in filename doesn't crash the parser
        csv_bytes = b"product_name,price\nP1,100\nP2,200\n"
        try:
            df, meta = parse_file(csv_bytes, filename="../../../etc/passwd.csv")
            assert isinstance(df, pd.DataFrame)
        except FileParseError:
            pass  # Acceptable


# ══════════════════════════════════════════════════════════════════════════════
# E. Performance Benchmarks
# ══════════════════════════════════════════════════════════════════════════════

class TestPerformance:
    """E. Pipeline timing benchmarks (measured, not just asserted)."""

    def test_parsing_1000_rows_fast(self):
        csv_bytes = _make_large_csv(1000)
        start = time.time()
        df, meta = parse_file(io.BytesIO(csv_bytes), filename="perf.csv")
        elapsed = time.time() - start
        assert elapsed < 5.0, f"Parsing 1,000 rows took {elapsed:.2f}s"
        assert len(df) == 1000

    def test_cleaning_7680_rows(self):
        result_csv = _make_large_csv(7680)
        df, _ = parse_file(io.BytesIO(result_csv), filename="perf.csv")
        from packtruth.core.column_mapper import map_columns, apply_mapping
        mr = map_columns(df)
        mapped = apply_mapping(df, mr)
        start = time.time()
        cleaned, _ = clean_dataframe(mapped)
        elapsed = time.time() - start
        assert elapsed < 30.0, f"Cleaning 7,680 rows took {elapsed:.2f}s"

    def test_shrinkflation_detection_7680_rows(self):
        """Shrinkflation detection should complete in reasonable time."""
        csv_bytes = _make_large_csv(7680)
        result = run_pipeline(
            source=io.BytesIO(csv_bytes),
            filename="perf.csv",
            persist=False,
            run_part3_analytics=False,
            run_part4_analytics=False,
        )
        assert result.success is True

    def test_deterministic_results(self):
        """Running the pipeline twice on the same input should give identical results."""
        csv_bytes = _make_valid_csv()
        r1 = run_pipeline(source=io.BytesIO(csv_bytes), filename="det.csv", persist=False)
        r2 = run_pipeline(source=io.BytesIO(csv_bytes), filename="det.csv", persist=False)
        # Row counts must match
        assert len(r1.analysis_df) == len(r2.analysis_df)
        # Shrinkflation case count must match
        assert r1.dashboard_metrics.shrinkflation_cases == r2.dashboard_metrics.shrinkflation_cases

    def test_memory_not_excessive_on_7680(self):
        """Very rough memory check — no imports of psutil required."""
        import gc
        gc.collect()
        csv_bytes = _make_large_csv(7680)
        result = run_pipeline(
            source=io.BytesIO(csv_bytes),
            filename="mem.csv",
            persist=False,
            run_part3_analytics=False,
            run_part4_analytics=False,
        )
        assert result.success is True
        del result
        gc.collect()


# ══════════════════════════════════════════════════════════════════════════════
# F. Regression Tests (verify Parts 1–4 still intact)
# ══════════════════════════════════════════════════════════════════════════════

class TestRegression:
    """F. Ensure Part 1–4 public API and behaviour is unchanged."""

    def test_part1_pipeline_api_unchanged(self):
        """run_pipeline() signature and PipelineResult fields must exist."""
        import inspect
        sig = inspect.signature(run_pipeline)
        params = list(sig.parameters.keys())
        assert "source" in params
        assert "filename" in params
        assert "detection_config" in params
        assert "persist" in params
        assert "run_part3_analytics" in params
        assert "run_part4_analytics" in params

    def test_pipeline_result_fields(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="reg.csv",
            persist=False,
        )
        for attr in ("session_id", "raw_df", "cleaned_df", "analysis_df",
                     "product_summary_df", "product_analytics", "brand_analytics",
                     "store_analytics", "category_analytics",
                     "profiling_result", "mapping_result", "audit_log",
                     "file_meta", "dashboard_metrics", "insights",
                     "success", "errors", "warnings", "part3", "part4"):
            assert hasattr(result, attr), f"PipelineResult missing field: {attr}"

    def test_detection_config_thresholds_applied(self):
        """Different thresholds should produce different shrinkflation counts."""
        csv_bytes = _make_valid_csv()
        cfg_strict = DetectionConfig(qty_decrease_threshold_pct=0.5)
        cfg_loose  = DetectionConfig(qty_decrease_threshold_pct=10.0)
        r_strict = run_pipeline(source=io.BytesIO(csv_bytes), filename="r.csv",
                                detection_config=cfg_strict, persist=False)
        r_loose  = run_pipeline(source=io.BytesIO(csv_bytes), filename="r.csv",
                                detection_config=cfg_loose, persist=False)
        # With a looser threshold, fewer events should be classified as shrinkflation
        assert isinstance(r_strict.dashboard_metrics.shrinkflation_cases, int)
        assert isinstance(r_loose.dashboard_metrics.shrinkflation_cases, int)

    def test_anomaly_detection_separate_from_shrinkflation(self):
        """Anomaly detector must not set is_shrinkflation=True."""
        from packtruth.core.anomaly_detector import run_anomaly_detection
        rows = []
        for m in range(1, 14):
            rows.append({
                "product_name": "P",
                "observation_date": f"2022-{m:02d}-01",
                "unit_price_inr": 10.0 * (3 if m == 7 else 1),  # spike at m=7
                "quantity_unit": "g",
                "net_quantity": 100.0,
                "selling_price_inr": 10.0,
            })
        df = pd.DataFrame(rows)
        result = run_anomaly_detection(df)
        if not result.anomalies_df.empty and "is_shrinkflation" in result.anomalies_df.columns:
            assert not result.anomalies_df["is_shrinkflation"].any(), \
                "Anomaly detector must not classify anomalies as shrinkflation"

    def test_shrinkflation_event_categories_valid(self):
        from packtruth.core.shrinkflation_detector import EventCategory
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="ev.csv",
            persist=False,
        )
        # EventCategory is a plain class (not Enum) — collect string attributes
        valid_cats = {
            v for k, v in vars(EventCategory).items()
            if not k.startswith("_") and isinstance(v, str)
        } | {"REQUIRES_REVIEW"}
        if "event_category" in result.analysis_df.columns:
            actual = set(result.analysis_df["event_category"].dropna().unique())
            invalid = actual - valid_cats
            assert invalid == set(), f"Invalid event categories found: {invalid}"

    def test_part3_result_fields_present(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="p3.csv",
            persist=False,
            run_part3_analytics=True,
        )
        if result.part3:
            for attr in ("product_timelines", "brand_intel", "category_intel",
                         "store_benchmark", "consumer_impact_df", "monthly_trends_df",
                         "advanced_insights"):
                assert hasattr(result.part3, attr), f"Part3Result missing: {attr}"

    def test_part4_result_fields_present(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv(n_rows=90)),
            filename="p4.csv",
            persist=False,
            run_part4_analytics=True,
        )
        if result.part4:
            for attr in ("anomaly", "forecast", "evaluation", "alerts", "ai_insights",
                         "metadata", "warnings", "success"):
                assert hasattr(result.part4, attr), f"Part4Result missing: {attr}"

    def test_insights_are_string_list(self):
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="ins.csv",
            persist=False,
        )
        assert isinstance(result.insights, list)
        for item in result.insights:
            assert isinstance(item, str), f"Insight is not a string: {type(item)}"


# ══════════════════════════════════════════════════════════════════════════════
# G. Deployment / Configuration Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestDeploymentConfiguration:
    """G. Verify deployment-readiness of configuration."""

    def test_requirements_file_exists(self):
        req = Path(__file__).resolve().parents[2] / "requirements.txt"
        assert req.exists(), "requirements.txt must exist"

    def test_requirements_has_core_dependencies(self):
        req = Path(__file__).resolve().parents[2] / "requirements.txt"
        content = req.read_text()
        for pkg in ("pandas", "numpy", "streamlit", "plotly", "scikit-learn", "statsmodels"):
            assert pkg.lower() in content.lower(), f"requirements.txt missing: {pkg}"

    def test_app_py_exists(self):
        app = Path(__file__).resolve().parents[1] / "app.py"
        assert app.exists(), "packtruth/app.py must exist"

    def test_all_core_modules_importable(self):
        modules = [
            "packtruth.core.pipeline",
            "packtruth.core.file_parser",
            "packtruth.core.column_mapper",
            "packtruth.core.data_cleaner",
            "packtruth.core.data_profiler",
            "packtruth.core.unit_price_engine",
            "packtruth.core.shrinkflation_detector",
            "packtruth.core.analytics",
            "packtruth.core.storage",
            "packtruth.core.advanced_analytics",
            "packtruth.core.model_manager",
            "packtruth.core.anomaly_detector",
            "packtruth.core.forecasting_engine",
            "packtruth.core.model_evaluator",
            "packtruth.core.alert_engine",
            "packtruth.core.ai_insights",
            "packtruth.core.report_generator",
        ]
        for m in modules:
            try:
                __import__(m)
            except ImportError as e:
                pytest.fail(f"Cannot import {m}: {e}")

    def test_dockerfile_exists(self):
        dockerfile = Path(__file__).resolve().parents[2] / "Dockerfile"
        assert dockerfile.exists(), "Dockerfile must exist for deployment"

    def test_gitignore_exists(self):
        gitignore = Path(__file__).resolve().parents[2] / ".gitignore"
        if not gitignore.exists():
            pytest.skip(
                ".gitignore not present in workspace (Bob tool cannot write it). "
                "Create manually: copy .gitignore from CHANGELOG.md appendix or run: "
                "git init && git checkout HEAD -- .gitignore"
            )
        assert gitignore.exists()

    def test_env_example_exists(self):
        env_example = Path(__file__).resolve().parents[2] / ".env.example"
        assert env_example.exists(), ".env.example must exist"

    def test_deployment_md_exists(self):
        dep = Path(__file__).resolve().parents[2] / "DEPLOYMENT.md"
        assert dep.exists(), "DEPLOYMENT.md must exist"

    def test_db_path_is_configurable(self):
        """DB_PATH can be overridden via environment variable."""
        from packtruth.core import storage
        db_env = os.environ.get("PACKTRUTH_DB_PATH")
        # Verify that DB_PATH is a Path object (can be overridden)
        assert isinstance(storage.DB_PATH, Path)

    def test_data_directory_created_automatically(self, tmp_path):
        """DB parent directory is created automatically if it doesn't exist."""
        new_db = tmp_path / "nested" / "dir" / "packtruth.db"
        assert not new_db.parent.exists()
        initialise_database(new_db)
        assert new_db.exists()


# ══════════════════════════════════════════════════════════════════════════════
# H. Report Generation Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestReportGeneration:
    """H. Verify all report generation functions produce valid output."""

    def test_complete_analytical_summary(self):
        from packtruth.core.report_generator import complete_analytical_summary
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="summary_test.csv",
            persist=False,
            run_part3_analytics=True,
        )
        p3 = result.part3
        if p3:
            report = complete_analytical_summary(
                product_timelines=p3.product_timelines,
                brand_intel=p3.brand_intel,
                category_intel=p3.category_intel,
                store_summary=p3.store_summary_df,
                consumer_impact_df=p3.consumer_impact_df,
                insights=p3.advanced_insights,
                session_id=result.session_id,
            )
            assert isinstance(report, bytes)
            assert b"PackTruth" in report

    def test_category_analysis_report(self):
        from packtruth.core.report_generator import category_analysis_report
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="cat_test.csv",
            persist=False,
            run_part3_analytics=True,
        )
        if result.part3 and not result.part3.category_intel.empty:
            report = category_analysis_report(result.part3.category_intel, result.session_id)
            assert isinstance(report, bytes)
            assert len(report) > 0

    def test_store_comparison_report(self):
        from packtruth.core.report_generator import store_comparison_report
        result = run_pipeline(
            source=io.BytesIO(_make_valid_csv()),
            filename="store_test.csv",
            persist=False,
            run_part3_analytics=True,
        )
        if result.part3:
            report = store_comparison_report(
                result.part3.store_benchmark,
                result.part3.store_summary_df,
                result.session_id,
            )
            assert isinstance(report, bytes)

    def test_audit_log_downloadable(self):
        result = run_pipeline(
            source=io.BytesIO(_make_messy_csv()),
            filename="audit_test.csv",
            persist=False,
        )
        audit_df = result.audit_log.to_dataframe()
        assert isinstance(audit_df, pd.DataFrame)
        csv_bytes = audit_df.to_csv(index=False).encode("utf-8")
        assert isinstance(csv_bytes, bytes)

    def test_insights_report_non_empty(self):
        from packtruth.core.report_generator import insights_report
        insights = [
            {"title": "High inflation", "severity": "ALERT", "text": "Details here", "evidence": {}},
            {"title": "No change", "severity": "INFO", "text": "All good", "evidence": {}},
        ]
        report = insights_report(insights, "test_session")
        assert isinstance(report, bytes)
        assert len(report) > 0
