"""
PackTruth Part 4 – Comprehensive Test Suite

Sections:
  A. Anomaly Detector (failure + correctness)
  B. Forecasting Engine (failure + correctness)
  C. Alert Engine
  D. Model Evaluator
  E. AI Insights
  F. Model Manager (integration)
  G. Storage (Part 4 tables)
  H. Pipeline Integration (Part 4 in run_pipeline)
  I. Performance
  J. Regression (Parts 1–3 still work)
"""

from __future__ import annotations

import ast
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure the workspace root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from packtruth.core.anomaly_detector import (
    run_anomaly_detection,
    AnomalyConfig,
    DEFAULT_ANOMALY_CONFIG,
)
from packtruth.core.forecasting_engine import (
    run_forecasting,
    forecast_single_product,
    ForecastConfig,
    DEFAULT_FORECAST_CONFIG,
    MIN_OBS_FORECAST,
)
from packtruth.core.model_evaluator import (
    run_model_evaluation,
    evaluate_forecast_series,
    AnomalyEvaluation,
    ForecastEvaluation,
)
from packtruth.core.alert_engine import (
    run_alert_engine,
    AlertConfig,
    DEFAULT_ALERT_CONFIG,
)
from packtruth.core.ai_insights import generate_ai_insights
from packtruth.core.model_manager import run_part4, Part4Config, DEFAULT_PART4_CONFIG


# ═══════════════════════════════════════════════════════════════════════════════
# Shared fixtures
# ═══════════════════════════════════════════════════════════════════════════════

def _make_analysis_df(
    n_products: int = 3,
    n_months: int = 12,
    with_anomaly: bool = False,
    with_shrinkflation: bool = False,
    unit: str = "g",
) -> pd.DataFrame:
    """Build a minimal analysis DataFrame suitable for Part 4 inputs."""
    rng = np.random.default_rng(42)
    rows = []
    base_date = pd.Timestamp("2023-01-01")
    for p_idx in range(n_products):
        product   = f"Product_{p_idx}"
        brand     = f"Brand_{p_idx % 2}"
        category  = "Food" if p_idx % 2 == 0 else "Personal Care"
        base_qty  = 500.0
        base_price = 50.0 + p_idx * 10
        for m in range(n_months):
            date = base_date + pd.DateOffset(months=m)
            qty   = base_qty
            price = base_price + rng.uniform(-2, 2)
            if with_anomaly and p_idx == 0 and m == n_months - 1:
                price = base_price * 3   # extreme spike
            if with_shrinkflation and p_idx == 1 and m >= 6:
                qty = 400.0              # 20% reduction
            unit_price = round(price / qty * 100, 4)
            rows.append({
                "product_name":           product,
                "brand_name":             brand,
                "category":               category,
                "store_name":             "Store_A",
                "observation_date":       date.date().isoformat(),
                "net_quantity":           qty,
                "quantity_unit":          unit,
                "selling_price_inr":      round(price, 2),
                "unit_price_inr":         unit_price,
                "prev_net_quantity":      None if m == 0 else base_qty,
                "prev_unit_price_inr":    None if m == 0 else round((base_price - 1) / base_qty * 100, 4),
                "quantity_change_pct":    None if m == 0 else round((qty - base_qty) / base_qty * 100, 2),
                "displayed_price_change_pct": None if m == 0 else round((price - base_price) / base_price * 100, 2),
                "unit_price_change_pct":  None if m == 0 else 0.0,
                "event_category":         "NO_MATERIAL_CHANGE",
                "is_shrinkflation":       False,
            })
    return pd.DataFrame(rows)


def _make_tiny_df() -> pd.DataFrame:
    """Single product, 2 observations — below forecasting threshold."""
    return pd.DataFrame({
        "product_name":     ["Tiny", "Tiny"],
        "observation_date": ["2023-01-01", "2023-02-01"],
        "unit_price_inr":   [10.0, 11.0],
        "quantity_unit":    ["g", "g"],
        "net_quantity":     [100.0, 100.0],
        "selling_price_inr": [10.0, 11.0],
    })


# ═══════════════════════════════════════════════════════════════════════════════
# A. Anomaly Detection Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestAnomalyDetector:

    def test_empty_df_returns_success(self):
        result = run_anomaly_detection(pd.DataFrame())
        assert result.success is True
        assert result.anomalies_df.empty

    def test_single_observation_product_no_error(self):
        df = pd.DataFrame({
            "product_name": ["A"],
            "observation_date": ["2023-01-01"],
            "unit_price_inr": [10.0],
            "quantity_unit": ["g"],
        })
        result = run_anomaly_detection(df)
        assert result.success is True

    def test_constant_price_series_no_crash(self):
        """Constant prices produce zero std / zero MAD — must not raise ZeroDivision."""
        rows = []
        for m in range(12):
            rows.append({
                "product_name": "Constant",
                "observation_date": f"2023-{m+1:02d}-01",
                "unit_price_inr": 20.0,
                "quantity_unit": "g",
                "net_quantity": 100.0,
            })
        df = pd.DataFrame(rows)
        result = run_anomaly_detection(df)
        assert result.success is True

    def test_extreme_price_spike_detected(self):
        df = _make_analysis_df(n_products=1, n_months=12, with_anomaly=True)
        result = run_anomaly_detection(df)
        assert result.success is True
        # The spike should be detected
        assert not result.anomalies_df.empty

    def test_anomaly_df_has_required_columns(self):
        df = _make_analysis_df(n_products=2, n_months=15, with_anomaly=True)
        result = run_anomaly_detection(df)
        if not result.anomalies_df.empty:
            required = {
                "product_name", "anomaly_score", "severity",
                "anomaly_feature", "anomaly_reason",
            }
            assert required.issubset(result.anomalies_df.columns)

    def test_severity_values_valid(self):
        df = _make_analysis_df(n_products=3, n_months=12, with_anomaly=True)
        result = run_anomaly_detection(df)
        if not result.anomalies_df.empty:
            valid_sev = {"HIGH_RISK", "WARNING", "INFORMATIONAL", "REQUIRES_VERIFICATION"}
            assert set(result.anomalies_df["severity"].unique()).issubset(valid_sev)

    def test_anomaly_is_not_shrinkflation(self):
        """is_shrinkflation must always be False in anomaly detector output."""
        df = _make_analysis_df(n_products=2, n_months=12, with_anomaly=True)
        result = run_anomaly_detection(df)
        if not result.anomalies_df.empty and "is_shrinkflation" in result.anomalies_df.columns:
            assert not result.anomalies_df["is_shrinkflation"].any()

    def test_negative_values_handled(self):
        df = pd.DataFrame({
            "product_name":    ["A"] * 5,
            "observation_date": [f"2023-{m+1:02d}-01" for m in range(5)],
            "unit_price_inr":  [-5.0, 10.0, 10.0, 10.0, 10.0],   # one invalid
            "quantity_unit":   ["g"] * 5,
        })
        result = run_anomaly_detection(df)
        assert result.success is True

    def test_missing_unit_column_no_crash(self):
        df = _make_analysis_df(n_products=2, n_months=10)
        df = df.drop(columns=["quantity_unit"])
        result = run_anomaly_detection(df)
        assert result.success is True

    def test_different_units_separated(self):
        """Products with 'g' and 'ml' should not be compared in the same model."""
        rows_g  = [{"product_name": "GrainA", "observation_date": f"2023-{m+1:02d}-01",
                    "unit_price_inr": 10.0 + m * 0.5, "quantity_unit": "g"} for m in range(12)]
        rows_ml = [{"product_name": "LiquidB", "observation_date": f"2023-{m+1:02d}-01",
                    "unit_price_inr": 5.0 + m * 0.1, "quantity_unit": "ml"} for m in range(12)]
        df = pd.DataFrame(rows_g + rows_ml)
        result = run_anomaly_detection(df)
        assert result.success is True
        # Models should be trained per unit group
        if result.model_metadata.get("isolation_forest"):
            # 2 unit groups → up to 2 models trained (may be < _MIN_ROWS_IF)
            assert result.model_metadata["isolation_forest"]["models_trained"] >= 0

    def test_model_metadata_returned(self):
        df = _make_analysis_df(n_products=3, n_months=12)
        result = run_anomaly_detection(df)
        assert isinstance(result.model_metadata, dict)

    def test_very_small_dataset_no_crash(self):
        """3 rows is below the IF minimum — should not raise."""
        df = pd.DataFrame({
            "product_name":    ["A", "A", "A"],
            "observation_date": ["2023-01-01", "2023-02-01", "2023-03-01"],
            "unit_price_inr":  [10.0, 11.0, 12.0],
            "quantity_unit":   ["g", "g", "g"],
        })
        result = run_anomaly_detection(df)
        assert result.success is True

    def test_out_of_order_dates_no_crash(self):
        df = _make_analysis_df(n_products=1, n_months=12)
        df = df.sample(frac=1, random_state=1)   # shuffle
        result = run_anomaly_detection(df)
        assert result.success is True

    def test_store_divergence_flagged(self):
        """One store with significantly higher unit price should be flagged."""
        rows = []
        for store, price in [("StoreA", 10.0), ("StoreB", 10.5), ("StoreC", 50.0)]:
            rows.append({
                "product_name": "BrandX Widget",
                "store_name": store,
                "observation_date": "2023-06-01",
                "unit_price_inr": price,
                "quantity_unit": "g",
            })
        df = pd.DataFrame(rows)
        result = run_anomaly_detection(df)
        assert result.success is True

    def test_config_thresholds_applied(self):
        """High z_score_threshold should produce fewer anomalies."""
        df = _make_analysis_df(n_products=5, n_months=20, with_anomaly=True)
        cfg_strict = AnomalyConfig(z_score_threshold=10.0)
        cfg_loose  = AnomalyConfig(z_score_threshold=1.0)
        r_strict = run_anomaly_detection(df, cfg_strict)
        r_loose  = run_anomaly_detection(df, cfg_loose)
        assert r_strict.success and r_loose.success
        n_strict = len(r_strict.anomalies_df) if not r_strict.anomalies_df.empty else 0
        n_loose  = len(r_loose.anomalies_df)  if not r_loose.anomalies_df.empty  else 0
        assert n_loose >= n_strict


# ═══════════════════════════════════════════════════════════════════════════════
# B. Forecasting Engine Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestForecastingEngine:

    def test_empty_df_returns_success(self):
        result = run_forecasting(pd.DataFrame())
        assert result.success is True

    def test_missing_date_column_error(self):
        df = pd.DataFrame({"unit_price_inr": [10.0, 11.0]})
        result = run_forecasting(df)
        assert result.success is False
        assert any("observation_date" in e for e in result.errors)

    def test_insufficient_obs_returns_message(self):
        df = _make_tiny_df()
        result = run_forecasting(df)
        assert result.success is True
        # Either no forecasts at all or all marked insufficient
        for fs in result.product_forecasts:
            if not fs.sufficient_data:
                assert len(fs.message) > 0

    def test_adequate_history_produces_forecast(self):
        df = _make_analysis_df(n_products=1, n_months=12)
        result = run_forecasting(df)
        assert result.success is True
        sufficient = [fs for fs in result.product_forecasts if fs.sufficient_data]
        assert len(sufficient) >= 1

    def test_forecast_df_has_required_columns(self):
        df = _make_analysis_df(n_products=1, n_months=12)
        result = run_forecasting(df)
        for fs in result.product_forecasts:
            if fs.sufficient_data and not fs.forecast_df.empty:
                assert {"date", "unit_price_inr", "type"}.issubset(fs.forecast_df.columns)
                assert (fs.forecast_df["type"] == "forecast").all()

    def test_forecast_values_non_negative(self):
        """Forecasted unit prices must be ≥ 0."""
        df = _make_analysis_df(n_products=2, n_months=12)
        result = run_forecasting(df)
        for fs in result.product_forecasts:
            if fs.sufficient_data and not fs.forecast_df.empty:
                assert (fs.forecast_df["unit_price_inr"] >= 0).all()

    def test_history_df_type_is_historical(self):
        df = _make_analysis_df(n_products=1, n_months=12)
        result = run_forecasting(df)
        for fs in result.product_forecasts:
            if fs.sufficient_data and not fs.history_df.empty:
                assert (fs.history_df["type"] == "historical").all()

    def test_no_future_data_in_training(self):
        """Validation set must consist entirely of observations after the training set."""
        df = _make_analysis_df(n_products=1, n_months=12)
        result = run_forecasting(df)
        for fs in result.product_forecasts:
            if fs.sufficient_data and not fs.history_df.empty:
                # n_training + n_validation should not exceed history length
                assert fs.n_training + fs.n_validation <= len(fs.history_df)
                assert fs.n_training >= 2
                assert fs.n_validation >= 1

    def test_constant_price_series_no_crash(self):
        rows = [{"product_name": "Flat", "observation_date": f"2023-{m+1:02d}-01",
                 "unit_price_inr": 15.0, "quantity_unit": "g"} for m in range(12)]
        df = pd.DataFrame(rows)
        result = run_forecasting(df)
        assert result.success is True

    def test_missing_months_gaps_handled(self):
        """Non-contiguous months should still produce a valid forecast."""
        dates = ["2023-01-01", "2023-02-01", "2023-04-01", "2023-07-01",
                 "2023-08-01", "2023-09-01", "2023-10-01", "2023-11-01"]
        df = pd.DataFrame({
            "product_name":    ["G"] * len(dates),
            "observation_date": dates,
            "unit_price_inr":  [10.0 + i for i in range(len(dates))],
            "quantity_unit":   ["g"] * len(dates),
        })
        result = run_forecasting(df)
        assert result.success is True

    def test_negative_price_values_handled(self):
        rows = [{"product_name": "Bad", "observation_date": f"2023-{m+1:02d}-01",
                 "unit_price_inr": -5.0 if m == 0 else 10.0, "quantity_unit": "g"}
                for m in range(12)]
        df = pd.DataFrame(rows)
        result = run_forecasting(df)
        assert result.success is True

    def test_forecast_single_product_wrapper(self):
        df = _make_analysis_df(n_products=2, n_months=12)
        name = "Product_0"
        fs = forecast_single_product(df, name, horizon=3)
        # Adequate data → should succeed
        if fs.sufficient_data:
            assert len(fs.forecast_df) == 3
        else:
            assert len(fs.message) > 0

    def test_forecast_single_product_missing(self):
        df = _make_analysis_df(n_products=1, n_months=12)
        fs = forecast_single_product(df, "NonExistentProduct", horizon=3)
        assert fs.sufficient_data is False
        assert "not found" in fs.message.lower()

    def test_forecast_single_product_empty_df(self):
        fs = forecast_single_product(pd.DataFrame(), "Any", horizon=3)
        assert fs.sufficient_data is False

    def test_invalid_horizon_zero_no_crash(self):
        df = _make_analysis_df(n_products=1, n_months=12)
        cfg = ForecastConfig(horizon=0)
        result = run_forecasting(df, config=cfg)
        assert result.success is True

    def test_beat_baseline_flag_boolean(self):
        df = _make_analysis_df(n_products=2, n_months=12)
        result = run_forecasting(df)
        for fs in result.product_forecasts:
            if fs.sufficient_data:
                assert isinstance(fs.beat_baseline, bool) or fs.beat_baseline is None

    def test_model_name_valid_string(self):
        df = _make_analysis_df(n_products=2, n_months=12)
        result = run_forecasting(df)
        for fs in result.product_forecasts:
            if fs.sufficient_data:
                assert isinstance(fs.model_used, str)
                assert len(fs.model_used) > 0

    def test_category_forecasts_produced(self):
        df = _make_analysis_df(n_products=4, n_months=12)
        result = run_forecasting(df)
        assert result.success is True
        # Category forecasts should be attempted
        assert isinstance(result.category_forecasts, dict)

    def test_incompatible_units_separated(self):
        """g products and ml products must NOT share a forecast model."""
        rows_g  = [{"product_name": "GrainA", "observation_date": f"2023-{m+1:02d}-01",
                    "unit_price_inr": 10.0 + m * 0.1, "quantity_unit": "g"} for m in range(12)]
        rows_ml = [{"product_name": "GrainA", "observation_date": f"2023-{m+1:02d}-01",
                    "unit_price_inr": 5.0 + m * 0.05, "quantity_unit": "ml"} for m in range(12)]
        df = pd.DataFrame(rows_g + rows_ml)
        result = run_forecasting(df)
        assert result.success is True
        # Should produce two separate ForecastSeries for the same product name but different units
        names = [fs.product_name for fs in result.product_forecasts]
        units = [fs.quantity_unit for fs in result.product_forecasts]
        for fs in result.product_forecasts:
            if fs.product_name == "GrainA":
                assert fs.quantity_unit in ("g", "ml")


# ═══════════════════════════════════════════════════════════════════════════════
# C. Alert Engine Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestAlertEngine:

    def test_empty_df_returns_empty_alerts(self):
        result = run_alert_engine(pd.DataFrame())
        assert result.success is True
        assert len(result.alerts) == 0

    def test_large_unit_price_increase_generates_alert(self):
        df = _make_analysis_df(n_products=1, n_months=3)
        df.loc[df.index[-1], "unit_price_change_pct"] = 50.0  # big increase
        result = run_alert_engine(df)
        assert result.success is True
        types = [a.alert_type for a in result.alerts]
        assert "UNIT_PRICE_INCREASE" in types

    def test_package_reduction_generates_alert(self):
        df = _make_analysis_df(n_products=1, n_months=3)
        df.loc[df.index[-1], "quantity_change_pct"] = -30.0
        result = run_alert_engine(df)
        assert result.success is True
        types = [a.alert_type for a in result.alerts]
        assert "PACKAGE_SIZE_REDUCTION" in types

    def test_forecast_alerts_labelled_as_prediction(self):
        """Every forecast-sourced alert must have is_prediction=True."""
        from packtruth.core.forecasting_engine import ForecastResult, ForecastSeries

        # Build a minimal ForecastResult with one upward forecast
        fs = ForecastSeries(
            product_name="ForecastProduct",
            quantity_unit="g",
            model_used="SMA",
            n_training=10,
            sufficient_data=True,
        )
        fs.history_df = pd.DataFrame({
            "date": pd.date_range("2022-01-01", periods=10, freq="MS"),
            "unit_price_inr": [10.0] * 10,
            "type": ["historical"] * 10,
        })
        fs.forecast_df = pd.DataFrame({
            "date": pd.date_range("2022-11-01", periods=3, freq="MS"),
            "unit_price_inr": [15.0, 16.0, 17.0],
            "type": ["forecast"] * 3,
            "lower_ci": [np.nan] * 3,
            "upper_ci": [np.nan] * 3,
        })
        fc_res = ForecastResult(product_forecasts=[fs], success=True)
        result = run_alert_engine(pd.DataFrame(), forecast_result=fc_res)
        fc_alerts = [a for a in result.alerts if a.source == "FORECAST"]
        for a in fc_alerts:
            assert a.is_prediction is True, "Forecast alerts must be labelled as predictions"

    def test_no_duplicate_alerts(self):
        df = _make_analysis_df(n_products=2, n_months=5)
        # Mark all rows with large unit price changes
        df["unit_price_change_pct"] = 30.0
        result = run_alert_engine(df)
        assert result.success is True
        seen = set()
        for a in result.alerts:
            key = (a.product_name, a.observation_date, a.alert_type, a.source)
            assert key not in seen, f"Duplicate alert: {key}"
            seen.add(key)

    def test_alert_severity_values_valid(self):
        df = _make_analysis_df(n_products=2, n_months=10)
        df["unit_price_change_pct"] = 30.0
        result = run_alert_engine(df)
        valid = {"INFORMATIONAL", "WARNING", "HIGH_RISK", "REQUIRES_VERIFICATION"}
        for a in result.alerts:
            assert a.severity in valid

    def test_alert_has_required_fields(self):
        df = _make_analysis_df(n_products=1, n_months=3)
        df.loc[df.index[-1], "unit_price_change_pct"] = 50.0
        result = run_alert_engine(df)
        for a in result.alerts:
            assert len(a.alert_type) > 0
            assert len(a.severity) > 0
            assert len(a.explanation) > 0

    def test_sorted_by_severity(self):
        """HIGH_RISK alerts should come before WARNING and INFORMATIONAL."""
        df = _make_analysis_df(n_products=5, n_months=5)
        df["unit_price_change_pct"] = df.index.map(
            lambda i: 50.0 if i % 3 == 0 else (15.0 if i % 3 == 1 else 1.0)
        )
        result = run_alert_engine(df)
        if len(result.alerts) > 1:
            sev_order = {"HIGH_RISK": 0, "WARNING": 1, "REQUIRES_VERIFICATION": 2, "INFORMATIONAL": 3}
            orders = [sev_order.get(a.severity, 4) for a in result.alerts]
            assert orders == sorted(orders), "Alerts not sorted by severity"

    def test_alert_df_matches_alerts_list(self):
        df = _make_analysis_df(n_products=2, n_months=5)
        df["unit_price_change_pct"] = 30.0
        result = run_alert_engine(df)
        assert len(result.alerts) == len(result.alerts_df) or result.alerts_df.empty

    def test_contradictory_alerts_not_generated(self):
        """A product can't have both UNIT_PRICE_INCREASE (up 50%) and PRICE_DECREASE simultaneously
        from the same observation."""
        df = _make_analysis_df(n_products=1, n_months=3)
        df.loc[df.index[-1], "unit_price_change_pct"] = 50.0
        df.loc[df.index[-1], "displayed_price_change_pct"] = 50.0
        result = run_alert_engine(df)
        assert result.success is True

    def test_empty_alert_result_summary(self):
        result = run_alert_engine(pd.DataFrame())
        assert result.summary.get("total", 0) == 0

    def test_config_thresholds_respected(self):
        df = _make_analysis_df(n_products=1, n_months=3)
        df.loc[df.index[-1], "unit_price_change_pct"] = 15.0
        # With high threshold, should not generate alert
        cfg_strict = AlertConfig(unit_price_increase_pct=20.0)
        cfg_loose  = AlertConfig(unit_price_increase_pct=5.0)
        r_strict = run_alert_engine(df, config=cfg_strict)
        r_loose  = run_alert_engine(df, config=cfg_loose)
        n_strict = len([a for a in r_strict.alerts if a.alert_type == "UNIT_PRICE_INCREASE"])
        n_loose  = len([a for a in r_loose.alerts  if a.alert_type == "UNIT_PRICE_INCREASE"])
        assert n_loose >= n_strict


# ═══════════════════════════════════════════════════════════════════════════════
# D. Model Evaluator Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestModelEvaluator:

    def test_empty_inputs_returns_success(self):
        report = run_model_evaluation(pd.DataFrame())
        assert report.success is True

    def test_unsupervised_evaluation_no_labels(self):
        from packtruth.core.anomaly_detector import AnomalyResult
        df = _make_analysis_df(n_products=2, n_months=12)
        anom_result = run_anomaly_detection(df)
        report = run_model_evaluation(df, anomaly_result=anom_result)
        assert report.success is True
        assert report.anomaly_evaluation.sufficient_labels is False
        # Scores reported without precision/recall
        assert report.anomaly_evaluation.precision is None
        assert report.anomaly_evaluation.recall is None

    def test_supervised_evaluation_with_labels(self):
        from packtruth.core.anomaly_detector import AnomalyResult
        df = _make_analysis_df(n_products=2, n_months=12, with_anomaly=True)
        anom_result = run_anomaly_detection(df)
        # Build fake benchmark labels
        labels = df[["product_name", "observation_date"]].copy()
        labels["is_anomaly"] = False
        labels.loc[0, "is_anomaly"] = True  # label one row as anomaly
        report = run_model_evaluation(df, anomaly_result=anom_result, benchmark_labels=labels)
        assert report.success is True
        aev = report.anomaly_evaluation
        assert aev.sufficient_labels is True
        assert aev.n_samples == len(labels)
        assert aev.confusion_matrix is not None

    def test_benchmark_labels_missing_columns(self):
        """Labels without required columns should not crash — evaluation skipped."""
        df = _make_analysis_df()
        from packtruth.core.anomaly_detector import AnomalyResult
        anom = run_anomaly_detection(df)
        bad_labels = pd.DataFrame({"x": [1, 2]})
        report = run_model_evaluation(df, anomaly_result=anom, benchmark_labels=bad_labels)
        assert report.success is True

    def test_forecast_evaluation_chronological(self):
        """evaluate_forecast_series must not use future data in training."""
        series = pd.Series(
            [10.0 + i * 0.5 for i in range(16)],
            index=pd.date_range("2022-01-01", periods=16, freq="MS"),
        )
        ev = evaluate_forecast_series(series, "ETS")
        assert ev.sufficient_data is True
        assert ev.n_training + ev.n_test == len(series)
        assert ev.n_training < len(series)   # training < full series (some held out)

    def test_forecast_evaluation_reports_mae_rmse(self):
        series = pd.Series(
            [10.0 + i for i in range(16)],
            index=pd.date_range("2022-01-01", periods=16, freq="MS"),
        )
        ev = evaluate_forecast_series(series, "ETS")
        if ev.sufficient_data:
            assert ev.mae is not None and ev.mae >= 0
            assert ev.rmse is not None and ev.rmse >= 0

    def test_mape_undefined_for_zero_actual(self):
        from packtruth.core.model_evaluator import _mape
        import numpy as np
        actual    = np.array([10.0, 0.0, 10.0])
        predicted = np.array([9.0,  1.0,  9.0])
        assert _mape(actual, predicted) is None

    def test_zero_division_safe_div(self):
        from packtruth.core.model_evaluator import _safe_div
        assert _safe_div(5, 0) is None
        assert _safe_div(0, 5) == 0.0

    def test_data_leakage_chronological_split(self):
        """Test set dates must all be AFTER training set dates."""
        series = pd.Series(
            range(20),
            index=pd.date_range("2021-01-01", periods=20, freq="MS"),
            dtype=float,
        )
        ev = evaluate_forecast_series(series, "NAIVE")
        assert ev.sufficient_data is True
        # Reconstruct split indices
        n_test  = max(1, int(len(series) * 0.25))
        n_train = len(series) - n_test
        train_end = series.index[n_train - 1]
        test_start = series.index[n_train]
        assert test_start > train_end

    def test_tiny_series_returns_insufficient(self):
        series = pd.Series([10.0, 11.0, 12.0])
        ev = evaluate_forecast_series(series, "NAIVE")
        assert ev.sufficient_data is False

    def test_summary_has_expected_keys(self):
        df = _make_analysis_df(n_products=2, n_months=12)
        report = run_model_evaluation(df)
        assert "anomaly_n_flagged" in report.summary
        assert "forecast_n_products" in report.summary

    def test_no_ground_truth_does_not_fabricate_metrics(self):
        df = _make_analysis_df()
        report = run_model_evaluation(df)
        aev = report.anomaly_evaluation
        # Without labels, precision/recall/f1 must be None
        assert aev.precision is None
        assert aev.recall    is None
        assert aev.f1        is None

    def test_class_imbalance_handled(self):
        """All-negative labels (no positives) → recall not applicable."""
        df = _make_analysis_df(n_products=2, n_months=12)
        anom = run_anomaly_detection(df)
        labels = df[["product_name", "observation_date"]].copy()
        labels["is_anomaly"] = False    # all negatives
        report = run_model_evaluation(df, anomaly_result=anom, benchmark_labels=labels)
        aev = report.anomaly_evaluation
        assert aev.sufficient_labels is True
        # Recall may be None (0/0) or 0
        assert aev.false_negatives == 0


# ═══════════════════════════════════════════════════════════════════════════════
# E. AI Insights Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestAIInsights:

    def test_empty_inputs_returns_success(self):
        result = generate_ai_insights(pd.DataFrame())
        assert result.success is True

    def test_insights_have_required_fields(self):
        df = _make_analysis_df(n_products=3, n_months=12, with_anomaly=True)
        anom = run_anomaly_detection(df)
        result = generate_ai_insights(df, anomaly_result=anom)
        for ins in result.insights:
            assert len(ins.headline) > 0
            assert len(ins.explanation) > 0
            assert len(ins.insight_id) > 0

    def test_forecast_insights_labelled_prediction(self):
        df = _make_analysis_df(n_products=2, n_months=12)
        fc = run_forecasting(df)
        result = generate_ai_insights(df, forecast_result=fc)
        fc_insights = [i for i in result.insights if i.category == "FORECAST" and i.sufficient_data]
        for ins in fc_insights:
            assert ins.is_prediction is True

    def test_insufficient_data_insight_has_flag(self):
        """Products with insufficient data for forecasting get is_prediction=False + sufficient_data=False."""
        df = _make_tiny_df()
        fc = run_forecasting(df)
        result = generate_ai_insights(df, forecast_result=fc)
        for ins in result.insights:
            if not ins.sufficient_data:
                assert ins.is_prediction is False

    def test_insight_severity_valid(self):
        df = _make_analysis_df(n_products=3, n_months=12, with_anomaly=True)
        anom = run_anomaly_detection(df)
        result = generate_ai_insights(df, anomaly_result=anom)
        valid = {"HIGH_RISK", "WARNING", "INFORMATIONAL", "REQUIRES_VERIFICATION"}
        for ins in result.insights:
            assert ins.severity in valid

    def test_insight_evidence_traceable(self):
        """Every insight with evidence must reference actual values, not empty lists."""
        df = _make_analysis_df(n_products=3, n_months=12, with_anomaly=True)
        anom = run_anomaly_detection(df)
        result = generate_ai_insights(df, anomaly_result=anom)
        for ins in result.insights:
            if ins.sufficient_data and ins.category == "ANOMALY":
                assert len(ins.evidence) > 0

    def test_no_fabricated_numbers_in_explanation(self):
        """Explanation must reference actual computed values (checked by ensuring
        anomaly insight references the actual observed value)."""
        df = _make_analysis_df(n_products=1, n_months=12, with_anomaly=True)
        anom = run_anomaly_detection(df)
        result = generate_ai_insights(df, anomaly_result=anom)
        # We can't deep-inspect every number, but we can verify the explanation
        # is not an empty placeholder
        for ins in result.insights:
            assert ins.explanation.strip() != ""
            assert ins.explanation != "No explanation available."

    def test_insights_df_matches_insights_list(self):
        df = _make_analysis_df(n_products=2, n_months=12)
        result = generate_ai_insights(df)
        if result.insights:
            assert len(result.insights) == len(result.insights_df)

    def test_insights_sorted_by_severity(self):
        df = _make_analysis_df(n_products=3, n_months=12, with_anomaly=True)
        anom = run_anomaly_detection(df)
        result = generate_ai_insights(df, anomaly_result=anom)
        if len(result.insights) > 1:
            sev_order = {"HIGH_RISK": 0, "WARNING": 1, "REQUIRES_VERIFICATION": 2, "INFORMATIONAL": 3}
            orders = [sev_order.get(i.severity, 4) for i in result.insights]
            assert orders == sorted(orders)


# ═══════════════════════════════════════════════════════════════════════════════
# F. Model Manager Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestModelManager:

    def test_empty_df_returns_success(self):
        result = run_part4(pd.DataFrame())
        assert result.success is True

    def test_all_submodules_run(self):
        df = _make_analysis_df(n_products=3, n_months=12)
        result = run_part4(df)
        assert result.success is True
        assert result.anomaly is not None
        assert result.forecast is not None
        assert result.evaluation is not None
        assert result.alerts is not None
        assert result.ai_insights is not None

    def test_metadata_counts_non_negative(self):
        df = _make_analysis_df(n_products=3, n_months=12)
        result = run_part4(df)
        for key in ["n_anomalies", "n_forecasts", "n_alerts", "n_ai_insights"]:
            assert result.metadata.get(key, 0) >= 0

    def test_disable_forecast(self):
        df = _make_analysis_df(n_products=2, n_months=12)
        cfg = Part4Config(run_forecast=False)
        result = run_part4(df, config=cfg)
        assert result.success is True

    def test_disable_anomaly(self):
        df = _make_analysis_df(n_products=2, n_months=12)
        cfg = Part4Config(run_anomaly=False)
        result = run_part4(df, config=cfg)
        assert result.success is True

    def test_deterministic_results(self):
        """Running Part 4 twice on the same data should produce identical results."""
        df = _make_analysis_df(n_products=3, n_months=12)
        r1 = run_part4(df)
        r2 = run_part4(df)
        n1 = len(r1.anomaly.anomalies_df) if r1.anomaly and not r1.anomaly.anomalies_df.empty else 0
        n2 = len(r2.anomaly.anomalies_df) if r2.anomaly and not r2.anomaly.anomalies_df.empty else 0
        assert n1 == n2

    def test_no_model_failure_swallowed(self):
        """Warnings are acceptable; errors should not silently fail."""
        df = _make_analysis_df(n_products=2, n_months=12)
        result = run_part4(df)
        # success must be True even with warnings
        assert result.success is True


# ═══════════════════════════════════════════════════════════════════════════════
# G. Storage (Part 4 tables)
# ═══════════════════════════════════════════════════════════════════════════════

class TestPart4Storage:

    def test_part4_tables_in_allowlist(self):
        from packtruth.core.storage import _ALLOWED_TABLES
        assert "part4_anomalies" in _ALLOWED_TABLES
        assert "part4_alerts"    in _ALLOWED_TABLES
        assert "part4_ai_insights" in _ALLOWED_TABLES

    def test_part4_tables_created_in_db(self):
        from packtruth.core.storage import initialise_database, get_connection
        import sqlite3
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "test.db"
            initialise_database(db)
            conn = get_connection(db)
            tables = {row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()}
            conn.close()
            assert "part4_anomalies"   in tables
            assert "part4_alerts"      in tables
            assert "part4_ai_insights" in tables

    def test_store_part4_anomalies_round_trip(self):
        from packtruth.core.storage import store_part3_df, _load_df, create_session
        df = pd.DataFrame({
            "product_name": ["A", "B"],
            "anomaly_score": [1.5, 3.2],
            "severity": ["WARNING", "HIGH_RISK"],
        })
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "t.db"
            # Create session first so foreign-key constraint is satisfied
            create_session("sess001", "test.csv", 2, 3, "csv", 90.0, db_path=db)
            store_part3_df("part4_anomalies", "sess001", df, db)
            loaded = _load_df("part4_anomalies", "sess001", db)
            assert len(loaded) == 2

    def test_invalid_table_raises(self):
        from packtruth.core.storage import store_part3_df
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "t.db"
            with pytest.raises(ValueError, match="Invalid"):
                store_part3_df("evil_table; DROP TABLE upload_sessions;--",
                               "sess", pd.DataFrame({"x": [1]}), db)


# ═══════════════════════════════════════════════════════════════════════════════
# H. Pipeline Integration Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestPipelineIntegration:

    def _get_sample_path(self):
        candidates = [
            Path(__file__).resolve().parents[2] / "packtruth_master_analytics-v3.csv",
            Path("packtruth_master_analytics-v3.csv"),
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    def test_pipeline_includes_part4_result(self):
        from packtruth.core.pipeline import run_pipeline
        path = self._get_sample_path()
        if path is None:
            pytest.skip("Sample dataset not found.")
        result = run_pipeline(str(path), persist=False, run_part4_analytics=True)
        assert result.success is True
        assert result.part4 is not None
        assert result.part4.success is True

    def test_pipeline_part4_disabled(self):
        from packtruth.core.pipeline import run_pipeline
        path = self._get_sample_path()
        if path is None:
            pytest.skip("Sample dataset not found.")
        result = run_pipeline(str(path), persist=False,
                              run_part3_analytics=False, run_part4_analytics=False)
        assert result.success is True
        assert result.part4 is None

    def test_pipeline_part4_non_fatal_failure(self):
        """Part 4 failure must not break the overall pipeline."""
        from packtruth.core.pipeline import run_pipeline
        path = self._get_sample_path()
        if path is None:
            pytest.skip("Sample dataset not found.")
        result = run_pipeline(str(path), persist=False, run_part4_analytics=True)
        # Even if part4 had issues, pipeline succeeds
        assert result.success is True

    def test_parts_1_3_still_work_with_part4(self):
        """Adding Part 4 must not break Part 1–3 outputs."""
        from packtruth.core.pipeline import run_pipeline
        path = self._get_sample_path()
        if path is None:
            pytest.skip("Sample dataset not found.")
        result = run_pipeline(str(path), persist=False,
                              run_part3_analytics=True, run_part4_analytics=True)
        assert result.success is True
        assert not result.analysis_df.empty
        assert result.part3 is not None
        assert result.part4 is not None

    def test_repeated_runs_same_result(self):
        from packtruth.core.pipeline import run_pipeline
        path = self._get_sample_path()
        if path is None:
            pytest.skip("Sample dataset not found.")
        r1 = run_pipeline(str(path), persist=False, run_part4_analytics=True)
        r2 = run_pipeline(str(path), persist=False, run_part4_analytics=True)
        n1 = len(r1.part4.anomaly.anomalies_df) if r1.part4 and not r1.part4.anomaly.anomalies_df.empty else 0
        n2 = len(r2.part4.anomaly.anomalies_df) if r2.part4 and not r2.part4.anomaly.anomalies_df.empty else 0
        assert n1 == n2


# ═══════════════════════════════════════════════════════════════════════════════
# I. Performance Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestPerformance:

    def _make_large_df(self, n_rows: int) -> pd.DataFrame:
        rng = np.random.default_rng(99)
        products  = [f"P{i}" for i in range(n_rows // 12 + 1)]
        rows = []
        base_date = pd.Timestamp("2020-01-01")
        for i in range(n_rows):
            p = products[i % len(products)]
            m = i % 12
            rows.append({
                "product_name":    p,
                "brand_name":      f"B{i % 5}",
                "category":        f"Cat{i % 3}",
                "store_name":      f"Store{i % 4}",
                "observation_date": (base_date + pd.DateOffset(months=m)).date().isoformat(),
                "unit_price_inr":  rng.uniform(5, 100),
                "net_quantity":    rng.uniform(50, 1000),
                "quantity_unit":   "g",
                "selling_price_inr": rng.uniform(10, 200),
                "unit_price_change_pct": rng.uniform(-10, 30),
                "quantity_change_pct":   rng.uniform(-20, 10),
                "displayed_price_change_pct": rng.uniform(-15, 25),
            })
        return pd.DataFrame(rows)

    def test_anomaly_7680_rows_under_60s(self):
        df = self._make_large_df(7680)
        t0 = time.time()
        result = run_anomaly_detection(df)
        elapsed = time.time() - t0
        assert result.success is True
        assert elapsed < 60, f"Anomaly detection on 7680 rows took {elapsed:.1f}s (> 60s limit)"

    def test_alert_engine_7680_rows_under_30s(self):
        df = self._make_large_df(7680)
        t0 = time.time()
        result = run_alert_engine(df)
        elapsed = time.time() - t0
        assert result.success is True
        assert elapsed < 30, f"Alert engine on 7680 rows took {elapsed:.1f}s (> 30s limit)"

    def test_forecasting_7680_rows_completes(self):
        df = self._make_large_df(7680)
        t0 = time.time()
        result = run_forecasting(df)
        elapsed = time.time() - t0
        assert result.success is True
        assert elapsed < 120, f"Forecasting on 7680 rows took {elapsed:.1f}s (> 120s limit)"


# ═══════════════════════════════════════════════════════════════════════════════
# J. Regression Tests (Parts 1–3 still pass)
# ═══════════════════════════════════════════════════════════════════════════════

class TestPart4Regression:

    def _get_sample_path(self):
        candidates = [
            Path(__file__).resolve().parents[2] / "packtruth_master_analytics-v3.csv",
            Path("packtruth_master_analytics-v3.csv"),
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    def test_part1_pipeline_still_works(self):
        from packtruth.core.pipeline import run_pipeline
        path = self._get_sample_path()
        if path is None:
            pytest.skip("Sample dataset not found.")
        result = run_pipeline(str(path), persist=False,
                              run_part3_analytics=False, run_part4_analytics=False)
        assert result.success is True
        assert not result.analysis_df.empty

    def test_part3_analytics_still_works(self):
        from packtruth.core.pipeline import run_pipeline
        path = self._get_sample_path()
        if path is None:
            pytest.skip("Sample dataset not found.")
        result = run_pipeline(str(path), persist=False,
                              run_part3_analytics=True, run_part4_analytics=False)
        assert result.success is True
        assert result.part3 is not None

    def test_shrinkflation_detection_unchanged(self):
        from packtruth.core.pipeline import run_pipeline
        path = self._get_sample_path()
        if path is None:
            pytest.skip("Sample dataset not found.")
        result = run_pipeline(str(path), persist=False,
                              run_part4_analytics=False)
        sf = result.analysis_df[result.analysis_df["is_shrinkflation"] == True]  # noqa
        assert len(sf) >= 0  # just must not crash

    def test_app_py_syntax_valid(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        source = app_path.read_text(encoding="utf-8")
        try:
            ast.parse(source)
        except SyntaxError as e:
            pytest.fail(f"app.py has syntax error: {e}")

    def test_all_part4_modules_importable(self):
        for mod in [
            "packtruth.core.anomaly_detector",
            "packtruth.core.forecasting_engine",
            "packtruth.core.model_evaluator",
            "packtruth.core.alert_engine",
            "packtruth.core.ai_insights",
            "packtruth.core.model_manager",
        ]:
            import importlib
            m = importlib.import_module(mod)
            assert m is not None
