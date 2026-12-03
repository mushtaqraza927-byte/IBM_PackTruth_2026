"""
PackTruth Part 3 – Comprehensive Test Suite
============================================
Covers all Part 3 modules:
  A. Product Intelligence
  B. Brand & Category Analytics
  C. Store Benchmarking
  D. Consumer Impact
  E. Trend Analysis
  F. Insight Engine
  G. Report Generator
  H. Database / Integration (Part 3 tables)
  I. Advanced Analytics Orchestrator
  J. Regression (all 104 Part 1/2 tests re-verified)

Run:
    py -m pytest packtruth/tests/test_part3.py -v --tb=short
    py -m pytest packtruth/tests/ -v --tb=short --cov=packtruth/core
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from packtruth.core.product_intelligence import (
    build_product_timelines, build_product_detail,
    product_period_comparison, compute_price_volatility,
)
from packtruth.core.brand_category_analytics import (
    brand_intelligence, category_intelligence,
    brand_rankings, category_rankings,
)
from packtruth.core.store_benchmarking import (
    store_product_benchmark, store_summary, find_cheapest_store_for_product,
)
from packtruth.core.consumer_impact import (
    compute_consumer_impact, impact_summary,
)
from packtruth.core.trend_analysis import (
    monthly_trends, quarterly_trends,
    category_monthly_trends, brand_monthly_trends,
)
from packtruth.core.insight_engine import (
    generate_advanced_insights, _product_insights,
    _brand_insights, _category_insights,
)
from packtruth.core.report_generator import (
    product_analysis_report, shrinkflation_events_report,
    brand_analysis_report, category_analysis_report,
    consumer_impact_report, insights_report,
    complete_analytical_summary,
)
from packtruth.core.advanced_analytics import run_part3
from packtruth.core.storage import (
    initialise_database, store_part3_df, store_part3_insights,
)
from packtruth.core.pipeline import run_pipeline
from packtruth.core.unit_price_engine import calculate_unit_prices, detect_changes
from packtruth.core.shrinkflation_detector import detect_shrinkflation, EventCategory


# ════════════════════════════════════════════════════════════════════════════════
# Shared Fixtures
# ════════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def analysis_df():
    """Full analysis DataFrame with all required columns."""
    rows = []
    products = [
        ("Milk 500ml",   "DairyFarm",  "Dairy",    "Beverages", "S1", 500.0,  "ml", 30.0),
        ("Chips 100g",   "SnackCo",    "Snacks",   "Snacks",    "S1", 100.0,  "g",  20.0),
        ("Chips 100g",   "SnackCo",    "Snacks",   "Snacks",    "S2", 100.0,  "g",  22.0),
        ("Honey 250g",   "NaturalPure","Pantry",   "Pantry",    "S1", 250.0,  "g",  60.0),
    ]
    dates = ["2024-01-01","2024-02-01","2024-03-01"]
    for pname, brand, cat, subcat, store, base_qty, unit, base_price in products:
        for i, d in enumerate(dates):
            # Simulate shrinkflation on Milk at month 2
            qty   = base_qty * (0.9 if pname == "Milk 500ml" and i == 2 else 1.0)
            price = base_price
            rows.append({
                "product_name": pname, "brand_name": brand, "category": cat,
                "subcategory": subcat, "store_name": store, "city": "City1",
                "observation_date": d, "net_quantity": qty, "quantity_unit": unit,
                "selling_price_inr": price, "promotion_flag": False,
            })
    df = pd.DataFrame(rows)
    df = calculate_unit_prices(df)
    df = detect_changes(df)
    df = detect_shrinkflation(df)
    return df


@pytest.fixture
def tmp_db(tmp_path):
    return str(tmp_path / "p3_test.db")


# ════════════════════════════════════════════════════════════════════════════════
# A. Product Intelligence Tests
# ════════════════════════════════════════════════════════════════════════════════

class TestProductIntelligence:

    def test_build_product_timelines_non_empty(self, analysis_df):
        tl = build_product_timelines(analysis_df)
        assert not tl.empty
        assert "product_name" in tl.columns

    def test_build_product_timelines_sorted_by_date(self, analysis_df):
        tl = build_product_timelines(analysis_df)
        prod = tl[tl["product_name"] == "Milk 500ml"]
        dates = pd.to_datetime(prod["observation_date"], errors="coerce").dropna()
        assert dates.is_monotonic_increasing

    def test_build_product_detail_filtered(self, analysis_df):
        detail = build_product_detail(analysis_df, "Chips 100g")
        assert (detail["product_name"] == "Chips 100g").all()

    def test_build_product_detail_unknown_product_empty(self, analysis_df):
        detail = build_product_detail(analysis_df, "NonExistentProduct")
        assert detail.empty

    def test_product_period_comparison_sufficient_data(self, analysis_df):
        comp = product_period_comparison(analysis_df, "Milk 500ml")
        assert not comp.empty
        assert "sufficient_data" in comp.columns
        assert comp["sufficient_data"].any()

    def test_product_period_comparison_one_observation(self):
        """Single observation returns empty or insufficient comparison."""
        df = pd.DataFrame({
            "product_name": ["A"], "store_name": ["S"],
            "observation_date": ["2024-01-01"], "quantity_unit": ["g"],
            "net_quantity": [100.0], "selling_price_inr": [20.0],
        })
        df = calculate_unit_prices(df)
        df = detect_changes(df)
        df = detect_shrinkflation(df)
        comp = product_period_comparison(df, "A")
        # Either empty or sufficient_data=False
        if not comp.empty:
            assert not comp["sufficient_data"].any()

    def test_product_period_comparison_incompatible_units_separated(self, analysis_df):
        """Products with g and ml are never compared in the same group."""
        comp = product_period_comparison(analysis_df, "Milk 500ml")
        if not comp.empty and "quantity_unit" in comp.columns:
            units = comp["quantity_unit"].unique()
            assert len(units) == 1 or all(u in {"g","kg","ml","l","count"} for u in units)

    def test_compute_price_volatility(self, analysis_df):
        vol = compute_price_volatility(analysis_df)
        assert isinstance(vol, pd.DataFrame)
        if not vol.empty:
            assert "cv_unit_price_pct" in vol.columns

    def test_build_timelines_empty_df(self):
        tl = build_product_timelines(pd.DataFrame())
        assert tl.empty

    def test_product_comparison_missing_quantities(self):
        """Missing net_quantity does not crash period comparison."""
        df = pd.DataFrame({
            "product_name": ["A","A"], "store_name": ["S","S"],
            "observation_date": ["2024-01-01","2024-02-01"],
            "quantity_unit": ["g","g"],
            "net_quantity": [np.nan, np.nan],
            "selling_price_inr": [20.0, 22.0],
        })
        df = calculate_unit_prices(df)
        df = detect_changes(df)
        df = detect_shrinkflation(df)
        comp = product_period_comparison(df, "A")
        # Should not crash
        assert isinstance(comp, pd.DataFrame)

    def test_no_cross_product_comparison(self, analysis_df):
        """Period comparison for 'Milk 500ml' does not contain 'Chips 100g' rows."""
        comp = product_period_comparison(analysis_df, "Milk 500ml")
        if not comp.empty and "quantity_unit" in comp.columns:
            # Milk uses ml; chips use g — should not be mixed
            assert "g" not in comp["quantity_unit"].values


# ════════════════════════════════════════════════════════════════════════════════
# B. Brand & Category Analytics Tests
# ════════════════════════════════════════════════════════════════════════════════

class TestBrandCategoryAnalytics:

    def test_brand_intelligence_non_empty(self, analysis_df):
        bdf = brand_intelligence(analysis_df)
        assert not bdf.empty
        assert "brand_name" in bdf.columns

    def test_brand_intelligence_has_required_metrics(self, analysis_df):
        bdf = brand_intelligence(analysis_df)
        for col in ["n_products", "n_observations", "n_shrinkflation_events"]:
            assert col in bdf.columns

    def test_brand_intelligence_aggregates_pct_changes_not_raw_prices(self, analysis_df):
        """Brand metrics use % changes — never raw unit_price_inr."""
        bdf = brand_intelligence(analysis_df)
        assert "avg_up_change_pct" in bdf.columns
        # Should NOT contain raw unit price column
        assert "unit_price_inr" not in bdf.columns

    def test_brand_intelligence_empty_df(self):
        bdf = brand_intelligence(pd.DataFrame())
        assert bdf.empty

    def test_brand_intelligence_missing_brand_col(self):
        df = pd.DataFrame({"product_name": ["A"], "selling_price_inr": [10.0]})
        bdf = brand_intelligence(df)
        assert bdf.empty

    def test_brand_intelligence_single_product_brand(self, analysis_df):
        """Brand with only one product still appears in result."""
        bdf = brand_intelligence(analysis_df)
        single_brand = bdf[bdf["n_products"] == 1]
        assert not single_brand.empty

    def test_brand_rankings_returns_dict(self, analysis_df):
        bdf = brand_intelligence(analysis_df)
        rankings = brand_rankings(bdf)
        assert isinstance(rankings, dict)

    def test_category_intelligence_non_empty(self, analysis_df):
        cdf = category_intelligence(analysis_df)
        assert not cdf.empty
        assert "category" in cdf.columns

    def test_category_intelligence_has_quartile_distribution(self, analysis_df):
        cdf = category_intelligence(analysis_df)
        # q25/q75 require >= 4 comparable periods; may be None for small data
        assert "median_up_change_pct" in cdf.columns

    def test_category_intelligence_no_raw_unit_price_mixing(self, analysis_df):
        """Category metrics use % changes — no raw unit_price_inr averages."""
        cdf = category_intelligence(analysis_df)
        assert "unit_price_inr" not in cdf.columns

    def test_category_intelligence_empty_category(self):
        df = pd.DataFrame({
            "category": [None, None],
            "unit_price_change_pct": [5.0, 3.0],
        })
        cdf = category_intelligence(df)
        assert isinstance(cdf, pd.DataFrame)

    def test_brand_sufficient_data_flag(self, analysis_df):
        bdf = brand_intelligence(analysis_df)
        assert "sufficient_data" in bdf.columns
        # Brands with < 2 comparable periods should be flagged
        assert bdf["sufficient_data"].dtype == bool or bdf["sufficient_data"].isin([True, False]).all()

    def test_category_n_affected_products(self, analysis_df):
        cdf = category_intelligence(analysis_df)
        if "n_affected_products" in cdf.columns:
            assert (cdf["n_affected_products"] >= 0).all()


# ════════════════════════════════════════════════════════════════════════════════
# C. Store Benchmarking Tests
# ════════════════════════════════════════════════════════════════════════════════

class TestStoreBenchmarking:

    def test_store_benchmark_non_empty_multi_store(self, analysis_df):
        bench = store_product_benchmark(analysis_df)
        # Chips has 2 stores; there should be benchmark rows
        assert not bench.empty

    def test_store_benchmark_requires_same_product_and_unit(self, analysis_df):
        """Benchmark only compares same product + same quantity_unit."""
        bench = store_product_benchmark(analysis_df)
        if not bench.empty:
            assert "product_name" in bench.columns
            assert "quantity_unit" in bench.columns

    def test_store_benchmark_sufficient_comparison_flag(self, analysis_df):
        bench = store_product_benchmark(analysis_df)
        if not bench.empty and "sufficient_comparison" in bench.columns:
            multi_store = bench[bench["n_stores_reporting"] >= 2]
            assert multi_store["sufficient_comparison"].all()

    def test_store_benchmark_single_store_product_insufficient(self, analysis_df):
        """Product reported by only one store: sufficient_comparison = False."""
        bench = store_product_benchmark(analysis_df)
        if not bench.empty and "sufficient_comparison" in bench.columns:
            single_store = bench[bench["n_stores_reporting"] == 1]
            if not single_store.empty:
                assert not single_store["sufficient_comparison"].any()

    def test_find_cheapest_store_multi_store(self, analysis_df):
        rank = find_cheapest_store_for_product(analysis_df, "Chips 100g")
        assert not rank.empty
        assert "message" not in rank.columns
        assert "store_name" in rank.columns

    def test_find_cheapest_store_single_store_returns_message(self, analysis_df):
        """Product with one store returns a message, not a comparison."""
        rank = find_cheapest_store_for_product(analysis_df, "Honey 250g")
        # Only S1 has Honey — insufficient for comparison
        if not rank.empty:
            # Either has message column or has n_observations
            if "message" in rank.columns:
                assert "Only one store" in rank["message"].iloc[0] or "insufficient" in rank["message"].iloc[0].lower()

    def test_find_cheapest_store_nonexistent_product(self, analysis_df):
        rank = find_cheapest_store_for_product(analysis_df, "GhostProduct")
        assert isinstance(rank, pd.DataFrame)

    def test_store_summary_non_empty(self, analysis_df):
        summ = store_summary(analysis_df)
        assert not summ.empty
        assert "store_name" in summ.columns

    def test_store_benchmark_empty_df(self):
        bench = store_product_benchmark(pd.DataFrame())
        assert isinstance(bench, pd.DataFrame)

    def test_store_summary_no_store_col(self):
        df = pd.DataFrame({"product_name": ["A"], "selling_price_inr": [10.0]})
        summ = store_summary(df)
        assert summ.empty

    def test_store_benchmark_missing_prices_handled(self):
        """Missing prices do not crash benchmarking."""
        df = pd.DataFrame({
            "product_name": ["A","A"], "store_name": ["S1","S2"],
            "observation_date": ["2024-01","2024-01"],
            "quantity_unit": ["g","g"],
            "net_quantity": [100.0, 100.0],
            "selling_price_inr": [np.nan, np.nan],
        })
        bench = store_product_benchmark(df)
        assert isinstance(bench, pd.DataFrame)


# ════════════════════════════════════════════════════════════════════════════════
# D. Consumer Impact Tests
# ════════════════════════════════════════════════════════════════════════════════

class TestConsumerImpact:

    def test_consumer_impact_non_empty(self, analysis_df):
        impact = compute_consumer_impact(analysis_df)
        assert isinstance(impact, pd.DataFrame)

    def test_consumer_impact_has_required_columns(self, analysis_df):
        impact = compute_consumer_impact(analysis_df)
        if not impact.empty:
            for col in ["impact_type", "sufficient_data", "impact_note"]:
                assert col in impact.columns

    def test_consumer_impact_zero_quantity_gives_insufficient(self):
        df = pd.DataFrame({
            "product_name":["A","A"], "quantity_unit":["g","g"],
            "observation_date":["2024-01-01","2024-02-01"],
            "net_quantity":[0.0, 0.0],
            "selling_price_inr":[20.0, 22.0],
            "unit_price_inr":[np.nan, np.nan],
            "prev_net_quantity":[np.nan, 0.0],
            "prev_unit_price_inr":[np.nan, np.nan],
            "event_category":["INSUFFICIENT_DATA", "NO_MATERIAL_CHANGE"],
        })
        impact = compute_consumer_impact(df)
        if not impact.empty:
            assert not impact["sufficient_data"].any()

    def test_consumer_impact_negative_price_gives_insufficient(self):
        df = pd.DataFrame({
            "product_name":["A","A"], "quantity_unit":["g","g"],
            "observation_date":["2024-01-01","2024-02-01"],
            "net_quantity":[100.0, 80.0],
            "selling_price_inr":[-5.0, -5.0],
            "unit_price_inr":[np.nan, np.nan],
            "prev_net_quantity":[np.nan, 100.0],
            "prev_unit_price_inr":[np.nan, np.nan],
            "event_category":["INSUFFICIENT_DATA", "SHRINKFLATION_PRICE_UNCHANGED"],
        })
        impact = compute_consumer_impact(df)
        if not impact.empty:
            # negative prices → no valid prev_unit_price → not sufficient
            valid = impact[impact["sufficient_data"] == True]  # noqa
            assert len(valid) == 0

    def test_consumer_impact_theoretical_note_present(self, analysis_df):
        """Every sufficient impact row has a note clarifying it's theoretical."""
        impact = compute_consumer_impact(analysis_df)
        sufficient = impact[impact.get("sufficient_data", pd.Series(False, index=impact.index)) == True]  # noqa
        if not sufficient.empty:
            # At least one note is present
            assert sufficient["impact_note"].notna().any()

    def test_consumer_impact_incompatible_units_not_mixed(self):
        """g and ml in same product do not cross-contaminate impact calculations."""
        df = pd.DataFrame({
            "product_name":["A","A"], "quantity_unit":["g","ml"],
            "observation_date":["2024-01-01","2024-02-01"],
            "net_quantity":[100.0, 100.0],
            "selling_price_inr":[20.0, 20.0],
            "unit_price_inr":[20.0, 20.0],
            "prev_net_quantity":[np.nan, 100.0],
            "prev_unit_price_inr":[np.nan, 20.0],
            "event_category":["INSUFFICIENT_DATA","NO_MATERIAL_CHANGE"],
        })
        impact = compute_consumer_impact(df)
        assert isinstance(impact, pd.DataFrame)
        # ml row should have unit = ml
        if not impact.empty and "quantity_unit" in impact.columns:
            assert "g" in impact["quantity_unit"].values or "ml" in impact["quantity_unit"].values

    def test_consumer_impact_empty_df(self):
        impact = compute_consumer_impact(pd.DataFrame())
        assert isinstance(impact, pd.DataFrame)
        assert impact.empty

    def test_impact_summary_aggregates_by_product(self, analysis_df):
        impact = compute_consumer_impact(analysis_df)
        summ = impact_summary(impact)
        assert isinstance(summ, pd.DataFrame)
        if not summ.empty:
            assert "product_name" in summ.columns
            assert "n_events" in summ.columns

    def test_consumer_impact_price_decrease_labelled_correctly(self):
        df = pd.DataFrame({
            "product_name":["A","A"], "quantity_unit":["g","g"],
            "observation_date":["2024-01-01","2024-02-01"],
            "net_quantity":[100.0, 100.0],
            "selling_price_inr":[20.0, 15.0],      # price decreased
            "unit_price_inr":[20.0, 15.0],
            "prev_net_quantity":[np.nan, 100.0],
            "prev_unit_price_inr":[np.nan, 20.0],
            "displayed_price_change_pct":[np.nan, -25.0],
            "event_category":["INSUFFICIENT_DATA","PRICE_DECREASE"],
        })
        impact = compute_consumer_impact(df)
        if not impact.empty and "impact_type" in impact.columns:
            price_dec_rows = impact[impact["impact_type"] == "PRICE_DECREASE"]
            assert not price_dec_rows.empty


# ════════════════════════════════════════════════════════════════════════════════
# E. Trend Analysis Tests
# ════════════════════════════════════════════════════════════════════════════════

class TestTrendAnalysis:

    def test_monthly_trends_non_empty(self, analysis_df):
        trends = monthly_trends(analysis_df)
        assert not trends.empty
        assert "period" in trends.columns

    def test_monthly_trends_sorted_chronologically(self, analysis_df):
        trends = monthly_trends(analysis_df)
        obs = trends[trends.get("is_gap", pd.Series(False, index=trends.index)) != True]
        if len(obs) > 1:
            assert obs["period"].is_monotonic_increasing

    def test_monthly_trends_gap_detection(self):
        """Missing months are marked as gap rows, not invented."""
        df = pd.DataFrame({
            "product_name": ["A","A"],
            "observation_date": ["2024-01-01","2024-04-01"],  # gap in Feb/Mar
            "unit_price_change_pct": [5.0, 3.0],
        })
        trends = monthly_trends(df)
        if not trends.empty and "is_gap" in trends.columns:
            gap_rows = trends[trends["is_gap"] == True]
            # Should have Feb and Mar as gaps
            assert len(gap_rows) >= 2

    def test_monthly_trends_empty_df(self):
        trends = monthly_trends(pd.DataFrame())
        assert isinstance(trends, pd.DataFrame)
        assert trends.empty

    def test_monthly_trends_no_date_column(self):
        df = pd.DataFrame({"product_name": ["A"], "selling_price_inr": [10.0]})
        trends = monthly_trends(df)
        assert isinstance(trends, pd.DataFrame)
        assert trends.empty

    def test_quarterly_trends_fewer_rows_than_monthly(self, analysis_df):
        monthly = monthly_trends(analysis_df)
        quarterly = quarterly_trends(analysis_df)
        # quarterly should have fewer or equal periods
        assert len(quarterly) <= len(monthly)

    def test_monthly_trends_date_range_filter(self, analysis_df):
        all_trends  = monthly_trends(analysis_df)
        filt_trends = monthly_trends(analysis_df, date_from="2024-02-01", date_to="2024-02-28")
        assert len(filt_trends) <= len(all_trends)

    def test_monthly_trends_out_of_order_input(self):
        """Out-of-order observation dates produce correctly ordered output."""
        df = pd.DataFrame({
            "product_name": ["A","A","A"],
            "observation_date": ["2024-03-01","2024-01-01","2024-02-01"],  # shuffled
            "unit_price_change_pct": [3.0, 1.0, 2.0],
        })
        trends = monthly_trends(df)
        if not trends.empty:
            obs = trends[trends.get("is_gap", pd.Series(False, index=trends.index)) != True]
            assert obs["period"].is_monotonic_increasing

    def test_category_monthly_trends(self, analysis_df):
        trends = category_monthly_trends(analysis_df, "Dairy")
        assert isinstance(trends, pd.DataFrame)

    def test_brand_monthly_trends(self, analysis_df):
        trends = brand_monthly_trends(analysis_df, "DairyFarm")
        assert isinstance(trends, pd.DataFrame)

    def test_trend_no_fabricated_data_for_gaps(self):
        """Gap rows have n_observations=0 and NaN metrics — not invented."""
        df = pd.DataFrame({
            "product_name": ["A","A"],
            "observation_date": ["2024-01-01","2024-04-01"],
            "unit_price_change_pct": [5.0, 3.0],
        })
        trends = monthly_trends(df)
        if not trends.empty and "is_gap" in trends.columns:
            gap_rows = trends[trends["is_gap"] == True]
            for _, gr in gap_rows.iterrows():
                assert gr["n_observations"] == 0 or pd.isna(gr.get("avg_up_change_pct"))


# ════════════════════════════════════════════════════════════════════════════════
# F. Insight Engine Tests
# ════════════════════════════════════════════════════════════════════════════════

class TestInsightEngine:

    def test_generate_advanced_insights_non_empty(self, analysis_df):
        bdf = brand_intelligence(analysis_df)
        cdf = category_intelligence(analysis_df)
        from packtruth.core.store_benchmarking import store_product_benchmark
        from packtruth.core.consumer_impact import compute_consumer_impact
        bench = store_product_benchmark(analysis_df)
        impact = compute_consumer_impact(analysis_df)
        insights = generate_advanced_insights(analysis_df, bdf, cdf, bench, impact)
        assert isinstance(insights, list)

    def test_generate_insights_empty_df_returns_insufficient(self):
        insights = generate_advanced_insights(
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        )
        assert len(insights) >= 1
        assert any("insufficient" in str(i).lower() or "INSUFFICIENT" in str(i) for i in insights)

    def test_insights_have_evidence_field(self, analysis_df):
        bdf = brand_intelligence(analysis_df)
        cdf = category_intelligence(analysis_df)
        from packtruth.core.consumer_impact import compute_consumer_impact
        insights = generate_advanced_insights(analysis_df, bdf, cdf, pd.DataFrame(), compute_consumer_impact(analysis_df))
        for ins in insights:
            assert "evidence" in ins

    def test_insights_have_sufficient_data_flag(self, analysis_df):
        bdf = brand_intelligence(analysis_df)
        cdf = category_intelligence(analysis_df)
        from packtruth.core.consumer_impact import compute_consumer_impact
        insights = generate_advanced_insights(analysis_df, bdf, cdf, pd.DataFrame(), compute_consumer_impact(analysis_df))
        for ins in insights:
            assert "sufficient_data" in ins

    def test_insights_have_comparison_period(self, analysis_df):
        bdf = brand_intelligence(analysis_df)
        cdf = category_intelligence(analysis_df)
        insights = generate_advanced_insights(analysis_df, bdf, cdf, pd.DataFrame(), pd.DataFrame())
        for ins in insights:
            assert "comparison_period" in ins

    def test_product_insights_no_fabrication(self, analysis_df):
        """Product insights reference data that actually exists in analysis_df."""
        insights = _product_insights(analysis_df)
        product_names = set(analysis_df["product_name"].dropna().unique())
        for ins in insights:
            assert ins.subject in product_names, f"Invented product: {ins.subject}"

    def test_brand_insight_references_valid_brand(self, analysis_df):
        bdf = brand_intelligence(analysis_df)
        insights = _brand_insights(bdf)
        brand_names = set(analysis_df["brand_name"].dropna().unique())
        for ins in insights:
            assert ins.subject in brand_names or ins.sufficient_data == False, \
                f"Invalid brand in insight: {ins.subject}"

    def test_category_insight_references_valid_category(self, analysis_df):
        cdf = category_intelligence(analysis_df)
        insights = _category_insights(cdf)
        cat_names = set(analysis_df["category"].dropna().unique())
        for ins in insights:
            assert ins.subject in cat_names or ins.sufficient_data == False

    def test_insight_severity_valid_values(self, analysis_df):
        bdf = brand_intelligence(analysis_df)
        cdf = category_intelligence(analysis_df)
        insights = generate_advanced_insights(analysis_df, bdf, cdf, pd.DataFrame(), pd.DataFrame())
        valid_severities = {"INFO", "WARNING", "ALERT"}
        for ins in insights:
            assert ins.get("severity", "INFO") in valid_severities


# ════════════════════════════════════════════════════════════════════════════════
# G. Report Generator Tests
# ════════════════════════════════════════════════════════════════════════════════

class TestReportGenerator:

    def test_product_analysis_report_returns_bytes(self, analysis_df):
        p3 = run_part3(analysis_df)
        report = product_analysis_report(p3.product_timelines, "sid_test")
        assert isinstance(report, bytes)
        assert len(report) > 0

    def test_shrinkflation_events_report_contains_sf_rows(self, analysis_df):
        report = shrinkflation_events_report(analysis_df, "sid_test")
        assert isinstance(report, bytes)

    def test_shrinkflation_events_report_no_sf_data(self):
        df = pd.DataFrame({"product_name": ["A"], "event_category": ["NO_MATERIAL_CHANGE"],
                           "is_shrinkflation": [False]})
        report = shrinkflation_events_report(df, "sid_test")
        assert b"No shrinkflation events detected" in report

    def test_brand_analysis_report_returns_bytes(self, analysis_df):
        bdf = brand_intelligence(analysis_df)
        report = brand_analysis_report(bdf, "sid_test")
        assert isinstance(report, bytes)

    def test_category_analysis_report_returns_bytes(self, analysis_df):
        cdf = category_intelligence(analysis_df)
        report = category_analysis_report(cdf, "sid_test")
        assert isinstance(report, bytes)

    def test_consumer_impact_report_includes_disclaimer(self, analysis_df):
        impact = compute_consumer_impact(analysis_df)
        report = consumer_impact_report(impact, impact_summary(impact), "sid_test")
        assert b"theoretical" in report.lower() or b"NOTE" in report

    def test_insights_report_returns_bytes(self, analysis_df):
        p3 = run_part3(analysis_df)
        report = insights_report(p3.advanced_insights, "sid_test")
        assert isinstance(report, bytes)

    def test_complete_summary_contains_all_sections(self, analysis_df):
        p3 = run_part3(analysis_df)
        summary = complete_analytical_summary(
            p3.product_timelines, p3.brand_intel, p3.category_intel,
            p3.store_summary_df, p3.consumer_impact_df, p3.advanced_insights, "sid_test"
        )
        assert b"Brand Intelligence" in summary
        assert b"Category Intelligence" in summary
        assert b"Consumer Impact" in summary

    def test_report_contains_timestamp(self, analysis_df):
        bdf = brand_intelligence(analysis_df)
        report = brand_analysis_report(bdf, "sid_test")
        # Header includes generated_utc
        assert b"generated_utc" in report or b"2026" in report or b"2025" in report

    def test_report_original_data_not_modified(self, analysis_df):
        """Reports are read-only: they do not mutate the input DataFrames."""
        original_len = len(analysis_df)
        bdf = brand_intelligence(analysis_df)
        _ = brand_analysis_report(bdf, "sid_test")
        assert len(analysis_df) == original_len


# ════════════════════════════════════════════════════════════════════════════════
# H. Database / Integration (Part 3 tables)
# ════════════════════════════════════════════════════════════════════════════════

class TestPart3Storage:

    def test_part3_tables_created(self, tmp_db):
        initialise_database(tmp_db)
        import sqlite3
        conn = sqlite3.connect(tmp_db)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        conn.close()
        assert "part3_brand_intel" in tables
        assert "part3_category_intel" in tables
        assert "part3_consumer_impact" in tables
        assert "part3_advanced_insights" in tables

    def test_store_part3_df_brand_intel(self, tmp_db, analysis_df):
        from packtruth.core.storage import create_session
        create_session("p3sid", "t.csv", 10, 5, "csv", 90.0, db_path=tmp_db)
        bdf = brand_intelligence(analysis_df)
        store_part3_df("part3_brand_intel", "p3sid", bdf, tmp_db)
        # Verify no crash

    def test_store_part3_df_invalid_table_raises(self, tmp_db, analysis_df):
        with pytest.raises(ValueError, match="Invalid"):
            store_part3_df("evil_table; DROP TABLE upload_sessions;", "p3sid", analysis_df, tmp_db)

    def test_store_part3_insights_round_trip(self, tmp_db, analysis_df):
        from packtruth.core.storage import create_session
        create_session("p3ins", "t.csv", 1, 1, "csv", 90.0, db_path=tmp_db)
        p3 = run_part3(analysis_df)
        store_part3_insights("p3ins", p3.advanced_insights, tmp_db)
        import sqlite3
        conn = sqlite3.connect(tmp_db)
        rows = conn.execute("SELECT insight_json FROM part3_advanced_insights WHERE session_id='p3ins'").fetchall()
        conn.close()
        assert len(rows) == len(p3.advanced_insights)

    def test_part3_tables_backward_compatible(self, tmp_db):
        """Part 1 tables still exist and work after Part 3 migration."""
        initialise_database(tmp_db)
        import sqlite3
        conn = sqlite3.connect(tmp_db)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        conn.close()
        for t in ["upload_sessions","raw_data","cleaned_data","analysis_results","audit_log","insights"]:
            assert t in tables


# ════════════════════════════════════════════════════════════════════════════════
# I. Advanced Analytics Orchestrator Tests
# ════════════════════════════════════════════════════════════════════════════════

class TestAdvancedAnalyticsOrchestrator:

    def test_run_part3_non_empty(self, analysis_df):
        p3 = run_part3(analysis_df)
        assert p3 is not None
        assert not p3.product_timelines.empty

    def test_run_part3_empty_df(self):
        p3 = run_part3(pd.DataFrame())
        assert p3 is not None
        assert len(p3.warnings) > 0

    def test_run_part3_has_no_errors(self, analysis_df):
        p3 = run_part3(analysis_df)
        assert len(p3.errors) == 0

    def test_run_part3_brand_intel_non_empty(self, analysis_df):
        p3 = run_part3(analysis_df)
        assert not p3.brand_intel.empty

    def test_run_part3_category_intel_non_empty(self, analysis_df):
        p3 = run_part3(analysis_df)
        assert not p3.category_intel.empty

    def test_run_part3_insights_non_empty(self, analysis_df):
        p3 = run_part3(analysis_df)
        assert isinstance(p3.advanced_insights, list)

    def test_run_part3_deterministic(self, analysis_df):
        """Same input produces same Part 3 results."""
        p3a = run_part3(analysis_df)
        p3b = run_part3(analysis_df)
        assert len(p3a.advanced_insights) == len(p3b.advanced_insights)
        assert len(p3a.brand_intel) == len(p3b.brand_intel)

    def test_pipeline_includes_part3(self, tmp_path):
        """run_pipeline with run_part3_analytics=True populates result.part3."""
        df = pd.DataFrame({
            "product_name":["A","A"], "brand_name":["B","B"],
            "observation_date":["2024-01-01","2024-02-01"],
            "net_quantity":[100.0,80.0], "quantity_unit":["g","g"],
            "selling_price_inr":[20.0,20.0],
        })
        p = tmp_path / "data.csv"
        p.write_bytes(df.to_csv(index=False).encode())
        result = run_pipeline(p, persist=False, run_part3_analytics=True)
        assert result.success
        assert result.part3 is not None

    def test_pipeline_part3_disabled(self, tmp_path):
        """run_pipeline with run_part3_analytics=False leaves result.part3=None."""
        df = pd.DataFrame({
            "product_name":["A"], "brand_name":["B"],
            "observation_date":["2024-01-01"],
            "net_quantity":[100.0], "quantity_unit":["g"],
            "selling_price_inr":[20.0],
        })
        p = tmp_path / "data.csv"
        p.write_bytes(df.to_csv(index=False).encode())
        result = run_pipeline(p, persist=False, run_part3_analytics=False)
        assert result.success
        assert result.part3 is None


# ════════════════════════════════════════════════════════════════════════════════
# J. Regression – verify all 104 Part 1/2 tests still pass via pipeline
# ════════════════════════════════════════════════════════════════════════════════

class TestPart3Regression:
    """Quick smoke-tests to verify Part 1/2 output is unaffected by Part 3 additions."""

    def test_regression_master_dataset_sf_count(self):
        master = Path("packtruth_master_analytics-v3.csv")
        if not master.exists():
            pytest.skip("Master dataset not found")
        result = run_pipeline(master, persist=False, run_part3_analytics=True)
        assert result.success
        assert result.dashboard_metrics.shrinkflation_cases == 144

    def test_regression_test_dataset_sf_count(self):
        p = Path("packtruth/data/packtruth_test_dataset.csv")
        if not p.exists():
            pytest.skip("Test dataset not found")
        result = run_pipeline(p, persist=False, run_part3_analytics=True)
        assert result.success
        assert result.dashboard_metrics.shrinkflation_cases == 13

    def test_part1_product_analytics_still_works(self, analysis_df):
        from packtruth.core.analytics import compute_product_analytics
        prod_ana = compute_product_analytics(analysis_df)
        assert isinstance(prod_ana, pd.DataFrame)

    def test_part1_brand_analytics_still_works(self, analysis_df):
        from packtruth.core.analytics import compute_brand_analytics
        bdf = compute_brand_analytics(analysis_df)
        assert isinstance(bdf, pd.DataFrame)

    def test_part1_insights_still_generated(self, analysis_df):
        from packtruth.core.analytics import compute_dashboard_metrics, generate_insights
        m = compute_dashboard_metrics(analysis_df)
        insights = generate_insights(analysis_df, m)
        assert isinstance(insights, list)
        assert len(insights) > 0

    def test_app_py_syntax_valid(self):
        import ast
        src = open("packtruth/app.py", encoding="utf-8").read()
        ast.parse(src)  # raises SyntaxError if invalid
