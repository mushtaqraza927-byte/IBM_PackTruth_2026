"""
PackTruth – Hidden Inflation Detector
Complete Streamlit dashboard (Parts 1–4).

Run with:
    streamlit run packtruth/app.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from packtruth.core.pipeline import run_pipeline, PipelineResult
from packtruth.core.shrinkflation_detector import DetectionConfig, EventCategory
from packtruth.core.storage import list_sessions, load_analysis_results
from packtruth.core.report_generator import (
    product_analysis_report, shrinkflation_events_report,
    brand_analysis_report, category_analysis_report,
    store_comparison_report, consumer_impact_report,
    insights_report, complete_analytical_summary,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PackTruth – Hidden Inflation Detector",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "PackTruth – Hidden Inflation Detector",
    },
)

# Hide the Streamlit top-right Deploy button and hamburger menu
st.markdown(
    """
    <style>
    /* Hide Deploy button in toolbar */
    [data-testid="stToolbar"] { visibility: hidden; height: 0; }
    /* Hide top-right status/deploy widget */
    .stDeployButton { display: none !important; }
    header[data-testid="stHeader"] { visibility: hidden; height: 0; }
    /* Reclaim top padding lost from hidden header */
    .block-container { padding-top: 1rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

COLOURS = {
    "shrinkflation": "#e63946",
    "price_increase": "#f4a261",
    "no_change": "#2a9d8f",
    "accent": "#264653",
    "light": "#a8dadc",
}

EVENT_COLOUR_MAP = {
    EventCategory.SHRINKFLATION_PRICE_UNCHANGED:        "#e63946",
    EventCategory.SHRINKFLATION_AND_PRICE_INCREASE:     "#c1121f",
    EventCategory.PRICE_INCREASE_ONLY:                  "#f4a261",
    EventCategory.PACKAGE_REDUCTION_NO_UNIT_INCREASE:   "#ffb703",
    EventCategory.QUANTITY_INCREASE:                    "#2a9d8f",
    EventCategory.PRICE_DECREASE:                       "#52b788",
    EventCategory.NO_MATERIAL_CHANGE:                   "#adb5bd",
    EventCategory.INSUFFICIENT_DATA:                    "#dee2e6",
    "REQUIRES_REVIEW":                                  "#9d4edd",
}


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════

def sidebar() -> tuple[io.BytesIO | None, str, DetectionConfig, dict]:
    """Render sidebar controls. Returns (file_buf, filename, config, filters)."""
    st.sidebar.title("📦 PackTruth")
    st.sidebar.caption("Hidden Inflation Detector")
    st.sidebar.markdown("---")

    # ── File upload ──────────────────────────────────────────────────────────
    st.sidebar.subheader("📂 Upload Dataset")
    uploaded = st.sidebar.file_uploader(
        "Choose a retail dataset",
        type=["csv", "xlsx", "xls", "json"],
        help="CSV, Excel (.xlsx/.xls) or JSON. Column names are auto-detected.",
        key="file_uploader",
    )

    file_buf: io.BytesIO | None = None
    fname: str = ""

    if uploaded is not None:
        # Read once into BytesIO so the buffer is reusable across the script run
        raw = uploaded.read()
        if len(raw) == 0:
            st.sidebar.error("⚠️ The selected file is empty. Please upload a valid file.")
        else:
            file_buf = io.BytesIO(raw)
            fname = uploaded.name
            st.sidebar.success(f"✅ **{fname}** selected")

    # ── Detection thresholds ─────────────────────────────────────────────────
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Detection Thresholds")
    qty_thresh = st.sidebar.slider(
        "Min qty decrease (%) for shrinkflation",
        min_value=0.5, max_value=20.0, value=1.0, step=0.5,
        help="Package quantity must drop by at least this % to count as a potential shrinkflation event.",
    )
    price_tol = st.sidebar.slider(
        "Price change tolerance (%)",
        min_value=0.5, max_value=10.0, value=2.0, step=0.5,
        help="Price changes within ±this % are treated as 'no change'.",
    )
    up_thresh = st.sidebar.slider(
        "Min unit-price increase (%) to flag",
        min_value=0.5, max_value=20.0, value=2.0, step=0.5,
        help="Unit price must increase by at least this % to be flagged as inflation.",
    )

    config = DetectionConfig(
        qty_decrease_threshold_pct=qty_thresh,
        price_change_tolerance_pct=price_tol,
        unit_price_increase_min_pct=up_thresh,
    )

    # ── Date filters ─────────────────────────────────────────────────────────
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔍 Date Filter")
    date_from = st.sidebar.date_input(
        "Date from",
        value=None,
        help="Filter displayed results to on or after this date. Leave blank for no lower bound.",
    )
    date_to = st.sidebar.date_input(
        "Date to",
        value=None,
        help="Filter displayed results to on or before this date. Leave blank for no upper bound.",
    )

    # Warn on inverted range immediately
    if date_from and date_to and date_from > date_to:
        st.sidebar.warning("⚠️ 'Date from' is after 'Date to' — no records will match.")

    filters: dict = {"date_from": date_from, "date_to": date_to}

    return file_buf, fname, config, filters


# ══════════════════════════════════════════════════════════════════════════════
# Date-filter helper (applied inside tabs that support it)
# ══════════════════════════════════════════════════════════════════════════════

def _apply_date_filter(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Return df filtered to the sidebar date range. Shows a notice when active."""
    if df.empty or "observation_date" not in df.columns:
        return df
    date_from = filters.get("date_from")
    date_to   = filters.get("date_to")
    if not date_from and not date_to:
        return df
    dates = pd.to_datetime(df["observation_date"], errors="coerce")
    mask  = pd.Series(True, index=df.index)
    if date_from:
        mask &= dates >= pd.Timestamp(date_from)
    if date_to:
        mask &= dates <= pd.Timestamp(date_to)
    filtered = df[mask]
    if filtered.empty:
        st.info("ℹ️ No records match the selected date range. Adjust the sidebar filters to show data.")
    else:
        label_parts = []
        if date_from:
            label_parts.append(f"from {date_from}")
        if date_to:
            label_parts.append(f"to {date_to}")
        st.caption(f"🗓️ Date filter active: {', '.join(label_parts)} — {len(filtered):,} of {len(df):,} rows shown.")
    return filtered


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    file_buf, fname, config, filters = sidebar()

    st.title("📦 PackTruth – Hidden Inflation Detector")
    st.markdown(
        "Upload your retail dataset and PackTruth will automatically detect "
        "**shrinkflation**, **hidden price increases**, and **unit-price inflation**, "
        "then explain the consumer financial impact."
    )

    # ── Idle state: no file uploaded yet ────────────────────────────────────
    if file_buf is None:
        st.info("👈  Upload a dataset using the sidebar to begin analysis.")
        _show_format_guide()
        # Clear any stale results from a previous session
        for key in ("result", "cache_key", "upload_fname"):
            st.session_state.pop(key, None)
        return

    # ── Build a cache key that includes filename + thresholds ────────────────
    cache_key = (
        f"{fname}"
        f"_{config.qty_decrease_threshold_pct}"
        f"_{config.price_change_tolerance_pct}"
        f"_{config.unit_price_increase_min_pct}"
    )

    # Detect when the uploaded file changes (different name or new upload)
    prev_fname = st.session_state.get("upload_fname", "")
    if prev_fname != fname:
        # New file — clear all stale state so the new file is processed fresh
        for key in ("result", "cache_key"):
            st.session_state.pop(key, None)
        st.session_state["upload_fname"] = fname

    # ── Run pipeline only when cache is stale ───────────────────────────────
    if st.session_state.get("cache_key") != cache_key:
        with st.spinner("🔄 Processing dataset…"):
            try:
                result: PipelineResult = run_pipeline(
                    source=file_buf,
                    filename=fname,
                    detection_config=config,
                    persist=True,
                    run_part3_analytics=True,
                    run_part4_analytics=True,
                )
            except Exception as exc:
                st.error(f"Unexpected error during processing: {exc}")
                st.session_state.pop("cache_key", None)
                return
        st.session_state["result"]    = result
        st.session_state["cache_key"] = cache_key

    result: PipelineResult = st.session_state["result"]

    # ── Pipeline errors ──────────────────────────────────────────────────────
    if not result.success:
        for err in result.errors:
            st.error(f"❌ {err}")
        st.info("Please check your file format and try uploading again.")
        return

    # ── Non-fatal warnings ───────────────────────────────────────────────────
    if result.warnings:
        with st.expander("⚠️ Processing warnings", expanded=False):
            for w in result.warnings:
                st.warning(w)

    p3 = result.part3   # Part3Result or None
    p4 = result.part4   # Part4Result or None

    # ── Build tab list dynamically: only include tabs that have data ─────────
    # Always-present tabs (Part 1/2)
    tab_defs = [
        ("📊 Overview",          lambda: _tab_overview(result, filters)),
        ("🗂️ Data Quality",      lambda: _tab_data_quality(result)),
        ("💡 Insights",          lambda: _tab_insights(result)),
        ("📉 Shrinkflation",     lambda: _tab_shrinkflation(result, filters)),
        ("🏷️ Products",          lambda: _tab_products(result, filters)),
        ("🏢 Brands & Categories", lambda: _tab_brands_categories(result)),
        ("🏪 Stores",            lambda: _tab_stores(result)),
        ("📋 Data Explorer",     lambda: _tab_data_explorer(result)),
        ("🔧 Column Mapping",    lambda: _tab_column_mapping(result)),
        ("📜 Audit Log",         lambda: _tab_audit_log(result)),
    ]

    # Part 3 tabs — only shown when Part 3 produced results
    p3_has_timelines  = p3 is not None and not p3.product_timelines.empty
    p3_has_brand      = p3 is not None and not p3.brand_intel.empty
    p3_has_category   = p3 is not None and not p3.category_intel.empty
    p3_has_store      = p3 is not None
    p3_has_consumer   = p3 is not None and not p3.consumer_impact_df.empty
    p3_has_trends     = p3 is not None and not p3.monthly_trends_df.empty
    p3_has_insights   = p3 is not None and bool(p3.advanced_insights)
    has_events        = not result.analysis_df.empty and "event_category" in result.analysis_df.columns
    has_reports       = True  # always show; buttons are gated inside

    if p3_has_timelines:
        tab_defs.append(("🔬 Product Intelligence", lambda: _tab_product_intelligence(result, p3, filters)))
    if p3_has_brand:
        tab_defs.append(("📊 Brand Intelligence",   lambda: _tab_brand_intelligence(p3)))
    if p3_has_category:
        tab_defs.append(("📈 Category Inflation",   lambda: _tab_category_inflation(p3)))
    if p3_has_store:
        tab_defs.append(("🏪 Store Benchmarking",   lambda: _tab_store_benchmarking(p3, result)))
    if p3_has_consumer:
        tab_defs.append(("💰 Consumer Impact",      lambda: _tab_consumer_impact(p3)))
    if p3_has_trends:
        tab_defs.append(("📅 Trend Analysis",       lambda: _tab_trend_analysis(p3, filters)))
    if has_events:
        tab_defs.append(("🔎 Evidence Explorer",    lambda: _tab_evidence_explorer(result, filters)))
    if p3_has_insights:
        tab_defs.append(("💡 Explainable Insights", lambda: _tab_explainable_insights(p3)))

    tab_defs.append(("⬇️ Download Reports", lambda: _tab_download_reports(result, p3)))

    # Part 4 tabs — only shown when Part 4 succeeded
    p4_ok = p4 is not None and p4.success
    if p4_ok:
        p4_has_anomaly  = p4.anomaly  is not None and p4.anomaly.success
        p4_has_forecast = p4.forecast is not None and p4.forecast.success
        p4_has_alerts   = p4.alerts   is not None and p4.alerts.success
        p4_has_ai       = p4.ai_insights is not None and p4.ai_insights.success
        p4_has_eval     = p4.evaluation  is not None and p4.evaluation.success

        if p4_has_anomaly:
            tab_defs.append(("🤖 Anomaly Detection",  lambda: _tab_p4_anomaly(p4)))
        if p4_has_forecast:
            tab_defs.append(("📈 Price Forecasting",  lambda: _tab_p4_forecasting(p4)))
        if p4_has_alerts:
            tab_defs.append(("🚨 Early Warnings",     lambda: _tab_p4_alerts(p4)))
        if p4_has_ai:
            tab_defs.append(("🧠 AI Insights",        lambda: _tab_p4_ai_insights(p4)))
        if p4_has_eval:
            tab_defs.append(("📐 Model Evaluation",   lambda: _tab_p4_model_evaluation(p4)))

    # ── Render tabs ──────────────────────────────────────────────────────────
    labels    = [t[0] for t in tab_defs]
    renderers = [t[1] for t in tab_defs]
    tabs = st.tabs(labels)
    for tab, renderer in zip(tabs, renderers):
        with tab:
            renderer()


# ══════════════════════════════════════════════════════════════════════════════
# Part 1/2 Tabs
# ══════════════════════════════════════════════════════════════════════════════

def _tab_overview(result: PipelineResult, filters: dict):
    m = result.dashboard_metrics
    st.subheader("Dashboard Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Products",       m.total_products)
    c2.metric("Total Brands",         m.total_brands)
    c3.metric("Total Stores",         m.total_stores)
    c4.metric("Total Observations",   m.total_observations)
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Shrinkflation Cases",  m.shrinkflation_cases)
    c6.metric("Price Increase Cases", m.price_increase_cases)
    avg_inf = f"{m.avg_unit_price_inflation_pct:+.2f}%" if m.avg_unit_price_inflation_pct is not None else "N/A"
    c7.metric("Avg Unit-Price Inflation", avg_inf)
    c8.metric(
        "Highest-Impact Product",
        (m.highest_impact_product or "N/A")[:25],
        delta=f"{m.highest_impact_product_up_change:+.1f}%" if m.highest_impact_product_up_change else None,
    )
    if m.date_range_start and m.date_range_end:
        st.caption(f"📅 Dataset spans **{m.date_range_start}** to **{m.date_range_end}**")

    st.markdown("---")
    df = _apply_date_filter(result.analysis_df, filters)
    if not df.empty and "event_category" in df.columns:
        ec_counts = df["event_category"].value_counts().reset_index()
        ec_counts.columns = ["Event Category", "Count"]
        fig = px.pie(
            ec_counts, names="Event Category", values="Count",
            title="Distribution of Transition Event Categories",
            color="Event Category", color_discrete_map=EVENT_COLOUR_MAP, hole=0.4,
        )
        st.plotly_chart(fig, use_container_width=True)


def _tab_data_quality(result: PipelineResult):
    pr = result.profiling_result
    st.subheader("Data Quality Report")
    score_color = "green" if pr.quality_score >= 80 else ("orange" if pr.quality_score >= 60 else "red")
    st.markdown(
        f"### Data Quality Score: <span style='color:{score_color};font-size:2rem;font-weight:bold'>"
        f"{pr.quality_score:.0f}/100</span>",
        unsafe_allow_html=True,
    )
    if pr.quality_deductions:
        with st.expander("Issues affecting score", expanded=True):
            for d in pr.quality_deductions:
                st.warning(d)
    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Basic Statistics**")
        stats_df = pd.DataFrame({
            "Metric": [
                "Total Rows", "Total Columns", "Unique Products", "Unique Brands",
                "Unique Categories", "Unique Stores", "Duplicate Rows",
                "Invalid Prices", "Invalid Quantities",
            ],
            "Value": [
                pr.total_rows, pr.total_cols, pr.unique_products, pr.unique_brands,
                pr.unique_categories, pr.unique_stores, pr.duplicate_rows,
                pr.invalid_prices, pr.invalid_quantities,
            ],
        })
        st.dataframe(stats_df, use_container_width=True, hide_index=True)
    with c2:
        missing_df = pd.DataFrame({
            "Column": list(pr.missing_pct.keys()),
            "Missing %": list(pr.missing_pct.values()),
        }).sort_values("Missing %", ascending=False)
        fig = px.bar(
            missing_df.head(15), x="Column", y="Missing %",
            title="Top 15 Columns by Missing Values",
            color="Missing %", color_continuous_scale="Reds",
        )
        st.plotly_chart(fig, use_container_width=True)


def _tab_insights(result: PipelineResult):
    st.subheader("Automatic Insights")
    if not result.insights:
        st.info("No insights generated for this dataset.")
        return
    for i, insight in enumerate(result.insights, 1):
        low = insight.lower()
        if "insufficient" in low:
            st.warning(f"{i}. {insight}")
        elif any(w in low for w in ["shrinkflation", "increase", "inflation"]):
            st.error(f"🚨 {i}. {insight}")
        else:
            st.success(f"✅ {i}. {insight}")


def _tab_shrinkflation(result: PipelineResult, filters: dict):
    st.subheader("Shrinkflation & Hidden Inflation Analysis")
    df = _apply_date_filter(result.analysis_df, filters)
    if df.empty or "event_category" not in df.columns:
        st.warning("No classified events available.")
        return

    if "observation_date" in df.columns and "is_shrinkflation" in df.columns:
        sf = df[df["is_shrinkflation"]]
        if not sf.empty:
            tl = (
                sf.groupby(pd.to_datetime(sf["observation_date"]).dt.to_period("M").astype(str))
                .size()
                .reset_index()
            )
            tl.columns = ["Month", "Shrinkflation Events"]
            fig = px.bar(
                tl, x="Month", y="Shrinkflation Events",
                title="Shrinkflation Events by Month",
                color_discrete_sequence=[COLOURS["shrinkflation"]],
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("✅ No shrinkflation events in the selected date range.")

    if "unit_price_change_pct" in df.columns:
        valid = df["unit_price_change_pct"].dropna()
        if not valid.empty:
            fig = px.histogram(
                valid, nbins=50,
                title="Distribution of Unit-Price Changes (%)",
                color_discrete_sequence=[COLOURS["accent"]],
            )
            fig.add_vline(x=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig, use_container_width=True)

    sf_df = result.product_summary_df
    if not sf_df.empty and "has_shrinkflation" in sf_df.columns:
        sf_prods = sf_df[sf_df["has_shrinkflation"]].sort_values(
            "unit_price_change_overall_pct", ascending=False
        )
        if not sf_prods.empty:
            display_cols = [
                c for c in [
                    "product_name", "brand_name", "category",
                    "shrinkflation_events", "unit_price_change_overall_pct", "qty_change_overall_pct",
                ] if c in sf_prods.columns
            ]
            st.markdown("**Products with Shrinkflation**")
            st.dataframe(sf_prods[display_cols], use_container_width=True, hide_index=True)


def _tab_products(result: PipelineResult, filters: dict):
    st.subheader("Product-Level Analysis")
    df = result.analysis_df
    if df.empty or "product_name" not in df.columns:
        st.warning("No product data available.")
        return
    products = sorted(df["product_name"].dropna().unique().tolist())
    selected = st.selectbox("Select a product", products, key="p1_product")
    prod_df = _apply_date_filter(
        df[df["product_name"] == selected].sort_values("observation_date"),
        filters,
    )
    if prod_df.empty:
        return
    col1, col2 = st.columns(2)
    price_col = _pick_price_col(prod_df)
    with col1:
        if price_col and "observation_date" in prod_df.columns:
            fig = px.line(
                prod_df, x="observation_date", y=price_col,
                title=f"{selected} – Price History", markers=True,
            )
            st.plotly_chart(fig, use_container_width=True)
    with col2:
        if "unit_price_inr" in prod_df.columns:
            fig = px.line(
                prod_df, x="observation_date", y="unit_price_inr",
                title=f"{selected} – Unit Price History", markers=True,
                color_discrete_sequence=[COLOURS["shrinkflation"]],
            )
            st.plotly_chart(fig, use_container_width=True)
    if "net_quantity" in prod_df.columns:
        fig = px.line(
            prod_df, x="observation_date", y="net_quantity",
            title=f"{selected} – Package Quantity History", markers=True,
        )
        st.plotly_chart(fig, use_container_width=True)


def _tab_brands_categories(result: PipelineResult):
    st.subheader("Brand & Category Analysis")
    col1, col2 = st.columns(2)
    with col1:
        bdf = result.brand_analytics
        if not bdf.empty and "brand_name" in bdf.columns and "avg_unit_price_change_pct" in bdf.columns:
            fig = px.bar(
                bdf.sort_values("avg_unit_price_change_pct", ascending=False).head(20),
                x="brand_name", y="avg_unit_price_change_pct",
                title="Avg Unit-Price Change by Brand (%)",
                color="avg_unit_price_change_pct", color_continuous_scale="RdYlGn_r",
            )
            fig.update_layout(xaxis_tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No brand analytics available for this dataset.")
    with col2:
        cdf = result.category_analytics
        if not cdf.empty and "category" in cdf.columns and "avg_unit_price_change_pct" in cdf.columns:
            fig = px.bar(
                cdf.sort_values("avg_unit_price_change_pct", ascending=False),
                x="category", y="avg_unit_price_change_pct",
                title="Avg Unit-Price Change by Category (%)",
                color="avg_unit_price_change_pct", color_continuous_scale="RdYlGn_r",
            )
            fig.update_layout(xaxis_tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No category analytics available for this dataset.")


def _tab_stores(result: PipelineResult):
    st.subheader("Store Comparison")
    sdf = result.store_analytics
    if sdf.empty or "store_name" not in sdf.columns:
        st.info("No store data available. Ensure your dataset has a store/retailer column.")
        return
    if "avg_price" in sdf.columns:
        fig = px.bar(
            sdf.sort_values("avg_price"), x="store_name", y="avg_price",
            title="Average Price by Store",
            color="avg_price", color_continuous_scale="Blues",
        )
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(sdf, use_container_width=True, hide_index=True)


def _tab_data_explorer(result: PipelineResult):
    st.subheader("Data Explorer")
    view = st.radio(
        "View",
        ["Processed & Analysed", "Cleaned", "Original Upload"],
        horizontal=True,
        key="data_explorer_view",
    )
    df_map = {
        "Processed & Analysed": result.analysis_df,
        "Cleaned":               result.cleaned_df,
        "Original Upload":       result.raw_df,
    }
    df    = df_map[view]
    label = view.lower().replace(" & ", "_").replace(" ", "_")
    if df.empty:
        st.warning("No data available for this view.")
        return
    st.caption(f"{len(df):,} rows × {len(df.columns)} columns")
    if "product_name" in df.columns:
        products = ["All"] + sorted(df["product_name"].dropna().unique().tolist())
        sel = st.selectbox("Filter by product", products, key=f"explorer_{label}")
        if sel != "All":
            df = df[df["product_name"] == sel]
    st.dataframe(df, use_container_width=True, height=400)
    st.download_button(
        f"⬇️ Download {view} CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=f"packtruth_{label}.csv",
        mime="text/csv",
    )


def _tab_column_mapping(result: PipelineResult):
    st.subheader("Column Mapping")
    mr = result.mapping_result
    if not mr.mapping:
        st.warning("No column mapping available.")
        return
    rows = [
        {
            "Schema Field": sf,
            "Your Column":  oc,
            "Confidence":   f"{mr.confidence.get(sf, 1.0):.0%}",
            "Status":       "✅ Mapped" if mr.confidence.get(sf, 1.0) >= 0.75 else "⚠️ Low confidence",
        }
        for sf, oc in mr.mapping.items()
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if mr.unmapped_schema:
        st.warning(f"Schema fields not found in your dataset: `{', '.join(mr.unmapped_schema)}`")


def _tab_audit_log(result: PipelineResult):
    st.subheader("Data Transformation Audit Log")
    audit_df = result.audit_log.to_dataframe()
    if audit_df.empty:
        st.success("✅ No data transformations were applied.")
        return
    st.caption(f"{len(audit_df):,} transformation(s) recorded.")
    st.dataframe(audit_df, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download Audit Log CSV",
        data=audit_df.to_csv(index=False).encode("utf-8"),
        file_name="packtruth_audit_log.csv",
        mime="text/csv",
    )


# ══════════════════════════════════════════════════════════════════════════════
# Part 3 Tabs
# ══════════════════════════════════════════════════════════════════════════════

def _tab_product_intelligence(result: PipelineResult, p3, filters: dict):
    st.subheader("Product Intelligence – Deep Dive")
    df = result.analysis_df
    products = sorted(df["product_name"].dropna().unique().tolist()) if "product_name" in df.columns else []
    if not products:
        st.warning("No products found.")
        return

    selected = st.selectbox("Select product", products, key="p3_product")

    from packtruth.core.product_intelligence import product_period_comparison, compute_price_volatility

    comparison = product_period_comparison(df, selected)
    volatility  = compute_price_volatility(df)

    st.markdown("### Period-to-Period Comparison")
    if not comparison.empty and "sufficient_data" in comparison.columns:
        st.dataframe(comparison, use_container_width=True, hide_index=True)
    else:
        st.info("Insufficient comparison data for this product.")

    prod_df = _apply_date_filter(
        p3.product_timelines[p3.product_timelines["product_name"] == selected],
        filters,
    )
    if not prod_df.empty:
        col1, col2 = st.columns(2)
        price_col = _pick_price_col(prod_df)
        with col1:
            if price_col:
                fig = px.line(prod_df, x="observation_date", y=price_col, color="store_name",
                              title=f"{selected} – Price by Store", markers=True)
                st.plotly_chart(fig, use_container_width=True)
        with col2:
            if "unit_price_inr" in prod_df.columns:
                fig = px.line(prod_df, x="observation_date", y="unit_price_inr", color="store_name",
                              title=f"{selected} – Unit Price by Store", markers=True,
                              color_discrete_sequence=px.colors.qualitative.Set1)
                st.plotly_chart(fig, use_container_width=True)
        if "net_quantity" in prod_df.columns:
            fig = px.line(prod_df, x="observation_date", y="net_quantity", color="store_name",
                          title=f"{selected} – Package Quantity History", markers=True)
            st.plotly_chart(fig, use_container_width=True)
        if "event_category" in prod_df.columns:
            st.markdown("**Classified Events**")
            event_cols = [c for c in [
                "observation_date", "store_name", "quantity_unit", "net_quantity",
                "unit_price_inr", "event_category", "detection_note",
            ] if c in prod_df.columns]
            st.dataframe(prod_df[event_cols], use_container_width=True, hide_index=True)

    if not volatility.empty and "product_name" in volatility.columns:
        prod_vol = volatility[volatility["product_name"] == selected]
        if not prod_vol.empty:
            st.markdown("**Price Volatility (CV of unit price)**")
            st.dataframe(prod_vol, use_container_width=True, hide_index=True)


def _tab_brand_intelligence(p3):
    st.subheader("Brand Intelligence")
    bdf = p3.brand_intel
    col1, col2 = st.columns(2)
    with col1:
        if "median_up_change_pct" in bdf.columns:
            top = bdf.dropna(subset=["median_up_change_pct"]).head(20)
            fig = px.bar(top, x="brand_name", y="median_up_change_pct",
                         title="Median Unit-Price Change by Brand (%)",
                         color="median_up_change_pct", color_continuous_scale="RdYlGn_r",
                         hover_data=["n_products", "n_comparable_periods"])
            fig.update_layout(xaxis_tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
    with col2:
        if "n_shrinkflation_events" in bdf.columns:
            top_sf = bdf.sort_values("n_shrinkflation_events", ascending=False).head(15)
            fig = px.bar(top_sf, x="brand_name", y="n_shrinkflation_events",
                         title="Shrinkflation Events by Brand",
                         color_discrete_sequence=[COLOURS["shrinkflation"]],
                         hover_data=["n_products"])
            fig.update_layout(xaxis_tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Full Brand Intelligence Table**")
    st.dataframe(bdf, use_container_width=True, hide_index=True)


def _tab_category_inflation(p3):
    st.subheader("Category Inflation Analysis")
    cdf = p3.category_intel
    col1, col2 = st.columns(2)
    with col1:
        if "median_up_change_pct" in cdf.columns:
            fig = px.bar(cdf.dropna(subset=["median_up_change_pct"]),
                         x="category", y="median_up_change_pct",
                         title="Median Unit-Price Change by Category (%)",
                         color="median_up_change_pct", color_continuous_scale="RdYlGn_r",
                         hover_data=["n_products", "n_brands", "n_shrinkflation_events"])
            fig.update_layout(xaxis_tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
    with col2:
        if "q25_up_change_pct" in cdf.columns and "q75_up_change_pct" in cdf.columns:
            fig = go.Figure()
            for _, row in cdf.dropna(subset=["q25_up_change_pct", "q75_up_change_pct"]).iterrows():
                fig.add_trace(go.Box(
                    name=str(row["category"]),
                    q1=[row["q25_up_change_pct"]], median=[row["median_up_change_pct"]],
                    q3=[row["q75_up_change_pct"]], lowerfence=[row["median_up_change_pct"]],
                    upperfence=[row["max_up_change_pct"]],
                ))
            fig.update_layout(title="Unit-Price Change Distribution by Category (%)")
            st.plotly_chart(fig, use_container_width=True)
    st.dataframe(cdf, use_container_width=True, hide_index=True)


def _tab_store_benchmarking(p3, result: PipelineResult):
    st.subheader("Store Benchmarking")
    df = result.analysis_df
    products = sorted(df["product_name"].dropna().unique().tolist()) if "product_name" in df.columns else []
    if products:
        sel_prod = st.selectbox("Product to compare across stores", products, key="store_bench_prod")
        from packtruth.core.store_benchmarking import find_cheapest_store_for_product
        store_rank = find_cheapest_store_for_product(df, sel_prod)
        if not store_rank.empty and "message" not in store_rank.columns:
            st.markdown(f"**Store prices for '{sel_prod}'**")
            fig = px.bar(store_rank, x="store_name", y="avg_price",
                         title=f"{sel_prod} – Average Price by Store",
                         color="avg_price", color_continuous_scale="Blues",
                         hover_data=[c for c in ["avg_unit_price", "n_observations"] if c in store_rank.columns])
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(store_rank, use_container_width=True, hide_index=True)
        else:
            st.info("Insufficient data to compare stores for this product.")
    if p3.store_summary_df is not None and not p3.store_summary_df.empty:
        st.markdown("**Overall Store Summary**")
        st.dataframe(p3.store_summary_df, use_container_width=True, hide_index=True)
    if p3.store_benchmark is not None and not p3.store_benchmark.empty and "price_spread_pct" in p3.store_benchmark.columns:
        st.markdown("**Products with Highest Price Spread Across Stores**")
        top_spread = (
            p3.store_benchmark
            .dropna(subset=["price_spread_pct"])
            .sort_values("price_spread_pct", ascending=False)
            .head(15)
        )
        fig = px.bar(top_spread, x="product_name", y="price_spread_pct",
                     title="Price Spread (%) for Same Product Across Stores",
                     color="price_spread_pct", color_continuous_scale="Oranges",
                     hover_data=[c for c in ["cheapest_store", "most_expensive_store", "observation_month"] if c in top_spread.columns])
        fig.update_layout(xaxis_tickangle=45)
        st.plotly_chart(fig, use_container_width=True)


def _tab_consumer_impact(p3):
    st.subheader("Consumer Financial Impact")
    impact  = p3.consumer_impact_df
    summary = p3.impact_summary_df
    st.markdown(
        "> **Note:** 'Equivalent-quantity cost' is a theoretical calculation — "
        "the cost to purchase the original quantity at the new unit price. "
        "This is **not** actual customer expenditure unless confirmed by sales data."
    )
    col1, col2 = st.columns(2)
    with col1:
        valid = impact[impact.get("sufficient_data", pd.Series(False, index=impact.index)) == True]  # noqa: E712
        if not valid.empty and "additional_cost_pct" in valid.columns:
            top = valid.dropna(subset=["additional_cost_pct"]).sort_values("additional_cost_pct", ascending=False).head(15)
            fig = px.bar(top, x="product_name", y="additional_cost_pct",
                         title="Effective Cost Increase per Original Package (%)",
                         color="impact_type",
                         hover_data=[c for c in ["old_qty", "new_qty", "quantity_unit", "old_price", "new_price"] if c in top.columns])
            fig.update_layout(xaxis_tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
    with col2:
        if not summary.empty and "impact_type" in summary.columns:
            fig = px.pie(summary, names="impact_type", values="n_events",
                         title="Consumer Impact Types Distribution", hole=0.4)
            st.plotly_chart(fig, use_container_width=True)
    if not summary.empty:
        st.markdown("**Impact Summary by Product**")
        st.dataframe(summary, use_container_width=True, hide_index=True)
    st.markdown("**Detailed Consumer Impact Events**")
    st.dataframe(impact, use_container_width=True, hide_index=True)


def _tab_trend_analysis(p3, filters: dict):
    st.subheader("Historical Trend Analysis")
    monthly  = p3.monthly_trends_df
    quarterly = p3.quarterly_trends_df

    # Apply date filter to trend data where possible
    monthly_view = _apply_date_filter(monthly, filters) if "observation_date" in monthly.columns else monthly

    col1, col2 = st.columns(2)
    with col1:
        obs = monthly_view[monthly_view.get("is_gap", pd.Series(False, index=monthly_view.index)) != True]  # noqa: E712
        if not obs.empty and "avg_up_change_pct" in obs.columns:
            fig = px.line(obs, x="period", y="avg_up_change_pct",
                          title="Monthly Avg Unit-Price Change (%)", markers=True)
            fig.add_hline(y=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig, use_container_width=True)
    with col2:
        if not obs.empty and "n_shrinkflation_events" in obs.columns:
            fig = px.bar(obs, x="period", y="n_shrinkflation_events",
                         title="Monthly Shrinkflation Events",
                         color_discrete_sequence=[COLOURS["shrinkflation"]])
            st.plotly_chart(fig, use_container_width=True)

    gap_months = int(monthly.get("is_gap", pd.Series(False, index=monthly.index)).sum())
    if gap_months > 0:
        st.warning(f"⚠️ {gap_months} month(s) with no observations detected (shown as gaps, not invented).")

    st.markdown("**Monthly Trend Table**")
    st.dataframe(monthly, use_container_width=True, hide_index=True)
    if quarterly is not None and not quarterly.empty:
        st.markdown("**Quarterly Trend Table**")
        st.dataframe(quarterly, use_container_width=True, hide_index=True)


def _tab_evidence_explorer(result: PipelineResult, filters: dict):
    st.subheader("Shrinkflation Evidence Explorer")
    df = _apply_date_filter(result.analysis_df, filters)
    if df.empty or "event_category" not in df.columns:
        st.info("No classified events.")
        return
    col1, col2, col3 = st.columns(3)
    with col1:
        cats = ["All"] + sorted(df["event_category"].dropna().unique().tolist())
        sel_cat = st.selectbox("Event Category", cats, key="ev_cat")
    with col2:
        prods = ["All"] + (sorted(df["product_name"].dropna().unique().tolist()) if "product_name" in df.columns else [])
        sel_prod = st.selectbox("Product", prods, key="ev_prod")
    with col3:
        brands = ["All"] + (sorted(df["brand_name"].dropna().unique().tolist()) if "brand_name" in df.columns else [])
        sel_brand = st.selectbox("Brand", brands, key="ev_brand")
    filtered = df.copy()
    if sel_cat  != "All": filtered = filtered[filtered["event_category"] == sel_cat]
    if sel_prod != "All": filtered = filtered[filtered["product_name"]   == sel_prod]
    if sel_brand!= "All": filtered = filtered[filtered["brand_name"]     == sel_brand]
    if filtered.empty:
        st.info("No events match the selected filters.")
        return
    st.caption(f"{len(filtered):,} events shown")
    display_cols = [c for c in [
        "observation_date", "product_name", "brand_name", "category", "store_name",
        "quantity_unit", "net_quantity", "prev_net_quantity", "quantity_change_pct",
        "unit_price_inr", "prev_unit_price_inr", "unit_price_change_pct",
        "event_category", "detection_note",
    ] if c in filtered.columns]
    st.dataframe(filtered[display_cols], use_container_width=True, height=500, hide_index=True)
    st.download_button(
        "⬇️ Download Filtered Events CSV",
        data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
        file_name="packtruth_evidence.csv",
        mime="text/csv",
    )


def _tab_explainable_insights(p3):
    st.subheader("Explainable Insights")
    st.markdown(
        "Every insight below is backed by data from your uploaded dataset. "
        "Evidence values are shown alongside each finding."
    )
    severity_icon = {"ALERT": "🚨", "WARNING": "⚠️", "INFO": "ℹ️"}
    for ins in p3.advanced_insights:
        icon = severity_icon.get(ins.get("severity", "INFO"), "ℹ️")
        with st.expander(f"{icon} [{ins.get('category', '')}] {ins.get('title', '')}", expanded=False):
            st.markdown(ins.get("text", ""))
            ev = ins.get("evidence", {})
            if ev and str(ev) not in ("", "{}"):
                st.markdown("**Supporting evidence:**")
                st.json(ev)
            st.caption(
                f"Period: {ins.get('comparison_period', '')} | "
                f"Observations: {ins.get('n_observations', 0)} | "
                f"Sufficient data: {ins.get('sufficient_data', False)}"
            )


def _tab_download_reports(result: PipelineResult, p3):
    st.subheader("Downloadable Reports")
    st.markdown("All reports include generation timestamps. The original uploaded data is never modified.")
    p3_ok = p3 is not None
    sid   = result.session_id
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Core Reports**")
        if not result.analysis_df.empty:
            st.download_button(
                "⬇️ Shrinkflation Events CSV",
                data=shrinkflation_events_report(result.analysis_df, sid),
                file_name="shrinkflation_events.csv", mime="text/csv",
            )
        if not result.cleaned_df.empty:
            st.download_button(
                "⬇️ Cleaned Dataset CSV",
                data=result.cleaned_df.to_csv(index=False).encode("utf-8"),
                file_name="cleaned_data.csv", mime="text/csv",
            )
        audit_df = result.audit_log.to_dataframe()
        if not audit_df.empty:
            st.download_button(
                "⬇️ Audit Log CSV",
                data=audit_df.to_csv(index=False).encode("utf-8"),
                file_name="audit_log.csv", mime="text/csv",
            )
    with col2:
        st.markdown("**Advanced Reports**")
        if p3_ok and not p3.product_timelines.empty:
            st.download_button(
                "⬇️ Product Analysis CSV",
                data=product_analysis_report(p3.product_timelines, sid),
                file_name="product_analysis.csv", mime="text/csv",
            )
        if p3_ok and not p3.brand_intel.empty:
            st.download_button(
                "⬇️ Brand Intelligence CSV",
                data=brand_analysis_report(p3.brand_intel, sid),
                file_name="brand_intelligence.csv", mime="text/csv",
            )
        if p3_ok and not p3.category_intel.empty:
            st.download_button(
                "⬇️ Category Analysis CSV",
                data=category_analysis_report(p3.category_intel, sid),
                file_name="category_intelligence.csv", mime="text/csv",
            )
        if p3_ok and not p3.consumer_impact_df.empty:
            st.download_button(
                "⬇️ Consumer Impact CSV",
                data=consumer_impact_report(p3.consumer_impact_df, p3.impact_summary_df, sid),
                file_name="consumer_impact.csv", mime="text/csv",
            )
        if p3_ok and p3.advanced_insights:
            st.download_button(
                "⬇️ Insights Report CSV",
                data=insights_report(p3.advanced_insights, sid),
                file_name="insights.csv", mime="text/csv",
            )
    if not p3_ok:
        st.info("Advanced reports are available after a dataset with sufficient product history is uploaded.")


# ══════════════════════════════════════════════════════════════════════════════
# Part 4 Tab Renderers
# ══════════════════════════════════════════════════════════════════════════════

def _tab_p4_anomaly(p4):
    st.header("🤖 AI Anomaly Detection")
    anom = p4.anomaly
    if anom.anomalies_df.empty:
        st.success("✅ No significant anomalies detected in this dataset.")
        with st.expander("ℹ️ About Anomaly Detection"):
            _anomaly_about()
        return
    adf = anom.anomalies_df.copy()
    n       = len(adf)
    n_high  = int((adf["severity"] == "HIGH_RISK").sum())
    n_warn  = int((adf["severity"] == "WARNING").sum())
    n_info  = int((adf["severity"] == "INFORMATIONAL").sum())
    n_rev   = int((adf["severity"] == "REQUIRES_VERIFICATION").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Anomalies", n)
    c2.metric("🔴 High Risk",    n_high)
    c3.metric("🟡 Warning",      n_warn)
    c4.metric("🔵 Informational", n_info + n_rev)
    st.markdown("---")
    sev_filter = st.multiselect(
        "Filter by severity",
        options=["HIGH_RISK", "WARNING", "REQUIRES_VERIFICATION", "INFORMATIONAL"],
        default=["HIGH_RISK", "WARNING"],
        key="p4_anom_sev",
    )
    display_df = adf[adf["severity"].isin(sev_filter)] if sev_filter else adf
    if display_df.empty:
        st.info("No anomalies match the selected severity filters.")
    else:
        if "product_name" in display_df.columns and "anomaly_score" in display_df.columns:
            fig = px.scatter(
                display_df, x="observation_date", y="anomaly_score", color="severity",
                hover_data=["product_name", "anomaly_feature", "anomaly_reason"],
                title="Anomaly Score Timeline",
                color_discrete_map={
                    "HIGH_RISK": "#e63946", "WARNING": "#f4a261",
                    "REQUIRES_VERIFICATION": "#9d4edd", "INFORMATIONAL": "#adb5bd",
                },
            )
            st.plotly_chart(fig, use_container_width=True)
        if "detection_method" in display_df.columns:
            mc = display_df["detection_method"].value_counts().reset_index()
            mc.columns = ["Method", "Count"]
            fig2 = px.bar(mc, x="Method", y="Count", title="Anomalies by Detection Method", color="Method")
            st.plotly_chart(fig2, use_container_width=True)
        st.markdown("#### Anomaly Details")
        dcols = [c for c in [
            "product_name", "brand_name", "category", "store_name",
            "observation_date", "quantity_unit", "detection_method",
            "anomaly_feature", "anomaly_score", "observed_value",
            "reference_value", "pct_deviation", "severity", "anomaly_reason",
        ] if c in display_df.columns]
        st.dataframe(display_df[dcols], use_container_width=True)
        st.download_button(
            "⬇️ Download Anomalies CSV",
            data=display_df.to_csv(index=False).encode("utf-8"),
            file_name="packtruth_anomalies.csv", mime="text/csv",
        )
    with st.expander("ℹ️ About Anomaly Detection"):
        _anomaly_about()


def _anomaly_about():
    st.markdown("""
**Methods used:**
- **Z-Score (Robust MAD-based):** Flags observations deviating significantly from the product/unit median.
- **Isolation Forest:** Density-based multi-feature outlier detection per unit group.
- **Store Divergence:** Flags stores where a product's unit price diverges unusually from other stores.

**Important:** An anomaly is NOT automatically shrinkflation. A price spike can be anomalous without any
package reduction. Anomaly scores are relative to the uploaded dataset — they do not represent absolute
accuracy claims.
    """)


def _tab_p4_forecasting(p4):
    st.header("📈 Price Forecasting")
    fc_result = p4.forecast
    forecasts = [fs for fs in fc_result.product_forecasts if fs.sufficient_data]
    if not forecasts:
        st.info(
            "Insufficient historical data to generate forecasts for any product. "
            "A minimum of 6 monthly observations per product is required."
        )
        # Show insufficient products list
        all_fs = fc_result.product_forecasts
        if all_fs:
            st.markdown("**Products without sufficient history:**")
            rows = [{"Product": fs.product_name, "Unit": fs.quantity_unit,
                     "Observations": len(fs.history_df), "Reason": fs.message or "Insufficient data"}
                    for fs in all_fs if not fs.sufficient_data]
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        return

    product_options = [fs.product_name for fs in forecasts]
    selected = st.selectbox("Select product to forecast", options=product_options, key="p4_fc_prod")
    fs_sel = next((fs for fs in forecasts if fs.product_name == selected), None)
    if fs_sel is None:
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model",          fs_sel.model_used)
    c2.metric("Training Obs.",  fs_sel.n_training)
    c3.metric("Model RMSE",     f"{fs_sel.model_rmse:.4g}" if fs_sel.model_rmse else "N/A")
    c4.metric("Beat Baseline?", "✅ Yes" if fs_sel.beat_baseline else "❌ No")

    hist_df = fs_sel.history_df.copy()
    fc_df   = fs_sel.forecast_df.copy()
    hist_df["date"] = pd.to_datetime(hist_df["date"], errors="coerce")
    fc_df["date"]   = pd.to_datetime(fc_df["date"],   errors="coerce")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist_df["date"], y=hist_df["unit_price_inr"],
        mode="lines+markers", name="Historical", line=dict(color="#264653"),
    ))
    fig.add_trace(go.Scatter(
        x=fc_df["date"], y=fc_df["unit_price_inr"],
        mode="lines+markers", name="Forecast (PREDICTION)",
        line=dict(color="#e63946", dash="dash"),
    ))
    if "lower_ci" in fc_df.columns and fc_df["lower_ci"].notna().any():
        fig.add_trace(go.Scatter(
            x=pd.concat([fc_df["date"], fc_df["date"].iloc[::-1]]),
            y=pd.concat([fc_df["upper_ci"], fc_df["lower_ci"].iloc[::-1]]),
            fill="toself", fillcolor="rgba(230,57,70,0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="95% CI", showlegend=True,
        ))
    fig.update_layout(
        title=f"Unit Price Forecast – {selected} [{fs_sel.quantity_unit}]",
        xaxis_title="Date", yaxis_title="Unit Price (INR)", legend_title="Series",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "⚠️ **[PREDICTION]** Forecasted values are statistical projections based on historical data. "
        "They are NOT confirmed future prices."
    )
    if not fc_df.empty:
        st.markdown("#### Forecast Values")
        st.dataframe(fc_df, use_container_width=True)

    if fc_result.category_forecasts:
        st.markdown("---")
        st.subheader("Category-Level Forecasts")
        cat_options = list(fc_result.category_forecasts.keys())
        sel_cat = st.selectbox("Select category forecast", options=cat_options, key="p4_fc_cat")
        cat_fs  = fc_result.category_forecasts.get(sel_cat)
        if cat_fs and cat_fs.sufficient_data and not cat_fs.forecast_df.empty:
            cat_hist = cat_fs.history_df.copy()
            cat_fc   = cat_fs.forecast_df.copy()
            cat_hist["date"] = pd.to_datetime(cat_hist["date"], errors="coerce")
            cat_fc["date"]   = pd.to_datetime(cat_fc["date"],   errors="coerce")
            fig_cat = go.Figure()
            fig_cat.add_trace(go.Scatter(x=cat_hist["date"], y=cat_hist["unit_price_inr"],
                                         mode="lines", name="Historical Median", line=dict(color="#264653")))
            fig_cat.add_trace(go.Scatter(x=cat_fc["date"], y=cat_fc["unit_price_inr"],
                                         mode="lines+markers", name="Forecast [PREDICTION]",
                                         line=dict(color="#f4a261", dash="dash")))
            fig_cat.update_layout(title=f"Category Forecast: {sel_cat}",
                                   xaxis_title="Date", yaxis_title="Median Unit Price (INR)")
            st.plotly_chart(fig_cat, use_container_width=True)
            st.caption("⚠️ Category forecast is a projection of median unit price — NOT a confirmed trend.")
        elif cat_fs:
            st.info(cat_fs.message or "Insufficient data for this category.")


def _tab_p4_alerts(p4):
    st.header("🚨 Early-Warning Alerts")
    alert_result = p4.alerts
    if not alert_result.alerts:
        st.success("✅ No alerts generated for this dataset.")
        return
    summary = alert_result.summary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Alerts",   summary.get("total", 0))
    c2.metric("🔴 High Risk",   summary.get("high_risk", 0))
    c3.metric("🟡 Warning",     summary.get("warning", 0))
    c4.metric("ℹ️ Informational", summary.get("informational", 0))
    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        source_data = {
            "Historical": summary.get("historical", 0),
            "Anomaly":    summary.get("anomaly", 0),
            "Forecast":   summary.get("forecast", 0),
        }
        if any(v > 0 for v in source_data.values()):
            fig_src = px.pie(values=list(source_data.values()), names=list(source_data.keys()),
                             title="Alerts by Source")
            st.plotly_chart(fig_src, use_container_width=True)
    with col_b:
        sev_data = {
            "HIGH_RISK":    summary.get("high_risk", 0),
            "WARNING":      summary.get("warning", 0),
            "INFORMATIONAL": summary.get("informational", 0),
            "REQUIRES_VERIFICATION": summary.get("requires_verification", 0),
        }
        fig_sev = px.bar(
            x=list(sev_data.keys()), y=list(sev_data.values()),
            title="Alerts by Severity", color=list(sev_data.keys()),
            color_discrete_map={"HIGH_RISK": "#e63946", "WARNING": "#f4a261",
                                 "INFORMATIONAL": "#adb5bd", "REQUIRES_VERIFICATION": "#9d4edd"},
        )
        st.plotly_chart(fig_sev, use_container_width=True)
    sev_filter = st.multiselect(
        "Filter by severity",
        options=["HIGH_RISK", "WARNING", "REQUIRES_VERIFICATION", "INFORMATIONAL"],
        default=["HIGH_RISK", "WARNING"],
        key="p4_alert_sev",
    )
    adf = alert_result.alerts_df.copy() if not alert_result.alerts_df.empty else pd.DataFrame()
    if not adf.empty and sev_filter:
        adf = adf[adf["severity"].isin(sev_filter)]
    if not adf.empty:
        st.info("⚠️ Alerts with **Source = FORECAST** are **predictions** based on statistical models, not confirmed events.")
        st.dataframe(adf, use_container_width=True)
        st.download_button(
            "⬇️ Download Alerts CSV",
            data=alert_result.alerts_df.to_csv(index=False).encode("utf-8"),
            file_name="packtruth_alerts.csv", mime="text/csv",
        )
    else:
        st.info("No alerts match the selected filters.")


def _tab_p4_ai_insights(p4):
    st.header("🧠 AI Explainable Insights")
    ai_ins = p4.ai_insights
    if not ai_ins.insights:
        st.info("No AI insights generated for this dataset.")
        return
    summary = ai_ins.summary
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Insights", summary.get("total", 0))
    c2.metric("🔴 High Risk",   summary.get("high_risk", 0))
    c3.metric("Predictions",    summary.get("predictions", 0))
    st.markdown("---")
    cat_opts = list({i.category for i in ai_ins.insights})
    sel_cats = st.multiselect("Filter by insight type", options=cat_opts, default=cat_opts, key="p4_ai_cats")
    sev_opts = ["HIGH_RISK", "WARNING", "REQUIRES_VERIFICATION", "INFORMATIONAL"]
    sel_sevs = st.multiselect("Filter by severity", options=sev_opts, default=sev_opts, key="p4_ai_sevs")
    shown = 0
    for ins in ai_ins.insights:
        if ins.category not in sel_cats or ins.severity not in sel_sevs:
            continue
        shown += 1
        icon = {"HIGH_RISK": "🔴", "WARNING": "🟡", "INFORMATIONAL": "🔵"}.get(ins.severity, "⚪")
        pred_badge = " **[PREDICTION]**" if ins.is_prediction else ""
        with st.expander(f"{icon} {ins.headline}{pred_badge}", expanded=(ins.severity == "HIGH_RISK")):
            st.markdown(f"**Category:** {ins.category} | **Severity:** {ins.severity} | **Source:** {ins.source_module}")
            st.markdown(ins.explanation)
            if ins.evidence:
                st.markdown("**Supporting Evidence:**")
                st.json(ins.evidence)
    if shown == 0:
        st.info("No insights match the selected filters.")
    if not ai_ins.insights_df.empty:
        st.markdown("---")
        st.download_button(
            "⬇️ Download AI Insights CSV",
            data=ai_ins.insights_df.to_csv(index=False).encode("utf-8"),
            file_name="packtruth_ai_insights.csv", mime="text/csv",
        )


def _tab_p4_model_evaluation(p4):
    st.header("📐 Model Performance & Evaluation")
    ev = p4.evaluation
    st.subheader("Anomaly Detection Evaluation")
    aev = ev.anomaly_evaluation
    if aev.sufficient_labels:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precision", f"{aev.precision:.3f}"           if aev.precision is not None else "N/A")
        c2.metric("Recall",    f"{aev.recall:.3f}"              if aev.recall    is not None else "N/A")
        c3.metric("F1-Score",  f"{aev.f1:.3f}"                  if aev.f1        is not None else "N/A")
        c4.metric("FP Rate",   f"{aev.false_positive_rate:.3f}" if aev.false_positive_rate is not None else "N/A")
        if aev.confusion_matrix:
            cm = aev.confusion_matrix
            st.markdown(f"Confusion Matrix: TP={cm['TP']}, FP={cm['FP']}, FN={cm['FN']}, TN={cm['TN']}")
    else:
        st.info(aev.evaluation_note or "No benchmark labels available. Anomaly scores reported without precision/recall.")
        st.metric("Anomalies Flagged", aev.n_detected)
        st.metric("Dataset Rows",      aev.n_samples)
    st.markdown("---")
    st.subheader("Forecasting Evaluation")
    fc_evals = [e for e in ev.forecast_evaluations if e.sufficient_data]
    if not fc_evals:
        st.info("No forecasting evaluations available (insufficient product history).")
    else:
        rows = [{
            "Product": e.product_name, "Unit": e.quantity_unit, "Model": e.model_name,
            "Train N": e.n_training, "Test N": e.n_test,
            "MAE": e.mae, "RMSE": e.rmse, "MAPE (%)": e.mape,
            "Baseline RMSE": e.baseline_rmse,
            "Beat Baseline": "✅" if e.beat_baseline else "❌",
        } for e in fc_evals]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        summary = ev.summary
        c1, c2, c3 = st.columns(3)
        c1.metric("Beat Baseline %", f"{summary.get('forecast_beat_baseline_pct', 'N/A')}%")
        c2.metric("Avg RMSE",   f"{summary.get('forecast_avg_rmse', 'N/A'):.4g}" if summary.get("forecast_avg_rmse") else "N/A")
        c3.metric("Avg MAPE %", f"{summary.get('forecast_avg_mape', 'N/A'):.4g}" if summary.get("forecast_avg_mape") else "N/A")
    with st.expander("ℹ️ Evaluation Methodology"):
        st.markdown("""
**Anomaly Detection**
- Unsupervised evaluation: anomaly scores reported; precision/recall requires benchmark labels.
- Methods: Isolation Forest, Z-score (MAD-based), Store Divergence.

**Forecasting**
- Chronological train/test split (last 25% held out for evaluation).
- Baseline: Naive last-value forecast.
- Metrics: MAE, RMSE, MAPE (MAPE omitted when actual values contain zeros).
- Model selection: ETS or ARIMA selected only if RMSE improves over SMA baseline.
- **No future data is used in model training** (chronological order strictly enforced).
        """)


# ══════════════════════════════════════════════════════════════════════════════
# Shared helpers
# ══════════════════════════════════════════════════════════════════════════════

def _pick_price_col(df: pd.DataFrame) -> str | None:
    for col in ["selling_price_inr", "displayed_price_inr", "mrp_inr"]:
        if col in df.columns and df[col].notna().any():
            return col
    return None


def _show_format_guide():
    st.markdown("---")
    st.markdown("### Supported Dataset Formats")
    st.markdown("""
| Format | Notes |
|--------|-------|
| **CSV** | UTF-8, semicolon, or tab-delimited; currency symbols stripped automatically |
| **Excel (.xlsx / .xls)** | First non-empty sheet used |
| **JSON** | List of records preferred (`[{"Product": ..., "Price": ...}, ...]`) |

PackTruth auto-detects column names — no renaming required.

#### Minimum required columns
| Column | Examples |
|--------|---------|
| Product name | `Product Name`, `item`, `description` |
| Observation date | `Date`, `Month`, `observation_date` |
| Net quantity | `Pack Size`, `Weight`, `net_quantity` |
| Selling price | `Price`, `MRP`, `selling_price` |
    """)


if __name__ == "__main__":
    main()
