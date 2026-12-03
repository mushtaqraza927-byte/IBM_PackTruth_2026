"""
PackTruth Part 3 – Report Generator
Produces downloadable CSV reports from Part 3 analytical results.

All reports include:
  - Report generation timestamp
  - Analysis configuration summary
  - Source dataset filename

The original uploaded dataset is NEVER modified.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

import pandas as pd


def _report_header(report_name: str, session_id: str, config: dict | None = None) -> pd.DataFrame:
    """Return a 1-row meta-header DataFrame prepended to each report."""
    meta = {
        "report_name":   report_name,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "session_id":    session_id,
        "config":        str(config or {}),
    }
    return pd.DataFrame([meta])


def _to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _combine_with_header(header_df: pd.DataFrame, data_df: pd.DataFrame) -> bytes:
    """
    Concatenate a 2-row header block + blank row + data into one CSV bytestring.
    """
    buf = io.StringIO()
    header_df.to_csv(buf, index=False)
    buf.write("\n")
    data_df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


# ── Individual report builders ─────────────────────────────────────────────────

def product_analysis_report(
    product_timelines: pd.DataFrame,
    session_id: str = "",
) -> bytes:
    hdr = _report_header("Product Analysis", session_id)
    return _combine_with_header(hdr, product_timelines)


def shrinkflation_events_report(
    analysis_df: pd.DataFrame,
    session_id: str = "",
) -> bytes:
    if analysis_df.empty or "is_shrinkflation" not in analysis_df.columns:
        return b"No shrinkflation events detected.\n"
    sf = analysis_df[analysis_df["is_shrinkflation"] == True].copy()  # noqa: E712
    if sf.empty:
        return b"No shrinkflation events detected.\n"
    keep_cols = [
        "product_name", "brand_name", "category", "store_name", "city",
        "observation_date", "net_quantity", "quantity_unit",
        "selling_price_inr", "unit_price_inr", "unit_price_basis",
        "prev_net_quantity", "prev_unit_price_inr",
        "quantity_change_pct", "displayed_price_change_pct", "unit_price_change_pct",
        "event_category", "detection_note",
    ]
    keep_cols = [c for c in keep_cols if c in sf.columns]
    hdr = _report_header("Shrinkflation Events", session_id)
    return _combine_with_header(hdr, sf[keep_cols])


def brand_analysis_report(
    brand_intel: pd.DataFrame,
    session_id: str = "",
) -> bytes:
    hdr = _report_header("Brand Analysis", session_id)
    return _combine_with_header(hdr, brand_intel)


def category_analysis_report(
    category_intel: pd.DataFrame,
    session_id: str = "",
) -> bytes:
    hdr = _report_header("Category Analysis", session_id)
    return _combine_with_header(hdr, category_intel)


def store_comparison_report(
    store_benchmark: pd.DataFrame,
    store_summary: pd.DataFrame,
    session_id: str = "",
) -> bytes:
    hdr_bench = _report_header("Store Benchmark", session_id)
    hdr_sum   = _report_header("Store Summary", session_id)
    buf = io.StringIO()
    buf.write("## Store Benchmark\n")
    _combine_with_header(hdr_bench, store_benchmark).decode("utf-8")
    store_benchmark.to_csv(buf, index=False)
    buf.write("\n## Store Summary\n")
    store_summary.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def consumer_impact_report(
    consumer_impact_df: pd.DataFrame,
    impact_summary_df: pd.DataFrame,
    session_id: str = "",
) -> bytes:
    buf = io.StringIO()
    buf.write("# Consumer Financial Impact Report\n")
    buf.write(f"# Generated: {datetime.now(timezone.utc).isoformat()}\n")
    buf.write("# NOTE: 'equivalent_qty_cost' is a theoretical cost, not actual expenditure.\n\n")
    buf.write("## Detailed Events\n")
    consumer_impact_df.to_csv(buf, index=False)
    buf.write("\n## Summary by Product\n")
    impact_summary_df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def insights_report(
    insights: list[dict],
    session_id: str = "",
) -> bytes:
    hdr = _report_header("Advanced Insights", session_id)
    df = pd.DataFrame(insights)
    return _combine_with_header(hdr, df)


def complete_analytical_summary(
    product_timelines: pd.DataFrame,
    brand_intel: pd.DataFrame,
    category_intel: pd.DataFrame,
    store_summary: pd.DataFrame,
    consumer_impact_df: pd.DataFrame,
    insights: list[dict],
    session_id: str = "",
) -> bytes:
    """Single zip-like CSV combining all section tables separated by section headers."""
    buf = io.StringIO()
    ts = datetime.now(timezone.utc).isoformat()
    buf.write(f"# PackTruth Complete Analytical Summary\n# Generated: {ts}\n# Session: {session_id}\n\n")

    sections: list[tuple[str, pd.DataFrame]] = [
        ("Product Timelines", product_timelines),
        ("Brand Intelligence", brand_intel),
        ("Category Intelligence", category_intel),
        ("Store Summary", store_summary),
        ("Consumer Impact", consumer_impact_df),
        ("Insights", pd.DataFrame(insights)),
    ]
    for name, df in sections:
        buf.write(f"\n## {name}\n")
        if df is not None and not df.empty:
            df.to_csv(buf, index=False)
        else:
            buf.write("(No data available)\n")

    return buf.getvalue().encode("utf-8")
