"""
PackTruth Part 3 – Advanced Analytics Engine
Orchestrates all Part 3 analytics from a PipelineResult.
Keeps results in a structured Part3Result dataclass that the dashboard
and report generator consume.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .product_intelligence   import build_product_timelines, build_product_detail
from .brand_category_analytics import brand_intelligence, category_intelligence
from .store_benchmarking     import store_product_benchmark, store_summary
from .consumer_impact        import compute_consumer_impact, impact_summary
from .trend_analysis         import monthly_trends, quarterly_trends
from .insight_engine         import generate_advanced_insights


@dataclass
class Part3Result:
    """Container for all Part 3 analytical artefacts."""
    # Product-level
    product_timelines: pd.DataFrame = field(default_factory=pd.DataFrame)
    product_detail: dict[str, pd.DataFrame] = field(default_factory=dict)

    # Brand / category
    brand_intel: pd.DataFrame = field(default_factory=pd.DataFrame)
    category_intel: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Store benchmarking
    store_benchmark: pd.DataFrame = field(default_factory=pd.DataFrame)
    store_summary_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Consumer impact
    consumer_impact_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    impact_summary_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Trend analysis
    monthly_trends_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    quarterly_trends_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Insights
    advanced_insights: list[dict] = field(default_factory=list)

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def run_part3(analysis_df: pd.DataFrame) -> Part3Result:
    """
    Run all Part 3 analytics on the analysis DataFrame produced by Part 1 pipeline.

    Parameters
    ----------
    analysis_df : fully processed DataFrame from PipelineResult.analysis_df

    Returns
    -------
    Part3Result containing all advanced analytics artefacts.
    """
    r = Part3Result()

    if analysis_df is None or analysis_df.empty:
        r.warnings.append("Part 3 analytics skipped: empty analysis DataFrame.")
        return r

    _safe(r, "product_timelines",   lambda: build_product_timelines(analysis_df))
    _safe(r, "brand_intel",         lambda: brand_intelligence(analysis_df))
    _safe(r, "category_intel",      lambda: category_intelligence(analysis_df))
    _safe(r, "store_benchmark",     lambda: store_product_benchmark(analysis_df))
    _safe(r, "store_summary_df",    lambda: store_summary(analysis_df))
    _safe(r, "consumer_impact_df",  lambda: compute_consumer_impact(analysis_df))
    _safe(r, "impact_summary_df",   lambda: impact_summary(r.consumer_impact_df))
    _safe(r, "monthly_trends_df",   lambda: monthly_trends(analysis_df))
    _safe(r, "quarterly_trends_df", lambda: quarterly_trends(analysis_df))
    _safe(r, "advanced_insights",   lambda: generate_advanced_insights(
        analysis_df, r.brand_intel, r.category_intel,
        r.store_benchmark, r.consumer_impact_df,
    ))

    return r


# ── Utility ────────────────────────────────────────────────────────────────────

def _safe(result: Part3Result, attr: str, fn) -> None:
    """Call fn() and assign to result.attr; on error append to result.warnings."""
    try:
        setattr(result, attr, fn())
    except Exception as exc:
        result.warnings.append(f"Part 3 '{attr}' computation failed: {exc}")
