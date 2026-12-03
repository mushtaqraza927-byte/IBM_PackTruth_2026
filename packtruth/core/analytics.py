"""
PackTruth Part 1 – Analytics Engine
Generates brand-, store-, category-, and product-level aggregations and
human-readable insight strings from the fully processed DataFrame.

CRITICAL RULE: every insight is derived from the uploaded data.
If data is insufficient, we report that explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .shrinkflation_detector import EventCategory, SHRINKFLATION_EVENTS, INFLATION_EVENTS


# ── Dashboard metrics ──────────────────────────────────────────────────────────

@dataclass
class DashboardMetrics:
    total_products: int = 0
    total_brands: int = 0
    total_stores: int = 0
    total_observations: int = 0
    shrinkflation_cases: int = 0
    price_increase_cases: int = 0
    avg_unit_price_inflation_pct: float | None = None
    highest_impact_product: str | None = None
    highest_impact_product_up_change: float | None = None
    date_range_start: Any = None
    date_range_end: Any = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# ── Public API ─────────────────────────────────────────────────────────────────

def compute_dashboard_metrics(df: pd.DataFrame) -> DashboardMetrics:
    m = DashboardMetrics()
    m.total_observations = len(df)
    m.total_products  = _nunique(df, "product_name")
    m.total_brands    = _nunique(df, "brand_name")
    m.total_stores    = _nunique(df, "store_name")

    if "is_shrinkflation" in df.columns:
        m.shrinkflation_cases = int(df["is_shrinkflation"].sum())
    if "is_inflation" in df.columns:
        m.price_increase_cases = int(
            (df["event_category"] == EventCategory.PRICE_INCREASE_ONLY).sum()
        )

    if "unit_price_change_pct" in df.columns:
        valid = df["unit_price_change_pct"].dropna()
        if not valid.empty:
            m.avg_unit_price_inflation_pct = round(float(valid.mean()), 2)

    if "observation_date" in df.columns:
        dates = pd.to_datetime(df["observation_date"], errors="coerce").dropna()
        if not dates.empty:
            m.date_range_start = dates.min().date()
            m.date_range_end   = dates.max().date()

    # Highest-impact product: largest cumulative unit-price increase
    if "unit_price_change_pct" in df.columns and "product_name" in df.columns:
        prod_up = (
            df.groupby("product_name", dropna=False)["unit_price_change_pct"]
              .mean()
              .dropna()
        )
        if not prod_up.empty:
            m.highest_impact_product = str(prod_up.idxmax())
            m.highest_impact_product_up_change = round(float(prod_up.max()), 2)

    return m


def compute_product_analytics(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per product with price/quantity/unit-price history stats."""
    group = _group_key(df, ["product_name", "brand_name", "category"])
    agg_map: dict[str, Any] = {}

    if "selling_price_inr" in df.columns:
        agg_map["avg_selling_price"]  = ("selling_price_inr", "mean")
        agg_map["min_selling_price"]  = ("selling_price_inr", "min")
        agg_map["max_selling_price"]  = ("selling_price_inr", "max")

    if "net_quantity" in df.columns:
        agg_map["avg_net_quantity"] = ("net_quantity", "mean")

    if "unit_price_inr" in df.columns:
        agg_map["avg_unit_price"]  = ("unit_price_inr", "mean")
        agg_map["min_unit_price"]  = ("unit_price_inr", "min")
        agg_map["max_unit_price"]  = ("unit_price_inr", "max")

    if "unit_price_change_pct" in df.columns:
        agg_map["avg_unit_price_change_pct"] = ("unit_price_change_pct", "mean")
        agg_map["max_unit_price_change_pct"] = ("unit_price_change_pct", "max")

    if "is_shrinkflation" in df.columns:
        agg_map["shrinkflation_count"] = ("is_shrinkflation", "sum")

    if "event_category" in df.columns:
        agg_map["total_events"] = ("event_category", "count")

    if not agg_map:
        return pd.DataFrame()

    result = df.groupby(group, dropna=False).agg(**agg_map).reset_index()
    return result.round(4)


def compute_brand_analytics(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per brand with aggregated inflation metrics."""
    if "brand_name" not in df.columns:
        return pd.DataFrame()

    agg_map: dict[str, Any] = {}
    if "unit_price_change_pct" in df.columns:
        agg_map["avg_unit_price_change_pct"] = ("unit_price_change_pct", "mean")
    if "displayed_price_change_pct" in df.columns:
        agg_map["avg_price_change_pct"] = ("displayed_price_change_pct", "mean")
    if "is_shrinkflation" in df.columns:
        agg_map["shrinkflation_frequency"] = ("is_shrinkflation", "sum")
    if "event_category" in df.columns:
        agg_map["total_events"] = ("event_category", "count")

    if not agg_map:
        return pd.DataFrame()

    result = df.groupby("brand_name", dropna=False).agg(**agg_map).reset_index()
    return result.round(4)


def compute_store_analytics(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-store price statistics for comparison."""
    if "store_name" not in df.columns:
        return pd.DataFrame()

    agg_map: dict[str, Any] = {}
    price_col = _pick_price_col(df)
    if price_col:
        agg_map["avg_price"]  = (price_col, "mean")
        agg_map["min_price"]  = (price_col, "min")
        agg_map["max_price"]  = (price_col, "max")
    if "unit_price_inr" in df.columns:
        agg_map["avg_unit_price"] = ("unit_price_inr", "mean")
    if "unit_price_change_pct" in df.columns:
        agg_map["avg_unit_price_change_pct"] = ("unit_price_change_pct", "mean")
    if "is_inflation" in df.columns:
        agg_map["inflation_events"] = ("is_inflation", "sum")

    if not agg_map:
        return pd.DataFrame()

    result = df.groupby("store_name", dropna=False).agg(**agg_map).reset_index()
    return result.round(4)


def compute_category_analytics(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-category inflation metrics."""
    if "category" not in df.columns:
        return pd.DataFrame()

    agg_map: dict[str, Any] = {}
    if "unit_price_change_pct" in df.columns:
        agg_map["avg_unit_price_change_pct"] = ("unit_price_change_pct", "mean")
    if "displayed_price_change_pct" in df.columns:
        agg_map["avg_price_change_pct"] = ("displayed_price_change_pct", "mean")
    if "is_shrinkflation" in df.columns:
        agg_map["shrinkflation_frequency"] = ("is_shrinkflation", "sum")
    if "event_category" in df.columns:
        agg_map["total_events"] = ("event_category", "count")

    if not agg_map:
        return pd.DataFrame()

    result = df.groupby("category", dropna=False).agg(**agg_map).reset_index()
    return result.round(4)


# ── Insight generation ─────────────────────────────────────────────────────────

def generate_insights(
    df: pd.DataFrame,
    metrics: DashboardMetrics,
) -> list[str]:
    """
    Return a list of human-readable insight strings derived from the data.
    Returns 'Insufficient data...' strings where data is unavailable.
    """
    insights: list[str] = []

    if metrics.total_observations == 0:
        return ["Insufficient data available for this analysis."]

    # 1. Overview
    insights.append(
        f"Dataset contains {metrics.total_observations:,} observations across "
        f"{metrics.total_products} products from {metrics.total_brands} brands "
        f"and {metrics.total_stores} stores."
    )

    # 2. Date range
    if metrics.date_range_start and metrics.date_range_end:
        insights.append(
            f"Data spans from {metrics.date_range_start} to {metrics.date_range_end}."
        )
    else:
        insights.append("Insufficient data available for date range analysis.")

    # 3. Shrinkflation
    if "is_shrinkflation" in df.columns:
        total_transitions = int(df["is_shrinkflation"].notna().sum())
        if metrics.shrinkflation_cases > 0:
            pct = round(metrics.shrinkflation_cases / max(total_transitions, 1) * 100, 1)
            insights.append(
                f"{metrics.shrinkflation_cases} price transitions show potential shrinkflation "
                f"({pct}% of all comparable periods)."
            )
        else:
            insights.append("No shrinkflation events detected in the dataset.")
    else:
        insights.append("Insufficient data available for shrinkflation analysis.")

    # 4. Price increases
    if metrics.price_increase_cases > 0:
        insights.append(
            f"{metrics.price_increase_cases} transitions show direct price increases "
            f"without package-size changes."
        )

    # 5. Average unit-price inflation
    if metrics.avg_unit_price_inflation_pct is not None:
        direction = "increased" if metrics.avg_unit_price_inflation_pct >= 0 else "decreased"
        insights.append(
            f"The average unit-price {direction} by "
            f"{abs(metrics.avg_unit_price_inflation_pct):.2f}% across all comparable periods."
        )
    else:
        insights.append("Insufficient data available for average unit-price inflation analysis.")

    # 6. Highest-impact product
    if metrics.highest_impact_product:
        insights.append(
            f"'{metrics.highest_impact_product}' had the highest average unit-price "
            f"increase at {metrics.highest_impact_product_up_change:.1f}% per period."
        )

    # 7. Category with highest inflation
    if "category" in df.columns and "unit_price_change_pct" in df.columns:
        cat_agg = (
            df.groupby("category", dropna=False)["unit_price_change_pct"]
              .mean()
              .dropna()
        )
        if not cat_agg.empty:
            worst_cat = cat_agg.idxmax()
            worst_val = round(float(cat_agg.max()), 2)
            insights.append(
                f"'{worst_cat}' has the highest average unit-price increase at {worst_val:.2f}% per period."
            )
    else:
        insights.append("Insufficient data available for category-level inflation analysis.")

    # 8. Store comparison
    if "store_name" in df.columns:
        price_col = _pick_price_col(df)
        if price_col:
            store_agg = df.groupby("store_name", dropna=False)[price_col].mean().dropna()
            if len(store_agg) >= 2:
                cheapest = store_agg.idxmin()
                expensive = store_agg.idxmax()
                insights.append(
                    f"'{cheapest}' is the cheapest store on average; "
                    f"'{expensive}' is the most expensive."
                )

    # 9. Shrinkflation sub-types breakdown
    if "event_category" in df.columns:
        ec_counts = df["event_category"].value_counts()
        sf_price_unch = int(ec_counts.get(EventCategory.SHRINKFLATION_PRICE_UNCHANGED, 0))
        sf_price_up   = int(ec_counts.get(EventCategory.SHRINKFLATION_AND_PRICE_INCREASE, 0))
        if sf_price_unch > 0:
            insights.append(
                f"{sf_price_unch} transitions: pack size decreased while displayed price remained unchanged."
            )
        if sf_price_up > 0:
            insights.append(
                f"{sf_price_up} transitions: pack size decreased AND price increased simultaneously."
            )

    # 10. Products with single observation (cannot be analysed for change)
    if "product_name" in df.columns:
        obs_counts = df.groupby("product_name", dropna=False).size()
        single_obs = int((obs_counts == 1).sum())
        if single_obs > 0:
            insights.append(
                f"{single_obs} product(s) have only one observation — "
                f"change detection requires at least two observations per product."
            )

    return insights


# ── Utility helpers ────────────────────────────────────────────────────────────

def _nunique(df: pd.DataFrame, col: str) -> int:
    if col not in df.columns:
        return 0
    return int(df[col].dropna().nunique())


def _pick_price_col(df: pd.DataFrame) -> str | None:
    for col in ["selling_price_inr", "displayed_price_inr", "mrp_inr"]:
        if col in df.columns and df[col].notna().any():
            return col
    return None


def _group_key(df: pd.DataFrame, candidates: list[str]) -> list[str]:
    return [c for c in candidates if c in df.columns and df[c].notna().any()]
