"""
PackTruth Part 3 – Brand & Category Intelligence

Rules:
- Aggregate *percentage changes*, not raw unit prices, across brands/categories.
- Never average unit prices expressed in different units (g vs ml vs count).
- Always report n_products_supporting every ranking.
- Return clearly labelled results when evidence is insufficient.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .shrinkflation_detector import EventCategory


# ── Brand Intelligence ─────────────────────────────────────────────────────────

def brand_intelligence(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per brand with enriched inflation metrics.

    Columns returned (where data available):
      brand_name, n_products, n_observations,
      n_shrinkflation_events, n_price_increase_events,
      median_up_change_pct, avg_up_change_pct, max_up_change_pct,
      median_price_change_pct, avg_price_change_pct,
      shrinkflation_rate_pct, inflation_rate_pct,
      sufficient_data (bool)
    """
    if df.empty or "brand_name" not in df.columns:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []

    for brand, grp in df.groupby("brand_name", dropna=False):
        row = _brand_row(str(brand), grp)
        rows.append(row)

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    # Sort by median_up_change_pct descending (highest inflation first)
    if "median_up_change_pct" in result.columns:
        result = result.sort_values("median_up_change_pct", ascending=False, na_position="last")

    return result.round(4).reset_index(drop=True)


def _brand_row(brand: str, grp: pd.DataFrame) -> dict[str, Any]:
    n_obs     = len(grp)
    n_prods   = int(grp["product_name"].nunique()) if "product_name" in grp.columns else 0
    n_sf      = int(grp["is_shrinkflation"].sum()) if "is_shrinkflation" in grp.columns else 0
    n_pi      = int((grp["event_category"] == EventCategory.PRICE_INCREASE_ONLY).sum()) if "event_category" in grp.columns else 0

    up_changes = pd.to_numeric(grp["unit_price_change_pct"], errors="coerce").dropna() if "unit_price_change_pct" in grp.columns else pd.Series([], dtype=float)
    px_changes = pd.to_numeric(grp["displayed_price_change_pct"], errors="coerce").dropna() if "displayed_price_change_pct" in grp.columns else pd.Series([], dtype=float)

    comparable = int(grp["unit_price_change_pct"].notna().sum()) if "unit_price_change_pct" in grp.columns else 0
    sf_rate    = round(n_sf / max(comparable, 1) * 100, 2) if comparable > 0 else None
    inf_rate   = round((n_sf + n_pi) / max(comparable, 1) * 100, 2) if comparable > 0 else None

    return {
        "brand_name":              brand,
        "n_products":              n_prods,
        "n_observations":          n_obs,
        "n_comparable_periods":    comparable,
        "n_shrinkflation_events":  n_sf,
        "n_price_increase_events": n_pi,
        "median_up_change_pct":    float(up_changes.median()) if len(up_changes) > 0 else None,
        "avg_up_change_pct":       float(up_changes.mean())   if len(up_changes) > 0 else None,
        "max_up_change_pct":       float(up_changes.max())    if len(up_changes) > 0 else None,
        "std_up_change_pct":       float(up_changes.std())    if len(up_changes) > 1 else None,
        "median_price_change_pct": float(px_changes.median()) if len(px_changes) > 0 else None,
        "avg_price_change_pct":    float(px_changes.mean())   if len(px_changes) > 0 else None,
        "shrinkflation_rate_pct":  sf_rate,
        "inflation_rate_pct":      inf_rate,
        "sufficient_data":         comparable >= 2,
    }


def brand_rankings(brand_df: pd.DataFrame, top_n: int = 10) -> dict[str, pd.DataFrame]:
    """
    Return several ranked views of the brand intelligence table.
    Each ranking includes n_products_supporting so the user can judge the evidence.
    """
    if brand_df.empty:
        return {}

    rankings: dict[str, pd.DataFrame] = {}

    _rank_col(rankings, brand_df, "highest_unit_price_increase",
              "median_up_change_pct", ascending=False, top_n=top_n)
    _rank_col(rankings, brand_df, "most_shrinkflation_events",
              "n_shrinkflation_events", ascending=False, top_n=top_n)
    _rank_col(rankings, brand_df, "highest_inflation_rate",
              "inflation_rate_pct", ascending=False, top_n=top_n)

    return rankings


def _rank_col(rankings: dict, df: pd.DataFrame, key: str, col: str,
              ascending: bool, top_n: int) -> None:
    if col not in df.columns:
        return
    keep_cols = ["brand_name", col, "n_products", "n_comparable_periods"]
    keep_cols = [c for c in keep_cols if c in df.columns]
    rankings[key] = (
        df[keep_cols]
        .dropna(subset=[col])
        .sort_values(col, ascending=ascending)
        .head(top_n)
        .reset_index(drop=True)
    )


# ── Category Intelligence ──────────────────────────────────────────────────────

def category_intelligence(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per category with enriched inflation metrics.
    Aggregates product-level percentage changes — never mixes raw unit prices
    across incompatible units.
    """
    if df.empty or "category" not in df.columns:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []

    for cat, grp in df.groupby("category", dropna=False):
        row = _category_row(str(cat), grp)
        rows.append(row)

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    if "median_up_change_pct" in result.columns:
        result = result.sort_values("median_up_change_pct", ascending=False, na_position="last")

    return result.round(4).reset_index(drop=True)


def _category_row(category: str, grp: pd.DataFrame) -> dict[str, Any]:
    n_obs     = len(grp)
    n_prods   = int(grp["product_name"].nunique()) if "product_name" in grp.columns else 0
    n_brands  = int(grp["brand_name"].nunique())   if "brand_name"   in grp.columns else 0
    n_sf      = int(grp["is_shrinkflation"].sum())  if "is_shrinkflation" in grp.columns else 0
    n_pi      = int((grp["event_category"] == EventCategory.PRICE_INCREASE_ONLY).sum()) if "event_category" in grp.columns else 0

    up_changes = pd.to_numeric(grp["unit_price_change_pct"], errors="coerce").dropna() if "unit_price_change_pct" in grp.columns else pd.Series([], dtype=float)
    px_changes = pd.to_numeric(grp["displayed_price_change_pct"], errors="coerce").dropna() if "displayed_price_change_pct" in grp.columns else pd.Series([], dtype=float)

    comparable     = int(grp["unit_price_change_pct"].notna().sum()) if "unit_price_change_pct" in grp.columns else 0
    n_affected_prods = int(grp.loc[grp.get("is_shrinkflation", pd.Series(False, index=grp.index)).astype(bool), "product_name"].nunique()) if "product_name" in grp.columns and "is_shrinkflation" in grp.columns else 0
    sf_rate        = round(n_sf / max(comparable, 1) * 100, 2) if comparable > 0 else None

    # Distribution quartiles of unit-price changes
    q25 = float(up_changes.quantile(0.25)) if len(up_changes) >= 4 else None
    q75 = float(up_changes.quantile(0.75)) if len(up_changes) >= 4 else None

    return {
        "category":                category,
        "n_products":              n_prods,
        "n_brands":                n_brands,
        "n_observations":          n_obs,
        "n_comparable_periods":    comparable,
        "n_shrinkflation_events":  n_sf,
        "n_price_increase_events": n_pi,
        "n_affected_products":     n_affected_prods,
        "median_up_change_pct":    float(up_changes.median()) if len(up_changes) > 0 else None,
        "avg_up_change_pct":       float(up_changes.mean())   if len(up_changes) > 0 else None,
        "max_up_change_pct":       float(up_changes.max())    if len(up_changes) > 0 else None,
        "q25_up_change_pct":       q25,
        "q75_up_change_pct":       q75,
        "avg_price_change_pct":    float(px_changes.mean())   if len(px_changes) > 0 else None,
        "shrinkflation_rate_pct":  sf_rate,
        "sufficient_data":         comparable >= 2,
    }


def category_rankings(cat_df: pd.DataFrame, top_n: int = 10) -> dict[str, pd.DataFrame]:
    """Return ranked category views."""
    if cat_df.empty:
        return {}
    rankings: dict[str, pd.DataFrame] = {}
    _rank_col(rankings, cat_df.rename(columns={"category": "brand_name"}),
              "highest_inflation", "median_up_change_pct", False, top_n)
    _rank_col(rankings, cat_df.rename(columns={"category": "brand_name"}),
              "most_affected_products", "n_affected_products", False, top_n)
    # Rename back
    for key in rankings:
        rankings[key] = rankings[key].rename(columns={"brand_name": "category"})
    return rankings
