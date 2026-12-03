"""
PackTruth Part 3 – Historical Trend Analysis

Builds monthly and quarterly trend tables from the analysis DataFrame.

Rules:
- Never invent observations for missing months; mark them as gaps.
- Distinguish historical description from prediction.
- Support date-range filtering.
- Handle out-of-order observations and duplicates gracefully.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .shrinkflation_detector import EventCategory


def monthly_trends(
    df: pd.DataFrame,
    date_from: str | None = None,
    date_to:   str | None = None,
) -> pd.DataFrame:
    """
    Aggregate per calendar month:
      obs_month, n_observations, n_products, n_brands,
      n_shrinkflation_events, n_price_increase_events,
      avg_up_change_pct, median_up_change_pct,
      avg_price_change_pct,
      n_promotions, notes (gap indicator)
    """
    return _build_trends(df, "M", date_from, date_to)


def quarterly_trends(
    df: pd.DataFrame,
    date_from: str | None = None,
    date_to:   str | None = None,
) -> pd.DataFrame:
    """
    Same as monthly_trends but aggregated per calendar quarter (Q).
    """
    return _build_trends(df, "Q", date_from, date_to)


def category_monthly_trends(
    df: pd.DataFrame,
    category: str,
    date_from: str | None = None,
    date_to:   str | None = None,
) -> pd.DataFrame:
    """Monthly trends filtered to a specific category."""
    if "category" not in df.columns:
        return pd.DataFrame()
    sub = df[df["category"] == category]
    return _build_trends(sub, "M", date_from, date_to)


def brand_monthly_trends(
    df: pd.DataFrame,
    brand: str,
    date_from: str | None = None,
    date_to:   str | None = None,
) -> pd.DataFrame:
    """Monthly trends filtered to a specific brand."""
    if "brand_name" not in df.columns:
        return pd.DataFrame()
    sub = df[df["brand_name"] == brand]
    return _build_trends(sub, "M", date_from, date_to)


def store_monthly_trends(
    df: pd.DataFrame,
    store: str,
    date_from: str | None = None,
    date_to:   str | None = None,
) -> pd.DataFrame:
    """Monthly trends filtered to a specific store."""
    if "store_name" not in df.columns:
        return pd.DataFrame()
    sub = df[df["store_name"] == store]
    return _build_trends(sub, "M", date_from, date_to)


# ── Core builder ───────────────────────────────────────────────────────────────

def _build_trends(
    df: pd.DataFrame,
    freq: str,
    date_from: str | None,
    date_to:   str | None,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    if "observation_date" not in df.columns:
        return pd.DataFrame()

    work = df.copy()
    work["_date"] = pd.to_datetime(work["observation_date"], errors="coerce")
    work = work.dropna(subset=["_date"])
    if work.empty:
        return pd.DataFrame()

    # Date range filter
    if date_from:
        work = work[work["_date"] >= pd.Timestamp(date_from)]
    if date_to:
        work = work[work["_date"] <= pd.Timestamp(date_to)]
    if work.empty:
        return pd.DataFrame()

    work["_period"] = work["_date"].dt.to_period(freq).astype(str)

    rows: list[dict[str, Any]] = []
    for period, grp in work.groupby("_period", sort=True):
        n_obs    = len(grp)
        n_prods  = int(grp["product_name"].nunique())   if "product_name"  in grp.columns else 0
        n_brands = int(grp["brand_name"].nunique())     if "brand_name"    in grp.columns else 0
        n_sf     = int(grp["is_shrinkflation"].sum())   if "is_shrinkflation" in grp.columns else 0
        n_pi     = int((grp["event_category"] == EventCategory.PRICE_INCREASE_ONLY).sum()) if "event_category" in grp.columns else 0
        n_promo  = int(grp["promotion_flag"].sum())     if "promotion_flag" in grp.columns else 0

        up_ch   = pd.to_numeric(grp["unit_price_change_pct"],     errors="coerce").dropna() if "unit_price_change_pct"     in grp.columns else pd.Series([], dtype=float)
        px_ch   = pd.to_numeric(grp["displayed_price_change_pct"],errors="coerce").dropna() if "displayed_price_change_pct" in grp.columns else pd.Series([], dtype=float)

        rows.append({
            "period":                   str(period),
            "n_observations":           n_obs,
            "n_products":               n_prods,
            "n_brands":                 n_brands,
            "n_shrinkflation_events":   n_sf,
            "n_price_increase_events":  n_pi,
            "n_promotions":             n_promo,
            "avg_up_change_pct":        float(up_ch.mean())   if len(up_ch) > 0 else None,
            "median_up_change_pct":     float(up_ch.median()) if len(up_ch) > 0 else None,
            "avg_price_change_pct":     float(px_ch.mean())   if len(px_ch) > 0 else None,
            "n_comparable_periods":     int(up_ch.count()),
        })

    result = pd.DataFrame(rows)

    # Mark genuine gaps (months with no data between first and last observation)
    result = _mark_gaps(result, freq)
    return result.round(4)


def _mark_gaps(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """
    Insert gap rows for months/quarters that have no observations between
    first and last observed period.  Gap rows have is_gap=True and NaN metrics.
    """
    if df.empty or len(df) < 2:
        df["is_gap"] = False
        return df

    try:
        first = pd.Period(df["period"].iloc[0],  freq=freq)
        last  = pd.Period(df["period"].iloc[-1], freq=freq)
    except Exception:
        df["is_gap"] = False
        return df

    all_periods = {str(p): False for p in pd.period_range(first, last, freq=freq)}
    for p in df["period"]:
        all_periods[p] = False  # observed

    gap_periods = [p for p, observed in all_periods.items() if p not in df["period"].values]
    df["is_gap"] = False

    if gap_periods:
        gap_rows = pd.DataFrame([{
            "period": p, "n_observations": 0, "is_gap": True,
        } for p in gap_periods])
        df = pd.concat([df, gap_rows], ignore_index=True).sort_values("period").reset_index(drop=True)

    return df
