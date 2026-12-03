"""
PackTruth Part 3 – Store Benchmarking

Rules:
- Only compare the SAME product, SAME quantity_unit, SAME (or close) observation period.
- Never compare unrelated products and present the result as a price ranking.
- Clearly label comparisons where data is insufficient.
- Price differences are only computed when both stores have an observation
  within the same calendar month.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# ── Store-Product Benchmark ────────────────────────────────────────────────────

def store_product_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (product_name, quantity_unit, observation_month) combination,
    compute min/max/spread across stores.

    Returns a DataFrame with columns:
      product_name, quantity_unit, observation_month,
      n_stores_reporting,
      cheapest_store, cheapest_price,
      most_expensive_store, most_expensive_price,
      price_spread_inr, price_spread_pct,
      cheapest_unit_price_store, cheapest_unit_price,
      most_expensive_unit_price_store, most_expensive_unit_price,
      unit_price_spread_pct,
      sufficient_comparison (bool: n_stores >= 2)
    """
    if df.empty or "store_name" not in df.columns:
        return pd.DataFrame()

    price_col = _pick_price_col(df)
    if not price_col:
        return pd.DataFrame()

    work = df.copy()
    if "observation_date" in work.columns:
        work["observation_date"] = pd.to_datetime(work["observation_date"], errors="coerce")
        work["obs_month"] = work["observation_date"].dt.to_period("M").astype(str)
    else:
        work["obs_month"] = "unknown"

    group_cols = [c for c in ["product_name", "quantity_unit", "obs_month"] if c in work.columns]
    rows: list[dict[str, Any]] = []

    for keys, grp in work.groupby(group_cols, dropna=False):
        # deduplicate: one price per store (take mean within month)
        price_by_store = (
            grp.groupby("store_name", dropna=False)[price_col]
               .mean()
               .dropna()
        )
        n_stores = len(price_by_store)

        up_by_store = None
        if "unit_price_inr" in grp.columns:
            up_by_store = (
                grp.groupby("store_name", dropna=False)["unit_price_inr"]
                   .mean()
                   .dropna()
            )

        if n_stores == 0:
            continue

        prod     = keys[0] if isinstance(keys, tuple) else str(keys)
        unit     = keys[1] if isinstance(keys, tuple) and len(keys) > 1 else ""
        month    = keys[2] if isinstance(keys, tuple) and len(keys) > 2 else ""

        cheapest_store   = price_by_store.idxmin()
        expensive_store  = price_by_store.idxmax()
        cheapest_price   = float(price_by_store.min())
        expensive_price  = float(price_by_store.max())
        spread_inr       = round(expensive_price - cheapest_price, 4) if n_stores >= 2 else None
        spread_pct       = round((expensive_price - cheapest_price) / cheapest_price * 100, 2) if n_stores >= 2 and cheapest_price > 0 else None

        row: dict[str, Any] = {
            "product_name":               prod,
            "quantity_unit":              unit,
            "observation_month":          month,
            "n_stores_reporting":         n_stores,
            "cheapest_store":             cheapest_store,
            "cheapest_price":             cheapest_price,
            "most_expensive_store":       expensive_store,
            "most_expensive_price":       expensive_price,
            "price_spread_inr":           spread_inr,
            "price_spread_pct":           spread_pct,
            "sufficient_comparison":      n_stores >= 2,
        }

        if up_by_store is not None and len(up_by_store) >= 1:
            row["cheapest_unit_price_store"]       = up_by_store.idxmin()
            row["cheapest_unit_price"]              = float(up_by_store.min())
            row["most_expensive_unit_price_store"]  = up_by_store.idxmax()
            row["most_expensive_unit_price"]        = float(up_by_store.max())
            row["unit_price_spread_pct"] = (
                round((up_by_store.max() - up_by_store.min()) / up_by_store.min() * 100, 2)
                if len(up_by_store) >= 2 and up_by_store.min() > 0 else None
            )
        else:
            row.update({
                "cheapest_unit_price_store": None, "cheapest_unit_price": None,
                "most_expensive_unit_price_store": None, "most_expensive_unit_price": None,
                "unit_price_spread_pct": None,
            })

        rows.append(row)

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def store_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per store showing overall average prices, inflation events,
    and promotional pattern.
    """
    if df.empty or "store_name" not in df.columns:
        return pd.DataFrame()

    price_col = _pick_price_col(df)
    agg: dict[str, Any] = {}

    if price_col:
        agg["avg_selling_price"]  = (price_col, "mean")
        agg["min_selling_price"]  = (price_col, "min")
        agg["max_selling_price"]  = (price_col, "max")
    if "unit_price_inr" in df.columns:
        agg["avg_unit_price"] = ("unit_price_inr", "mean")
    if "unit_price_change_pct" in df.columns:
        agg["avg_unit_price_change_pct"] = ("unit_price_change_pct", "mean")
    if "is_inflation" in df.columns:
        agg["n_inflation_events"] = ("is_inflation", "sum")
    if "is_shrinkflation" in df.columns:
        agg["n_shrinkflation_events"] = ("is_shrinkflation", "sum")
    if "promotion_flag" in df.columns:
        agg["n_promotions"] = ("promotion_flag", "sum")

    if not agg:
        return pd.DataFrame()

    result = df.groupby("store_name", dropna=False).agg(**agg).reset_index()
    result["n_products_tracked"] = (
        df.groupby("store_name", dropna=False)["product_name"].nunique().values
        if "product_name" in df.columns else 0
    )
    return result.round(4)


def find_cheapest_store_for_product(
    df: pd.DataFrame,
    product_name: str,
    quantity_unit: str | None = None,
) -> pd.DataFrame:
    """
    Return a ranked table of stores for a specific product,
    showing average displayed price and unit price.
    Only valid if multiple stores report the same product.
    """
    if df.empty or "store_name" not in df.columns:
        return _insufficient("No store data.")

    mask = df["product_name"] == product_name if "product_name" in df.columns else pd.Series(False, index=df.index)
    if quantity_unit:
        mask = mask & (df.get("quantity_unit", pd.Series(dtype=str)) == quantity_unit)

    sub = df[mask].copy()
    if sub.empty:
        return _insufficient(f"No observations found for '{product_name}'.")

    if sub["store_name"].nunique() < 2:
        return _insufficient(f"Only one store reports '{product_name}'. No comparison possible.")

    price_col = _pick_price_col(sub)
    agg_parts: dict[str, Any] = {"n_observations": ("store_name", "count")}
    if price_col:
        agg_parts["avg_price"] = (price_col, "mean")
    if "unit_price_inr" in sub.columns:
        agg_parts["avg_unit_price"] = ("unit_price_inr", "mean")

    result = sub.groupby("store_name", dropna=False).agg(**agg_parts).reset_index()
    if "avg_price" in result.columns:
        result = result.sort_values("avg_price")
    return result.round(4).reset_index(drop=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _insufficient(msg: str) -> pd.DataFrame:
    return pd.DataFrame({"message": [msg]})


def _pick_price_col(df: pd.DataFrame) -> str | None:
    for col in ["selling_price_inr", "displayed_price_inr", "mrp_inr"]:
        if col in df.columns and df[col].notna().any():
            return col
    return None
