"""
PackTruth Part 3 – Consumer Financial Impact Calculator

For every validated shrinkflation transition, computes:
  - Equivalent-quantity cost at new unit price
  - Additional cost the consumer effectively pays to get the original amount
  - Separate attribution to: price increase vs. package reduction vs. combined

CRITICAL RULES:
  - Never label theoretical equivalent-quantity cost as actual customer expenditure
    unless transaction-level sales data is provided.
  - Only compute impact where both old and new quantities AND prices are available.
  - Never mix units (g vs ml vs count).
  - Zero / negative / missing quantities → impact = None with reason label.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .shrinkflation_detector import EventCategory, SHRINKFLATION_EVENTS


def compute_consumer_impact(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns one row per transition event that has sufficient data for impact analysis.

    Columns:
      product_name, brand_name, category, store_name, quantity_unit,
      observation_date,
      old_qty, new_qty, qty_reduction_pct,
      old_price, new_price, price_change_pct,
      old_unit_price, new_unit_price, unit_price_increase_pct,
      equivalent_qty_cost,          ← cost to buy old_qty at new unit price
      additional_cost_per_purchase, ← equivalent_qty_cost - old_price
      additional_cost_pct,          ← additional cost as % of old_price
      impact_type,                  ← SHRINKFLATION / PRICE_INCREASE / COMBINED / PROMOTONAL_REDUCTION
      event_category,
      impact_note,
      sufficient_data
    """
    if df.empty:
        return pd.DataFrame()

    required_cols = {"net_quantity", "unit_price_inr"}
    if not required_cols.issubset(df.columns):
        return pd.DataFrame()

    price_col = _pick_price_col(df)
    rows: list[dict[str, Any]] = []

    for idx, row in df.iterrows():
        cat = row.get("event_category", EventCategory.INSUFFICIENT_DATA)
        if cat in {EventCategory.INSUFFICIENT_DATA}:
            continue

        old_qty   = _safe_pos(row.get("prev_net_quantity"))
        new_qty   = _safe_pos(row.get("net_quantity"))
        old_up    = _safe_pos(row.get("prev_unit_price_inr"))
        new_up    = _safe_pos(row.get("unit_price_inr"))
        # new_price is the current observation's price column value
        new_price     = _safe_pos(row.get(price_col)) if price_col else None
        price_chg_pct = _safe_num(row.get("displayed_price_change_pct"))
        # old_price is always derived from new_price + price_chg_pct
        # (the price column holds the *current* observation's value, not the previous one)
        old_price: float | None = None
        if new_price is not None and price_chg_pct is not None:
            denom = 1 + price_chg_pct / 100
            old_price = round(new_price / denom, 4) if denom != 0 else None

        unit = str(row.get("quantity_unit", "")) or "unknown"
        sufficient = all(v is not None for v in [old_qty, new_qty, old_up, new_up])

        # Equivalent-quantity cost: what would old_qty cost at new unit price?
        # unit_price_inr is INR per ref_qty (100g, 100ml, or 1 count)
        # ref_qty is baked into unit_price_inr; to get cost of old_qty:
        # cost = new_up * (old_qty / ref_qty)   where ref_qty is 100 for weight/volume, 1 for count
        from .unit_price_engine import DISPLAY_BASIS, get_dimension
        dim = get_dimension(unit)
        ref_qty = DISPLAY_BASIS.get(dim, (1.0, ""))[0] if dim else 1.0

        equiv_cost = None
        additional_cost = None
        additional_cost_pct = None
        impact_type = "INSUFFICIENT_DATA"
        note = "Insufficient data for impact calculation."

        if sufficient:
            equiv_cost = round(new_up * (old_qty / ref_qty), 4)
            if old_price is not None and old_price > 0:
                additional_cost     = round(equiv_cost - old_price, 4)
                additional_cost_pct = round(additional_cost / old_price * 100, 2)

            # Classify impact type
            qty_reduced   = new_qty < old_qty * 0.99   # > 1% reduction
            price_changed = (new_price is not None and old_price is not None and
                             abs(new_price - old_price) / old_price > 0.02)
            price_up      = price_changed and new_price > old_price  # type: ignore[operator]

            if qty_reduced and price_up:
                impact_type = "COMBINED_SHRINKFLATION"
                note = (f"Package reduced {abs(_pct(old_qty, new_qty)):.1f}% AND price"
                        f" increased {price_chg_pct:.1f}%."
                        if price_chg_pct is not None else "Package reduced and price increased.")
            elif qty_reduced:
                impact_type = "PACKAGE_REDUCTION"
                qty_pct = abs(_pct(old_qty, new_qty))
                note = f"Package reduced by {qty_pct:.1f}%; price approximately unchanged."
            elif price_up:
                impact_type = "PRICE_INCREASE_ONLY"
                note = f"Price increased {price_chg_pct:.1f}%; package unchanged."
            elif new_price is not None and old_price is not None and new_price < old_price * 0.98:
                impact_type = "PRICE_DECREASE"
                note = "Price decreased (possible promotion or correction)."
            else:
                impact_type = "NO_MATERIAL_IMPACT"
                note = "No significant consumer impact detected."

        rows.append({
            "product_name":               row.get("product_name"),
            "brand_name":                 row.get("brand_name"),
            "category":                   row.get("category"),
            "store_name":                 row.get("store_name"),
            "quantity_unit":              unit,
            "observation_date":           row.get("observation_date"),
            "old_qty":                    old_qty,
            "new_qty":                    new_qty,
            "qty_reduction_pct":          _pct(old_qty, new_qty),
            "old_price":                  old_price,
            "new_price":                  new_price,
            "price_change_pct":           price_chg_pct,
            "old_unit_price":             old_up,
            "new_unit_price":             new_up,
            "unit_price_increase_pct":    _safe_num(row.get("unit_price_change_pct")),
            "equivalent_qty_cost":        equiv_cost,
            "additional_cost_per_purchase": additional_cost,
            "additional_cost_pct":        additional_cost_pct,
            "impact_type":                impact_type,
            "event_category":             cat,
            "impact_note":                note,
            "sufficient_data":            sufficient,
        })

    result = pd.DataFrame(rows)
    return result.round(4) if not result.empty else result


def impact_summary(impact_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise consumer impact by product and impact_type.
    Returns avg/max additional_cost_pct and count per product.
    """
    if impact_df.empty or "product_name" not in impact_df.columns:
        return pd.DataFrame()

    valid = impact_df[impact_df["sufficient_data"] == True].copy()  # noqa: E712
    if valid.empty:
        return pd.DataFrame()

    result = (
        valid.groupby(["product_name", "impact_type"], dropna=False)
             .agg(
                 n_events=("impact_type", "count"),
                 avg_additional_cost_pct=("additional_cost_pct", "mean"),
                 max_additional_cost_pct=("additional_cost_pct", "max"),
                 avg_unit_price_increase_pct=("unit_price_increase_pct", "mean"),
             )
             .reset_index()
             .round(4)
    )
    return result.sort_values("avg_additional_cost_pct", ascending=False, na_position="last").reset_index(drop=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _safe_pos(val) -> float | None:
    """Return float if val is a positive finite number, else None."""
    try:
        f = float(val)
        return f if (not np.isnan(f)) and f > 0 else None
    except Exception:
        return None


def _safe_num(val) -> float | None:
    try:
        f = float(val)
        return None if np.isnan(f) else f
    except Exception:
        return None


def _pct(old, new) -> float | None:
    try:
        old, new = float(old), float(new)
        return round((new - old) / old * 100, 2) if old != 0 else None
    except Exception:
        return None


def _pick_price_col(df: pd.DataFrame) -> str | None:
    for col in ["selling_price_inr", "displayed_price_inr", "mrp_inr"]:
        if col in df.columns and df[col].notna().any():
            return col
    return None
