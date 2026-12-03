"""
PackTruth Part 3 – Product Intelligence
Builds per-product historical timelines and detailed drill-down views.

Rules:
- Only compare observations of the same product, same quantity_unit.
- Never compare g with ml with count.
- Insufficient evidence (< 2 observations) returns an appropriately labelled result.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .shrinkflation_detector import EventCategory, SHRINKFLATION_EVENTS

# ── Columns we enrich the timeline with ───────────────────────────────────────
_TIMELINE_COLS = [
    "product_name", "brand_name", "category", "subcategory",
    "store_name", "city", "observation_date",
    "net_quantity", "quantity_unit",
    "selling_price_inr", "displayed_price_inr", "mrp_inr",
    "unit_price_inr", "unit_price_basis",
    "quantity_change_pct", "displayed_price_change_pct", "unit_price_change_pct",
    "prev_net_quantity", "prev_unit_price_inr",
    "event_category", "is_shrinkflation", "is_inflation", "detection_note",
    "promotion_flag",
]

_NUMERIC_CHANGE_COLS = [
    "quantity_change_pct", "displayed_price_change_pct", "unit_price_change_pct",
]


def build_product_timelines(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a subset of the analysis DataFrame with only relevant columns,
    sorted by (product_name, quantity_unit, store_name, observation_date).

    This is the master table the Product Intelligence tab queries from.
    """
    if df.empty:
        return pd.DataFrame()

    keep = [c for c in _TIMELINE_COLS if c in df.columns]
    tl = df[keep].copy()

    if "observation_date" in tl.columns:
        tl["observation_date"] = pd.to_datetime(tl["observation_date"], errors="coerce")

    sort_cols = [c for c in ["product_name", "quantity_unit", "store_name", "observation_date"] if c in tl.columns]
    if sort_cols:
        tl = tl.sort_values(sort_cols, na_position="last").reset_index(drop=True)

    return tl


def build_product_detail(df: pd.DataFrame, product_name: str) -> pd.DataFrame:
    """
    Return the full timeline for a single product across all stores.
    Compatible units are kept together; incompatible units are split into separate groups.
    """
    if df.empty or "product_name" not in df.columns:
        return pd.DataFrame()

    tl = build_product_timelines(df)
    prod = tl[tl["product_name"] == product_name].copy()
    return prod.reset_index(drop=True)


def product_period_comparison(df: pd.DataFrame, product_name: str) -> pd.DataFrame:
    """
    For a single product, build a comparison table:
    One row per (store_name, quantity_unit) pair showing:
      earliest_date, latest_date,
      earliest_qty, latest_qty, qty_change_pct,
      earliest_price, latest_price, price_change_pct,
      earliest_unit_price, latest_unit_price, unit_price_change_pct,
      n_observations, n_shrinkflation_events, evidence_summary
    """
    prod_df = build_product_detail(df, product_name)
    if prod_df.empty:
        return _empty_comparison()

    rows: list[dict[str, Any]] = []
    group_cols = [c for c in ["store_name", "quantity_unit"] if c in prod_df.columns]

    for keys, grp in prod_df.groupby(group_cols, dropna=False):
        grp = grp.sort_values("observation_date", na_position="last") if "observation_date" in grp.columns else grp
        n = len(grp)
        store_name = keys[0] if isinstance(keys, tuple) and len(keys) > 0 else str(keys)
        unit       = keys[1] if isinstance(keys, tuple) and len(keys) > 1 else ""

        price_col  = _pick_price_col(grp)
        up_col     = "unit_price_inr" if "unit_price_inr" in grp.columns else None

        earliest = grp.iloc[0]
        latest   = grp.iloc[-1]

        def _chg(a, b):
            try:
                a, b = float(a), float(b)
                return round((b - a) / a * 100, 2) if a and not np.isnan(a) else None
            except Exception:
                return None

        row: dict[str, Any] = {
            "store_name":           store_name,
            "quantity_unit":        unit,
            "n_observations":       n,
            "earliest_date":        _safe_date(earliest.get("observation_date")),
            "latest_date":          _safe_date(latest.get("observation_date")),
            "earliest_qty":         _safe_num(earliest.get("net_quantity")),
            "latest_qty":           _safe_num(latest.get("net_quantity")),
            "qty_change_pct":       _chg(earliest.get("net_quantity"), latest.get("net_quantity")),
            "earliest_price":       _safe_num(earliest.get(price_col)) if price_col else None,
            "latest_price":         _safe_num(latest.get(price_col))   if price_col else None,
            "price_change_pct":     _chg(earliest.get(price_col) if price_col else None,
                                         latest.get(price_col)   if price_col else None),
            "earliest_unit_price":  _safe_num(earliest.get(up_col))   if up_col else None,
            "latest_unit_price":    _safe_num(latest.get(up_col))      if up_col else None,
            "unit_price_change_pct": _chg(earliest.get(up_col) if up_col else None,
                                          latest.get(up_col)   if up_col else None),
            "n_shrinkflation_events": int(grp["is_shrinkflation"].sum()) if "is_shrinkflation" in grp.columns else 0,
            "evidence_summary":     _build_evidence(grp),
            "sufficient_data":      n >= 2,
        }
        rows.append(row)

    return pd.DataFrame(rows) if rows else _empty_comparison()


def compute_price_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (product_name, store_name, quantity_unit) group, compute
    the coefficient of variation of unit_price_inr as a volatility measure.
    Returns one row per group with product_name, store_name, quantity_unit, cv_unit_price.
    """
    if df.empty or "unit_price_inr" not in df.columns:
        return pd.DataFrame()

    group_cols = [c for c in ["product_name", "store_name", "quantity_unit"] if c in df.columns]
    if not group_cols:
        return pd.DataFrame()

    def cv(x):
        x = x.dropna()
        if len(x) < 2 or x.mean() == 0:
            return np.nan
        return round(float(x.std() / x.mean() * 100), 4)

    result = df.groupby(group_cols, dropna=False)["unit_price_inr"].agg(cv).reset_index()
    result.columns = group_cols + ["cv_unit_price_pct"]
    return result


# ── Helpers ────────────────────────────────────────────────────────────────────

def _empty_comparison() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "store_name", "quantity_unit", "n_observations",
        "earliest_date", "latest_date",
        "earliest_qty", "latest_qty", "qty_change_pct",
        "earliest_price", "latest_price", "price_change_pct",
        "earliest_unit_price", "latest_unit_price", "unit_price_change_pct",
        "n_shrinkflation_events", "evidence_summary", "sufficient_data",
    ])


def _build_evidence(grp: pd.DataFrame) -> str:
    """Build a human-readable evidence string from the event history of a group."""
    if "event_category" not in grp.columns:
        return "No event data."
    events = grp["event_category"].value_counts().to_dict()
    parts = []
    for cat, cnt in sorted(events.items(), key=lambda x: -x[1]):
        if cat not in {EventCategory.INSUFFICIENT_DATA}:
            parts.append(f"{cnt}x {cat}")
    return "; ".join(parts) if parts else "No classified events."


def _safe_num(val) -> float | None:
    try:
        f = float(val)
        return None if np.isnan(f) else round(f, 4)
    except Exception:
        return None


def _safe_date(val) -> str | None:
    try:
        return str(pd.Timestamp(val).date())
    except Exception:
        return None


def _pick_price_col(df: pd.DataFrame) -> str | None:
    for col in ["selling_price_inr", "displayed_price_inr", "mrp_inr"]:
        if col in df.columns and df[col].notna().any():
            return col
    return None
