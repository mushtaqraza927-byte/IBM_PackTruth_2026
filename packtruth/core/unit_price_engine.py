"""
PackTruth Part 1 – Unit Price Engine
Calculates a comparable unit price for every valid record and
groups products into comparison-compatible buckets.

Hardened for Part 2:
  - _pick_price_column called once per function, not inside loops
  - detect_changes vectorised with groupby().shift() — no row-by-row .at[] mutation
  - Zero-division guard
  - Missing quantity_unit handled gracefully
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data_cleaner import WEIGHT_UNITS, VOLUME_UNITS, COUNT_UNITS


# ── Dimension classification ───────────────────────────────────────────────────

def get_dimension(unit: str) -> str | None:
    """Return 'weight', 'volume', 'count', or None for unknown."""
    if pd.isna(unit):
        return None
    u = str(unit).strip().lower()
    if u in WEIGHT_UNITS:
        return "weight"
    if u in VOLUME_UNITS:
        return "volume"
    if u in COUNT_UNITS:
        return "count"
    return None


# ── Unit-price calculation ─────────────────────────────────────────────────────

# Display basis per dimension: express unit price per these reference quantities
DISPLAY_BASIS: dict[str, tuple[float, str]] = {
    "weight": (100.0, "INR per 100g"),
    "volume": (100.0, "INR per 100ml"),
    "count":  (1.0,   "INR per unit"),
}


def calculate_unit_prices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add columns:
      - dimension         : weight / volume / count / unknown
      - unit_price_inr    : price per reference-unit (100g, 100ml, or 1 unit)
      - unit_price_basis  : human-readable label

    Records where net_quantity or selling_price_inr is missing/zero are
    left as NaN in unit_price_inr.
    """
    df = df.copy()

    if "quantity_unit" not in df.columns:
        df["dimension"]        = None
        df["unit_price_inr"]   = np.nan
        df["unit_price_basis"] = None
        return df

    df["dimension"] = df["quantity_unit"].apply(
        lambda u: get_dimension(u) if pd.notna(u) else None
    )

    price_col = _pick_price_column(df)

    qty   = pd.to_numeric(df["net_quantity"], errors="coerce") if "net_quantity" in df.columns else pd.Series(np.nan, index=df.index)
    price = pd.to_numeric(df[price_col], errors="coerce") if price_col else pd.Series(np.nan, index=df.index)

    # Build ref_qty lookup Series from dimension
    ref_qty_map  = {dim: DISPLAY_BASIS[dim][0] for dim in DISPLAY_BASIS}
    basis_map    = {dim: DISPLAY_BASIS[dim][1] for dim in DISPLAY_BASIS}

    ref_qty   = df["dimension"].map(ref_qty_map)
    basis_lbl = df["dimension"].map(basis_map)

    # unit_price = (price / qty) * ref_qty — guard against zero/nan
    valid_mask = qty.notna() & (qty > 0) & price.notna() & (price > 0) & df["dimension"].notna()

    unit_price = pd.Series(np.nan, index=df.index)
    unit_price[valid_mask] = ((price[valid_mask] / qty[valid_mask]) * ref_qty[valid_mask]).round(4)

    df["unit_price_inr"]   = unit_price
    df["unit_price_basis"] = basis_lbl.where(valid_mask, other=None)

    return df


def _pick_price_column(df: pd.DataFrame) -> str | None:
    for col in ["selling_price_inr", "displayed_price_inr", "mrp_inr"]:
        if col in df.columns and df[col].notna().any():
            return col
    return None


# ── Historical change detection ────────────────────────────────────────────────

def detect_changes(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (product_name, quantity_unit, store_name) group, sort by
    observation_date and compute period-over-period change percentages.

    Vectorised with groupby().shift() — avoids O(N) row-by-row mutation.

    Adds columns:
      - prev_net_quantity
      - prev_unit_price_inr
      - quantity_change_pct
      - displayed_price_change_pct
      - unit_price_change_pct
    """
    df = df.copy()

    if "observation_date" in df.columns:
        df["observation_date"] = pd.to_datetime(df["observation_date"], errors="coerce")

    group_cols = _get_group_cols(df)

    # Sort once
    sort_cols = group_cols + (["observation_date"] if "observation_date" in df.columns else [])
    df = df.sort_values(sort_cols, na_position="last").reset_index(drop=True)

    if not group_cols:
        # No grouping possible — still fill NaN change columns
        for col in ["quantity_change_pct", "displayed_price_change_pct",
                    "unit_price_change_pct", "prev_net_quantity", "prev_unit_price_inr"]:
            df[col] = np.nan
        return df

    # Add numeric helper columns before groupby so they are included in the groupby object
    if "net_quantity" in df.columns:
        df["_qty_num"] = pd.to_numeric(df["net_quantity"], errors="coerce")
    else:
        df["_qty_num"] = np.nan

    price_col = _pick_price_column(df)
    if price_col:
        df["_price_num"] = pd.to_numeric(df[price_col], errors="coerce")
    else:
        df["_price_num"] = np.nan

    if "unit_price_inr" in df.columns:
        df["_up_num"] = pd.to_numeric(df["unit_price_inr"], errors="coerce")
    else:
        df["_up_num"] = np.nan

    # Create groupby AFTER adding helper columns
    grp = df.groupby(group_cols, dropna=False, sort=False)

    # Shifted previous values
    df["prev_net_quantity"]    = grp["_qty_num"].shift(1)
    df["prev_unit_price_inr"]  = grp["_up_num"].shift(1)

    with np.errstate(divide="ignore", invalid="ignore"):
        # Quantity change
        df["quantity_change_pct"] = np.where(
            df["prev_net_quantity"].notna() & (df["prev_net_quantity"] != 0),
            ((df["_qty_num"] - df["prev_net_quantity"]) / df["prev_net_quantity"] * 100).round(2),
            np.nan,
        )
        # Price change
        if price_col:
            prev_price = grp["_price_num"].shift(1)
            df["displayed_price_change_pct"] = np.where(
                prev_price.notna() & (prev_price != 0),
                ((df["_price_num"] - prev_price) / prev_price * 100).round(2),
                np.nan,
            )
        else:
            df["displayed_price_change_pct"] = np.nan
        # Unit-price change
        df["unit_price_change_pct"] = np.where(
            df["prev_unit_price_inr"].notna() & (df["prev_unit_price_inr"] != 0),
            ((df["_up_num"] - df["prev_unit_price_inr"]) / df["prev_unit_price_inr"] * 100).round(2),
            np.nan,
        )

    df = df.drop(columns=["_qty_num", "_price_num", "_up_num"])
    return df


def _get_group_cols(df: pd.DataFrame) -> list[str]:
    candidates = ["product_name", "brand_name", "quantity_unit", "store_name"]
    return [c for c in candidates if c in df.columns and df[c].notna().any()]
