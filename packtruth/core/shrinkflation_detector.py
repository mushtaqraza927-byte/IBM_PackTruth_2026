"""
PackTruth Part 1 – Shrinkflation Detector
Classifies each observation transition according to whether it represents
hidden inflation (shrinkflation), overt price increases, or no material change.

All thresholds are configurable via DetectionConfig.

Hardened for Part 2:
  - Fixed: price_down + qty_decreased + up_increased was misclassified
  - Added REQUIRES_REVIEW for borderline cases
  - Vectorised classification via apply() instead of pure iterrows()
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass
class DetectionConfig:
    """
    Configurable thresholds for shrinkflation / inflation classification.

    qty_decrease_threshold_pct   : minimum % quantity decrease to be considered a reduction
    qty_increase_threshold_pct   : minimum % quantity increase to be considered an increase
    price_change_tolerance_pct   : price change within this % is considered "unchanged"
    unit_price_increase_min_pct  : minimum unit-price % increase to call it meaningful inflation
    min_observations             : skip classification when fewer than this many observations exist
    """
    qty_decrease_threshold_pct:  float = 1.0
    qty_increase_threshold_pct:  float = 1.0
    price_change_tolerance_pct:  float = 2.0
    unit_price_increase_min_pct: float = 2.0
    min_observations:            int   = 2


DEFAULT_CONFIG = DetectionConfig()


# ── Event categories ───────────────────────────────────────────────────────────

class EventCategory:
    SHRINKFLATION_PRICE_UNCHANGED      = "SHRINKFLATION_PRICE_UNCHANGED"
    SHRINKFLATION_AND_PRICE_INCREASE   = "SHRINKFLATION_AND_PRICE_INCREASE"
    PRICE_INCREASE_ONLY                = "PRICE_INCREASE_ONLY"
    PACKAGE_REDUCTION_NO_UNIT_INCREASE = "PACKAGE_REDUCTION_NO_UNIT_INCREASE"
    QUANTITY_INCREASE                  = "QUANTITY_INCREASE"
    PRICE_DECREASE                     = "PRICE_DECREASE"
    NO_MATERIAL_CHANGE                 = "NO_MATERIAL_CHANGE"
    INSUFFICIENT_DATA                  = "INSUFFICIENT_DATA"
    REQUIRES_REVIEW                    = "REQUIRES_REVIEW"


SHRINKFLATION_EVENTS = {
    EventCategory.SHRINKFLATION_PRICE_UNCHANGED,
    EventCategory.SHRINKFLATION_AND_PRICE_INCREASE,
}

INFLATION_EVENTS = SHRINKFLATION_EVENTS | {EventCategory.PRICE_INCREASE_ONLY}


# ── Public API ─────────────────────────────────────────────────────────────────

def detect_shrinkflation(
    df: pd.DataFrame,
    config: DetectionConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """
    Classify every row of the processed DataFrame.

    Requires columns produced by unit_price_engine.detect_changes():
      - quantity_change_pct
      - displayed_price_change_pct
      - unit_price_change_pct

    Adds columns:
      - event_category   : one of EventCategory.*
      - is_shrinkflation : bool
      - is_inflation     : bool
      - detection_note   : human-readable explanation
    """
    df = df.copy()

    # Vectorised classification — faster than iterrows on large DataFrames
    results = df.apply(lambda row: _classify_row(row, config), axis=1, result_type="expand")
    results.columns = ["event_category", "detection_note"]

    df["event_category"]   = results["event_category"]
    df["detection_note"]   = results["detection_note"]
    df["is_shrinkflation"] = df["event_category"].isin(SHRINKFLATION_EVENTS)
    df["is_inflation"]     = df["event_category"].isin(INFLATION_EVENTS)

    return df


def summarise_product_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per product: return one row per product with counts of each event type.
    """
    if "event_category" not in df.columns:
        return pd.DataFrame()

    group = ["product_name"]
    if "brand_name" in df.columns:
        group.append("brand_name")
    if "category" in df.columns:
        group.append("category")

    agg = (
        df.groupby(group, dropna=False)
          .agg(
              total_observations=("event_category", "count"),
              shrinkflation_events=("is_shrinkflation", "sum"),
              inflation_events=("is_inflation", "sum"),
              latest_unit_price=("unit_price_inr", "last"),
              earliest_unit_price=("unit_price_inr", "first"),
              latest_net_quantity=("net_quantity", "last"),
              earliest_net_quantity=("net_quantity", "first"),
          )
          .reset_index()
    )

    agg["unit_price_change_overall_pct"] = np.where(
        agg["earliest_unit_price"] > 0,
        ((agg["latest_unit_price"] - agg["earliest_unit_price"]) / agg["earliest_unit_price"] * 100).round(2),
        np.nan,
    )
    agg["qty_change_overall_pct"] = np.where(
        agg["earliest_net_quantity"] > 0,
        ((agg["latest_net_quantity"] - agg["earliest_net_quantity"]) / agg["earliest_net_quantity"] * 100).round(2),
        np.nan,
    )
    agg["has_shrinkflation"] = agg["shrinkflation_events"] > 0
    return agg


# ── Classification logic ───────────────────────────────────────────────────────

def _classify_row(row: pd.Series, cfg: DetectionConfig) -> tuple[str, str]:
    qty_chg   = _safe_float(row.get("quantity_change_pct"))
    price_chg = _safe_float(row.get("displayed_price_change_pct"))
    up_chg    = _safe_float(row.get("unit_price_change_pct"))

    # Insufficient data: all three changes must be calculable
    if qty_chg is None and price_chg is None and up_chg is None:
        return EventCategory.INSUFFICIENT_DATA, "No previous observation to compare."

    # Convenience booleans
    qty_decreased   = qty_chg   is not None and qty_chg   < -cfg.qty_decrease_threshold_pct
    qty_increased   = qty_chg   is not None and qty_chg   >  cfg.qty_increase_threshold_pct
    price_up        = price_chg is not None and price_chg >  cfg.price_change_tolerance_pct
    price_down      = price_chg is not None and price_chg < -cfg.price_change_tolerance_pct
    price_unchanged = price_chg is None     or abs(price_chg) <= cfg.price_change_tolerance_pct
    up_increased    = up_chg    is not None and up_chg    >  cfg.unit_price_increase_min_pct

    # ── Shrinkflation: quantity down + unit price up ──────────────────────────
    if qty_decreased and up_increased:
        if price_unchanged:
            return (
                EventCategory.SHRINKFLATION_PRICE_UNCHANGED,
                f"Package quantity down {abs(qty_chg):.1f}%, price unchanged "
                f"(+/-{abs(price_chg or 0):.1f}%), unit price up {up_chg:.1f}%."
            )
        if price_up:
            return (
                EventCategory.SHRINKFLATION_AND_PRICE_INCREASE,
                f"Package quantity down {abs(qty_chg):.1f}%, price up {price_chg:.1f}%, "
                f"unit price up {up_chg:.1f}%."
            )
        # FIX: price_down + qty_decreased + up_increased was previously falling through
        # to PACKAGE_REDUCTION_NO_UNIT_INCREASE. The unit price did increase, so this
        # is a borderline case that needs review — not outright shrinkflation but suspicious.
        if price_down:
            return (
                EventCategory.REQUIRES_REVIEW,
                f"Package quantity down {abs(qty_chg):.1f}%, price down {abs(price_chg):.1f}% "
                f"but unit price still up {up_chg:.1f}%. Review price basis."
            )

    # ── Package reduction but no unit-price increase ──────────────────────────
    if qty_decreased and not up_increased:
        return (
            EventCategory.PACKAGE_REDUCTION_NO_UNIT_INCREASE,
            f"Package quantity down {abs(qty_chg):.1f}%, but unit price did not increase meaningfully."
        )

    # ── Overt price increase only (quantity unchanged) ────────────────────────
    if price_up and not qty_decreased and up_increased:
        return (
            EventCategory.PRICE_INCREASE_ONLY,
            f"Price up {price_chg:.1f}%, quantity unchanged, unit price up {up_chg:.1f}%."
        )

    # ── Positive changes ──────────────────────────────────────────────────────
    if qty_increased:
        return EventCategory.QUANTITY_INCREASE, f"Package quantity up {qty_chg:.1f}%."

    if price_down:
        return EventCategory.PRICE_DECREASE, f"Price down {abs(price_chg):.1f}%."

    return EventCategory.NO_MATERIAL_CHANGE, "No significant package or price change."


def _safe_float(val) -> float | None:
    try:
        f = float(val)
        return f if not np.isnan(f) else None
    except (TypeError, ValueError):
        return None
