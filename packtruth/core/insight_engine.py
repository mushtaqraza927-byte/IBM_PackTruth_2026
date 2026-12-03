"""
PackTruth Part 3 – Explainable Insight Engine

Generates structured, evidence-backed insights. Every insight includes:
  - underlying entity (product / brand / category / store)
  - comparison period
  - old and new values with units
  - percentage changes
  - supporting observation count
  - data-sufficiency flag

Rules:
  - Never invent metrics.
  - If evidence is insufficient, return an INSUFFICIENT insight instead.
  - An LLM may improve wording but must never replace the numerical engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .shrinkflation_detector import EventCategory, SHRINKFLATION_EVENTS


# ── Insight model ──────────────────────────────────────────────────────────────

@dataclass
class Insight:
    """A single data-backed insight."""
    id: str                          # unique slug
    category: str                    # PRODUCT / BRAND / CATEGORY / STORE / CONSUMER / TREND
    subject: str                     # the entity the insight is about
    title: str                       # short one-liner
    text: str                        # detailed natural-language explanation
    evidence: dict[str, Any]         # supporting raw values
    comparison_period: str           # e.g. "2024-01 to 2024-06"
    n_observations: int              # number of data points supporting this
    sufficient_data: bool            # False → treat as tentative
    severity: str = "INFO"           # INFO / WARNING / ALERT
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: (v if not isinstance(v, dict) else str(v)) for k, v in self.__dict__.items()}


INSUFFICIENT_INSIGHT = Insight(
    id="insufficient",
    category="SYSTEM",
    subject="Dataset",
    title="Insufficient data for this analysis",
    text="The uploaded dataset does not contain enough information to generate this insight.",
    evidence={},
    comparison_period="N/A",
    n_observations=0,
    sufficient_data=False,
    severity="INFO",
)


# ── Public API ─────────────────────────────────────────────────────────────────

def generate_advanced_insights(
    analysis_df: pd.DataFrame,
    brand_df: pd.DataFrame,
    category_df: pd.DataFrame,
    store_benchmark_df: pd.DataFrame,
    consumer_impact_df: pd.DataFrame,
) -> list[dict]:
    """
    Generate all advanced insights and return them as a list of dicts
    (suitable for display in Streamlit and storage in SQLite).
    """
    insights: list[Insight] = []

    if analysis_df is None or analysis_df.empty:
        return [INSUFFICIENT_INSIGHT.to_dict()]

    insights.extend(_product_insights(analysis_df))
    insights.extend(_brand_insights(brand_df))
    insights.extend(_category_insights(category_df))
    insights.extend(_store_insights(store_benchmark_df))
    insights.extend(_consumer_impact_insights(consumer_impact_df))
    insights.extend(_trend_insights(analysis_df))

    return [i.to_dict() for i in insights]


# ── Product insights ───────────────────────────────────────────────────────────

def _product_insights(df: pd.DataFrame) -> list[Insight]:
    insights: list[Insight] = []
    if "product_name" not in df.columns:
        return insights

    for prod, grp in df.groupby("product_name", dropna=False):
        grp = grp.sort_values("observation_date") if "observation_date" in grp.columns else grp
        n   = len(grp)
        sf_rows = grp[grp.get("is_shrinkflation", pd.Series(False, index=grp.index))]

        if sf_rows.empty:
            continue

        # Earliest and latest shrinkflation event
        for _, srow in sf_rows.iterrows():
            old_qty   = _flt(srow.get("prev_net_quantity"))
            new_qty   = _flt(srow.get("net_quantity"))
            unit      = srow.get("quantity_unit", "")
            old_up    = _flt(srow.get("prev_unit_price_inr"))
            new_up    = _flt(srow.get("unit_price_inr"))
            qty_chg   = _flt(srow.get("quantity_change_pct"))
            up_chg    = _flt(srow.get("unit_price_change_pct"))
            obs_date  = str(srow.get("observation_date", ""))[:10]
            ec        = srow.get("event_category", "")
            store     = srow.get("store_name", "")

            if old_qty is None or new_qty is None:
                continue

            title = f"{prod}: {ec.replace('_', ' ').title()}"
            text  = (
                f"'{prod}' reduced its package from {old_qty:.0f}{unit} to {new_qty:.0f}{unit} "
                f"({qty_chg:+.1f}%)"
                if qty_chg is not None else
                f"'{prod}' package changed from {old_qty:.0f}{unit} to {new_qty:.0f}{unit}."
            )
            if old_up is not None and new_up is not None and up_chg is not None:
                text += (
                    f" Its effective unit price increased from "
                    f"{old_up:.2f} to {new_up:.2f} INR/{_basis(unit)} ({up_chg:+.1f}%)."
                )
            if store:
                text += f" Observed at {store} on {obs_date}."

            severity = "ALERT" if ec in SHRINKFLATION_EVENTS else "WARNING"

            insights.append(Insight(
                id=f"product_{_slug(prod)}_{obs_date}_{_slug(store)}",
                category="PRODUCT",
                subject=str(prod),
                title=title,
                text=text,
                evidence={
                    "old_qty": old_qty, "new_qty": new_qty, "unit": unit,
                    "qty_change_pct": qty_chg,
                    "old_unit_price": old_up, "new_unit_price": new_up,
                    "unit_price_change_pct": up_chg,
                    "event_category": ec,
                    "observation_date": obs_date,
                    "store_name": store,
                },
                comparison_period=obs_date,
                n_observations=n,
                sufficient_data=True,
                severity=severity,
                tags=["shrinkflation", ec],
            ))

    return insights


# ── Brand insights ─────────────────────────────────────────────────────────────

def _brand_insights(brand_df: pd.DataFrame) -> list[Insight]:
    insights: list[Insight] = []
    if brand_df is None or brand_df.empty or "brand_name" not in brand_df.columns:
        return insights

    # Highest median unit-price increase brand
    suf = brand_df[brand_df.get("sufficient_data", pd.Series(True, index=brand_df.index)) == True]  # noqa: E712
    if suf.empty:
        return insights

    if "median_up_change_pct" in suf.columns:
        top = suf.dropna(subset=["median_up_change_pct"]).sort_values("median_up_change_pct", ascending=False)
        if not top.empty:
            row    = top.iloc[0]
            brand  = row["brand_name"]
            med    = row["median_up_change_pct"]
            n_comp = int(row.get("n_comparable_periods", 0))
            n_sf   = int(row.get("n_shrinkflation_events", 0))
            insights.append(Insight(
                id=f"brand_top_up_{_slug(str(brand))}",
                category="BRAND",
                subject=str(brand),
                title=f"{brand}: Highest Median Unit-Price Increase",
                text=(
                    f"'{brand}' has the highest median unit-price increase among brands "
                    f"with sufficient comparable observations ({n_comp} periods). "
                    f"Median increase: {med:+.2f}%. "
                    f"Shrinkflation events detected: {n_sf}."
                ),
                evidence={"median_up_change_pct": med, "n_comparable_periods": n_comp,
                          "n_shrinkflation_events": n_sf},
                comparison_period="full dataset",
                n_observations=n_comp,
                sufficient_data=True,
                severity="ALERT" if med > 10 else "WARNING",
                tags=["brand", "unit_price_increase"],
            ))

    # Brand with most shrinkflation events
    if "n_shrinkflation_events" in suf.columns:
        top_sf = suf.dropna(subset=["n_shrinkflation_events"]).sort_values("n_shrinkflation_events", ascending=False)
        if not top_sf.empty and int(top_sf.iloc[0]["n_shrinkflation_events"]) > 0:
            row   = top_sf.iloc[0]
            brand = row["brand_name"]
            n_sf  = int(row["n_shrinkflation_events"])
            insights.append(Insight(
                id=f"brand_most_sf_{_slug(str(brand))}",
                category="BRAND",
                subject=str(brand),
                title=f"{brand}: Most Shrinkflation Events",
                text=(
                    f"'{brand}' has the most detected shrinkflation events ({n_sf}) "
                    f"among all brands with sufficient data."
                ),
                evidence={"n_shrinkflation_events": n_sf},
                comparison_period="full dataset",
                n_observations=int(row.get("n_observations", 0)),
                sufficient_data=True,
                severity="ALERT",
                tags=["brand", "shrinkflation"],
            ))

    return insights


# ── Category insights ──────────────────────────────────────────────────────────

def _category_insights(cat_df: pd.DataFrame) -> list[Insight]:
    insights: list[Insight] = []
    if cat_df is None or cat_df.empty or "category" not in cat_df.columns:
        return insights

    if "median_up_change_pct" in cat_df.columns:
        top = cat_df.dropna(subset=["median_up_change_pct"]).sort_values("median_up_change_pct", ascending=False)
        if not top.empty:
            row  = top.iloc[0]
            cat  = row["category"]
            med  = row["median_up_change_pct"]
            n_p  = int(row.get("n_products", 0))
            n_sf = int(row.get("n_shrinkflation_events", 0))
            insights.append(Insight(
                id=f"cat_top_inflation_{_slug(str(cat))}",
                category="CATEGORY",
                subject=str(cat),
                title=f"{cat}: Highest Category Unit-Price Inflation",
                text=(
                    f"'{cat}' has the highest median unit-price increase ({med:+.2f}%) "
                    f"across {n_p} products. {n_sf} shrinkflation events detected in this category."
                ),
                evidence={"median_up_change_pct": med, "n_products": n_p,
                          "n_shrinkflation_events": n_sf},
                comparison_period="full dataset",
                n_observations=int(row.get("n_observations", 0)),
                sufficient_data=int(row.get("n_comparable_periods", 0)) >= 2,
                severity="ALERT" if med > 10 else "WARNING",
                tags=["category", "unit_price_increase"],
            ))

    # Most affected category (n_affected_products)
    if "n_affected_products" in cat_df.columns:
        top_aff = cat_df.dropna(subset=["n_affected_products"]).sort_values("n_affected_products", ascending=False)
        if not top_aff.empty and int(top_aff.iloc[0]["n_affected_products"]) > 0:
            row  = top_aff.iloc[0]
            cat  = row["category"]
            n_ap = int(row["n_affected_products"])
            insights.append(Insight(
                id=f"cat_most_affected_{_slug(str(cat))}",
                category="CATEGORY",
                subject=str(cat),
                title=f"{cat}: Most Affected Category",
                text=(
                    f"'{cat}' has {n_ap} products with detected shrinkflation events, "
                    f"making it the most affected product category."
                ),
                evidence={"n_affected_products": n_ap},
                comparison_period="full dataset",
                n_observations=int(row.get("n_observations", 0)),
                sufficient_data=True,
                severity="ALERT",
                tags=["category", "shrinkflation"],
            ))

    return insights


# ── Store insights ─────────────────────────────────────────────────────────────

def _store_insights(store_df: pd.DataFrame) -> list[Insight]:
    insights: list[Insight] = []
    if store_df is None or store_df.empty:
        return insights

    # For each product, find the store with the greatest price spread
    if "product_name" in store_df.columns and "price_spread_pct" in store_df.columns and "sufficient_comparison" in store_df.columns:
        valid = store_df[store_df["sufficient_comparison"] == True].dropna(subset=["price_spread_pct"])  # noqa: E712
        if not valid.empty:
            top = valid.sort_values("price_spread_pct", ascending=False).iloc[0]
            prod  = top.get("product_name", "")
            cheap = top.get("cheapest_store", "")
            exp   = top.get("most_expensive_store", "")
            spread_pct = top.get("price_spread_pct")
            month = top.get("observation_month", "")
            insights.append(Insight(
                id=f"store_spread_{_slug(str(prod))}_{_slug(str(month))}",
                category="STORE",
                subject=str(prod),
                title=f"{prod}: Largest Price Spread Across Stores",
                text=(
                    f"For '{prod}' in {month}, '{cheap}' offers the lowest price "
                    f"while '{exp}' charges the highest — a spread of {spread_pct:.1f}% "
                    f"for the same product and package."
                ),
                evidence={
                    "cheapest_store": cheap,
                    "most_expensive_store": exp,
                    "price_spread_pct": spread_pct,
                    "observation_month": month,
                },
                comparison_period=str(month),
                n_observations=int(top.get("n_stores_reporting", 0)),
                sufficient_data=True,
                severity="INFO",
                tags=["store", "price_comparison"],
            ))

    return insights


# ── Consumer impact insights ───────────────────────────────────────────────────

def _consumer_impact_insights(impact_df: pd.DataFrame) -> list[Insight]:
    insights: list[Insight] = []
    if impact_df is None or impact_df.empty:
        return insights

    valid = impact_df[impact_df.get("sufficient_data", pd.Series(False, index=impact_df.index)) == True]  # noqa: E712
    if valid.empty:
        return insights

    # Highest additional cost %
    if "additional_cost_pct" in valid.columns:
        top = valid.dropna(subset=["additional_cost_pct"]).sort_values("additional_cost_pct", ascending=False)
        if not top.empty:
            row  = top.iloc[0]
            prod = row.get("product_name", "")
            ac_pct = row.get("additional_cost_pct", 0)
            old_p  = row.get("old_price")
            new_p  = row.get("old_price")  # equiv cost
            eq_cost = row.get("equivalent_qty_cost")
            unit   = row.get("quantity_unit", "")
            old_qty = row.get("old_qty")

            text = (
                f"To purchase the equivalent of the original package of '{prod}' "
                f"({old_qty:.0f}{unit} @ {old_p:.2f} INR) at the new unit price, "
                f"the effective cost is {eq_cost:.2f} INR — "
                f"{ac_pct:.1f}% more than the original price. "
                f"(This is a theoretical equivalent-quantity cost, not actual expenditure.)"
            ) if None not in [old_qty, old_p, eq_cost, ac_pct] else (
                f"'{prod}' shows a significant effective price increase of "
                f"{ac_pct:.1f}% per equivalent original package."
            )

            insights.append(Insight(
                id=f"consumer_top_impact_{_slug(str(prod))}",
                category="CONSUMER",
                subject=str(prod),
                title=f"{prod}: Highest Effective Cost Increase",
                text=text,
                evidence={
                    "product_name": prod, "additional_cost_pct": ac_pct,
                    "equivalent_qty_cost": eq_cost, "original_price": old_p,
                },
                comparison_period=str(row.get("observation_date", ""))[:10],
                n_observations=1,
                sufficient_data=True,
                severity="ALERT" if ac_pct > 20 else "WARNING",
                tags=["consumer", "financial_impact"],
            ))

    return insights


# ── Trend insights ─────────────────────────────────────────────────────────────

def _trend_insights(df: pd.DataFrame) -> list[Insight]:
    insights: list[Insight] = []
    if "observation_date" not in df.columns or "unit_price_change_pct" not in df.columns:
        return insights

    work = df.copy()
    work["_date"] = pd.to_datetime(work["observation_date"], errors="coerce")
    work = work.dropna(subset=["_date"])
    if work.empty:
        return insights

    work["_month"] = work["_date"].dt.to_period("M").astype(str)
    monthly = work.groupby("_month")["unit_price_change_pct"].mean().dropna()
    if len(monthly) < 2:
        return insights

    rising_months = int((monthly > 2).sum())
    total_months  = len(monthly)
    overall_avg   = float(monthly.mean())

    if rising_months > total_months // 2:
        insights.append(Insight(
            id="trend_sustained_inflation",
            category="TREND",
            subject="Dataset",
            title="Sustained Unit-Price Inflation Trend",
            text=(
                f"Unit prices increased in {rising_months} of {total_months} observed months "
                f"(average monthly change: {overall_avg:+.2f}%). "
                f"This is a historical observation — no forecast is implied."
            ),
            evidence={
                "rising_months": rising_months, "total_months": total_months,
                "avg_monthly_up_change": overall_avg,
            },
            comparison_period=f"{monthly.index[0]} to {monthly.index[-1]}",
            n_observations=total_months,
            sufficient_data=total_months >= 3,
            severity="WARNING" if overall_avg > 2 else "INFO",
            tags=["trend", "inflation"],
        ))

    return insights


# ── Helpers ────────────────────────────────────────────────────────────────────

def _flt(val) -> float | None:
    try:
        f = float(val)
        return None if np.isnan(f) else f
    except Exception:
        return None


def _slug(s: str) -> str:
    return s.lower().replace(" ", "_").replace("/", "_")[:30]


def _basis(unit: str) -> str:
    from .unit_price_engine import DISPLAY_BASIS, get_dimension
    dim = get_dimension(unit)
    if dim:
        return DISPLAY_BASIS.get(dim, (1, unit))[1]
    return unit
