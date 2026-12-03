"""
PackTruth Part 1 – Data Profiler
Generates a comprehensive data-quality report on the standardised DataFrame.
Returns structured results that drive the dashboard and the Data Quality Score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .column_mapper import SCHEMA_FIELDS, REQUIRED_FIELDS


# ── Result dataclass ───────────────────────────────────────────────────────────

@dataclass
class ProfilingResult:
    # Basic counts
    total_rows: int = 0
    total_cols: int = 0
    unique_products: int = 0
    unique_brands: int = 0
    unique_categories: int = 0
    unique_stores: int = 0
    unique_cities: int = 0
    date_range_start: Any = None
    date_range_end: Any = None

    # Quality issues
    missing_counts: dict[str, int] = field(default_factory=dict)
    missing_pct: dict[str, float] = field(default_factory=dict)
    duplicate_rows: int = 0
    invalid_prices: int = 0        # negative or zero
    invalid_quantities: int = 0    # negative or zero
    impossible_values: list[str] = field(default_factory=list)

    # Detected types / metadata
    detected_dtypes: dict[str, str] = field(default_factory=dict)
    quantity_units_found: list[str] = field(default_factory=list)
    currency_detected: str = "INR (assumed)"
    usable_columns: list[str] = field(default_factory=list)
    missing_required_fields: list[str] = field(default_factory=list)

    # Score
    quality_score: float = 100.0
    quality_deductions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# ── Public API ─────────────────────────────────────────────────────────────────

def profile_dataframe(df: pd.DataFrame) -> ProfilingResult:
    """
    Run full data profiling on a standardised DataFrame.
    Returns a ProfilingResult with all metrics and a 0–100 quality score.
    """
    result = ProfilingResult()
    result.total_rows = len(df)
    result.total_cols = len(df.columns)

    # ── Cardinality ───────────────────────────────────────────────────────────
    result.unique_products  = _nunique(df, "product_name")
    result.unique_brands    = _nunique(df, "brand_name")
    result.unique_categories = _nunique(df, "category")
    result.unique_stores    = _nunique(df, "store_name")
    result.unique_cities    = _nunique(df, "city")

    # ── Date range ───────────────────────────────────────────────────────────
    if "observation_date" in df.columns:
        dates = pd.to_datetime(df["observation_date"], errors="coerce")
        valid_dates = dates.dropna()
        if not valid_dates.empty:
            result.date_range_start = valid_dates.min().date()
            result.date_range_end   = valid_dates.max().date()

    # ── Missing values ────────────────────────────────────────────────────────
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        result.missing_counts[col] = n_missing
        result.missing_pct[col]    = round(n_missing / max(len(df), 1) * 100, 2)

    # ── Duplicates ────────────────────────────────────────────────────────────
    result.duplicate_rows = int(df.duplicated().sum())

    # ── Invalid numeric values ────────────────────────────────────────────────
    price_cols = [c for c in ["selling_price_inr", "displayed_price_inr", "mrp_inr"] if c in df.columns]
    for col in price_cols:
        numeric = pd.to_numeric(df[col], errors="coerce")
        n_invalid = int((numeric <= 0).sum())
        result.invalid_prices += n_invalid
        if n_invalid:
            result.impossible_values.append(f"{col}: {n_invalid} non-positive values")

    if "net_quantity" in df.columns:
        numeric = pd.to_numeric(df["net_quantity"], errors="coerce")
        result.invalid_quantities = int((numeric <= 0).sum())
        if result.invalid_quantities:
            result.impossible_values.append(f"net_quantity: {result.invalid_quantities} non-positive values")

    # ── Detected types ────────────────────────────────────────────────────────
    for col in df.columns:
        result.detected_dtypes[col] = str(df[col].dtype)

    # ── Quantity units ────────────────────────────────────────────────────────
    if "quantity_unit" in df.columns:
        result.quantity_units_found = sorted(df["quantity_unit"].dropna().unique().tolist())

    # ── Usable columns ────────────────────────────────────────────────────────
    result.usable_columns = [c for c in df.columns if result.missing_pct.get(c, 0) < 50]

    # ── Missing required schema fields ────────────────────────────────────────
    result.missing_required_fields = [f for f in REQUIRED_FIELDS if f not in df.columns or df[f].isna().all()]

    # ── Quality Score ─────────────────────────────────────────────────────────
    result.quality_score, result.quality_deductions = _compute_score(df, result)

    return result


def format_profile_report(result: ProfilingResult) -> str:
    """Return a human-readable string summary of the profiling result."""
    lines = [
        "╔══════════════════════════════════════════╗",
        "║      PackTruth – Data Quality Report     ║",
        "╚══════════════════════════════════════════╝",
        f"  Rows              : {result.total_rows:,}",
        f"  Columns           : {result.total_cols}",
        f"  Unique Products   : {result.unique_products}",
        f"  Unique Brands     : {result.unique_brands}",
        f"  Unique Categories : {result.unique_categories}",
        f"  Unique Stores     : {result.unique_stores}",
        f"  Unique Cities     : {result.unique_cities}",
        f"  Date Range        : {result.date_range_start} → {result.date_range_end}",
        f"  Duplicate Rows    : {result.duplicate_rows}",
        f"  Invalid Prices    : {result.invalid_prices}",
        f"  Invalid Quantities: {result.invalid_quantities}",
        f"  Currency          : {result.currency_detected}",
        f"  Quantity Units    : {result.quantity_units_found}",
        "",
        f"  ★ Data Quality Score: {result.quality_score:.0f}/100",
    ]
    if result.quality_deductions:
        lines.append("  Issues affecting score:")
        for d in result.quality_deductions:
            lines.append(f"    • {d}")
    if result.missing_required_fields:
        lines.append(f"  ⚠ Missing required fields: {result.missing_required_fields}")
    return "\n".join(lines)


# ── Score calculation ──────────────────────────────────────────────────────────

def _compute_score(df: pd.DataFrame, result: ProfilingResult) -> tuple[float, list[str]]:
    score = 100.0
    deductions: list[str] = []

    # Missing required fields: −10 each (max −30)
    n_missing_req = len(result.missing_required_fields)
    if n_missing_req:
        ded = min(n_missing_req * 10, 30)
        score -= ded
        deductions.append(f"Missing {n_missing_req} required field(s): −{ded} pts")

    # Duplicate rows
    dup_pct = result.duplicate_rows / max(result.total_rows, 1) * 100
    if dup_pct > 0:
        ded = min(dup_pct * 0.5, 15)
        score -= ded
        deductions.append(f"{result.duplicate_rows} duplicate rows ({dup_pct:.1f}%): −{ded:.1f} pts")

    # High missing values in key columns
    key_cols = ["product_name", "brand_name", "selling_price_inr", "net_quantity", "observation_date"]
    for col in key_cols:
        pct = result.missing_pct.get(col, 0)
        if pct > 5:
            ded = min(pct * 0.3, 10)
            score -= ded
            deductions.append(f"'{col}' has {pct:.1f}% missing values: −{ded:.1f} pts")

    # Invalid prices
    if result.invalid_prices:
        inv_pct = result.invalid_prices / max(result.total_rows, 1) * 100
        ded = min(inv_pct * 0.5, 10)
        score -= ded
        deductions.append(f"{result.invalid_prices} invalid price values: −{ded:.1f} pts")

    # Invalid quantities
    if result.invalid_quantities:
        inv_pct = result.invalid_quantities / max(result.total_rows, 1) * 100
        ded = min(inv_pct * 0.5, 10)
        score -= ded
        deductions.append(f"{result.invalid_quantities} invalid quantity values: −{ded:.1f} pts")

    # Too few rows for meaningful analysis
    if result.total_rows < 10:
        ded = 20
        score -= ded
        deductions.append(f"Only {result.total_rows} rows – insufficient for reliable analysis: −{ded} pts")
    elif result.total_rows < 50:
        ded = 10
        score -= ded
        deductions.append(f"Only {result.total_rows} rows – limited analysis possible: −{ded} pts")

    return max(round(score, 1), 0.0), deductions


# ── Utility ────────────────────────────────────────────────────────────────────

def _nunique(df: pd.DataFrame, col: str) -> int:
    if col not in df.columns:
        return 0
    return int(df[col].dropna().nunique())
