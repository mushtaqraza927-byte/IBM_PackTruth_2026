"""
PackTruth Part 1 – Column Mapper
Automatically maps arbitrary user column names to the PackTruth standard schema.
Uses string similarity + keyword heuristics; no ML dependency required.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Optional
import re

import pandas as pd


# ── Standard schema definition ─────────────────────────────────────────────────

SCHEMA_FIELDS = {
    # (field_name): (required, description, candidate_keywords)
    "product_id":           (False, "Unique product identifier",       ["product_id", "prod_id", "pid", "item_id", "sku", "product_code", "id"]),
    "product_name":         (True,  "Product name / description",      ["product_name", "product name", "productname", "product", "item", "item_name", "name", "product_desc", "description", "prod_name"]),
    "brand_name":           (True,  "Brand / manufacturer name",       ["brand_name", "brand", "manufacturer", "company", "maker", "mfr"]),
    "category":             (False, "Product category",                ["category", "cat", "product_category", "dept", "department", "section"]),
    "subcategory":          (False, "Product sub-category",            ["subcategory", "sub_category", "subcat", "sub_cat", "product_type", "type"]),
    "store_id":             (False, "Unique store identifier",         ["store_id", "store_code", "outlet_id", "shop_id"]),
    "store_name":           (False, "Store / outlet name",             ["store_name", "store", "outlet", "shop", "retailer", "supermarket", "mall"]),
    "store_type":           (False, "Store format",                    ["store_type", "outlet_type", "format", "channel"]),
    "city":                 (False, "City / location",                 ["city", "location", "area", "region", "locality", "place", "town"]),
    "observation_date":     (True,  "Date of price/quantity capture",  ["observation_date", "date", "recorded_date", "capture_date", "survey_date", "month", "year_month", "period"]),
    "net_quantity":         (True,  "Package net quantity (number)",   ["net_quantity", "quantity", "pack_size", "size", "weight", "volume", "net_weight", "content", "net_volume", "qty"]),
    "quantity_unit":        (False, "Unit of net_quantity",            ["quantity_unit", "unit", "uom", "measure", "measurement_unit", "unit_of_measure"]),
    "mrp_inr":              (False, "Maximum Retail Price (INR)",      ["mrp_inr", "mrp", "max_price", "maximum_price", "list_price", "maximum_retail_price"]),
    "displayed_price_inr":  (True,  "Displayed / shelf price (INR)",   ["displayed_price_inr", "displayed_price", "shelf_price", "tag_price", "price_tag"]),
    "selling_price_inr":    (True,  "Actual selling / transaction price (INR)", ["selling_price_inr", "selling_price", "price", "sale_price", "actual_price", "transaction_price", "cost", "amount", "value", "mrp"]),
    "promotion_flag":       (False, "Whether a promotion was active",  ["promotion_flag", "promotion", "promo", "discount_flag", "on_sale", "offer", "is_promo"]),
}

REQUIRED_FIELDS = {k for k, v in SCHEMA_FIELDS.items() if v[0]}

# Fields that can serve as a price when preferred fields are absent
PRICE_FALLBACK_ORDER = ["selling_price_inr", "displayed_price_inr", "mrp_inr"]


class ColumnMappingResult:
    """Holds the result of automatic column mapping."""

    def __init__(
        self,
        mapping: dict[str, str],          # schema_field → original_col
        unmapped_schema: list[str],        # schema fields not found
        unmapped_input: list[str],         # input columns not mapped to any field
        confidence: dict[str, float],      # schema_field → 0–1 confidence
        warnings: list[str],
    ):
        self.mapping = mapping
        self.unmapped_schema = unmapped_schema
        self.unmapped_input = unmapped_input
        self.confidence = confidence
        self.warnings = warnings

    @property
    def missing_required(self) -> list[str]:
        return [f for f in REQUIRED_FIELDS if f not in self.mapping]

    def summary(self) -> str:
        lines = ["=== Column Mapping Summary ==="]
        lines.append(f"Mapped fields  : {len(self.mapping)}")
        lines.append(f"Unmapped schema: {self.unmapped_schema}")
        lines.append(f"Unmapped input : {self.unmapped_input}")
        if self.missing_required:
            lines.append(f"⚠ Missing required: {self.missing_required}")
        for sf, oc in self.mapping.items():
            conf = self.confidence.get(sf, 1.0)
            lines.append(f"  {sf:<30} ← '{oc}'  (conf={conf:.2f})")
        for w in self.warnings:
            lines.append(f"  ⚠ {w}")
        return "\n".join(lines)


# ── Public API ─────────────────────────────────────────────────────────────────

def map_columns(df: pd.DataFrame, manual_overrides: Optional[dict[str, str]] = None) -> ColumnMappingResult:
    """
    Automatically map DataFrame columns to PackTruth standard schema fields.

    Parameters
    ----------
    df               : Raw uploaded DataFrame
    manual_overrides : Optional dict {schema_field: original_column} to force specific mappings

    Returns
    -------
    ColumnMappingResult
    """
    input_cols = list(df.columns)
    mapping: dict[str, str] = {}
    confidence: dict[str, float] = {}
    warnings: list[str] = []

    # Apply manual overrides first
    overrides = manual_overrides or {}
    for sf, oc in overrides.items():
        if sf in SCHEMA_FIELDS and oc in input_cols:
            mapping[sf] = oc
            confidence[sf] = 1.0

    already_assigned = set(mapping.values())

    # Auto-map remaining schema fields — required fields first so they claim columns first
    sorted_fields = sorted(
        SCHEMA_FIELDS.items(),
        key=lambda kv: (0 if kv[1][0] else 1),  # required=True sorts before optional
    )
    for schema_field, (required, desc, keywords) in sorted_fields:
        if schema_field in mapping:
            continue
        best_col, best_score = _find_best_match(schema_field, keywords, input_cols, already_assigned)
        if best_col and best_score >= 0.55:
            mapping[schema_field] = best_col
            confidence[schema_field] = best_score
            already_assigned.add(best_col)
        elif required:
            # Try content-based inference for price / quantity
            inferred = _infer_by_content(schema_field, df, already_assigned)
            if inferred:
                mapping[schema_field] = inferred
                confidence[schema_field] = 0.5
                already_assigned.add(inferred)
                warnings.append(f"'{schema_field}' was inferred from column content ('{inferred}') — please verify.")

    # Price fallback: if selling_price_inr missing but displayed_price_inr found, copy
    for target, source in [
        ("selling_price_inr", "displayed_price_inr"),
        ("selling_price_inr", "mrp_inr"),
        ("displayed_price_inr", "selling_price_inr"),
    ]:
        if target not in mapping and source in mapping:
            mapping[target] = mapping[source]
            confidence[target] = 0.6
            warnings.append(f"'{target}' was not found; using '{mapping[source]}' column as fallback.")
            break

    unmapped_schema = [sf for sf in SCHEMA_FIELDS if sf not in mapping]
    unmapped_input  = [c for c in input_cols if c not in already_assigned]

    return ColumnMappingResult(mapping, unmapped_schema, unmapped_input, confidence, warnings)


def apply_mapping(df: pd.DataFrame, result: ColumnMappingResult) -> pd.DataFrame:
    """
    Return a new DataFrame with columns renamed to the standard schema.
    Only mapped columns are retained; original columns not in the mapping are dropped
    (they can still be accessed via the original df).
    """
    rename = {v: k for k, v in result.mapping.items()}
    # Some schema fields may share the same source column (price fallbacks)
    # Build a safe rename: first occurrence wins
    seen_src: set[str] = set()
    safe_rename: dict[str, str] = {}
    for schema_col, src_col in result.mapping.items():
        if src_col not in seen_src:
            safe_rename[src_col] = schema_col
            seen_src.add(src_col)

    std_df = df[list(seen_src)].rename(columns=safe_rename).copy()

    # Add any missing optional columns as NaN
    for field in SCHEMA_FIELDS:
        if field not in std_df.columns:
            std_df[field] = pd.NA

    # Reorder columns to match schema
    ordered = [f for f in SCHEMA_FIELDS if f in std_df.columns]
    extras = [c for c in std_df.columns if c not in ordered]
    return std_df[ordered + extras]


# ── Internal helpers ───────────────────────────────────────────────────────────

def _normalise(s: str) -> str:
    """Lowercase, strip punctuation/spaces for fuzzy comparison."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _normalise(a), _normalise(b)).ratio()


def _find_best_match(
    schema_field: str,
    keywords: list[str],
    input_cols: list[str],
    already_assigned: set[str],
) -> tuple[Optional[str], float]:
    best_col: Optional[str] = None
    best_score: float = 0.0

    for col in input_cols:
        if col in already_assigned:
            continue
        norm_col = _normalise(col)
        # Exact keyword match → highest confidence
        for kw in keywords:
            if norm_col == _normalise(kw):
                return col, 1.0
        # Keyword substring match
        for kw in keywords:
            nkw = _normalise(kw)
            if nkw in norm_col or norm_col in nkw:
                score = 0.85
                if score > best_score:
                    best_score, best_col = score, col
        # Fuzzy similarity against each keyword
        for kw in keywords:
            score = _similarity(col, kw)
            if score > best_score:
                best_score, best_col = score, col

    return best_col, best_score


def _infer_by_content(schema_field: str, df: pd.DataFrame, already_assigned: set[str]) -> Optional[str]:
    """
    Heuristic: inspect column dtype/values to find the best candidate for a
    required field when name-matching failed.
    """
    unassigned = [c for c in df.columns if c not in already_assigned]

    if schema_field in {"selling_price_inr", "displayed_price_inr", "mrp_inr"}:
        for col in unassigned:
            series = pd.to_numeric(df[col], errors="coerce")
            valid_frac = series.notna().mean()
            if valid_frac >= 0.7 and series.median() > 0:
                return col

    if schema_field == "net_quantity":
        for col in unassigned:
            series = pd.to_numeric(df[col], errors="coerce")
            valid_frac = series.notna().mean()
            if valid_frac >= 0.7 and 0 < series.median() < 100_000:
                return col

    if schema_field == "observation_date":
        for col in unassigned:
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() >= 0.6:
                return col

    if schema_field in {"product_name", "brand_name"}:
        for col in unassigned:
            if df[col].dtype == object and df[col].nunique() > 1:
                return col

    return None
