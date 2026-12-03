"""
PackTruth Part 1 – Data Cleaner
Automated preprocessing pipeline that cleans and standardises the
standardised DataFrame.  Every transformation is logged in an audit trail
so the original data is never silently overwritten.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


# ── Audit log ─────────────────────────────────────────────────────────────────

@dataclass
class TransformRecord:
    column: str
    operation: str
    rows_affected: int
    before_example: Any = None
    after_example: Any = None
    note: str = ""


class AuditLog:
    def __init__(self):
        self._records: list[TransformRecord] = []

    def log(self, column: str, operation: str, rows_affected: int,
            before_example=None, after_example=None, note: str = ""):
        self._records.append(TransformRecord(
            column=column, operation=operation, rows_affected=rows_affected,
            before_example=before_example, after_example=after_example, note=note,
        ))

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([r.__dict__ for r in self._records])

    def summary(self) -> str:
        lines = [f"  [{r.operation}] {r.column}: {r.rows_affected} rows"
                 + (f" | {r.note}" if r.note else "")
                 for r in self._records]
        return "\n".join(lines)


# ── Public API ─────────────────────────────────────────────────────────────────

def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, AuditLog]:
    """
    Run the full cleaning pipeline on a standardised DataFrame.
    Returns (cleaned_df, audit_log).  The input df is NOT modified.
    """
    df = df.copy()
    log = AuditLog()

    df = _strip_whitespace(df, log)
    df = _remove_duplicates(df, log)
    df = _fix_dates(df, log)
    df = _fix_prices(df, log)
    df = _fix_quantities(df, log)
    df = _standardise_units(df, log)
    df = _standardise_text_fields(df, log)
    df = _fix_promotion_flag(df, log)
    df = _remove_impossible_values(df, log)

    return df, log


# ── Pipeline steps ─────────────────────────────────────────────────────────────

def _strip_whitespace(df: pd.DataFrame, log: AuditLog) -> pd.DataFrame:
    for col in df.select_dtypes(include="object").columns:
        before = df[col].copy()
        df[col] = df[col].str.strip()
        changed = (before != df[col]).sum()
        if changed:
            log.log(col, "strip_whitespace", int(changed))
    return df


def _remove_duplicates(df: pd.DataFrame, log: AuditLog) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed:
        log.log("*", "remove_duplicates", removed, note=f"Removed {removed} exact duplicate rows")
    return df.reset_index(drop=True)


def _fix_dates(df: pd.DataFrame, log: AuditLog) -> pd.DataFrame:
    if "observation_date" not in df.columns:
        return df

    col = "observation_date"
    before = df[col].copy()

    parsed = pd.to_datetime(df[col], errors="coerce")

    # Try YYYY-MM format (e.g. "2024-12")
    mask_failed = parsed.isna() & before.notna()
    if mask_failed.any():
        attempt = pd.to_datetime(before[mask_failed].astype(str) + "-01", errors="coerce")
        parsed[mask_failed] = attempt

    n_failed = int(parsed.isna().sum())
    n_fixed  = int((before != parsed.astype(str)).sum())

    df[col] = parsed
    if n_fixed:
        log.log(col, "parse_dates", n_fixed, note=f"{n_failed} could not be parsed (NaT)")
    return df


def _clean_numeric_string(series: pd.Series) -> pd.Series:
    """Remove currency symbols, commas, whitespace from a string series."""
    return (
        series.astype(str)
              .str.replace(r"[₹$€£,\s]", "", regex=True)
              .str.replace(r"[^\d.\-]", "", regex=True)
    )


def _fix_prices(df: pd.DataFrame, log: AuditLog) -> pd.DataFrame:
    price_cols = [c for c in ["selling_price_inr", "displayed_price_inr", "mrp_inr"] if c in df.columns]
    for col in price_cols:
        raw = df[col].copy()
        cleaned = _clean_numeric_string(df[col])
        numeric = pd.to_numeric(cleaned, errors="coerce")

        # Flag negatives as NaN (use boolean index assignment, not in-place on slice)
        n_neg = int((numeric < 0).sum())
        numeric = numeric.where(numeric >= 0, other=np.nan)

        df[col] = numeric
        n_changed = int((raw.astype(str) != df[col].astype(str)).sum())
        if n_changed:
            log.log(col, "clean_price", n_changed,
                    before_example=raw[raw.astype(str) != df[col].astype(str)].iloc[0] if n_changed else None,
                    note=f"{n_neg} negative values set to NaN")
    return df


def _fix_quantities(df: pd.DataFrame, log: AuditLog) -> pd.DataFrame:
    if "net_quantity" not in df.columns:
        return df

    col = "net_quantity"
    raw = df[col].copy()

    # Sometimes quantity is embedded in a string like "500g", "1 kg"
    # Try to split quantity from unit
    # NOTE: pandas 2.x may use StringDtype ('str') instead of object for string columns
    if df[col].dtype == object or str(df[col].dtype) in ("str", "string", "object"):
        extracted_qty, extracted_unit = _extract_quantity_and_unit(df[col])
        df[col] = extracted_qty
        # Only update quantity_unit where it was blank and we extracted something
        if "quantity_unit" in df.columns:
            mask = df["quantity_unit"].isna() & extracted_unit.notna()
            df.loc[mask, "quantity_unit"] = extracted_unit[mask]
            if mask.sum():
                log.log("quantity_unit", "extract_from_quantity_string", int(mask.sum()),
                        note="Unit extracted from net_quantity string")
        else:
            df["quantity_unit"] = extracted_unit

    numeric = pd.to_numeric(df[col], errors="coerce")
    n_neg = int((numeric <= 0).sum())
    numeric[numeric <= 0] = np.nan
    df[col] = numeric

    n_changed = int((raw.astype(str) != df[col].astype(str)).sum())
    if n_changed:
        log.log(col, "clean_quantity", n_changed,
                note=f"{n_neg} non-positive values set to NaN")
    return df


def _extract_quantity_and_unit(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Parse strings like '500g', '1.5 kg', '250 ml', '6 count' into
    (numeric_value, unit_string).
    """
    # Fixed: allow digits before AND after decimal point (e.g. "1.5 kg", "0.5l")
    pattern = re.compile(r"^\s*([\d]+(?:[\.,][\d]+)?)\s*([a-zA-Z]*)\s*$")
    quantities = []
    units = []
    for val in series:
        m = pattern.match(str(val)) if pd.notna(val) else None
        if m:
            qty_str = m.group(1).replace(",", ".")
            unit_str = m.group(2).strip().lower() or None
            quantities.append(float(qty_str))
            units.append(unit_str)
        else:
            # Try to extract digits
            digits = re.sub(r"[^\d\.]", "", str(val))
            quantities.append(float(digits) if digits else np.nan)
            units.append(None)
    return pd.Series(quantities, index=series.index), pd.Series(units, index=series.index)


# ── Unit standardization ───────────────────────────────────────────────────────

UNIT_ALIASES: dict[str, str] = {
    # weight → grams
    "g":       "g",
    "gm":      "g",
    "gms":     "g",
    "gram":    "g",
    "grams":   "g",
    "grm":     "g",
    "kg":      "kg",
    "kgs":     "kg",
    "kilogram":"kg",
    "kilograms":"kg",
    # volume → ml
    "ml":      "ml",
    "mls":     "ml",
    "milliliter": "ml",
    "millilitre": "ml",
    "milliliters": "ml",
    "millilitres": "ml",
    "l":       "l",
    "liter":   "l",
    "litre":   "l",
    "liters":  "l",
    "litres":  "l",
    # count
    "count":   "count",
    "pcs":     "count",
    "pc":      "count",
    "piece":   "count",
    "pieces":  "count",
    "nos":     "count",
    "no":      "count",
    "unit":    "count",
    "units":   "count",
    "pack":    "count",
    "tab":     "count",
    "tabs":    "count",
    "tablet":  "count",
    "tablets": "count",
    "capsule": "count",
    "capsules":"count",
}

# Conversion within the same dimension
# kg → g: multiply by 1000
# l  → ml: multiply by 1000
CONVERSIONS: dict[tuple[str, str], float] = {
    ("kg", "g"):  1000.0,
    ("g", "kg"):  0.001,
    ("l", "ml"):  1000.0,
    ("ml", "l"):  0.001,
}

# Default target unit per dimension
DEFAULT_TARGET: dict[str, str] = {
    "weight":  "g",    # always store in grams
    "volume":  "ml",   # always store in ml
    "count":   "count",
}

WEIGHT_UNITS = {"g", "kg"}
VOLUME_UNITS = {"ml", "l"}
COUNT_UNITS  = {"count"}


def _standardise_units(df: pd.DataFrame, log: AuditLog) -> pd.DataFrame:
    if "quantity_unit" not in df.columns or "net_quantity" not in df.columns:
        return df

    unit_col = df["quantity_unit"].copy()
    qty_col  = df["net_quantity"].copy()

    # Normalise unit strings (vectorised)
    normalised_units = unit_col.astype(str).str.strip().str.lower().map(
        lambda u: UNIT_ALIASES.get(u, u) if pd.notna(u) and u != "nan" else np.nan
    )

    changed_units = int((normalised_units.astype(str) != unit_col.astype(str)).sum())
    if changed_units:
        log.log("quantity_unit", "normalise_unit_aliases", changed_units,
                note="Mapped variant spellings to standard unit tokens")

    # Convert kg -> g and l -> ml (vectorised, no row-by-row loop)
    new_qty   = pd.to_numeric(qty_col, errors="coerce")
    new_units = normalised_units.copy()

    kg_mask = normalised_units == "kg"
    l_mask  = normalised_units == "l"

    new_qty   = new_qty.where(~kg_mask, new_qty * 1000.0)
    new_units = new_units.where(~kg_mask, "g")

    new_qty   = new_qty.where(~l_mask, new_qty * 1000.0)
    new_units = new_units.where(~l_mask, "ml")

    n_converted = int(kg_mask.sum()) + int(l_mask.sum())

    df["net_quantity"]   = new_qty
    df["quantity_unit"]  = new_units

    if n_converted:
        log.log("net_quantity/quantity_unit", "unit_conversion", n_converted,
                note="kg->g and L->ml conversions applied for uniformity")

    return df


# ── Text field standardization ─────────────────────────────────────────────────

def _standardise_text_fields(df: pd.DataFrame, log: AuditLog) -> pd.DataFrame:
    text_fields = {
        "product_name": "title",
        "brand_name":   "title",
        "category":     "title",
        "subcategory":  "title",
        "store_name":   "title",
        "store_type":   "title",
        "city":         "title",
    }
    for col, case in text_fields.items():
        if col not in df.columns:
            continue
        before = df[col].copy()
        if case == "title":
            df[col] = df[col].astype(str).str.strip().str.title()
            df[col] = df[col].replace("Nan", np.nan)
        changed = int((before.astype(str) != df[col].astype(str)).sum())
        if changed:
            log.log(col, f"standardise_text_{case}case", changed)
    return df


def _fix_promotion_flag(df: pd.DataFrame, log: AuditLog) -> pd.DataFrame:
    if "promotion_flag" not in df.columns:
        return df

    col = "promotion_flag"
    before = df[col].copy()

    true_vals  = {"true", "yes", "1", "y", "on", "t"}
    false_vals = {"false", "no", "0", "n", "off", "f"}

    def normalise_bool(v):
        if pd.isna(v):
            return False
        s = str(v).strip().lower()
        if s in true_vals:
            return True
        if s in false_vals:
            return False
        return False

    df[col] = df[col].apply(normalise_bool)
    changed = int((before.astype(str) != df[col].astype(str)).sum())
    if changed:
        log.log(col, "normalise_bool", changed, note="promotion_flag coerced to True/False")
    return df


def _remove_impossible_values(df: pd.DataFrame, log: AuditLog) -> pd.DataFrame:
    """Set truly impossible values to NaN (do not drop rows)."""
    # Price > 1,000,000 INR almost certainly data entry error
    for col in ["selling_price_inr", "displayed_price_inr", "mrp_inr"]:
        if col not in df.columns:
            continue
        mask = pd.to_numeric(df[col], errors="coerce") > 1_000_000
        n = int(mask.sum())
        if n:
            df.loc[mask, col] = np.nan
            log.log(col, "remove_impossible_price", n, note="Price > 1,000,000 INR → NaN")

    # Net quantity > 100,000 almost certainly wrong (100 kg or 100 L threshold)
    if "net_quantity" in df.columns and "quantity_unit" in df.columns:
        # already converted to g/ml, so 100 kg = 100,000 g
        mask = (pd.to_numeric(df["net_quantity"], errors="coerce") > 100_000) & (
            df["quantity_unit"].isin(["g", "ml"])
        )
        n = int(mask.sum())
        if n:
            df.loc[mask, "net_quantity"] = np.nan
            log.log("net_quantity", "remove_impossible_quantity", n, note="Quantity > 100,000 g/ml → NaN")

    return df
