"""
PackTruth Part 1 – Test Dataset Generator
Generates a compact, realistic synthetic retail dataset that exercises all
edge cases: shrinkflation, price increases, missing values, unit variants, etc.

Run:
    python -m packtruth.tests.generate_test_data
    or
    python packtruth/tests/generate_test_data.py
"""

from __future__ import annotations

import random
from pathlib import Path
from datetime import date, timedelta

import pandas as pd
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

OUT_DIR = Path(__file__).resolve().parents[2] / "packtruth" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


PRODUCTS = [
    # (name, brand, category, subcategory, base_qty, unit, base_price)
    ("Sunrise Refined Flour",     "Sunrise Mills",    "Pantry Staples",  "Flours",         1000, "g",     45.00),
    ("GoldenHarvest Basmati Rice","GoldenHarvest",    "Pantry Staples",  "Rice",           5000, "g",    220.00),
    ("FreshFarm Whole Milk",      "FreshFarm",        "Dairy",           "Milk",            500, "ml",    30.00),
    ("CleanSkin Face Wash",       "CleanSkin",        "Personal Care",   "Face Wash",       150, "ml",    99.00),
    ("ChipMunch Potato Chips",    "ChipMunch",        "Snacks",          "Chips",           100, "g",     20.00),
    ("BrightSmile Toothpaste",    "BrightSmile",      "Personal Care",   "Toothpaste",      200, "g",     85.00),
    ("QuickBrew Tea Bags",        "QuickBrew",        "Beverages",       "Tea",              50, "count", 55.00),
    ("NaturalPure Honey",         "NaturalPure",      "Pantry Staples",  "Condiments",      500, "g",    180.00),
    ("SwiftClean Dish Soap",      "SwiftClean",       "Household",       "Cleaning",        750, "ml",    65.00),
    ("TasteKing Tomato Sauce",    "TasteKing",        "Pantry Staples",  "Sauces",          500, "g",     55.00),
]

STORES = [
    ("STR001", "Nandi Fresh Mart",    "Supermarket", "Bengaluru"),
    ("STR002", "Sunrise Hypermarket", "Hypermarket", "Mumbai"),
    ("STR003", "ValueZone Retail",    "Discount",    "Delhi"),
    ("STR004", "FreshChoice Store",   "Supermarket", "Pune"),
]

START_DATE = date(2024, 1, 1)
MONTHS     = 18   # 18 months of data


def _month_dates(n: int) -> list[date]:
    dates = []
    d = START_DATE
    for _ in range(n):
        dates.append(d)
        # Advance by ~30 days
        d = date(d.year + (d.month // 12), (d.month % 12) + 1, 1)
    return dates


def generate() -> pd.DataFrame:
    dates  = _month_dates(MONTHS)
    rows   = []
    obs_id = 1

    for prod_idx, (pname, brand, cat, subcat, base_qty, unit, base_price) in enumerate(PRODUCTS):
        prod_id = f"PRD{prod_idx+1:03d}"

        for store_id, store_name, store_type, city in STORES:
            # Decide what event happens mid-way (month 9)
            event_type = random.choice([
                "shrinkflation_price_unchanged",
                "shrinkflation_price_increase",
                "price_increase_only",
                "no_change",
                "package_reduction_no_up",
            ])

            current_qty   = float(base_qty)
            current_price = float(base_price) * random.uniform(0.95, 1.05)
            promotion_on  = False

            for m_idx, obs_date in enumerate(dates):
                # Apply event at month 9
                if m_idx == 9:
                    if event_type == "shrinkflation_price_unchanged":
                        current_qty   = current_qty * random.uniform(0.78, 0.92)   # reduce qty 8–22%
                        # price stays same (small noise only)
                    elif event_type == "shrinkflation_price_increase":
                        current_qty   = current_qty * random.uniform(0.80, 0.90)
                        current_price = current_price * random.uniform(1.05, 1.15)  # +5–15%
                    elif event_type == "price_increase_only":
                        current_price = current_price * random.uniform(1.08, 1.20)  # +8–20%
                    elif event_type == "package_reduction_no_up":
                        current_qty   = current_qty * random.uniform(0.85, 0.95)
                        current_price = current_price * random.uniform(0.80, 0.90)  # price drops proportionally

                # Small monthly noise
                noisy_price = current_price * random.uniform(0.98, 1.02)

                # Occasional promotion
                promotion_on = random.random() < 0.08
                if promotion_on:
                    noisy_price *= random.uniform(0.85, 0.95)

                # Occasionally introduce missing values (5% rate)
                if random.random() < 0.04:
                    noisy_price = None
                if random.random() < 0.03:
                    record_qty = None
                else:
                    record_qty = round(current_qty, 2)

                # MRP ≈ 10–15% above selling price
                mrp = round(noisy_price * random.uniform(1.10, 1.15), 2) if noisy_price else None
                displayed = round(noisy_price, 2) if noisy_price else None

                rows.append({
                    "observation_id":    f"OBS{obs_id:05d}",
                    "observation_date":  obs_date.strftime("%Y-%m-%d"),
                    "product_id":        prod_id,
                    "product_name":      pname,
                    "brand_name":        brand,
                    "category":          cat,
                    "subcategory":       subcat,
                    "store_id":          store_id,
                    "store_name":        store_name,
                    "store_type":        store_type,
                    "city":              city,
                    "net_quantity":      record_qty,
                    "quantity_unit":     unit,
                    "mrp_inr":           mrp,
                    "displayed_price_inr": displayed,
                    "selling_price_inr": displayed,
                    "promotion_flag":    promotion_on,
                })
                obs_id += 1

    df = pd.DataFrame(rows)
    return df


def _make_messy_csv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a 'messy' version with:
    - Different column names
    - Mixed unit spellings
    - Currency symbols in price
    - Inconsistent capitalisation
    - A few duplicate rows
    """
    messy = df.sample(frac=0.4, random_state=99).copy()

    # Rename to user-style column names
    messy = messy.rename(columns={
        "product_name":      "Product Name",
        "brand_name":        "Brand",
        "category":          "Category",
        "net_quantity":      "Pack Size",
        "quantity_unit":     "Unit",
        "selling_price_inr": "Price",
        "mrp_inr":           "MRP",
        "observation_date":  "Date",
        "store_name":        "Store",
        "city":              "City",
    })

    # Currency symbols
    messy["Price"] = messy["Price"].apply(lambda x: f"₹{x:.2f}" if pd.notna(x) else x)
    messy["MRP"]   = messy["MRP"].apply(lambda x: f"₹{x:.2f}" if pd.notna(x) else x)

    # Unit spelling variants
    unit_variants = {"g": "gms", "ml": "ML", "count": "pcs", "kg": "KG", "l": "litre"}
    messy["Unit"] = messy["Unit"].map(lambda u: unit_variants.get(str(u).lower(), u))

    # Random uppercase/lowercase in category
    messy["Category"] = messy["Category"].apply(
        lambda c: c.upper() if random.random() < 0.3 else c.lower() if random.random() < 0.3 else c
    )

    # Add some duplicates
    dup = messy.sample(5, random_state=5)
    messy = pd.concat([messy, dup], ignore_index=True)

    return messy[["Product Name", "Brand", "Category", "Pack Size", "Unit",
                  "Price", "MRP", "Date", "Store", "City"]]


if __name__ == "__main__":
    df = generate()
    out_csv  = OUT_DIR / "packtruth_test_dataset.csv"
    out_xlsx = OUT_DIR / "packtruth_test_dataset.xlsx"
    out_json = OUT_DIR / "packtruth_test_dataset.json"

    df.to_csv(out_csv, index=False)
    df.to_excel(out_xlsx, index=False)
    df.to_json(out_json, orient="records", indent=2)

    # Messy variant to test column mapping
    messy_df = _make_messy_csv(df)
    messy_df.to_csv(OUT_DIR / "packtruth_test_messy.csv", index=False)

    print(f"Generated {len(df)} rows -> {out_csv}")
    print(f"Generated {len(df)} rows -> {out_xlsx}")
    print(f"Generated {len(df)} rows -> {out_json}")
    print(f"Generated {len(messy_df)} rows -> packtruth_test_messy.csv")
    print("Done.")
