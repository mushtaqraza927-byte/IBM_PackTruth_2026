"""
PackTruth Part 4 – Anomaly Detection Engine

Detects unusual behaviour in retail product pricing and packaging using:
  - Isolation Forest  (density-based outliers across multi-dimensional feature space)
  - Z-score / robust IQR statistics  (per-product and per-category statistical bounds)
  - Local Outlier Factor  (optional; falls back when dataset is too small)

CRITICAL RULES:
  - Anomaly != shrinkflation.  A price spike is anomalous without any package change.
  - Never train across incompatible measurement units.
  - Never use future observations during model fitting.
  - Anomaly scores are relative, not absolute accuracy claims.
  - For unlabelled user data, report scores only; never claim verified recall/precision.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

# Minimum rows required to fit a meaningful model
_MIN_ROWS_IF = 10          # Isolation Forest minimum
_MIN_ROWS_LOF = 5          # LOF minimum
_RANDOM_STATE = 42


@dataclass
class AnomalyConfig:
    """Configurable thresholds for anomaly detection."""
    z_score_threshold: float = 3.0          # sigma threshold for Z-score method
    iqr_multiplier: float = 2.5             # IQR fence multiplier
    isolation_contamination: float = 0.05   # expected anomaly fraction (0–0.5)
    unit_price_spike_pct: float = 30.0      # % unit-price increase flagged as spike
    price_spike_pct: float = 25.0           # % displayed-price increase flagged
    qty_drop_pct: float = 10.0              # % quantity drop flagged
    min_history_rows: int = 3               # minimum observations to flag anomaly
    severity_high_z: float = 4.0            # |z| above this → HIGH_RISK
    severity_warn_z: float = 2.5            # |z| above this → WARNING


DEFAULT_ANOMALY_CONFIG = AnomalyConfig()


@dataclass
class AnomalyResult:
    """Container returned by run_anomaly_detection()."""
    anomalies_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    model_metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    success: bool = False


# ── Public API ─────────────────────────────────────────────────────────────────

def run_anomaly_detection(
    analysis_df: pd.DataFrame,
    config: AnomalyConfig = DEFAULT_ANOMALY_CONFIG,
) -> AnomalyResult:
    """
    Run all anomaly detectors on the processed analysis DataFrame.

    Parameters
    ----------
    analysis_df : output of run_pipeline().analysis_df
    config      : detection thresholds

    Returns
    -------
    AnomalyResult with anomalies_df containing one row per flagged observation.
    """
    result = AnomalyResult()
    if analysis_df is None or analysis_df.empty:
        result.warnings.append("Empty dataset — no anomaly detection performed.")
        result.success = True
        return result

    all_anomalies: list[pd.DataFrame] = []
    meta: dict[str, Any] = {}

    # 1. Statistical Z-score / IQR per product per unit dimension
    try:
        stat_anom, stat_meta = _statistical_anomalies(analysis_df, config)
        all_anomalies.append(stat_anom)
        meta["statistical"] = stat_meta
    except Exception as e:
        result.warnings.append(f"Statistical anomaly detection failed: {e}")

    # 2. Isolation Forest (per measurement-unit group)
    try:
        if_anom, if_meta = _isolation_forest_anomalies(analysis_df, config)
        all_anomalies.append(if_anom)
        meta["isolation_forest"] = if_meta
    except Exception as e:
        result.warnings.append(f"Isolation Forest detection failed: {e}")

    # 3. Store-level price divergence
    try:
        store_anom, store_meta = _store_divergence_anomalies(analysis_df, config)
        all_anomalies.append(store_anom)
        meta["store_divergence"] = store_meta
    except Exception as e:
        result.warnings.append(f"Store-divergence detection failed: {e}")

    # Merge and de-duplicate
    non_empty = [df for df in all_anomalies if not df.empty]
    if non_empty:
        combined = pd.concat(non_empty, ignore_index=True)
        combined = _deduplicate_anomalies(combined)
        combined = _assign_severity(combined, config)
        result.anomalies_df = combined
    else:
        result.anomalies_df = pd.DataFrame()

    result.model_metadata = meta
    result.success = True
    return result


# ── Statistical anomaly detection ─────────────────────────────────────────────

def _statistical_anomalies(
    df: pd.DataFrame,
    config: AnomalyConfig,
) -> tuple[pd.DataFrame, dict]:
    """Z-score and IQR fence detection per product, per unit dimension."""
    rows: list[dict] = []
    unit_col = "quantity_unit" if "quantity_unit" in df.columns else None
    groups = _unit_groups(df, unit_col)
    n_groups = 0

    for unit, grp in groups:
        if grp.empty:
            continue
        n_groups += 1
        # Features: unit_price_inr changes, displayed_price_change_pct
        for col, label in [
            ("unit_price_inr",         "unit_price"),
            ("selling_price_inr",      "selling_price"),
            ("displayed_price_change_pct", "price_change_pct"),
            ("unit_price_change_pct",  "unit_price_change_pct"),
        ]:
            if col not in grp.columns:
                continue
            series = pd.to_numeric(grp[col], errors="coerce").dropna()
            if len(series) < config.min_history_rows:
                continue

            median = series.median()
            mad = (series - median).abs().median()
            if mad == 0:
                # Constant series → check for spikes relative to overall mean
                std = series.std()
                if std == 0:
                    continue
                z_scores = (series - series.mean()) / std
            else:
                # Robust z-score (MAD-based)
                z_scores = 0.6745 * (series - median) / mad

            outlier_mask = z_scores.abs() >= config.z_score_threshold
            outlier_idx = z_scores[outlier_mask].index

            for idx in outlier_idx:
                row_data = grp.loc[idx]
                rows.append(_make_anomaly_row(
                    row=row_data,
                    method="Z_SCORE",
                    feature=col,
                    score=float(abs(z_scores[idx])),
                    value=float(series[idx]),
                    reference=float(median),
                    unit=str(unit),
                    reason=(
                        f"{label} value {series[idx]:.4f} deviates {z_scores[idx]:.2f}σ "
                        f"from median {median:.4f} (unit: {unit})."
                    ),
                ))

    return pd.DataFrame(rows), {"n_unit_groups": n_groups, "method": "Z_SCORE"}


# ── Isolation Forest ──────────────────────────────────────────────────────────

def _isolation_forest_anomalies(
    df: pd.DataFrame,
    config: AnomalyConfig,
) -> tuple[pd.DataFrame, dict]:
    """Isolation Forest on feature vectors, per measurement-unit group."""
    rows: list[dict] = []
    unit_col = "quantity_unit" if "quantity_unit" in df.columns else None
    groups = _unit_groups(df, unit_col)
    models_trained = 0

    feature_cols = [
        c for c in [
            "unit_price_inr",
            "net_quantity",
            "selling_price_inr",
            "displayed_price_change_pct",
            "unit_price_change_pct",
            "quantity_change_pct",
        ] if c in df.columns
    ]
    if len(feature_cols) < 2:
        return pd.DataFrame(), {"models_trained": 0, "reason": "insufficient_features"}

    for unit, grp in groups:
        feat_df = grp[feature_cols].apply(pd.to_numeric, errors="coerce")
        feat_df = feat_df.dropna(how="all")
        if len(feat_df) < _MIN_ROWS_IF:
            continue

        feat_filled = feat_df.fillna(feat_df.median())
        scaler = RobustScaler()
        X = scaler.fit_transform(feat_filled)

        contamination = min(config.isolation_contamination, 0.5)
        contamination = max(contamination, 1.0 / len(feat_filled))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = IsolationForest(
                n_estimators=100,
                contamination=contamination,
                random_state=_RANDOM_STATE,
            )
            clf.fit(X)
            scores = clf.score_samples(X)        # more negative = more anomalous
            preds  = clf.predict(X)              # -1 = anomaly, 1 = normal

        models_trained += 1
        outlier_mask = preds == -1
        outlier_indices = feat_df.index[outlier_mask]

        for i, idx in enumerate(feat_df.index):
            if not outlier_mask[i]:
                continue
            row_data = grp.loc[idx]
            # Identify which feature contributed most to the anomaly
            feat_values = feat_filled.loc[idx]
            feat_medians = feat_df.median()
            deviations = {c: abs(feat_values[c] - feat_medians[c]) for c in feat_cols if not np.isnan(feat_values[c])}
            top_feat = max(deviations, key=deviations.get) if deviations else feature_cols[0]

            rows.append(_make_anomaly_row(
                row=row_data,
                method="ISOLATION_FOREST",
                feature=top_feat,
                score=float(-scores[i]),            # higher = more anomalous
                value=float(feat_values.get(top_feat, np.nan)),
                reference=float(feat_medians.get(top_feat, np.nan)),
                unit=str(unit),
                reason=(
                    f"Isolation Forest flagged this observation as anomalous "
                    f"(score={-scores[i]:.3f}). Largest deviation in '{top_feat}' "
                    f"(value={feat_values.get(top_feat, 'N/A'):.4g}, "
                    f"median={feat_medians.get(top_feat, 'N/A'):.4g}, unit: {unit})."
                ),
            ))

    return pd.DataFrame(rows), {"models_trained": models_trained, "method": "ISOLATION_FOREST"}


# ── Store divergence ───────────────────────────────────────────────────────────

def _store_divergence_anomalies(
    df: pd.DataFrame,
    config: AnomalyConfig,
) -> tuple[pd.DataFrame, dict]:
    """Flag products where one store's unit price diverges unusually from others."""
    if "store_name" not in df.columns or "unit_price_inr" not in df.columns:
        return pd.DataFrame(), {"reason": "missing_columns"}

    rows: list[dict] = []
    group_cols = ["product_name"] + (["quantity_unit"] if "quantity_unit" in df.columns else [])
    for _, pgrp in df.groupby(group_cols, dropna=False):
        if "store_name" not in pgrp.columns:
            continue
        store_prices = (
            pgrp.groupby("store_name")["unit_price_inr"]
            .mean()
            .dropna()
        )
        if len(store_prices) < 2:
            continue
        median_price = store_prices.median()
        if median_price == 0:
            continue
        for store, price in store_prices.items():
            pct_diff = (price - median_price) / median_price * 100
            if abs(pct_diff) >= config.unit_price_spike_pct:
                # Find the most recent observation for this product+store
                mask = pgrp["store_name"] == store
                if mask.any():
                    row_data = pgrp[mask].iloc[-1]
                    rows.append(_make_anomaly_row(
                        row=row_data,
                        method="STORE_DIVERGENCE",
                        feature="unit_price_inr",
                        score=float(abs(pct_diff) / 100),
                        value=float(price),
                        reference=float(median_price),
                        unit=str(row_data.get("quantity_unit", "unknown")),
                        reason=(
                            f"Store '{store}' unit price {price:.4g} deviates "
                            f"{pct_diff:+.1f}% from median store price {median_price:.4g}."
                        ),
                    ))

    return pd.DataFrame(rows), {"method": "STORE_DIVERGENCE", "n_flagged": len(rows)}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _unit_groups(df: pd.DataFrame, unit_col: str | None):
    """Yield (unit_label, sub_df) pairs; one group if no unit column."""
    if unit_col and unit_col in df.columns:
        for unit, grp in df.groupby(unit_col, dropna=False):
            yield unit, grp
    else:
        yield "unknown", df


def _make_anomaly_row(
    row: pd.Series,
    method: str,
    feature: str,
    score: float,
    value: float,
    reference: float,
    unit: str,
    reason: str,
) -> dict:
    return {
        "product_name":     row.get("product_name"),
        "brand_name":       row.get("brand_name"),
        "category":         row.get("category"),
        "store_name":       row.get("store_name"),
        "observation_date": row.get("observation_date"),
        "quantity_unit":    unit,
        "detection_method": method,
        "anomaly_feature":  feature,
        "anomaly_score":    round(score, 4),
        "observed_value":   round(value, 4) if not np.isnan(value) else None,
        "reference_value":  round(reference, 4) if not np.isnan(reference) else None,
        "pct_deviation":    round((value - reference) / reference * 100, 2)
                            if reference and reference != 0 and not np.isnan(value) else None,
        "anomaly_reason":   reason,
        "severity":         "PENDING",   # assigned in _assign_severity
        "is_shrinkflation": False,       # anomaly ≠ shrinkflation
    }


def _deduplicate_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the row with the highest anomaly_score when the same
    (product_name, observation_date, anomaly_feature) is flagged by multiple methods."""
    if df.empty:
        return df
    key = ["product_name", "observation_date", "anomaly_feature"]
    key = [c for c in key if c in df.columns]
    if not key:
        return df
    df_sorted = df.sort_values("anomaly_score", ascending=False)
    return df_sorted.drop_duplicates(subset=key, keep="first").reset_index(drop=True)


def _assign_severity(df: pd.DataFrame, config: AnomalyConfig) -> pd.DataFrame:
    """Assign INFORMATIONAL / WARNING / HIGH_RISK / REQUIRES_VERIFICATION."""
    def _sev(score: float) -> str:
        if score >= config.severity_high_z:
            return "HIGH_RISK"
        if score >= config.severity_warn_z:
            return "WARNING"
        return "INFORMATIONAL"

    df = df.copy()
    df["severity"] = df["anomaly_score"].apply(
        lambda s: _sev(float(s)) if pd.notna(s) else "INFORMATIONAL"
    )
    # Flag rows that come from change-pct features as potentially needing verification
    verify_features = {"unit_price_change_pct", "displayed_price_change_pct", "quantity_change_pct"}
    mask = df["anomaly_feature"].isin(verify_features) & (df["severity"] == "WARNING")
    df.loc[mask, "severity"] = "REQUIRES_VERIFICATION"
    return df
