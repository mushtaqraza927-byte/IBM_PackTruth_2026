"""
PackTruth Part 4 – Intelligent Early-Warning Alert Engine

Generates structured alerts for:
  - Significant unit-price increases (historical evidence)
  - Unusual package-size reductions
  - Sudden price fluctuations
  - Anomaly-based observations
  - Forecast-based predicted risks (clearly labelled as PREDICTIONS)

CRITICAL RULES:
  - Forecast-based alerts MUST be labelled as predictions.
  - Alert severity is INFORMATIONAL / WARNING / HIGH_RISK / REQUIRES_VERIFICATION.
  - Every alert contains supporting evidence traceable to observations.
  - Duplicate alerts for the same event are suppressed.
  - Anomaly alerts are NOT automatically classified as shrinkflation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .anomaly_detector import AnomalyResult
from .forecasting_engine import ForecastResult


@dataclass
class AlertConfig:
    """Thresholds for the alert engine."""
    unit_price_increase_pct: float = 10.0     # historical unit-price rise → WARNING
    unit_price_increase_high: float = 25.0    # higher threshold → HIGH_RISK
    qty_drop_pct: float = 5.0                 # quantity drop → WARNING
    qty_drop_high: float = 15.0               # large quantity drop → HIGH_RISK
    price_fluctuation_pct: float = 15.0       # sudden displayed-price change → alert
    forecast_increase_pct: float = 10.0       # forecast increase → INFORMATIONAL alert
    forecast_increase_warn: float = 20.0      # larger forecast increase → WARNING
    anomaly_score_threshold: float = 2.5      # minimum score to generate anomaly alert
    max_alerts_per_product: int = 10          # cap alerts per product


DEFAULT_ALERT_CONFIG = AlertConfig()


@dataclass
class Alert:
    """Single alert record."""
    alert_id: str = ""
    product_name: str = ""
    brand_name: str = ""
    category: str = ""
    store_name: str = ""
    observation_date: str = ""
    alert_type: str = ""
    severity: str = "INFORMATIONAL"
    source: str = ""          # "HISTORICAL" | "ANOMALY" | "FORECAST"
    is_prediction: bool = False
    supporting_value: float | None = None
    reference_value: float | None = None
    pct_change: float | None = None
    explanation: str = ""
    recommended_action: str = ""
    extra: dict = field(default_factory=dict)


@dataclass
class AlertResult:
    """Container returned by run_alert_engine()."""
    alerts: list[Alert] = field(default_factory=list)
    alerts_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    success: bool = False


# ── Public API ─────────────────────────────────────────────────────────────────

def run_alert_engine(
    analysis_df: pd.DataFrame,
    anomaly_result: AnomalyResult | None = None,
    forecast_result: ForecastResult | None = None,
    config: AlertConfig = DEFAULT_ALERT_CONFIG,
) -> AlertResult:
    """
    Generate intelligent early-warning alerts.

    Parameters
    ----------
    analysis_df     : processed pipeline DataFrame
    anomaly_result  : optional Part 4 anomaly detection output
    forecast_result : optional Part 4 forecasting output
    config          : alert thresholds

    Returns
    -------
    AlertResult with de-duplicated, severity-ranked alerts.
    """
    result = AlertResult()
    all_alerts: list[Alert] = []

    # 1. Historical change-based alerts
    if analysis_df is not None and not analysis_df.empty:
        try:
            hist_alerts = _historical_alerts(analysis_df, config)
            all_alerts.extend(hist_alerts)
        except Exception as e:
            result.warnings.append(f"Historical alert generation failed: {e}")

    # 2. Anomaly-based alerts
    if anomaly_result is not None and not anomaly_result.anomalies_df.empty:
        try:
            anom_alerts = _anomaly_alerts(anomaly_result, config)
            all_alerts.extend(anom_alerts)
        except Exception as e:
            result.warnings.append(f"Anomaly alert generation failed: {e}")

    # 3. Forecast-based alerts (labelled as predictions)
    if forecast_result is not None:
        try:
            fc_alerts = _forecast_alerts(forecast_result, config)
            all_alerts.extend(fc_alerts)
        except Exception as e:
            result.warnings.append(f"Forecast alert generation failed: {e}")

    # De-duplicate and assign IDs
    all_alerts = _deduplicate_alerts(all_alerts)
    for i, a in enumerate(all_alerts, 1):
        a.alert_id = f"ALT-{i:04d}"

    # Sort by severity
    severity_order = {"HIGH_RISK": 0, "WARNING": 1, "REQUIRES_VERIFICATION": 2, "INFORMATIONAL": 3}
    all_alerts.sort(key=lambda a: severity_order.get(a.severity, 4))

    result.alerts    = all_alerts
    result.alerts_df = _alerts_to_df(all_alerts)
    result.summary   = _alert_summary(all_alerts)
    result.success   = True
    return result


# ── Historical alerts ──────────────────────────────────────────────────────────

def _historical_alerts(df: pd.DataFrame, config: AlertConfig) -> list[Alert]:
    alerts: list[Alert] = []

    for _, row in df.iterrows():
        product = str(row.get("product_name", ""))
        alerts_this_product = sum(1 for a in alerts if a.product_name == product)
        if alerts_this_product >= config.max_alerts_per_product:
            continue

        # Unit price increase
        up_chg = _safe_num(row.get("unit_price_change_pct"))
        if up_chg is not None and up_chg >= config.unit_price_increase_pct:
            sev = "HIGH_RISK" if up_chg >= config.unit_price_increase_high else "WARNING"
            alerts.append(Alert(
                product_name=product,
                brand_name=str(row.get("brand_name", "")),
                category=str(row.get("category", "")),
                store_name=str(row.get("store_name", "")),
                observation_date=str(row.get("observation_date", "")),
                alert_type="UNIT_PRICE_INCREASE",
                severity=sev,
                source="HISTORICAL",
                is_prediction=False,
                supporting_value=_safe_num(row.get("unit_price_inr")),
                reference_value=_safe_num(row.get("prev_unit_price_inr")),
                pct_change=up_chg,
                explanation=(
                    f"Unit price increased {up_chg:.1f}% from "
                    f"{_fmt(row.get('prev_unit_price_inr'))} to "
                    f"{_fmt(row.get('unit_price_inr'))} "
                    f"({row.get('quantity_unit', '')})."
                ),
                recommended_action="Verify pack size and new price. Check whether a "
                                   "competing product offers better value.",
            ))

        # Quantity drop
        qty_chg = _safe_num(row.get("quantity_change_pct"))
        if qty_chg is not None and qty_chg <= -config.qty_drop_pct:
            sev = "HIGH_RISK" if qty_chg <= -config.qty_drop_high else "WARNING"
            alerts.append(Alert(
                product_name=product,
                brand_name=str(row.get("brand_name", "")),
                category=str(row.get("category", "")),
                store_name=str(row.get("store_name", "")),
                observation_date=str(row.get("observation_date", "")),
                alert_type="PACKAGE_SIZE_REDUCTION",
                severity=sev,
                source="HISTORICAL",
                is_prediction=False,
                supporting_value=_safe_num(row.get("net_quantity")),
                reference_value=_safe_num(row.get("prev_net_quantity")),
                pct_change=qty_chg,
                explanation=(
                    f"Package size reduced {abs(qty_chg):.1f}% from "
                    f"{_fmt(row.get('prev_net_quantity'))} to "
                    f"{_fmt(row.get('net_quantity'))} "
                    f"{row.get('quantity_unit', '')}."
                ),
                recommended_action=(
                    "Compare unit price before and after reduction. "
                    "Check event_category for shrinkflation classification."
                ),
            ))

        # Price fluctuation (sudden displayed-price change either direction)
        price_chg = _safe_num(row.get("displayed_price_change_pct"))
        if price_chg is not None and abs(price_chg) >= config.price_fluctuation_pct:
            direction = "increase" if price_chg > 0 else "decrease"
            alerts.append(Alert(
                product_name=product,
                brand_name=str(row.get("brand_name", "")),
                category=str(row.get("category", "")),
                store_name=str(row.get("store_name", "")),
                observation_date=str(row.get("observation_date", "")),
                alert_type="PRICE_FLUCTUATION",
                severity="WARNING" if abs(price_chg) >= config.unit_price_increase_high else "INFORMATIONAL",
                source="HISTORICAL",
                is_prediction=False,
                supporting_value=_safe_num(row.get("selling_price_inr")),
                pct_change=price_chg,
                explanation=(
                    f"Displayed price {direction} of {abs(price_chg):.1f}% detected on "
                    f"{row.get('observation_date', '')}."
                ),
                recommended_action="Verify whether this is a genuine price change or a "
                                   "temporary promotion.",
            ))

    return alerts


# ── Anomaly-based alerts ──────────────────────────────────────────────────────

def _anomaly_alerts(anomaly_result: AnomalyResult, config: AlertConfig) -> list[Alert]:
    alerts: list[Alert] = []
    adf = anomaly_result.anomalies_df
    if adf.empty:
        return alerts

    for _, row in adf.iterrows():
        score = _safe_num(row.get("anomaly_score", 0)) or 0
        if score < config.anomaly_score_threshold:
            continue
        severity = str(row.get("severity", "INFORMATIONAL"))
        alerts.append(Alert(
            product_name=str(row.get("product_name", "")),
            brand_name=str(row.get("brand_name", "")),
            category=str(row.get("category", "")),
            store_name=str(row.get("store_name", "")),
            observation_date=str(row.get("observation_date", "")),
            alert_type=f"ANOMALY_{str(row.get('anomaly_feature', 'UNKNOWN')).upper()}",
            severity=severity,
            source="ANOMALY",
            is_prediction=False,
            supporting_value=_safe_num(row.get("observed_value")),
            reference_value=_safe_num(row.get("reference_value")),
            pct_change=_safe_num(row.get("pct_deviation")),
            explanation=str(row.get("anomaly_reason", "Unusual behaviour detected.")),
            recommended_action=(
                "Review recent price and package history for this product. "
                "This anomaly does NOT automatically indicate shrinkflation."
            ),
            extra={"detection_method": str(row.get("detection_method", "")),
                   "anomaly_score": score},
        ))
    return alerts


# ── Forecast-based alerts ──────────────────────────────────────────────────────

def _forecast_alerts(forecast_result: ForecastResult, config: AlertConfig) -> list[Alert]:
    alerts: list[Alert] = []

    for fs in forecast_result.product_forecasts:
        if not fs.sufficient_data or fs.forecast_df.empty:
            continue
        if fs.history_df.empty:
            continue

        last_hist = fs.history_df["unit_price_inr"].iloc[-1]
        if last_hist <= 0:
            continue

        # Average forecast over horizon
        fc_vals = pd.to_numeric(fs.forecast_df["unit_price_inr"], errors="coerce").dropna()
        if fc_vals.empty:
            continue
        avg_fc = float(fc_vals.mean())
        pct_chg = (avg_fc - last_hist) / last_hist * 100

        if pct_chg >= config.forecast_increase_pct:
            sev = "WARNING" if pct_chg >= config.forecast_increase_warn else "INFORMATIONAL"
            first_fc_date = str(fs.forecast_df["date"].iloc[0]) if "date" in fs.forecast_df.columns else ""
            alerts.append(Alert(
                product_name=fs.product_name,
                brand_name="",
                category="",
                store_name="",
                observation_date=first_fc_date,
                alert_type="FORECAST_PRICE_INCREASE",
                severity=sev,
                source="FORECAST",
                is_prediction=True,         # CRITICAL: forecast, not confirmed
                supporting_value=round(avg_fc, 4),
                reference_value=round(last_hist, 4),
                pct_change=round(pct_chg, 2),
                explanation=(
                    f"[PREDICTION] Based on {fs.n_training} historical observations, "
                    f"model '{fs.model_used}' projects an average unit price of "
                    f"{avg_fc:.4g} over the next {len(fc_vals)} period(s), "
                    f"representing a {pct_chg:.1f}% increase from the last observed value "
                    f"of {last_hist:.4g}. "
                    f"This is a statistical projection, NOT a confirmed price."
                ),
                recommended_action=(
                    "Monitor upcoming price observations for this product. "
                    "Forecast accuracy depends on data quality and volume."
                ),
                extra={"model": fs.model_used, "horizon": len(fc_vals),
                       "model_rmse": fs.model_rmse, "beat_baseline": fs.beat_baseline},
            ))

    return alerts


# ── Helpers ────────────────────────────────────────────────────────────────────

def _deduplicate_alerts(alerts: list[Alert]) -> list[Alert]:
    """Remove exact duplicates by (product_name, observation_date, alert_type)."""
    seen: set[tuple] = set()
    out: list[Alert] = []
    for a in alerts:
        key = (a.product_name, a.observation_date, a.alert_type, a.source)
        if key not in seen:
            seen.add(key)
            out.append(a)
    return out


def _alerts_to_df(alerts: list[Alert]) -> pd.DataFrame:
    if not alerts:
        return pd.DataFrame()
    rows = []
    for a in alerts:
        rows.append({
            "alert_id":         a.alert_id,
            "product_name":     a.product_name,
            "brand_name":       a.brand_name,
            "category":         a.category,
            "store_name":       a.store_name,
            "observation_date": a.observation_date,
            "alert_type":       a.alert_type,
            "severity":         a.severity,
            "source":           a.source,
            "is_prediction":    a.is_prediction,
            "supporting_value": a.supporting_value,
            "reference_value":  a.reference_value,
            "pct_change":       a.pct_change,
            "explanation":      a.explanation,
            "recommended_action": a.recommended_action,
        })
    return pd.DataFrame(rows)


def _alert_summary(alerts: list[Alert]) -> dict[str, Any]:
    if not alerts:
        return {"total": 0}
    df = pd.DataFrame([{"severity": a.severity, "source": a.source, "type": a.alert_type} for a in alerts])
    return {
        "total":          len(alerts),
        "high_risk":      int((df["severity"] == "HIGH_RISK").sum()),
        "warning":        int((df["severity"] == "WARNING").sum()),
        "informational":  int((df["severity"] == "INFORMATIONAL").sum()),
        "requires_verification": int((df["severity"] == "REQUIRES_VERIFICATION").sum()),
        "historical":     int((df["source"] == "HISTORICAL").sum()),
        "anomaly":        int((df["source"] == "ANOMALY").sum()),
        "forecast":       int((df["source"] == "FORECAST").sum()),
    }


def _safe_num(val) -> float | None:
    try:
        f = float(val)
        return None if (f != f) else f   # NaN check
    except Exception:
        return None


def _fmt(val) -> str:
    try:
        return f"{float(val):.4g}"
    except Exception:
        return "N/A"
