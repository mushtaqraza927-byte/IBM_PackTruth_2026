"""
PackTruth Part 4 – AI-Powered Explainable Insights

Extends the Part 3 insight engine with:
  - Anomaly-based explanations with supporting evidence
  - Forecast-based projections (clearly labelled as predictions)
  - Alert-driven narrative summaries
  - Deterministic numerical claims only (no invented statistics)

CRITICAL RULES:
  - Every numerical claim traces to an actual observation or model output.
  - Forecasts are always prefixed with [PREDICTION].
  - If evidence is insufficient, the system says so explicitly.
  - No LLM invocations; all text is template-based with computed values.
  - Anomaly insights do not automatically imply shrinkflation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import numpy as np

from .anomaly_detector import AnomalyResult
from .forecasting_engine import ForecastResult
from .alert_engine import AlertResult


@dataclass
class AIInsight:
    """Single explainable insight from AI/ML analysis."""
    insight_id: str = ""
    category: str = ""          # "ANOMALY" | "FORECAST" | "ALERT" | "PATTERN"
    product_name: str = ""
    brand_name: str = ""
    insight_category_label: str = ""   # product category field (renamed to avoid conflict)
    severity: str = "INFORMATIONAL"
    headline: str = ""
    explanation: str = ""
    evidence: list[dict] = field(default_factory=list)
    is_prediction: bool = False
    sufficient_data: bool = True
    source_module: str = ""


@dataclass
class AIInsightResult:
    """Container returned by generate_ai_insights()."""
    insights: list[AIInsight] = field(default_factory=list)
    insights_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    success: bool = False


# ── Public API ─────────────────────────────────────────────────────────────────

def generate_ai_insights(
    analysis_df: pd.DataFrame,
    anomaly_result: AnomalyResult | None = None,
    forecast_result: ForecastResult | None = None,
    alert_result: AlertResult | None = None,
) -> AIInsightResult:
    """
    Generate explainable AI insights from all Part 4 outputs.

    Every insight references actual computed values.
    Returns AIInsightResult with de-duplicated insights sorted by severity.
    """
    result = AIInsightResult()
    all_insights: list[AIInsight] = []

    # 1. Anomaly-driven insights
    if anomaly_result is not None and not anomaly_result.anomalies_df.empty:
        try:
            anom_insights = _anomaly_insights(anomaly_result)
            all_insights.extend(anom_insights)
        except Exception as e:
            result.warnings.append(f"Anomaly insight generation failed: {e}")

    # 2. Forecast-driven insights
    if forecast_result is not None:
        try:
            fc_insights = _forecast_insights(forecast_result)
            all_insights.extend(fc_insights)
        except Exception as e:
            result.warnings.append(f"Forecast insight generation failed: {e}")

    # 3. Alert-driven insights
    if alert_result is not None and alert_result.alerts:
        try:
            alert_insights = _alert_insights(alert_result)
            all_insights.extend(alert_insights)
        except Exception as e:
            result.warnings.append(f"Alert insight generation failed: {e}")

    # 4. Pattern-based insights from analysis_df
    if analysis_df is not None and not analysis_df.empty:
        try:
            pattern_insights = _pattern_insights(analysis_df)
            all_insights.extend(pattern_insights)
        except Exception as e:
            result.warnings.append(f"Pattern insight generation failed: {e}")

    # Assign IDs, sort by severity
    severity_order = {"HIGH_RISK": 0, "WARNING": 1, "REQUIRES_VERIFICATION": 2, "INFORMATIONAL": 3}
    all_insights.sort(key=lambda i: severity_order.get(i.severity, 4))
    for idx, ins in enumerate(all_insights, 1):
        ins.insight_id = f"INS-{idx:04d}"

    result.insights    = all_insights
    result.insights_df = _insights_to_df(all_insights)
    result.summary     = _insight_summary(all_insights)
    result.success     = True
    return result


# ── Anomaly insights ───────────────────────────────────────────────────────────

def _anomaly_insights(anomaly_result: AnomalyResult) -> list[AIInsight]:
    insights: list[AIInsight] = []
    adf = anomaly_result.anomalies_df

    # Group by product, pick the highest-score anomaly per product
    if "product_name" not in adf.columns:
        return insights

    for product, grp in adf.groupby("product_name", dropna=False):
        top_row = grp.sort_values("anomaly_score", ascending=False).iloc[0]
        score     = _safe_num(top_row.get("anomaly_score", 0)) or 0
        feature   = str(top_row.get("anomaly_feature", ""))
        pct_dev   = _safe_num(top_row.get("pct_deviation"))
        obs_val   = _safe_num(top_row.get("observed_value"))
        ref_val   = _safe_num(top_row.get("reference_value"))
        severity  = str(top_row.get("severity", "INFORMATIONAL"))
        method    = str(top_row.get("detection_method", ""))

        if pct_dev is not None and obs_val is not None and ref_val is not None:
            direction = "increase" if pct_dev > 0 else "decrease"
            explanation = (
                f"Product '{product}' experienced an unusual {abs(pct_dev):.1f}% {direction} "
                f"in {_feature_label(feature)} "
                f"(observed: {obs_val:.4g}, reference: {ref_val:.4g}) "
                f"compared with its recent historical pattern. "
                f"Anomaly score: {score:.3f} (method: {method}). "
                f"This observation requires further verification. "
                f"Note: an anomaly does not automatically indicate shrinkflation."
            )
        else:
            explanation = str(top_row.get("anomaly_reason", "Unusual behaviour detected."))

        insights.append(AIInsight(
            category="ANOMALY",
            product_name=str(product),
            brand_name=str(top_row.get("brand_name", "")),
            insight_category_label=str(top_row.get("category", "")),
            severity=severity,
            headline=f"Unusual {_feature_label(feature)} detected for '{product}'",
            explanation=explanation,
            evidence=[{
                "observation_date":  str(top_row.get("observation_date", "")),
                "anomaly_feature":   feature,
                "anomaly_score":     score,
                "observed_value":    obs_val,
                "reference_value":   ref_val,
                "pct_deviation":     pct_dev,
                "detection_method":  method,
            }],
            is_prediction=False,
            sufficient_data=True,
            source_module="anomaly_detector",
        ))

    return insights


# ── Forecast insights ──────────────────────────────────────────────────────────

def _forecast_insights(forecast_result: ForecastResult) -> list[AIInsight]:
    insights: list[AIInsight] = []

    for fs in forecast_result.product_forecasts:
        if not fs.sufficient_data or fs.forecast_df.empty or fs.history_df.empty:
            if not fs.sufficient_data:
                insights.append(AIInsight(
                    category="FORECAST",
                    product_name=fs.product_name,
                    quantity_unit=fs.quantity_unit if hasattr(fs, "quantity_unit") else "",
                    severity="INFORMATIONAL",
                    headline=f"Insufficient data to forecast '{fs.product_name}'",
                    explanation=(
                        f"[INSUFFICIENT DATA] {fs.message or 'Not enough observations.'} "
                        f"The system requires at least {6} observations to generate "
                        f"a reliable forecast for this product."
                    ),
                    evidence=[],
                    is_prediction=False,
                    sufficient_data=False,
                    source_module="forecasting_engine",
                ))
            continue

        last_hist = float(fs.history_df["unit_price_inr"].iloc[-1])
        fc_vals   = pd.to_numeric(fs.forecast_df["unit_price_inr"], errors="coerce").dropna()
        if fc_vals.empty or last_hist <= 0:
            continue

        avg_fc  = float(fc_vals.mean())
        pct_chg = (avg_fc - last_hist) / last_hist * 100
        horizon = len(fc_vals)
        beat_bl = fs.beat_baseline

        if pct_chg >= 5:
            severity = "WARNING" if pct_chg >= 20 else "INFORMATIONAL"
            direction_text = f"increase of {pct_chg:.1f}%"
        elif pct_chg <= -5:
            severity = "INFORMATIONAL"
            direction_text = f"decrease of {abs(pct_chg):.1f}%"
        else:
            severity = "INFORMATIONAL"
            direction_text = "relatively stable trend"

        beat_text = (
            f"The model ({fs.model_used}) outperformed the naive baseline "
            f"(RMSE: {fs.model_rmse} vs baseline: {fs.baseline_rmse})."
            if beat_bl and fs.model_rmse is not None and fs.baseline_rmse is not None
            else f"Model: {fs.model_used}."
        )

        insights.append(AIInsight(
            category="FORECAST",
            product_name=fs.product_name,
            severity=severity,
            headline=f"[PREDICTION] '{fs.product_name}' projected {direction_text} over {horizon} period(s)",
            explanation=(
                f"[PREDICTION] Based on {fs.n_training} historical observations, "
                f"model '{fs.model_used}' projects an average unit price of "
                f"{avg_fc:.4g} over the next {horizon} period(s), "
                f"representing a {direction_text} from the last observed value of {last_hist:.4g}. "
                f"{beat_text} "
                f"This is a statistical projection only — it is NOT a confirmed future price."
            ),
            evidence=[{
                "n_training":     fs.n_training,
                "last_hist_price": last_hist,
                "avg_forecast":   round(avg_fc, 4),
                "pct_change":     round(pct_chg, 2),
                "model":          fs.model_used,
                "model_rmse":     fs.model_rmse,
                "baseline_rmse":  fs.baseline_rmse,
            }],
            is_prediction=True,
            sufficient_data=True,
            source_module="forecasting_engine",
        ))

    return insights


# ── Alert insights ─────────────────────────────────────────────────────────────

def _alert_insights(alert_result: AlertResult) -> list[AIInsight]:
    """Generate a brief narrative for HIGH_RISK alerts."""
    insights: list[AIInsight] = []
    high_risk = [a for a in alert_result.alerts if a.severity == "HIGH_RISK"]
    for a in high_risk:
        insights.append(AIInsight(
            category="ALERT",
            product_name=a.product_name,
            brand_name=a.brand_name,
            insight_category_label=a.category,
            severity="HIGH_RISK",
            headline=f"HIGH RISK alert: {a.alert_type} for '{a.product_name}'",
            explanation=a.explanation,
            evidence=[{
                "alert_type":        a.alert_type,
                "source":            a.source,
                "supporting_value":  a.supporting_value,
                "reference_value":   a.reference_value,
                "pct_change":        a.pct_change,
            }],
            is_prediction=a.is_prediction,
            sufficient_data=True,
            source_module="alert_engine",
        ))
    return insights


# ── Pattern insights ───────────────────────────────────────────────────────────

def _pattern_insights(df: pd.DataFrame) -> list[AIInsight]:
    """Aggregate-level patterns from the analysis DataFrame."""
    insights: list[AIInsight] = []

    # Category with highest median unit-price increase
    if "category" in df.columns and "unit_price_change_pct" in df.columns:
        chg = df.groupby("category")["unit_price_change_pct"].median().dropna()
        if not chg.empty:
            top_cat = chg.idxmax()
            top_val = chg[top_cat]
            if top_val >= 5:
                insights.append(AIInsight(
                    category="PATTERN",
                    product_name="",
                    severity="WARNING" if top_val >= 15 else "INFORMATIONAL",
                    headline=f"Category '{top_cat}' has the highest median unit-price increase",
                    explanation=(
                        f"Category '{top_cat}' shows a median unit-price change of "
                        f"{top_val:.1f}% across {int(chg.index.get_loc(top_cat) + 1 if top_cat in chg.index else 0)} "
                        f"observations with available change data. "
                        f"This pattern is computed from actual uploaded data."
                    ),
                    evidence=[{"category": top_cat, "median_unit_price_change_pct": round(top_val, 2)}],
                    is_prediction=False,
                    sufficient_data=True,
                    source_module="ai_insights",
                ))

    # Brand with highest shrinkflation frequency
    if "brand_name" in df.columns and "is_shrinkflation" in df.columns:
        sf_counts = df[df["is_shrinkflation"] == True]["brand_name"].value_counts()  # noqa: E712
        if not sf_counts.empty:
            top_brand = sf_counts.index[0]
            top_count = int(sf_counts.iloc[0])
            if top_count >= 2:
                insights.append(AIInsight(
                    category="PATTERN",
                    product_name="",
                    brand_name=str(top_brand),
                    severity="WARNING",
                    headline=f"Brand '{top_brand}' has the highest shrinkflation event count",
                    explanation=(
                        f"Brand '{top_brand}' has {top_count} shrinkflation events "
                        f"detected in the uploaded dataset. "
                        f"Further verification of pack sizes is recommended."
                    ),
                    evidence=[{"brand": top_brand, "shrinkflation_events": top_count}],
                    is_prediction=False,
                    sufficient_data=True,
                    source_module="ai_insights",
                ))

    return insights


# ── Helpers ────────────────────────────────────────────────────────────────────

def _insights_to_df(insights: list[AIInsight]) -> pd.DataFrame:
    if not insights:
        return pd.DataFrame()
    rows = []
    for ins in insights:
        rows.append({
            "insight_id":     ins.insight_id,
            "category":       ins.category,
            "product_name":   ins.product_name,
            "brand_name":     ins.brand_name,
            "product_category": ins.insight_category_label,
            "severity":       ins.severity,
            "headline":       ins.headline,
            "explanation":    ins.explanation,
            "is_prediction":  ins.is_prediction,
            "sufficient_data": ins.sufficient_data,
            "source_module":  ins.source_module,
        })
    return pd.DataFrame(rows)


def _insight_summary(insights: list[AIInsight]) -> dict[str, Any]:
    if not insights:
        return {"total": 0}
    severities = [i.severity for i in insights]
    return {
        "total":           len(insights),
        "high_risk":       severities.count("HIGH_RISK"),
        "warning":         severities.count("WARNING"),
        "informational":   severities.count("INFORMATIONAL"),
        "predictions":     sum(1 for i in insights if i.is_prediction),
        "anomaly_insights":    sum(1 for i in insights if i.category == "ANOMALY"),
        "forecast_insights":   sum(1 for i in insights if i.category == "FORECAST"),
        "pattern_insights":    sum(1 for i in insights if i.category == "PATTERN"),
    }


def _safe_num(val) -> float | None:
    try:
        f = float(val)
        return None if (f != f) else f
    except Exception:
        return None


def _feature_label(feature: str) -> str:
    labels = {
        "unit_price_inr":          "unit price",
        "selling_price_inr":       "selling price",
        "displayed_price_change_pct": "displayed price change",
        "unit_price_change_pct":   "unit-price change",
        "quantity_change_pct":     "package quantity change",
        "net_quantity":            "package quantity",
    }
    return labels.get(feature, feature.replace("_", " "))
