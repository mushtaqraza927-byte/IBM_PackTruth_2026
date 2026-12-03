"""
PackTruth Part 4 – Model Manager

Central orchestrator for all Part 4 AI/ML components:
  - Anomaly detection
  - Forecasting
  - Model evaluation
  - Alert generation
  - AI insights

Integrates with PipelineResult and stores Part 4 outputs to SQLite.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .anomaly_detector import run_anomaly_detection, AnomalyConfig, AnomalyResult, DEFAULT_ANOMALY_CONFIG
from .forecasting_engine import run_forecasting, ForecastConfig, ForecastResult, DEFAULT_FORECAST_CONFIG
from .model_evaluator import run_model_evaluation, ModelEvaluationReport
from .alert_engine import run_alert_engine, AlertConfig, AlertResult, DEFAULT_ALERT_CONFIG
from .ai_insights import generate_ai_insights, AIInsightResult


@dataclass
class Part4Config:
    """Combined configuration for all Part 4 modules."""
    anomaly: AnomalyConfig = field(default_factory=lambda: DEFAULT_ANOMALY_CONFIG)
    forecast: ForecastConfig = field(default_factory=lambda: DEFAULT_FORECAST_CONFIG)
    alert: AlertConfig = field(default_factory=lambda: DEFAULT_ALERT_CONFIG)
    run_anomaly: bool = True
    run_forecast: bool = True
    run_evaluation: bool = True
    run_alerts: bool = True
    run_ai_insights: bool = True
    benchmark_labels: "pd.DataFrame | None" = field(default=None)


DEFAULT_PART4_CONFIG = Part4Config()


@dataclass
class Part4Result:
    """Container for all Part 4 outputs."""
    anomaly: AnomalyResult = field(default_factory=AnomalyResult)
    forecast: ForecastResult = field(default_factory=ForecastResult)
    evaluation: ModelEvaluationReport = field(default_factory=ModelEvaluationReport)
    alerts: AlertResult = field(default_factory=AlertResult)
    ai_insights: AIInsightResult = field(default_factory=AIInsightResult)
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    success: bool = False


# ── Public API ─────────────────────────────────────────────────────────────────

def run_part4(
    analysis_df: pd.DataFrame,
    config: Part4Config = DEFAULT_PART4_CONFIG,
) -> Part4Result:
    """
    Run all Part 4 AI/ML components on the processed analysis DataFrame.

    Parameters
    ----------
    analysis_df : output of run_pipeline().analysis_df
    config      : combined Part 4 configuration

    Returns
    -------
    Part4Result with all AI/ML outputs.
    """
    result = Part4Result()

    if analysis_df is None or analysis_df.empty:
        result.warnings.append("Empty analysis DataFrame — Part 4 skipped.")
        result.success = True
        return result

    anomaly_result  = None
    forecast_result = None

    # Step 1: Anomaly detection
    if config.run_anomaly:
        try:
            anomaly_result = run_anomaly_detection(analysis_df, config.anomaly)
            result.anomaly = anomaly_result
        except Exception as e:
            result.warnings.append(f"Anomaly detection failed: {e}")
            anomaly_result = AnomalyResult()

    # Step 2: Forecasting
    if config.run_forecast:
        try:
            forecast_result = run_forecasting(analysis_df, config.forecast)
            result.forecast = forecast_result
        except Exception as e:
            result.warnings.append(f"Forecasting failed: {e}")
            forecast_result = ForecastResult()

    # Step 3: Model evaluation
    if config.run_evaluation:
        try:
            result.evaluation = run_model_evaluation(
                analysis_df,
                anomaly_result=anomaly_result,
                forecast_result=forecast_result,
                benchmark_labels=config.benchmark_labels,
            )
        except Exception as e:
            result.warnings.append(f"Model evaluation failed: {e}")

    # Step 4: Alert engine
    if config.run_alerts:
        try:
            result.alerts = run_alert_engine(
                analysis_df,
                anomaly_result=anomaly_result,
                forecast_result=forecast_result,
                config=config.alert,
            )
        except Exception as e:
            result.warnings.append(f"Alert engine failed: {e}")

    # Step 5: AI insights
    if config.run_ai_insights:
        try:
            result.ai_insights = generate_ai_insights(
                analysis_df,
                anomaly_result=anomaly_result,
                forecast_result=forecast_result,
                alert_result=result.alerts if config.run_alerts else None,
            )
        except Exception as e:
            result.warnings.append(f"AI insights failed: {e}")

    result.metadata = {
        "n_anomalies":    len(result.anomaly.anomalies_df) if result.anomaly and not result.anomaly.anomalies_df.empty else 0,
        "n_forecasts":    len(result.forecast.product_forecasts) if result.forecast else 0,
        "n_alerts":       len(result.alerts.alerts) if result.alerts else 0,
        "n_ai_insights":  len(result.ai_insights.insights) if result.ai_insights else 0,
    }
    result.success = True
    return result


def store_part4_results(
    session_id: str,
    part4_result: Part4Result,
    db_path: "Any" = None,
) -> None:
    """Persist Part 4 outputs to SQLite."""
    from .storage import store_part3_df, store_part3_insights, DB_PATH
    if db_path is None:
        db_path = DB_PATH

    # Store anomalies
    if part4_result.anomaly and not part4_result.anomaly.anomalies_df.empty:
        try:
            store_part3_df("part4_anomalies", session_id, part4_result.anomaly.anomalies_df, db_path)
        except Exception:
            pass

    # Store alerts
    if part4_result.alerts and not part4_result.alerts.alerts_df.empty:
        try:
            store_part3_df("part4_alerts", session_id, part4_result.alerts.alerts_df, db_path)
        except Exception:
            pass

    # Store AI insights
    if part4_result.ai_insights and not part4_result.ai_insights.insights_df.empty:
        try:
            store_part3_df("part4_ai_insights", session_id, part4_result.ai_insights.insights_df, db_path)
        except Exception:
            pass
