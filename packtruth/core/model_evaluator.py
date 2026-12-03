"""
PackTruth Part 4 – Model Evaluator

Provides evaluation frameworks for:
  - Anomaly detection (against labelled benchmark scenarios when available)
  - Forecasting (MAE, RMSE, MAPE vs. naive baseline)
  - Chronological train/test split validation

CRITICAL RULES:
  - Never randomly mix future observations into historical training data.
  - Splits are always chronological.
  - For unlabelled user data, report scores only; never claim verified recall/precision.
  - Zero-division is handled explicitly for all metrics.
  - Sample sizes and evaluation periods are always reported.
  - Metrics are computed from actual model outputs, not hardcoded values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .anomaly_detector import AnomalyResult, run_anomaly_detection, AnomalyConfig
from .forecasting_engine import ForecastSeries, ForecastResult


@dataclass
class AnomalyEvaluation:
    """Evaluation result for anomaly detection against labelled benchmarks."""
    n_samples: int = 0
    n_positives: int = 0          # labelled anomalies in benchmark
    n_detected: int = 0           # flagged by model
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    true_negatives: int = 0
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    false_positive_rate: float | None = None
    confusion_matrix: dict = field(default_factory=dict)
    evaluation_note: str = ""
    sufficient_labels: bool = False


@dataclass
class ForecastEvaluation:
    """Evaluation result for a single product/series forecast."""
    product_name: str = ""
    quantity_unit: str = ""
    model_name: str = ""
    n_training: int = 0
    n_test: int = 0
    evaluation_start: str = ""
    evaluation_end: str = ""
    mae: float | None = None
    rmse: float | None = None
    mape: float | None = None
    baseline_mae: float | None = None
    baseline_rmse: float | None = None
    beat_baseline: bool | None = None
    note: str = ""
    sufficient_data: bool = False


@dataclass
class ModelEvaluationReport:
    """Combined evaluation report for all Part 4 models."""
    anomaly_evaluation: AnomalyEvaluation = field(default_factory=AnomalyEvaluation)
    forecast_evaluations: list[ForecastEvaluation] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    success: bool = False


# ── Public API ─────────────────────────────────────────────────────────────────

def run_model_evaluation(
    analysis_df: pd.DataFrame,
    anomaly_result: AnomalyResult | None = None,
    forecast_result: ForecastResult | None = None,
    benchmark_labels: pd.DataFrame | None = None,
) -> ModelEvaluationReport:
    """
    Run model evaluation.

    Parameters
    ----------
    analysis_df      : processed pipeline DataFrame
    anomaly_result   : output of run_anomaly_detection()
    forecast_result  : output of run_forecasting()
    benchmark_labels : optional DataFrame with 'product_name', 'observation_date',
                       'is_anomaly' (bool) for supervised anomaly evaluation

    Returns
    -------
    ModelEvaluationReport
    """
    report = ModelEvaluationReport()

    # Anomaly evaluation
    if anomaly_result is not None:
        try:
            report.anomaly_evaluation = _evaluate_anomalies(
                anomaly_result, analysis_df, benchmark_labels
            )
        except Exception as e:
            report.warnings.append(f"Anomaly evaluation failed: {e}")

    # Forecast evaluation
    if forecast_result is not None:
        try:
            report.forecast_evaluations = _evaluate_forecasts(
                analysis_df, forecast_result
            )
        except Exception as e:
            report.warnings.append(f"Forecast evaluation failed: {e}")

    # Summary
    report.summary = _build_summary(report)
    report.success = True
    return report


def evaluate_forecast_series(
    history: pd.Series,
    model_name: str,
    test_fraction: float = 0.25,
) -> ForecastEvaluation:
    """
    Walk-forward evaluation of a single time series using a chronological split.

    Parameters
    ----------
    history      : pd.Series of unit prices indexed by date, sorted chronologically
    model_name   : for labelling the result
    test_fraction: fraction of observations held out as test set
    """
    ev = ForecastEvaluation(model_name=model_name)
    if history is None or len(history) < 4:
        ev.note = "Insufficient data for evaluation."
        return ev

    n_test = max(1, int(len(history) * test_fraction))
    n_train = len(history) - n_test
    train = history.iloc[:n_train]
    test  = history.iloc[n_train:]

    ev.n_training   = n_train
    ev.n_test       = n_test
    ev.evaluation_start = str(test.index[0])
    ev.evaluation_end   = str(test.index[-1])

    # Naive baseline: last training value repeated
    baseline = float(train.iloc[-1])
    baseline_preds = pd.Series([baseline] * n_test, index=test.index)
    ev.baseline_mae  = round(float((test - baseline_preds).abs().mean()), 4)
    ev.baseline_rmse = round(float(np.sqrt(((test - baseline_preds) ** 2).mean())), 4)

    # Model forecast (re-use trained forecaster)
    from .forecasting_engine import _select_best_model, ForecastConfig
    cfg = ForecastConfig(horizon=n_test, min_observations=4)
    _, model_rmse, model_preds, used_name = _select_best_model(train, test, cfg)

    if model_preds is None or len(model_preds) == 0:
        ev.note = "Model fitting failed."
        return ev

    ev.model_name   = used_name
    ev.mae          = round(float((test - model_preds).abs().mean()), 4)
    ev.rmse         = round(float(np.sqrt(((test - model_preds) ** 2).mean())), 4)
    ev.mape         = _mape(test.values, model_preds.values)
    ev.beat_baseline = ev.rmse < ev.baseline_rmse
    ev.sufficient_data = True
    return ev


# ── Anomaly evaluation ────────────────────────────────────────────────────────

def _evaluate_anomalies(
    anomaly_result: AnomalyResult,
    analysis_df: pd.DataFrame,
    benchmark_labels: pd.DataFrame | None,
) -> AnomalyEvaluation:
    ev = AnomalyEvaluation()

    if benchmark_labels is None or benchmark_labels.empty:
        # Unsupervised mode: report scores only
        n_det = len(anomaly_result.anomalies_df) if not anomaly_result.anomalies_df.empty else 0
        ev.n_detected = n_det
        ev.n_samples  = len(analysis_df) if analysis_df is not None else 0
        ev.evaluation_note = (
            "No benchmark labels provided. Anomaly scores reported without precision/recall. "
            f"{n_det} observations flagged from {ev.n_samples} total."
        )
        ev.sufficient_labels = False
        return ev

    # Supervised evaluation against benchmark labels
    required_cols = {"product_name", "observation_date", "is_anomaly"}
    if not required_cols.issubset(benchmark_labels.columns):
        ev.evaluation_note = f"Benchmark labels missing required columns: {required_cols - set(benchmark_labels.columns)}"
        return ev

    labels = benchmark_labels[["product_name", "observation_date", "is_anomaly"]].copy()
    labels["_key"] = labels["product_name"].astype(str) + "|" + labels["observation_date"].astype(str)
    labels["is_anomaly"] = labels["is_anomaly"].astype(bool)

    detected_keys: set[str] = set()
    if not anomaly_result.anomalies_df.empty and "product_name" in anomaly_result.anomalies_df.columns:
        adf = anomaly_result.anomalies_df
        adf["_key"] = adf["product_name"].astype(str) + "|" + adf["observation_date"].astype(str)
        detected_keys = set(adf["_key"].tolist())

    ev.n_samples   = len(labels)
    ev.n_positives = int(labels["is_anomaly"].sum())
    ev.n_detected  = len(detected_keys)
    ev.sufficient_labels = True

    for _, row in labels.iterrows():
        predicted = row["_key"] in detected_keys
        actual    = bool(row["is_anomaly"])
        if predicted and actual:
            ev.true_positives += 1
        elif predicted and not actual:
            ev.false_positives += 1
        elif not predicted and actual:
            ev.false_negatives += 1
        else:
            ev.true_negatives += 1

    ev.precision = _safe_div(ev.true_positives, ev.true_positives + ev.false_positives)
    ev.recall    = _safe_div(ev.true_positives, ev.true_positives + ev.false_negatives)
    ev.f1        = _safe_f1(ev.precision, ev.recall)
    total_neg    = ev.false_positives + ev.true_negatives
    ev.false_positive_rate = _safe_div(ev.false_positives, total_neg)
    ev.confusion_matrix = {
        "TP": ev.true_positives,
        "FP": ev.false_positives,
        "FN": ev.false_negatives,
        "TN": ev.true_negatives,
    }
    ev.evaluation_note = (
        f"Evaluated against {ev.n_samples} labelled observations "
        f"({ev.n_positives} anomalies)."
    )
    return ev


# ── Forecast evaluation ────────────────────────────────────────────────────────

def _evaluate_forecasts(
    analysis_df: pd.DataFrame,
    forecast_result: ForecastResult,
) -> list[ForecastEvaluation]:
    evaluations: list[ForecastEvaluation] = []

    for fs in forecast_result.product_forecasts:
        if not fs.sufficient_data or fs.history_df.empty:
            ev = ForecastEvaluation(
                product_name=fs.product_name,
                quantity_unit=fs.quantity_unit,
                model_name=fs.model_used,
                note=fs.message or "Insufficient data.",
                sufficient_data=False,
            )
            evaluations.append(ev)
            continue

        # Reconstruct history series
        hdf = fs.history_df.copy()
        hdf["date"] = pd.to_datetime(hdf["date"], errors="coerce")
        hdf = hdf.dropna(subset=["date", "unit_price_inr"])
        hdf = hdf.sort_values("date")
        series = hdf.set_index("date")["unit_price_inr"]
        series = pd.to_numeric(series, errors="coerce").dropna()

        ev = evaluate_forecast_series(series, fs.model_used)
        ev.product_name   = fs.product_name
        ev.quantity_unit  = fs.quantity_unit
        evaluations.append(ev)

    return evaluations


def _build_summary(report: ModelEvaluationReport) -> dict[str, Any]:
    fc_evals = [e for e in report.forecast_evaluations if e.sufficient_data]
    n_beat = sum(1 for e in fc_evals if e.beat_baseline)
    n_total_fc = len(fc_evals)

    return {
        "anomaly_n_flagged":   report.anomaly_evaluation.n_detected,
        "anomaly_precision":   report.anomaly_evaluation.precision,
        "anomaly_recall":      report.anomaly_evaluation.recall,
        "anomaly_f1":          report.anomaly_evaluation.f1,
        "anomaly_supervised":  report.anomaly_evaluation.sufficient_labels,
        "forecast_n_products": n_total_fc,
        "forecast_beat_baseline_pct": round(n_beat / n_total_fc * 100, 1) if n_total_fc else None,
        "forecast_avg_rmse":   round(np.mean([e.rmse for e in fc_evals if e.rmse is not None]), 4)
                               if fc_evals else None,
        "forecast_avg_mape":   round(np.mean([e.mape for e in fc_evals if e.mape is not None]), 4)
                               if fc_evals else None,
    }


# ── Math helpers ──────────────────────────────────────────────────────────────

def _safe_div(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return round(num / den, 4)


def _safe_f1(p: float | None, r: float | None) -> float | None:
    if p is None or r is None:
        return None
    denom = p + r
    if denom == 0:
        return 0.0
    return round(2 * p * r / denom, 4)


def _mape(actual: np.ndarray, predicted: np.ndarray) -> float | None:
    """Mean Absolute Percentage Error; returns None when actual contains zeros."""
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    if np.any(actual == 0):
        return None   # MAPE undefined when actual is zero
    return round(float(np.mean(np.abs((actual - predicted) / actual)) * 100), 4)
