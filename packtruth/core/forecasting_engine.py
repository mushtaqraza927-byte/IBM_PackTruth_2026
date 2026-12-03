"""
PackTruth Part 4 – Forecasting Engine

Forecasts future unit-price trends using time-series methods:
  - Baseline: Naive (last-value) and Simple Moving Average
  - ExponentialSmoothing (Holt-Winters) via statsmodels
  - ARIMA via statsmodels

CRITICAL RULES:
  - Training always uses chronologically ordered data.  No future data leakage.
  - Forecasts are labelled as PREDICTIONS, not confirmed prices.
  - Products with < MIN_OBS observations return an INSUFFICIENT_DATA result.
  - Confidence intervals are shown where supported.
  - Model selection is based on RMSE on a held-out validation set vs. the naive baseline.
  - Incompatible measurement units are never compared.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# Optional heavy imports — provide graceful fallbacks
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.arima.model import ARIMA
    _STATSMODELS_OK = True
except ImportError:  # pragma: no cover
    _STATSMODELS_OK = False

MIN_OBS_FORECAST = 6         # minimum observations to attempt a forecast
MIN_OBS_ARIMA    = 12        # minimum observations for ARIMA
_VAL_FRACTION    = 0.25      # fraction of series reserved for validation


@dataclass
class ForecastConfig:
    horizon: int = 3                        # number of future periods to forecast
    min_observations: int = MIN_OBS_FORECAST
    alpha: float = 0.8                      # exponential smoothing level parameter
    arima_order: tuple[int, int, int] = (1, 1, 1)
    confidence_level: float = 0.95
    prefer_model: str = "auto"              # "auto" | "ets" | "arima" | "sma" | "naive"


DEFAULT_FORECAST_CONFIG = ForecastConfig()


@dataclass
class ForecastSeries:
    """Forecast result for a single product+unit combination."""
    product_name: str = ""
    quantity_unit: str = ""
    model_used: str = ""
    model_mae: float | None = None
    model_rmse: float | None = None
    baseline_rmse: float | None = None
    beat_baseline: bool | None = None
    n_training: int = 0
    n_validation: int = 0
    history_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    forecast_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    sufficient_data: bool = False
    message: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass
class ForecastResult:
    """Container returned by run_forecasting()."""
    product_forecasts: list[ForecastSeries] = field(default_factory=list)
    category_forecasts: dict[str, ForecastSeries] = field(default_factory=dict)
    model_metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    success: bool = False


# ── Public API ─────────────────────────────────────────────────────────────────

def run_forecasting(
    analysis_df: pd.DataFrame,
    config: ForecastConfig = DEFAULT_FORECAST_CONFIG,
    product_filter: list[str] | None = None,
) -> ForecastResult:
    """
    Run forecasting on the analysis DataFrame.

    Parameters
    ----------
    analysis_df    : output of run_pipeline().analysis_df
    config         : forecast configuration
    product_filter : optional list of product names to restrict to

    Returns
    -------
    ForecastResult with per-product and per-category forecasts.
    """
    result = ForecastResult()
    if analysis_df is None or analysis_df.empty:
        result.warnings.append("Empty dataset — no forecasting performed.")
        result.success = True
        return result

    if "observation_date" not in analysis_df.columns:
        result.errors.append("'observation_date' column required for forecasting.")
        result.success = False
        return result

    df = analysis_df.copy()
    df["observation_date"] = pd.to_datetime(df["observation_date"], errors="coerce")
    df = df.dropna(subset=["observation_date"])
    if df.empty:
        result.warnings.append("No valid dates found — skipping forecasting.")
        result.success = True
        return result

    if "unit_price_inr" not in df.columns:
        result.errors.append("'unit_price_inr' column required for forecasting.")
        result.success = False
        return result

    # Product-level forecasts
    group_cols = ["product_name"] + (
        ["quantity_unit"] if "quantity_unit" in df.columns else []
    )
    products = df.groupby(group_cols, dropna=False)

    for keys, grp in products:
        name = keys[0] if isinstance(keys, tuple) else keys
        unit = keys[1] if isinstance(keys, tuple) and len(keys) > 1 else "unknown"
        if product_filter and name not in product_filter:
            continue
        fs = _forecast_product(grp, name, str(unit), config)
        result.product_forecasts.append(fs)

    # Category-level forecasts (aggregate median unit price per month)
    if "category" in df.columns:
        unit_col = "quantity_unit" if "quantity_unit" in df.columns else None
        for cat, cgrp in df.groupby("category", dropna=False):
            cat_groups = (
                cgrp.groupby("quantity_unit", dropna=False) if unit_col else [(None, cgrp)]
            )
            for unit, ugrp in cat_groups:
                fs = _forecast_category(ugrp, str(cat), str(unit) if unit else "unknown", config)
                key = f"{cat}__{unit}" if unit else str(cat)
                result.category_forecasts[key] = fs

    result.model_metadata = {
        "statsmodels_available": _STATSMODELS_OK,
        "horizon": config.horizon,
        "min_observations": config.min_observations,
    }
    result.success = True
    return result


def forecast_single_product(
    analysis_df: pd.DataFrame,
    product_name: str,
    horizon: int = 3,
    config: ForecastConfig | None = None,
) -> ForecastSeries:
    """
    Convenience wrapper to forecast a single product.
    Returns ForecastSeries directly (or one with sufficient_data=False).
    """
    cfg = config or ForecastConfig(horizon=horizon)
    cfg.horizon = horizon
    if analysis_df is None or analysis_df.empty:
        return ForecastSeries(product_name=product_name, message="Empty dataset.", sufficient_data=False)
    mask = analysis_df["product_name"] == product_name if "product_name" in analysis_df.columns else pd.Series(False, index=analysis_df.index)
    sub = analysis_df[mask]
    if sub.empty:
        return ForecastSeries(product_name=product_name, message=f"Product '{product_name}' not found.", sufficient_data=False)
    unit = str(sub["quantity_unit"].mode().iloc[0]) if "quantity_unit" in sub.columns and not sub.empty else "unknown"
    return _forecast_product(sub, product_name, unit, cfg)


# ── Per-product forecasting ────────────────────────────────────────────────────

def _forecast_product(
    grp: pd.DataFrame,
    product_name: str,
    unit: str,
    config: ForecastConfig,
) -> ForecastSeries:
    fs = ForecastSeries(product_name=product_name, quantity_unit=unit)

    # Build monthly unit-price time series
    ts = _build_monthly_series(grp, "unit_price_inr")
    if ts is None or len(ts) < config.min_observations:
        fs.message = (
            f"Insufficient data: {len(ts) if ts is not None else 0} observations, "
            f"need ≥ {config.min_observations}."
        )
        fs.sufficient_data = False
        return fs

    # Validate for impossible values
    ts = ts[ts > 0].dropna()
    if len(ts) < config.min_observations:
        fs.message = "Too many missing/zero values after cleaning."
        fs.sufficient_data = False
        return fs

    # Chronological train/validation split
    n_val = max(1, int(len(ts) * _VAL_FRACTION))
    train = ts.iloc[:-n_val]
    val   = ts.iloc[-n_val:]

    if len(train) < 2:
        fs.message = "Training series too short after validation split."
        fs.sufficient_data = False
        return fs

    fs.n_training   = len(train)
    fs.n_validation = len(val)
    fs.sufficient_data = True

    # Fit and select best model
    best_model, best_rmse, model_preds, model_name = _select_best_model(train, val, config)

    if best_model is None:
        fs.message = "All models failed; using naive baseline."
        model_name = "NAIVE"
        model_preds = pd.Series([train.iloc[-1]] * len(val), index=val.index)
        best_rmse = float(np.sqrt(((val - model_preds) ** 2).mean()))

    baseline_preds = pd.Series([train.iloc[-1]] * len(val), index=val.index)
    baseline_rmse  = float(np.sqrt(((val - baseline_preds) ** 2).mean()))

    fs.model_used     = model_name
    fs.model_rmse     = round(best_rmse, 4)
    fs.baseline_rmse  = round(baseline_rmse, 4)
    fs.beat_baseline  = best_rmse < baseline_rmse
    fs.model_mae      = round(float((val - model_preds).abs().mean()), 4)

    # Build history DataFrame
    fs.history_df = pd.DataFrame({
        "date":          ts.index,
        "unit_price_inr": ts.values,
        "type":          "historical",
    })

    # Generate forecast over full series then extend
    fs.forecast_df = _generate_forecast(ts, config, model_name)
    return fs


def _forecast_category(
    grp: pd.DataFrame,
    category: str,
    unit: str,
    config: ForecastConfig,
) -> ForecastSeries:
    fs = ForecastSeries(product_name=category, quantity_unit=unit)
    ts = _build_monthly_series(grp, "unit_price_inr", agg="median")
    if ts is None or len(ts) < config.min_observations:
        fs.message = f"Insufficient category data ({len(ts) if ts is not None else 0} months)."
        fs.sufficient_data = False
        return fs

    ts = ts[ts > 0].dropna()
    if len(ts) < config.min_observations:
        fs.sufficient_data = False
        fs.message = "Too many missing values in category series."
        return fs

    fs.n_training    = len(ts)
    fs.n_validation  = 0
    fs.sufficient_data = True
    fs.model_used    = "ETS_CATEGORY" if _STATSMODELS_OK else "SMA"
    fs.history_df    = pd.DataFrame({
        "date":          ts.index,
        "unit_price_inr": ts.values,
        "type":          "historical",
    })
    fs.forecast_df   = _generate_forecast(ts, config, fs.model_used)
    return fs


# ── Model selection ────────────────────────────────────────────────────────────

def _select_best_model(
    train: pd.Series,
    val: pd.Series,
    config: ForecastConfig,
) -> tuple[Any, float, pd.Series, str]:
    """Try ETS and ARIMA; return the one with lower RMSE on validation set."""
    best = (None, float("inf"), None, "NAIVE")

    # Simple Moving Average (always available as a reasonable fallback)
    sma_window = min(3, len(train))
    sma_pred = float(train.iloc[-sma_window:].mean())
    sma_preds = pd.Series([sma_pred] * len(val), index=val.index)
    sma_rmse  = float(np.sqrt(((val - sma_preds) ** 2).mean()))
    best = (None, sma_rmse, sma_preds, "SMA")

    if not _STATSMODELS_OK:
        return best

    # ETS / ExponentialSmoothing
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ets_model = ExponentialSmoothing(
                train.values,
                trend="add",
                seasonal=None,
                initialization_method="estimated",
            ).fit(disp=False, optimized=True)
        ets_fc = ets_model.forecast(len(val))
        ets_preds = pd.Series(ets_fc, index=val.index)
        ets_preds = np.maximum(ets_preds, 0)  # unit prices cannot be negative
        ets_rmse  = float(np.sqrt(((val - ets_preds) ** 2).mean()))
        if ets_rmse < best[1]:
            best = (ets_model, ets_rmse, ets_preds, "ETS")
    except Exception:
        pass

    # ARIMA (requires more data)
    if len(train) >= MIN_OBS_ARIMA:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arima_model = ARIMA(train.values, order=config.arima_order).fit()
            arima_fc = arima_model.forecast(len(val))
            arima_preds = pd.Series(np.maximum(arima_fc, 0), index=val.index)
            arima_rmse  = float(np.sqrt(((val - arima_preds) ** 2).mean()))
            if arima_rmse < best[1]:
                best = (arima_model, arima_rmse, arima_preds, "ARIMA")
        except Exception:
            pass

    return best


def _generate_forecast(
    ts: pd.Series,
    config: ForecastConfig,
    model_name: str,
) -> pd.DataFrame:
    """Generate a forecast DataFrame with columns: date, unit_price_inr, type, lower_ci, upper_ci."""
    horizon = config.horizon
    last_date = ts.index[-1]

    # Generate future monthly dates
    future_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1),
        periods=horizon,
        freq="MS",
    )

    fc_values = np.full(horizon, np.nan)
    lower_ci  = np.full(horizon, np.nan)
    upper_ci  = np.full(horizon, np.nan)

    if model_name == "NAIVE":
        fc_values[:] = float(ts.iloc[-1])
    elif model_name == "SMA":
        window = min(3, len(ts))
        fc_values[:] = float(ts.iloc[-window:].mean())
    elif _STATSMODELS_OK:
        try:
            if model_name == "ETS":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ExponentialSmoothing(
                        ts.values,
                        trend="add",
                        seasonal=None,
                        initialization_method="estimated",
                    ).fit(disp=False, optimized=True)
                pred = model.forecast(horizon)
                fc_values = np.maximum(pred, 0)
                # Approximate CI using historical residual std
                resid_std = float(np.std(model.resid))
                z = 1.96 if config.confidence_level >= 0.95 else 1.645
                for i in range(horizon):
                    lower_ci[i] = max(0, fc_values[i] - z * resid_std * np.sqrt(i + 1))
                    upper_ci[i] = fc_values[i] + z * resid_std * np.sqrt(i + 1)
            elif model_name in ("ARIMA", "ETS_CATEGORY") and len(ts) >= MIN_OBS_ARIMA:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ARIMA(ts.values, order=config.arima_order).fit()
                fc_res = model.get_forecast(horizon)
                fc_values = np.maximum(fc_res.predicted_mean, 0)
                ci = fc_res.conf_int(alpha=1 - config.confidence_level)
                lower_ci = np.maximum(ci[:, 0], 0)
                upper_ci = ci[:, 1]
            else:
                # Fallback to ETS for category with short series
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ExponentialSmoothing(
                        ts.values, trend="add", seasonal=None,
                        initialization_method="estimated",
                    ).fit(disp=False, optimized=True)
                pred = model.forecast(horizon)
                fc_values = np.maximum(pred, 0)
        except Exception:
            fc_values[:] = float(ts.iloc[-1])
    else:
        window = min(3, len(ts))
        fc_values[:] = float(ts.iloc[-window:].mean())

    return pd.DataFrame({
        "date":           future_dates,
        "unit_price_inr": np.round(fc_values, 4),
        "type":           "forecast",
        "lower_ci":       np.round(lower_ci, 4),
        "upper_ci":       np.round(upper_ci, 4),
    })


# ── Helper: monthly aggregation ────────────────────────────────────────────────

def _build_monthly_series(
    df: pd.DataFrame,
    value_col: str,
    agg: str = "mean",
) -> pd.Series | None:
    """Aggregate a column to a monthly frequency Series (chronologically ordered)."""
    if value_col not in df.columns:
        return None
    df = df.copy()
    df["observation_date"] = pd.to_datetime(df["observation_date"], errors="coerce")
    df = df.dropna(subset=["observation_date", value_col])
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna(subset=[value_col])
    if df.empty:
        return None
    df = df.set_index("observation_date")
    monthly = df[value_col].resample("MS").agg(agg).dropna()
    return monthly.sort_index()
