"""
PackTruth Part 1 – Pipeline Orchestrator
Single entry point that connects all modules:
  Upload → Parse → Map Columns → Profile → Clean → Standardise →
  Validate → Unit Price → Change Detection → Shrinkflation Detection →
  Analytics → Storage
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union
import io

import pandas as pd

from .file_parser import parse_file
from .column_mapper import map_columns, apply_mapping, ColumnMappingResult
from .data_profiler import profile_dataframe, ProfilingResult
from .data_cleaner import clean_dataframe, AuditLog
from .unit_price_engine import calculate_unit_prices, detect_changes
from .shrinkflation_detector import detect_shrinkflation, DetectionConfig, DEFAULT_CONFIG, summarise_product_events
from .analytics import (
    compute_dashboard_metrics,
    compute_product_analytics,
    compute_brand_analytics,
    compute_store_analytics,
    compute_category_analytics,
    generate_insights,
    DashboardMetrics,
)
from .storage import (
    create_session,
    store_raw_data,
    store_cleaned_data,
    store_analysis_results,
    store_audit_log,
    store_insights,
)


@dataclass
class PipelineResult:
    session_id: str = ""
    # DataFrames
    raw_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    mapped_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    cleaned_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    analysis_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    product_summary_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Analytics tables (Part 1)
    product_analytics: pd.DataFrame = field(default_factory=pd.DataFrame)
    brand_analytics: pd.DataFrame = field(default_factory=pd.DataFrame)
    store_analytics: pd.DataFrame = field(default_factory=pd.DataFrame)
    category_analytics: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Part 3 advanced analytics (populated when run_part3=True)
    part3: object = field(default=None)  # Part3Result; avoids circular import

    # Part 4 AI/ML analytics (populated when run_part4_analytics=True)
    part4: object = field(default=None)  # Part4Result; avoids circular import

    # Reports
    profiling_result: ProfilingResult = field(default_factory=ProfilingResult)
    mapping_result: ColumnMappingResult = field(default_factory=lambda: ColumnMappingResult({}, [], [], {}, []))
    audit_log: AuditLog = field(default_factory=AuditLog)
    file_meta: dict = field(default_factory=dict)
    dashboard_metrics: DashboardMetrics = field(default_factory=DashboardMetrics)
    insights: list[str] = field(default_factory=list)

    # Status
    success: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def run_pipeline(
    source: Union[str, Path, bytes, io.IOBase],
    filename: str = "",
    manual_column_overrides: dict[str, str] | None = None,
    detection_config: DetectionConfig = DEFAULT_CONFIG,
    persist: bool = True,
    run_part3_analytics: bool = True,
    run_part4_analytics: bool = True,
) -> PipelineResult:
    """
    Run the full PackTruth Part 1 pipeline on a user-supplied file.

    Parameters
    ----------
    source                  : file path, bytes, or file-like object
    filename                : original filename (for format detection)
    manual_column_overrides : optional {schema_field: original_column} overrides
    detection_config        : shrinkflation detection thresholds
    persist                 : whether to save results to SQLite

    Returns
    -------
    PipelineResult with all intermediate and final artefacts
    """
    result = PipelineResult(session_id=str(uuid.uuid4())[:8])

    # ── Step 1: Parse file ────────────────────────────────────────────────────
    try:
        raw_df, file_meta = parse_file(source, filename)
        result.raw_df   = raw_df
        result.file_meta = file_meta
    except Exception as e:
        result.errors.append(f"File parsing failed: {e}")
        return result

    # ── Step 2: Map columns ───────────────────────────────────────────────────
    mapping_result = map_columns(raw_df, manual_column_overrides)
    result.mapping_result = mapping_result
    result.warnings.extend(mapping_result.warnings)

    if mapping_result.missing_required:
        result.warnings.append(
            f"Required fields not auto-detected: {mapping_result.missing_required}. "
            "Some analyses will be limited."
        )

    mapped_df = apply_mapping(raw_df, mapping_result)
    result.mapped_df = mapped_df

    # ── Step 3: Profile (pre-clean) ───────────────────────────────────────────
    profiling_result = profile_dataframe(mapped_df)
    result.profiling_result = profiling_result

    # ── Step 4: Clean ─────────────────────────────────────────────────────────
    try:
        cleaned_df, audit_log = clean_dataframe(mapped_df)
        result.cleaned_df = cleaned_df
        result.audit_log  = audit_log
    except Exception as e:
        result.errors.append(f"Data cleaning failed: {e}")
        result.cleaned_df = mapped_df  # fall back to uncleaned
        result.audit_log  = AuditLog()

    # ── Step 5: Unit-price calculation ────────────────────────────────────────
    try:
        priced_df = calculate_unit_prices(result.cleaned_df)
    except Exception as e:
        result.warnings.append(f"Unit-price calculation incomplete: {e}")
        priced_df = result.cleaned_df

    # ── Step 6: Change detection ──────────────────────────────────────────────
    try:
        changed_df = detect_changes(priced_df)
    except Exception as e:
        result.warnings.append(f"Change detection incomplete: {e}")
        changed_df = priced_df

    # ── Step 7: Shrinkflation detection ──────────────────────────────────────
    try:
        analysis_df = detect_shrinkflation(changed_df, detection_config)
    except Exception as e:
        result.warnings.append(f"Shrinkflation detection incomplete: {e}")
        analysis_df = changed_df

    result.analysis_df = analysis_df

    # ── Step 8: Product summary ───────────────────────────────────────────────
    try:
        result.product_summary_df = summarise_product_events(analysis_df)
    except Exception as e:
        result.warnings.append(f"Product summary failed: {e}")

    # ── Step 9: Analytics ─────────────────────────────────────────────────────
    try:
        result.dashboard_metrics   = compute_dashboard_metrics(analysis_df)
        result.product_analytics   = compute_product_analytics(analysis_df)
        result.brand_analytics     = compute_brand_analytics(analysis_df)
        result.store_analytics     = compute_store_analytics(analysis_df)
        result.category_analytics  = compute_category_analytics(analysis_df)
        result.insights            = generate_insights(analysis_df, result.dashboard_metrics)
    except Exception as e:
        result.warnings.append(f"Analytics generation incomplete: {e}")

    # ── Step 10: Persist ──────────────────────────────────────────────────────
    if persist:
        try:
            create_session(
                session_id=result.session_id,
                filename=file_meta.get("filename", ""),
                raw_rows=file_meta.get("raw_rows", 0),
                raw_cols=file_meta.get("raw_cols", 0),
                file_format=file_meta.get("format", ""),
                quality_score=profiling_result.quality_score,
                extra_meta={
                    "mapped_fields": list(mapping_result.mapping.keys()),
                    "unmapped": mapping_result.unmapped_schema,
                },
            )
            store_raw_data(result.session_id, raw_df)
            store_cleaned_data(result.session_id, result.cleaned_df)
            store_analysis_results(result.session_id, result.analysis_df)
            store_audit_log(result.session_id, result.audit_log.to_dataframe())
            store_insights(result.session_id, result.insights)
        except Exception as e:
            result.warnings.append(f"Persistence layer error (non-fatal): {e}")

    # ── Step 11: Part 3 advanced analytics ───────────────────────────────────
    if run_part3_analytics:
        try:
            from .advanced_analytics import run_part3
            result.part3 = run_part3(result.analysis_df)
        except Exception as e:
            result.warnings.append(f"Part 3 analytics failed (non-fatal): {e}")

    # ── Step 12: Part 4 AI/ML analytics ──────────────────────────────────────
    if run_part4_analytics:
        try:
            from .model_manager import run_part4, store_part4_results
            result.part4 = run_part4(result.analysis_df)
            if persist and result.part4 and result.part4.success:
                store_part4_results(result.session_id, result.part4)
        except Exception as e:
            result.warnings.append(f"Part 4 analytics failed (non-fatal): {e}")

    result.success = True
    return result
