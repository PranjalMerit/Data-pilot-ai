"""Deterministic output validation gates for multi-agent handoffs."""

import math
from typing import List

from agents.state import DataPilotState
from agents.viz_agent import ChartValidationError, PlotlySchemaValidator


def validate_analysis_output(state: DataPilotState) -> List[str]:
    """Validate Data Analyst output before proceeding downstream."""
    errors: List[str] = []
    results = state.get("analysis_results")
    if not isinstance(results, dict):
        return ["Data Analyst produced no 'analysis_results' dictionary."]

    key_metrics = results.get("key_metrics") or {}
    grouped = results.get("grouped_tables") or {}
    if not key_metrics and not grouped:
        errors.append("Data Analyst produced empty 'key_metrics' and 'grouped_tables'.")

    plan = state.get("execution_plan") or {}
    if plan.get("requires_cleaning") and not state.get("cleaned_dataset_path"):
        errors.append("Cleaning was required but 'cleaned_dataset_path' is missing.")

    return errors


def validate_ml_output(state: DataPilotState) -> List[str]:
    """Validate ML Agent metrics and predictions contain no NaN/Inf values."""
    errors: List[str] = []
    ml_res = state.get("ml_results")
    if not isinstance(ml_res, dict):
        return ["ML Agent produced no 'ml_results' dictionary."]

    metrics = ml_res.get("metrics") or {}
    if not metrics:
        errors.append("ML Agent produced empty 'metrics' dictionary.")
        return errors

    for metric_name, val in metrics.items():
        if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            errors.append(f"ML metric '{metric_name}' is NaN or infinite.")

    return errors


def validate_charts(state: DataPilotState) -> List[str]:
    """Validate all generated Plotly charts using PlotlySchemaValidator."""
    errors: List[str] = []
    charts = state.get("charts") or []
    if not charts:
        return ["Visualization Agent produced zero charts."]

    for idx, chart in enumerate(charts):
        fig = chart.get("plotly_figure") if isinstance(chart, dict) else None
        try:
            PlotlySchemaValidator.validate(fig)
        except ChartValidationError as exc:
            errors.append(f"Chart[{idx}] failed validation: {exc}")

    return errors


def validate_report(state: DataPilotState) -> List[str]:
    """Validate Report Agent produced a non-empty Markdown report."""
    report_md = state.get("final_report_md")
    if not isinstance(report_md, str) or len(report_md.strip()) < 20:
        return ["Report Agent produced an empty or overly short 'final_report_md'."]
    return []
