"""Visualization Agent for generating validated Plotly JSON chart specifications."""

import json
from typing import Any, Dict, List, Optional

import plotly.io as pio
from pydantic import BaseModel, Field

from agents.llm_client import LLMClient, LLMClientError
from agents.state import DataPilotState

VIZ_SYSTEM_PROMPT = """You are the Visualization Agent for DataPilot AI.
Given AnalysisFindings (grouped_tables, key_metrics) and optional MLResults (predictions, feature_importances),
generate declarative Plotly figure specifications.

STRICT RULES:
1. NEVER invent or fabricate data points. Every x/y/z array MUST come directly from the provided AnalysisFindings or MLResults.
2. Each chart must include a clear `title`, `caption`, `chart_type` ('bar', 'line', 'scatter', or 'heatmap'), and a valid `plotly_figure` dict with `data` (non-empty list of traces) and `layout` (with `title`, `xaxis`, and `yaxis`).
"""


class ChartArtifact(BaseModel):
    """Validated Plotly chart artifact with metadata."""

    chart_id: str
    title: str
    chart_type: str
    caption: str
    plotly_figure: Dict[str, Any]


class ChartBatchOutput(BaseModel):
    """Batch of charts returned by the Visualization Agent."""

    charts: List[ChartArtifact] = Field(default_factory=list)


class ChartValidationError(ValueError):
    """Raised when a Plotly figure fails structural or data validation."""


class PlotlySchemaValidator:
    """Validates Plotly figure dictionaries against structural and Plotly schema rules."""

    @staticmethod
    def validate(figure: Dict[str, Any]) -> None:
        """Verify `figure` has non-empty traces, layout title, and parses via plotly.io.from_json."""
        if not isinstance(figure, dict):
            raise ChartValidationError("Plotly figure must be a dictionary.")

        traces = figure.get("data")
        if not isinstance(traces, list) or len(traces) == 0:
            raise ChartValidationError("Plotly figure 'data' must be a non-empty list of traces.")

        has_values = False
        for trace in traces:
            if not isinstance(trace, dict):
                raise ChartValidationError("Each Plotly trace must be a dictionary.")
            if any(
                isinstance(trace.get(axis), list) and len(trace.get(axis)) > 0
                for axis in ("x", "y", "z", "values", "labels")
            ):
                has_values = True
        if not has_values:
            raise ChartValidationError("Plotly figure traces contain no data values.")

        layout = figure.get("layout")
        if not isinstance(layout, dict) or not layout.get("title"):
            raise ChartValidationError("Plotly figure 'layout' must include a non-empty 'title'.")

        try:
            pio.from_json(json.dumps(figure))
        except Exception as exc:
            raise ChartValidationError(f"Invalid Plotly JSON specification: {exc}") from exc


class VisualizationAgent:
    """Generates and validates Plotly JSON visualizations from state findings."""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        validator: Optional[PlotlySchemaValidator] = None,
    ) -> None:
        self.llm_client = llm_client or LLMClient(temperature=0.0)
        self.validator = validator or PlotlySchemaValidator()

    @staticmethod
    def _build_fallback_charts(
        analysis_results: Dict[str, Any],
        ml_results: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Build deterministic Plotly charts from grounded findings when LLM chart generation fails."""
        charts: List[Dict[str, Any]] = []

        if ml_results:
            preds = ml_results.get("predictions") or []
            if preds:
                labels = [str(p.get("label", idx)) for idx, p in enumerate(preds)]
                actuals = [p.get("actual") for p in preds]
                predicted = [p.get("predicted") for p in preds]
                traces: List[Dict[str, Any]] = []
                if any(a is not None for a in actuals):
                    traces.append({"type": "scatter", "mode": "lines+markers", "name": "Actual", "x": labels, "y": actuals})
                traces.append({"type": "scatter", "mode": "lines+markers", "name": "Predicted", "x": labels, "y": predicted})
                charts.append(
                    {
                        "chart_id": "ml_predictions_fallback",
                        "title": f"Actual vs. Predicted ({ml_results.get('target_column', 'Target')})",
                        "chart_type": "line",
                        "caption": f"Model: {ml_results.get('model_name', 'ML')} ({ml_results.get('task_type', 'prediction')}).",
                        "plotly_figure": {
                            "data": traces,
                            "layout": {
                                "title": f"Actual vs. Predicted ({ml_results.get('target_column', 'Target')})",
                                "xaxis": {"title": "Observation / Period"},
                                "yaxis": {"title": str(ml_results.get("target_column", "Value"))},
                            },
                        },
                    }
                )

            importances = ml_results.get("feature_importances") or []
            if importances:
                top = importances[:10]
                charts.append(
                    {
                        "chart_id": "ml_feature_importance_fallback",
                        "title": "Top Feature Importances",
                        "chart_type": "bar",
                        "caption": "Most influential features used by the trained ML model.",
                        "plotly_figure": {
                            "data": [
                                {
                                    "type": "bar",
                                    "x": [str(item.get("feature", "")) for item in top],
                                    "y": [float(item.get("importance", 0.0)) for item in top],
                                    "name": "Importance",
                                }
                            ],
                            "layout": {
                                "title": "Top Feature Importances",
                                "xaxis": {"title": "Feature"},
                                "yaxis": {"title": "Importance"},
                            },
                        },
                    }
                )

        grouped_tables = analysis_results.get("grouped_tables") or {}
        for table_name, rows in list(grouped_tables.items())[:2]:
            if isinstance(rows, list) and rows and isinstance(rows[0], dict):
                keys = list(rows[0].keys())
                if len(keys) >= 2:
                    x_vals = [str(r.get(keys[0], "")) for r in rows[:15]]
                    y_vals = [r.get(keys[1], 0) for r in rows[:15]]
                    charts.append(
                        {
                            "chart_id": f"grouped_{table_name}_fallback",
                            "title": table_name.replace("_", " ").title(),
                            "chart_type": "bar",
                            "caption": f"Summary grouped by {keys[0]}.",
                            "plotly_figure": {
                                "data": [{"type": "bar", "x": x_vals, "y": y_vals, "name": str(keys[1])}],
                                "layout": {
                                    "title": table_name.replace("_", " ").title(),
                                    "xaxis": {"title": str(keys[0])},
                                    "yaxis": {"title": str(keys[1])},
                                },
                            },
                        }
                    )

        if not charts:
            key_metrics = analysis_results.get("key_metrics") or {}
            numeric_items = [(k, float(v)) for k, v in key_metrics.items() if isinstance(v, (int, float))]
            if numeric_items:
                charts.append(
                    {
                        "chart_id": "key_metrics_fallback",
                        "title": "Key Analytical Metrics",
                        "chart_type": "bar",
                        "caption": "Summary of computed numeric KPIs.",
                        "plotly_figure": {
                            "data": [
                                {
                                    "type": "bar",
                                    "x": [k.replace("_", " ").title() for k, _ in numeric_items],
                                    "y": [v for _, v in numeric_items],
                                    "name": "Value",
                                }
                            ],
                            "layout": {
                                "title": "Key Analytical Metrics",
                                "xaxis": {"title": "Metric"},
                                "yaxis": {"title": "Value"},
                            },
                        },
                    }
                )

        return charts

    def run(self, state: DataPilotState) -> Dict[str, Any]:
        """Generate validated Plotly charts grounded in analysis_results and ml_results."""
        job_id = state.get("job_id", "unassigned")
        analysis_results = state.get("analysis_results") or {}
        ml_results = state.get("ml_results")

        compact_ml = None
        if ml_results:
            compact_ml = dict(ml_results)
            if isinstance(compact_ml.get("predictions"), list):
                compact_ml["predictions"] = compact_ml["predictions"][:20]
            if isinstance(compact_ml.get("feature_importances"), list):
                compact_ml["feature_importances"] = compact_ml["feature_importances"][:10]

        prompt = (
            f"USER REQUEST: {state.get('user_prompt', '')}\n\n"
            f"ANALYSIS FINDINGS:\n{json.dumps(analysis_results, indent=2)}\n\n"
            f"ML RESULTS:\n{json.dumps(compact_ml, indent=2) if compact_ml else 'None'}\n\n"
            "Generate 1 to 3 validated Plotly charts summarizing these exact numbers."
        )

        telemetry_logs: List[Dict[str, Any]] = []
        validated_charts: List[Dict[str, Any]] = []

        try:
            batch, telemetry = self.llm_client.generate_structured(
                prompt=prompt,
                schema=ChartBatchOutput,
                system_prompt=VIZ_SYSTEM_PROMPT,
                agent_name="visualization_agent",
                job_id=job_id,
            )
            telemetry_logs.append(telemetry.model_dump())
            for chart in batch.charts:
                self.validator.validate(chart.plotly_figure)
                validated_charts.append(chart.model_dump())
        except LLMClientError:
            for chart_dict in self._build_fallback_charts(analysis_results, ml_results):
                self.validator.validate(chart_dict["plotly_figure"])
                validated_charts.append(chart_dict)

        return {
            "charts": validated_charts,
            "current_step": "visualization_completed",
            "telemetry_logs": telemetry_logs,
        }
