"""Visualization Agent for generating validated Plotly JSON chart specifications."""

import json
from typing import Any, Dict, List, Optional

import plotly.io as pio
from pydantic import BaseModel, Field

from agents.llm_client import LLMClient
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

    def run(self, state: DataPilotState) -> Dict[str, Any]:
        """Generate validated Plotly charts grounded in analysis_results and ml_results."""
        job_id = state.get("job_id", "unassigned")
        analysis_results = state.get("analysis_results") or {}
        ml_results = state.get("ml_results")

        prompt = (
            f"USER REQUEST: {state.get('user_prompt', '')}\n\n"
            f"ANALYSIS FINDINGS:\n{json.dumps(analysis_results, indent=2)}\n\n"
            f"ML RESULTS:\n{json.dumps(ml_results, indent=2) if ml_results else 'None'}\n\n"
            "Generate 1 to 3 validated Plotly charts summarizing these exact numbers."
        )

        batch, telemetry = self.llm_client.generate_structured(
            prompt=prompt,
            schema=ChartBatchOutput,
            system_prompt=VIZ_SYSTEM_PROMPT,
            agent_name="visualization_agent",
            job_id=job_id,
        )

        validated_charts: List[Dict[str, Any]] = []
        for chart in batch.charts:
            self.validator.validate(chart.plotly_figure)
            validated_charts.append(chart.model_dump())

        return {
            "charts": validated_charts,
            "current_step": "visualization_completed",
            "telemetry_logs": [telemetry.model_dump()],
        }
