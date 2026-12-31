"""Unit tests for Day 10 VisualizationAgent and ReportAgent."""

import json

import plotly.io as pio
import pytest

from agents.llm_client import LLMClient
from agents.report_agent import ExecutiveReport, ReportAgent
from agents.state import DataPilotState
from agents.viz_agent import (
    ChartBatchOutput,
    ChartValidationError,
    PlotlySchemaValidator,
    VisualizationAgent,
)


def test_plotly_schema_validator_rejects_empty_and_broken_figures():
    """PlotlySchemaValidator rejects missing traces, empty arrays, and missing title."""
    with pytest.raises(ChartValidationError, match="non-empty list"):
        PlotlySchemaValidator.validate({"data": [], "layout": {"title": "Test"}})

    with pytest.raises(ChartValidationError, match="no data values"):
        PlotlySchemaValidator.validate({"data": [{"type": "bar", "x": [], "y": []}], "layout": {"title": "Test"}})

    with pytest.raises(ChartValidationError, match="title"):
        PlotlySchemaValidator.validate({"data": [{"type": "bar", "x": ["A"], "y": [10]}], "layout": {}})


def test_visualization_agent_generates_valid_plotly_json():
    """VisualizationAgent outputs Plotly JSON that parses via plotly.io.from_json."""

    def mock_viz(prompt, system_prompt, schema):
        assert schema is ChartBatchOutput
        return (
            {
                "charts": [
                    {
                        "chart_id": "rev_by_product",
                        "title": "Revenue by Product",
                        "chart_type": "bar",
                        "caption": "Widget B leads total revenue at 250.0.",
                        "plotly_figure": {
                            "data": [
                                {
                                    "type": "bar",
                                    "x": ["Widget A", "Widget B", "Widget C"],
                                    "y": [100.0, 250.0, 175.0],
                                    "name": "Revenue",
                                }
                            ],
                            "layout": {
                                "title": {"text": "Revenue by Product"},
                                "xaxis": {"title": "Product"},
                                "yaxis": {"title": "Revenue ($)"},
                            },
                        },
                    }
                ]
            },
            180,
            110,
        )

    agent = VisualizationAgent(llm_client=LLMClient(mock_responder=mock_viz))
    state: DataPilotState = {
        "job_id": "job-viz-1",
        "user_prompt": "Plot revenue by product",
        "analysis_results": {
            "key_metrics": {"total_revenue": 525.0},
            "grouped_tables": {"revenue_by_product": {"Widget A": 100.0, "Widget B": 250.0, "Widget C": 175.0}},
        },
        "ml_results": None,
    }

    update = agent.run(state)
    assert len(update["charts"]) == 1
    fig_dict = update["charts"][0]["plotly_figure"]
    fig = pio.from_json(json.dumps(fig_dict))
    assert fig.data[0].x == ("Widget A", "Widget B", "Widget C")


def test_report_agent_generates_grounded_markdown_report():
    """ReportAgent synthesizes state into ExecutiveReport Markdown with required sections."""
    md = (
        "# Executive Sales Analysis Report\n\n"
        "## Executive Summary\nTotal revenue across 3 products reached $525.00.\n\n"
        "## Key Insights\n- Widget B generated $250.00 (top performer).\n\n"
        "## Methodology\nCleaned duplicates and aggregated via sandboxed Pandas.\n\n"
        "## Recommendations\n- Expand inventory for Widget B."
    )

    def mock_report(prompt, system_prompt, schema):
        assert schema is ExecutiveReport
        return (
            {
                "title": "Executive Sales Analysis Report",
                "executive_summary": "Total revenue reached $525.00.",
                "key_insights": ["Widget B generated $250.00."],
                "methodology": "Cleaned duplicates and aggregated via sandboxed Pandas.",
                "model_performance_summary": None,
                "recommendations": ["Expand inventory for Widget B."],
                "markdown_report": md,
            },
            220,
            140,
        )

    agent = ReportAgent(llm_client=LLMClient(mock_responder=mock_report))
    state: DataPilotState = {
        "job_id": "job-rep-1",
        "user_prompt": "Summarize sales",
        "eda_report": {"row_count": 3},
        "analysis_results": {"key_metrics": {"total_revenue": 525.0}},
        "charts": [{"chart_id": "rev_by_product", "title": "Revenue by Product", "caption": "Top products"}],
    }

    update = agent.run(state)
    assert "# Executive Sales Analysis Report" in update["final_report_md"]
    assert "## Recommendations" in update["final_report_md"]
    assert update["current_step"] == "report_completed"
