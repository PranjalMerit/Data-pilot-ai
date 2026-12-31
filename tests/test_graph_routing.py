"""Graph topology, conditional routing, and handoff contract tests for Day 11."""

import pytest

from agents.graph import HandoffContractError, build_datapilot_graph, run_datapilot_workflow
from agents.state import DataPilotState


class _StubManager:
    def __init__(self, requires_ml: bool = True, requires_viz: bool = True, requires_report: bool = True):
        self.requires_ml = requires_ml
        self.requires_viz = requires_viz
        self.requires_report = requires_report

    def plan_tasks(self, state: DataPilotState):
        return {
            "execution_plan": {
                "intent_summary": "Stub plan",
                "requires_cleaning": True,
                "requires_ml": self.requires_ml,
                "ml_task_type": "forecasting" if self.requires_ml else "none",
                "requires_visualization": self.requires_viz,
                "requires_report": self.requires_report,
            },
            "current_step": "manager_planned",
            "telemetry_logs": [{"agent_name": "manager_agent"}],
        }

    def compile_final_response(self, state: DataPilotState):
        return {"current_step": "completed"}


class _StubAnalyst:
    def run(self, state: DataPilotState):
        return {
            "cleaned_dataset_path": "cleaned.parquet",
            "analysis_results": {"key_metrics": {"total": 100.0}},
            "current_step": "data_analyst_completed",
            "telemetry_logs": [{"agent_name": "data_analyst"}],
        }


class _StubML:
    def run(self, state: DataPilotState):
        return {
            "ml_results": {"task_type": "forecasting", "metrics": {"r2": 0.91}},
            "current_step": "ml_completed",
            "telemetry_logs": [{"agent_name": "ml_agent"}],
        }


class _StubViz:
    def run(self, state: DataPilotState):
        return {
            "charts": [
                {
                    "chart_id": "c1",
                    "title": "Sales Trend",
                    "plotly_figure": {
                        "data": [{"type": "bar", "x": ["Q1", "Q2"], "y": [100, 150]}],
                        "layout": {"title": "Sales Trend"},
                    },
                }
            ],
            "current_step": "visualization_completed",
            "telemetry_logs": [{"agent_name": "visualization_agent"}],
        }


class _StubReport:
    def run(self, state: DataPilotState):
        return {
            "final_report_md": "# Executive Report\nSales analysis completed successfully.",
            "current_step": "report_completed",
            "telemetry_logs": [{"agent_name": "report_agent"}],
        }


def test_full_pipeline_routing():
    """Full pipeline traverses manager -> analyst -> ml -> viz -> reporter -> finalize."""
    graph = build_datapilot_graph(
        manager_agent=_StubManager(requires_ml=True, requires_viz=True, requires_report=True),
        analyst_agent=_StubAnalyst(),
        ml_agent=_StubML(),
        viz_agent=_StubViz(),
        report_agent=_StubReport(),
    )
    final_state = run_datapilot_workflow(
        {
            "job_id": "job-full",
            "user_prompt": "Forecast sales",
            "dataset_path": "raw.csv",
            "eda_report": {"row_count": 10},
        },
        compiled_graph=graph,
    )

    assert final_state["current_step"] == "completed"
    assert final_state["ml_results"]["metrics"]["r2"] == 0.91
    assert len(final_state["charts"]) == 1
    assert final_state["final_report_md"] == "# Executive Report\nSales analysis completed successfully."
    assert len(final_state["telemetry_logs"]) == 5


def test_lightweight_pipeline_skips_ml():
    """Descriptive request skips ml_engineer while running analyst, viz, and reporter."""
    graph = build_datapilot_graph(
        manager_agent=_StubManager(requires_ml=False, requires_viz=True, requires_report=True),
        analyst_agent=_StubAnalyst(),
        ml_agent=_StubML(),
        viz_agent=_StubViz(),
        report_agent=_StubReport(),
    )
    final_state = run_datapilot_workflow(
        {
            "job_id": "job-lite",
            "user_prompt": "Show top products",
            "dataset_path": "raw.csv",
            "eda_report": {"row_count": 10},
        },
        compiled_graph=graph,
    )

    assert final_state["current_step"] == "completed"
    assert final_state.get("ml_results") is None
    assert len(final_state["charts"]) == 1
    assert len(final_state["telemetry_logs"]) == 4


def test_minimal_pipeline_skips_ml_and_viz():
    """Summary-only request skips both ml_engineer and visualizer."""
    graph = build_datapilot_graph(
        manager_agent=_StubManager(requires_ml=False, requires_viz=False, requires_report=True),
        analyst_agent=_StubAnalyst(),
        ml_agent=_StubML(),
        viz_agent=_StubViz(),
        report_agent=_StubReport(),
    )
    final_state = run_datapilot_workflow(
        {
            "job_id": "job-min",
            "user_prompt": "Summary only",
            "dataset_path": "raw.csv",
            "eda_report": {"row_count": 10},
        },
        compiled_graph=graph,
    )

    assert final_state["current_step"] == "completed"
    assert final_state.get("ml_results") is None
    assert final_state.get("charts", []) == []
    assert len(final_state["telemetry_logs"]) == 3


def test_handoff_contract_violation_raises_error():
    """Missing required eda_report at manager_plan triggers HandoffContractError."""
    graph = build_datapilot_graph(
        manager_agent=_StubManager(),
        analyst_agent=_StubAnalyst(),
        ml_agent=_StubML(),
        viz_agent=_StubViz(),
        report_agent=_StubReport(),
    )
    with pytest.raises(HandoffContractError, match="eda_report"):
        run_datapilot_workflow(
            {"job_id": "job-bad", "user_prompt": "Analyze", "dataset_path": "raw.csv"},
            compiled_graph=graph,
        )


def test_mermaid_graph_topology():
    """Verify compiled LangGraph draws Mermaid diagram containing all expected nodes."""
    graph = build_datapilot_graph(
        manager_agent=_StubManager(),
        analyst_agent=_StubAnalyst(),
        ml_agent=_StubML(),
        viz_agent=_StubViz(),
        report_agent=_StubReport(),
    )
    mermaid = graph.get_graph().draw_mermaid()
    for node in ("manager_plan", "data_analyst", "ml_engineer", "visualizer", "reporter", "manager_finalize"):
        assert node in mermaid
