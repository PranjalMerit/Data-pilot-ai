"""Fault-injection and bounded self-correction tests for Day 12."""

import math

from agents.graph import build_datapilot_graph, run_datapilot_workflow
from agents.state import DataPilotState
from agents.validators import (
    validate_analysis_output,
    validate_charts,
    validate_ml_output,
    validate_report,
)


def test_validators_catch_invalid_outputs():
    """Verify all 4 deterministic validators detect malformed or empty outputs."""
    assert len(validate_analysis_output({"analysis_results": None})) == 1
    assert len(validate_ml_output({"ml_results": {"metrics": {"rmse": math.nan}}})) == 1
    assert len(validate_charts({"charts": [{"plotly_figure": {"data": [], "layout": {}}}]})) == 1
    assert len(validate_report({"final_report_md": "too short"})) == 1


class _StubManager:
    def plan_tasks(self, state: DataPilotState):
        return {
            "execution_plan": {
                "requires_cleaning": False,
                "requires_ml": False,
                "requires_visualization": True,
                "requires_report": True,
            },
            "current_step": "manager_planned",
        }

    def compile_final_response(self, state: DataPilotState):
        errors = state.get("validation_errors") or []
        return {"current_step": "completed_with_warnings" if errors else "completed"}


class _StubAnalyst:
    def run(self, state: DataPilotState):
        return {
            "cleaned_dataset_path": "cleaned.parquet",
            "analysis_results": {"key_metrics": {"total": 500.0}},
            "current_step": "data_analyst_completed",
        }


class _StubML:
    def run(self, state: DataPilotState):
        return {}


class _StubReport:
    def run(self, state: DataPilotState):
        return {
            "final_report_md": "# Executive Summary\nAll metrics validated cleanly.",
            "current_step": "report_completed",
        }


def test_fault_injection_self_corrects_on_retry_1():
    """Broken Plotly JSON on attempt 1 triggers 1 retry and succeeds on attempt 2."""
    attempts = {"count": 0}

    class _FlakyViz:
        def run(self, state: DataPilotState):
            attempts["count"] += 1
            if attempts["count"] == 1:
                return {
                    "charts": [{"chart_id": "bad", "plotly_figure": {"data": [], "layout": {}}}],
                    "current_step": "visualization_completed",
                }
            return {
                "charts": [
                    {
                        "chart_id": "good",
                        "plotly_figure": {
                            "data": [{"type": "bar", "x": ["A"], "y": [100]}],
                            "layout": {"title": "Fixed Chart"},
                        },
                    }
                ],
                "current_step": "visualization_completed",
            }

    graph = build_datapilot_graph(
        manager_agent=_StubManager(),
        analyst_agent=_StubAnalyst(),
        ml_agent=_StubML(),
        viz_agent=_FlakyViz(),
        report_agent=_StubReport(),
    )
    final_state = run_datapilot_workflow(
        {
            "job_id": "job-retry-ok",
            "user_prompt": "Plot chart",
            "dataset_path": "raw.csv",
            "eda_report": {"row_count": 10},
            "max_retries": 2,
        },
        compiled_graph=graph,
    )

    assert attempts["count"] == 2
    assert final_state["stage_retries"]["visualizer"] == 1
    assert final_state["current_step"] == "completed_with_warnings"
    assert final_state["final_report_md"].startswith("# Executive Summary")


def test_persistent_invalid_output_terminates_gracefully_at_max_retries():
    """Persistent broken output terminates at error_fallback after max_retries=2."""
    attempts = {"count": 0}

    class _BrokenViz:
        def run(self, state: DataPilotState):
            attempts["count"] += 1
            return {
                "charts": [{"chart_id": "bad", "plotly_figure": {"data": [], "layout": {}}}],
            }

    graph = build_datapilot_graph(
        manager_agent=_StubManager(),
        analyst_agent=_StubAnalyst(),
        ml_agent=_StubML(),
        viz_agent=_BrokenViz(),
        report_agent=_StubReport(),
    )
    final_state = run_datapilot_workflow(
        {
            "job_id": "job-retry-fail",
            "user_prompt": "Plot chart",
            "dataset_path": "raw.csv",
            "eda_report": {"row_count": 10},
            "max_retries": 2,
        },
        compiled_graph=graph,
    )

    # Initial attempt + 2 retries = 3 total attempts
    assert attempts["count"] == 3
    assert final_state["current_step"] == "failed_validation"
    assert len(final_state["validation_errors"]) == 3
