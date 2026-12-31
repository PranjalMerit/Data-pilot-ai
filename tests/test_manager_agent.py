"""Unit tests for Day 7 ManagerAgent."""

import pytest

from agents.llm_client import LLMClient
from agents.manager_agent import MLTaskType, ManagerAgent, PlanValidationError
from agents.state import DataPilotState


SAMPLE_EDA_REPORT = {
    "row_count": 1000,
    "column_count": 4,
    "numeric_columns": [{"column": "revenue"}, {"column": "units"}],
    "categorical_columns": [{"column": "product"}, {"column": "region"}],
    "datetime_columns": [{"column": "order_date"}],
    "data_quality": {
        "duplicate_row_count": 5,
        "missing_counts": {"revenue": 0, "units": 2, "product": 0, "region": 10, "order_date": 0},
        "missing_percentages": {"revenue": 0.0, "units": 0.2, "product": 0.0, "region": 1.0, "order_date": 0.0},
    },
}


def test_manager_descriptive_summary_skips_ml():
    """Descriptive query ('Show top 5 products') must set requires_ml=False."""

    def mock_descriptive(prompt, system_prompt, schema):
        return (
            {
                "intent_summary": "Identify top 5 products by revenue.",
                "requires_cleaning": True,
                "requires_ml": False,
                "ml_task_type": "none",
                "target_column": None,
                "feature_columns": [],
                "requires_visualization": True,
                "requires_report": True,
                "human_approval_required": False,
                "steps": [
                    {"step_id": 1, "agent_name": "data_analyst", "description": "Aggregate top 5 products"},
                    {"step_id": 2, "agent_name": "visualizer", "description": "Plot bar chart"},
                ],
            },
            180,
            70,
        )

    agent = ManagerAgent(llm_client=LLMClient(mock_responder=mock_descriptive))
    state: DataPilotState = {
        "job_id": "job-desc",
        "user_prompt": "Show top 5 products",
        "eda_report": SAMPLE_EDA_REPORT,
    }

    update = agent.plan_tasks(state)
    plan = update["execution_plan"]
    assert plan["requires_ml"] is False
    assert plan["ml_task_type"] == MLTaskType.NONE.value
    assert update["human_approval_required"] is False
    assert len(update["telemetry_logs"]) == 1


def test_manager_forecasting_requires_ml_and_hitl():
    """Forecasting query ('Predict next month revenue') enables ML and HITL approval."""

    def mock_forecast(prompt, system_prompt, schema):
        return (
            {
                "intent_summary": "Analyze trends and forecast next month revenue.",
                "requires_cleaning": True,
                "requires_ml": True,
                "ml_task_type": "forecasting",
                "target_column": "revenue",
                "feature_columns": ["order_date", "units"],
                "requires_visualization": True,
                "requires_report": True,
                "human_approval_required": True,
                "steps": [
                    {"step_id": 1, "agent_name": "data_analyst", "description": "Clean and aggregate monthly sales"},
                    {"step_id": 2, "agent_name": "ml_engineer", "description": "Train forecasting model"},
                ],
            },
            210,
            90,
        )

    agent = ManagerAgent(llm_client=LLMClient(mock_responder=mock_forecast))
    state: DataPilotState = {
        "job_id": "job-fcst",
        "user_prompt": "Predict next month's revenue",
        "eda_report": SAMPLE_EDA_REPORT,
    }

    update = agent.plan_tasks(state)
    plan = update["execution_plan"]
    assert plan["requires_ml"] is True
    assert plan["ml_task_type"] == MLTaskType.FORECASTING.value
    assert plan["target_column"] == "revenue"
    assert update["human_approval_required"] is True


def test_manager_rejects_hallucinated_column():
    """ExecutionPlan referencing a non-existent column must raise PlanValidationError."""

    def mock_bad_col(prompt, system_prompt, schema):
        return (
            {
                "intent_summary": "Predict nonexistent_profit.",
                "requires_cleaning": False,
                "requires_ml": True,
                "ml_task_type": "regression",
                "target_column": "nonexistent_profit",
                "feature_columns": ["units"],
                "requires_visualization": False,
                "requires_report": True,
                "human_approval_required": True,
                "steps": [],
            },
            150,
            60,
        )

    agent = ManagerAgent(llm_client=LLMClient(mock_responder=mock_bad_col))
    state: DataPilotState = {
        "job_id": "job-bad",
        "user_prompt": "Predict profit",
        "eda_report": SAMPLE_EDA_REPORT,
    }

    with pytest.raises(PlanValidationError, match="nonexistent_profit"):
        agent.plan_tasks(state)


def test_manager_compile_final_response():
    """compile_final_response sets completed or completed_with_warnings based on errors."""
    agent = ManagerAgent(llm_client=LLMClient())
    assert agent.compile_final_response({"validation_errors": []})["current_step"] == "completed"
    assert (
        agent.compile_final_response({"validation_errors": ["Chart 1 empty"]})["current_step"]
        == "completed_with_warnings"
    )
