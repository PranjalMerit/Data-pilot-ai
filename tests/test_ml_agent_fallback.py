"""Tests for MLAgent datetime detection and graceful regression fallback."""

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from agents.ml_agent import MLAgent, MLModelSelection


def _mock_llm(selection: MLModelSelection) -> MagicMock:
    mock_telemetry = MagicMock()
    mock_telemetry.model_dump.return_value = {
        "agent_name": "ml_agent",
        "model": "test",
        "token_count": 10,
        "latency_ms": 5,
    }
    mock = MagicMock()
    mock.generate_structured.return_value = (selection, mock_telemetry)
    return mock


def test_ml_agent_forecasting_detects_string_date_column(tmp_path: Path):
    """Forecasting should detect string-formatted date columns even if date_column is omitted."""
    df = pd.DataFrame(
        {
            "period": pd.date_range("2024-01-01", periods=12, freq="MS").astype(str),
            "revenue": [100 + i * 10 for i in range(12)],
            "units": [10 + i for i in range(12)],
        }
    )
    csv_path = tmp_path / "sales_dates.csv"
    df.to_csv(csv_path, index=False)

    agent = MLAgent(
        llm_client=_mock_llm(
            MLModelSelection(
                model_choice="ridge",
                target_column="revenue",
                feature_columns=["units"],
                date_column=None,
            )
        )
    )
    result = agent.run(
        {
            "job_id": "test-job-1",
            "user_prompt": "Forecast revenue",
            "dataset_path": str(csv_path),
            "execution_plan": {"ml_task_type": "forecasting", "target_column": "revenue"},
        }
    )
    assert result["current_step"] == "ml_completed"
    assert result["ml_results"]["task_type"] == "forecasting"


def test_ml_agent_forecasting_falls_back_to_regression_without_dates(tmp_path: Path):
    """Forecasting without any datetime column should fall back to regression instead of crashing."""
    df = pd.DataFrame(
        {
            "price": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            "discount": [0.1, 0.2, 0.1, 0.0, 0.15, 0.2, 0.05, 0.1],
            "sales": [100.0, 180.0, 250.0, 320.0, 410.0, 490.0, 560.0, 640.0],
        }
    )
    csv_path = tmp_path / "no_dates.csv"
    df.to_csv(csv_path, index=False)

    agent = MLAgent(
        llm_client=_mock_llm(
            MLModelSelection(
                model_choice="ridge",
                target_column="sales",
                feature_columns=["price", "discount"],
                date_column=None,
            )
        )
    )
    result = agent.run(
        {
            "job_id": "test-job-2",
            "user_prompt": "Forecast sales",
            "dataset_path": str(csv_path),
            "execution_plan": {"ml_task_type": "forecasting", "target_column": "sales"},
        }
    )
    assert result["current_step"] == "ml_completed"
    assert result["ml_results"]["task_type"] == "regression"
