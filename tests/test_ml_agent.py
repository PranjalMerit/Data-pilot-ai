"""Unit tests for Day 9 MLRunner and MLAgent."""

from pathlib import Path

import numpy as np
import pandas as pd

from agents.llm_client import LLMClient
from agents.ml_agent import MLAgent, MLModelSelection
from agents.state import DataPilotState


def test_ml_agent_forecasting_chronological_split(tmp_path: Path):
    """Forecasting achieves R2 > 0.70 on a clean linear trend with chronological split."""
    dates = pd.date_range("2024-01-01", periods=36, freq="MS")
    revenues = [1000.0 + i * 150.0 + (i % 3) * 10.0 for i in range(36)]
    df = pd.DataFrame({"order_date": dates, "revenue": revenues})
    parquet_path = tmp_path / "cleaned_dataset.parquet"
    df.to_parquet(parquet_path, index=False)

    def mock_select(prompt, system_prompt, schema):
        assert schema is MLModelSelection
        return (
            {
                "model_choice": "ridge",
                "target_column": "revenue",
                "feature_columns": ["order_date"],
                "date_column": "order_date",
            },
            150,
            40,
        )

    agent = MLAgent(llm_client=LLMClient(mock_responder=mock_select))
    state: DataPilotState = {
        "job_id": "job-ml-fcst",
        "user_prompt": "Predict next month revenue",
        "cleaned_dataset_path": str(parquet_path),
        "dataset_path": str(parquet_path),
        "execution_plan": {
            "ml_task_type": "forecasting",
            "target_column": "revenue",
            "feature_columns": ["order_date"],
        },
    }

    update = agent.run(state)
    res = update["ml_results"]

    assert res["task_type"] == "forecasting"
    assert res["metrics"]["r2"] > 0.70
    assert res["next_period_forecast"] is not None
    assert res["next_period_forecast"] > revenues[-2]
    assert len(res["predictions"]) > 0
    # Verify chronological order of test predictions
    labels = [p["label"] for p in res["predictions"]]
    assert labels == sorted(labels)


def test_ml_agent_classification_and_feature_importances(tmp_path: Path):
    """Classification returns accuracy, f1_weighted, roc_auc, and feature importances."""
    rng = np.random.default_rng(42)
    n = 120
    spend = rng.normal(500, 150, n)
    freq = rng.integers(1, 20, n)
    region = rng.choice(["North", "South", "East"], n)
    churn = ((spend < 480) & (freq < 10)).astype(int)

    df = pd.DataFrame({"spend": spend, "frequency": freq, "region": region, "churn": churn})
    parquet_path = tmp_path / "churn.parquet"
    df.to_parquet(parquet_path, index=False)

    def mock_select(prompt, system_prompt, schema):
        return (
            {
                "model_choice": "random_forest",
                "target_column": "churn",
                "feature_columns": ["spend", "frequency", "region"],
            },
            140,
            40,
        )

    agent = MLAgent(llm_client=LLMClient(mock_responder=mock_select))
    state: DataPilotState = {
        "job_id": "job-ml-cls",
        "user_prompt": "Predict customer churn",
        "cleaned_dataset_path": str(parquet_path),
        "dataset_path": str(parquet_path),
        "execution_plan": {
            "ml_task_type": "classification",
            "target_column": "churn",
            "feature_columns": ["spend", "frequency", "region"],
        },
    }

    update = agent.run(state)
    res = update["ml_results"]

    assert res["task_type"] == "classification"
    assert res["metrics"]["accuracy"] >= 0.75
    assert "f1_weighted" in res["metrics"]
    assert "roc_auc" in res["metrics"]
    assert len(res["feature_importances"]) > 0
