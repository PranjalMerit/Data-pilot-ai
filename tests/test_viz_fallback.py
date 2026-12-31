"""Tests for VisualizationAgent deterministic Plotly fallback on LLM failure."""

from unittest.mock import MagicMock

from agents.llm_client import LLMClientError
from agents.viz_agent import VisualizationAgent


def test_viz_agent_falls_back_to_deterministic_charts_on_llm_error():
    """If LLMClient raises LLMClientError, VisualizationAgent should emit valid fallback charts."""
    mock_llm = MagicMock()
    mock_llm.generate_structured.side_effect = LLMClientError("400 Provider returned error")

    agent = VisualizationAgent(llm_client=mock_llm)
    result = agent.run(
        {
            "job_id": "viz-fallback-test",
            "user_prompt": "Forecast sales",
            "analysis_results": {
                "key_metrics": {"total_revenue": 12500.0},
                "grouped_tables": {},
            },
            "ml_results": {
                "task_type": "forecasting",
                "model_name": "ridge",
                "target_column": "revenue",
                "metrics": {"r2": 0.91},
                "feature_importances": [{"feature": "lag_1", "importance": 0.85}],
                "predictions": [
                    {"label": "2024-01", "actual": 100.0, "predicted": 98.0},
                    {"label": "2024-02", "actual": 120.0, "predicted": 118.0},
                ],
            },
        }
    )

    assert result["current_step"] == "visualization_completed"
    assert len(result["charts"]) == 2
    assert result["charts"][0]["chart_id"] == "ml_predictions_fallback"
    assert result["charts"][1]["chart_id"] == "ml_feature_importance_fallback"
