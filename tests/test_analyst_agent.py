"""Unit tests for Day 8 DataAnalystAgent."""

from pathlib import Path

import pandas as pd
import pytest

from agents.analyst_agent import DataAnalystAgent, DataAnalystAgentError, GeneratedAnalysisCode
from agents.llm_client import LLMClient
from agents.state import DataPilotState
from backend.app.schemas.cleaning import CleaningConfig


@pytest.fixture()
def sample_sales_csv(tmp_path: Path) -> str:
    """Create a sample sales CSV with a duplicate row and missing value."""
    df = pd.DataFrame(
        {
            "product": ["Widget A", "Widget A", "Widget B", "Widget C"],
            "revenue": [100.0, 100.0, 250.0, None],
        }
    )
    csv_path = tmp_path / "raw_dataset.csv"
    df.to_csv(csv_path, index=False)
    return str(csv_path)


def test_analyst_agent_cleans_and_aggregates_revenue(sample_sales_csv: str, tmp_path: Path):
    """DataAnalystAgent cleans data to Parquet and computes grouped revenue via sandbox."""

    def mock_llm(prompt, system_prompt, schema):
        if schema is CleaningConfig:
            return (
                {
                    "drop_duplicates": True,
                    "missing_strategies": {"revenue": "median"},
                },
                150,
                50,
            )
        if schema is GeneratedAnalysisCode:
            code = """
by_prod = df.groupby("product")["revenue"].sum().to_dict()
result["key_metrics"] = {"total_revenue": float(df["revenue"].sum())}
result["grouped_tables"] = {"revenue_by_product": by_prod}
result["anomalies_detected"] = []
"""
            return ({"python_code": code, "rationale": "Aggregate revenue by product"}, 200, 80)
        raise AssertionError(f"Unexpected schema: {schema}")

    agent = DataAnalystAgent(llm_client=LLMClient(mock_responder=mock_llm))
    state: DataPilotState = {
        "job_id": "job-analyst-1",
        "user_prompt": "Analyze revenue by product",
        "dataset_path": sample_sales_csv,
        "eda_report": {"row_count": 4, "numeric_columns": [{"column": "revenue"}], "categorical_columns": [{"column": "product"}]},
        "execution_plan": {"requires_cleaning": True},
    }

    update = agent.run(state)

    cleaned_path = Path(update["cleaned_dataset_path"])
    assert cleaned_path.exists()
    assert cleaned_path.name == "cleaned_dataset.parquet"

    findings = update["analysis_results"]
    assert findings["cleaning_summary"]["duplicates_removed"] == 1
    assert findings["cleaning_summary"]["rows_after"] == 3
    # Median of [100.0, 250.0] is 175.0 -> total = 100 + 250 + 175 = 525.0
    assert findings["key_metrics"]["total_revenue"] == 525.0
    assert findings["grouped_tables"]["revenue_by_product"]["Widget B"] == 250.0
    assert len(update["telemetry_logs"]) == 2


def test_analyst_agent_retries_and_recovers_from_key_error(sample_sales_csv: str):
    """DataAnalystAgent feeds KeyError traceback back to LLM and succeeds on retry."""
    code_attempts = {"n": 0}

    def mock_flaky_code(prompt, system_prompt, schema):
        if schema is CleaningConfig:
            return ({"drop_duplicates": True}, 100, 30)
        code_attempts["n"] += 1
        if code_attempts["n"] == 1:
            return ({"python_code": "result['key_metrics'] = {'x': float(df['wrong_col'].sum())}"}, 100, 40)
        assert "KeyError" in prompt
        return ({"python_code": "result['key_metrics'] = {'row_count': int(len(df))}"}, 120, 45)

    agent = DataAnalystAgent(llm_client=LLMClient(mock_responder=mock_flaky_code), max_code_retries=2)
    state: DataPilotState = {
        "job_id": "job-analyst-retry",
        "user_prompt": "Count rows",
        "dataset_path": sample_sales_csv,
        "eda_report": {"row_count": 4},
        "execution_plan": {"requires_cleaning": False},
    }

    update = agent.run(state)
    assert code_attempts["n"] == 2
    assert update["analysis_results"]["key_metrics"]["row_count"] == 4


def test_analyst_agent_raises_on_persistent_security_violation(sample_sales_csv: str):
    """Persistent SecurityViolationError exhausts retries and raises DataAnalystAgentError."""

    def mock_malicious(prompt, system_prompt, schema):
        return ({"python_code": "import os\nresult['x'] = os.getcwd()"}, 100, 20)

    agent = DataAnalystAgent(llm_client=LLMClient(mock_responder=mock_malicious), max_code_retries=1)
    state: DataPilotState = {
        "job_id": "job-analyst-sec",
        "user_prompt": "Read host env",
        "dataset_path": sample_sales_csv,
        "eda_report": {"row_count": 4},
        "execution_plan": {"requires_cleaning": False},
    }

    with pytest.raises(DataAnalystAgentError, match="Forbidden import 'os'"):
        agent.run(state)
