"""Unit tests for Day 6 DataPilotState, TelemetryTracker, and LLMClient."""

import operator
from typing import get_type_hints

import pytest
from pydantic import BaseModel
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from agents.llm_client import LLMClient, LLMClientError
from agents.state import DataPilotState, TaskStep
from agents.telemetry import TelemetryTracker
from backend.app.db.models import AgentExecutionLog, AnalysisJob, Base, DatasetMetadata


class SamplePlanSchema(BaseModel):
    """Test Pydantic schema for structured LLM output."""

    summary: str
    requires_ml: bool


def test_datapilot_state_list_reducers():
    """Verify append-only state fields use Annotated[..., operator.add]."""
    hints = get_type_hints(DataPilotState, include_extras=True)
    for field_name in ("charts", "validation_errors", "telemetry_logs"):
        meta = getattr(hints[field_name], "__metadata__", ())
        assert operator.add in meta

    step = TaskStep(step_id=1, agent_name="manager", description="Plan tasks")
    assert step.status == "pending"


def test_telemetry_tracker_cost_and_db_persistence():
    """Verify cost estimation and SQLAlchemy AgentExecutionLog persistence."""
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, future=True)

    with Session() as db:
        ds = DatasetMetadata(
            id="ds-1",
            filename="sales.csv",
            storage_path="data/uploads/ds-1/raw_dataset.csv",
            row_count=10,
            column_count=2,
            schema_json={},
        )
        job = AnalysisJob(id="job-1", dataset_id="ds-1", status="RUNNING", user_prompt="Analyze")
        db.add_all([ds, job])
        db.commit()

        tracker = TelemetryTracker(db_session=db)
        entry = tracker.record(
            job_id="job-1",
            agent_name="manager_agent",
            model_name="gpt-4o-mini",
            prompt_tokens=1000,
            completion_tokens=500,
            latency_ms=250,
        )

        assert entry.total_tokens == 1500
        assert entry.estimated_cost_usd == pytest.approx(0.00045, rel=1e-5)

        saved_logs = db.query(AgentExecutionLog).filter_by(job_id="job-1").all()
        assert len(saved_logs) == 1
        assert saved_logs[0].token_count == 1500
        assert saved_logs[0].agent_name == "manager_agent"


def test_llm_client_structured_output_and_retry():
    """Verify LLMClient parses structured output, retries transient errors, and logs telemetry."""
    attempts = {"count": 0}

    def flaky_mock(prompt: str, system_prompt: str, schema):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TimeoutError("Transient API timeout")
        return ({"summary": "Forecast revenue", "requires_ml": True}, 200, 50)

    client = LLMClient(model_name="gpt-4o-mini", max_retries=2, mock_responder=flaky_mock)
    parsed, telemetry = client.generate_structured(
        prompt="Predict next month revenue",
        schema=SamplePlanSchema,
        agent_name="manager_agent",
        job_id="job-42",
    )

    assert attempts["count"] == 2
    assert parsed.requires_ml is True
    assert telemetry.total_tokens == 250
    assert telemetry.status == "SUCCESS"


def test_llm_client_exhausted_retries_raises_error():
    """Verify LLMClient raises LLMClientError after exhausting max_retries."""

    def always_fail(prompt: str, system_prompt: str, schema):
        raise RuntimeError("Upstream 503")

    client = LLMClient(model_name="gpt-4o-mini", max_retries=1, mock_responder=always_fail)
    with pytest.raises(LLMClientError, match="failed for analyst_agent"):
        client.generate_text(prompt="Run analysis", agent_name="analyst_agent", job_id="job-99")


def test_llm_client_openrouter_missing_key_raises_error(monkeypatch):
    """Verify LLMClient raises LLMClientError when provider is openrouter and key is missing."""
    from backend.app.core.config import settings

    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", None)
    client = LLMClient(provider="openrouter", model_name="openai/gpt-4o-mini")
    with pytest.raises(LLMClientError, match="OPENROUTER_API_KEY is not configured"):
        client.generate_text(prompt="Hello", agent_name="manager_agent", job_id="job-1")


def test_llm_client_openrouter_uses_openrouter_base_url(monkeypatch):
    """Verify openrouter provider and sk-or- keys route ChatOpenAI to OpenRouter."""
    import sys
    from types import ModuleType, SimpleNamespace
    from backend.app.core.config import settings

    captured = {}

    class DummyChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def invoke(self, messages):
            return SimpleNamespace(content="ok", usage_metadata={"input_tokens": 5, "output_tokens": 2})

    dummy_module = ModuleType("langchain_openai")
    dummy_module.ChatOpenAI = DummyChatOpenAI
    monkeypatch.setitem(sys.modules, "langchain_openai", dummy_module)
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "sk-or-v1-test-key")

    client = LLMClient(provider="openrouter", model_name="openai/gpt-4o-mini")
    text, _ = client.generate_text(prompt="Hi", agent_name="manager_agent", job_id="job-2")
    assert text == "ok"
    assert captured["api_key"] == "sk-or-v1-test-key"
    assert captured["base_url"] == "https://openrouter.ai/api/v1"

    captured.clear()
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "sk-or-v1-via-openai-var")
    client_auto = LLMClient(provider="openai", model_name="openai/gpt-4o-mini")
    text_auto, _ = client_auto.generate_text(prompt="Hi", agent_name="manager_agent", job_id="job-3")
    assert text_auto == "ok"
    assert captured["api_key"] == "sk-or-v1-via-openai-var"
    assert captured["base_url"] == "https://openrouter.ai/api/v1"


def test_llm_client_openai_structured_output_uses_function_calling(monkeypatch):
    """Verify openai/openrouter structured output uses function_calling to support Dict[str, Any] schemas."""
    import sys
    from types import ModuleType, SimpleNamespace
    from backend.app.core.config import settings
    from backend.app.schemas.cleaning import CleaningConfig

    captured_structured = {}

    class DummyStructuredLLM:
        def invoke(self, messages):
            return {
                "parsed": CleaningConfig(constant_fill_values={"city": "Unknown"}),
                "raw": SimpleNamespace(usage_metadata={"input_tokens": 10, "output_tokens": 5}),
                "parsing_error": None,
            }

    class DummyChatOpenAI:
        def __init__(self, **kwargs):
            pass

        def with_structured_output(self, schema, **kwargs):
            captured_structured["schema"] = schema
            captured_structured["kwargs"] = kwargs
            return DummyStructuredLLM()

    dummy_module = ModuleType("langchain_openai")
    dummy_module.ChatOpenAI = DummyChatOpenAI
    monkeypatch.setitem(sys.modules, "langchain_openai", dummy_module)
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "sk-or-v1-test-key")

    client = LLMClient(provider="openrouter", model_name="openai/gpt-4o-mini")
    result, _ = client.generate_structured(
        prompt="Clean data",
        schema=CleaningConfig,
        agent_name="data_analyst_cleaning",
        job_id="job-4",
    )
    assert isinstance(result, CleaningConfig)
    assert result.constant_fill_values == {"city": "Unknown"}
    assert captured_structured["schema"] is CleaningConfig
    assert captured_structured["kwargs"]["method"] == "function_calling"
    assert captured_structured["kwargs"]["include_raw"] is True
