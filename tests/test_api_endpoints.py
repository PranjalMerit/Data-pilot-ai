"""FastAPI integration tests for Day 15 REST and SSE endpoints."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from agents.graph import build_datapilot_graph
from agents.state import DataPilotState
from backend.app.api.v1.datasets import get_ingestor
from backend.app.api.v1.jobs import get_orchestrator, get_session_factory
from backend.app.db.models import Base
from backend.app.db.session import get_db
from backend.app.main import app
from backend.app.services.ingestion import DatasetIngestor
from backend.app.services.job_orchestrator import JobOrchestrator


class _StubManager:
    def plan_tasks(self, state: DataPilotState):
        return {
            "execution_plan": {
                "requires_cleaning": False,
                "requires_ml": True,
                "ml_task_type": "forecasting",
                "requires_visualization": True,
                "requires_report": True,
            },
            "human_approval_required": True,
            "current_step": "manager_planned",
        }

    def compile_final_response(self, state: DataPilotState):
        return {"current_step": "completed"}


class _StubAnalyst:
    def run(self, state: DataPilotState):
        return {
            "cleaned_dataset_path": state["dataset_path"],
            "analysis_results": {"key_metrics": {"total_sales": 600.0}},
            "current_step": "data_analyst_completed",
        }


class _StubML:
    def run(self, state: DataPilotState):
        return {
            "ml_results": {"task_type": "forecasting", "metrics": {"r2": 0.95}},
            "current_step": "ml_completed",
        }


class _StubViz:
    def run(self, state: DataPilotState):
        return {
            "charts": [
                {
                    "chart_id": "c1",
                    "title": "Sales",
                    "plotly_figure": {
                        "data": [{"type": "bar", "x": ["Jan", "Feb"], "y": [200, 400]}],
                        "layout": {"title": "Sales"},
                    },
                }
            ],
            "current_step": "visualization_completed",
        }


class _StubReport:
    def run(self, state: DataPilotState):
        return {
            "final_report_md": "# API Benchmark Report\nAll metrics and forecasts completed.",
            "current_step": "report_completed",
        }


@pytest.fixture()
def api_client(tmp_path: Path):
    """Provide a FastAPI TestClient wired to an isolated SQLite DB and stubbed orchestrator."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, future=True)

    ckpt_path = str(tmp_path / "api_ckpt.db")
    orchestrator = JobOrchestrator(
        graph_factory=lambda saver: build_datapilot_graph(
            manager_agent=_StubManager(),
            analyst_agent=_StubAnalyst(),
            ml_agent=_StubML(),
            viz_agent=_StubViz(),
            report_agent=_StubReport(),
            checkpointer=saver,
            interrupt_before=["ml_engineer"],
        ),
        sqlite_checkpoint_path=ckpt_path,
    )
    ingestor = DatasetIngestor(upload_root=tmp_path / "uploads")

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_session_factory] = lambda: TestingSessionLocal
    app.dependency_overrides[get_orchestrator] = lambda: orchestrator
    app.dependency_overrides[get_ingestor] = lambda: ingestor

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


def test_health_and_upload_validation(api_client: TestClient):
    """Verify /health, valid CSV upload (201), and disguised executable rejection (400)."""
    health = api_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    bad_resp = api_client.post(
        "/api/v1/datasets/upload",
        files={"file": ("malware.csv", b"MZ\x90\x00bad_exe", "text/csv")},
    )
    assert bad_resp.status_code == 400

    csv_bytes = b"month,sales\n2025-01,200\n2025-02,400\n"
    ok_resp = api_client.post(
        "/api/v1/datasets/upload",
        files={"file": ("sales.csv", csv_bytes, "text/csv")},
    )
    assert ok_resp.status_code == 201
    body = ok_resp.json()
    assert body["profile"]["row_count"] == 2
    assert body["eda_report"]["column_count"] == 2


def test_full_job_lifecycle_sse_hitl_and_results(api_client: TestClient):
    """Verify start (202), SSE stream (approval_required), approve (200), and results (200)."""
    # Missing dataset -> 404
    missing = api_client.post(
        "/api/v1/jobs/start",
        json={"dataset_id": "nonexistent", "user_prompt": "Analyze"},
    )
    assert missing.status_code == 404

    upload = api_client.post(
        "/api/v1/datasets/upload",
        files={"file": ("sales.csv", b"month,sales\n2025-01,200\n2025-02,400\n", "text/csv")},
    )
    dataset_id = upload.json()["dataset_id"]

    start_resp = api_client.post(
        "/api/v1/jobs/start",
        json={"dataset_id": dataset_id, "user_prompt": "Forecast next month sales"},
    )
    assert start_resp.status_code == 202
    job_id = start_resp.json()["job_id"]

    # SSE stream emits agent updates and terminates at approval_required
    stream_resp = api_client.get(f"/api/v1/jobs/{job_id}/stream")
    assert stream_resp.status_code == 200
    assert "text/event-stream" in stream_resp.headers["content-type"]
    assert "event: approval_required" in stream_resp.text

    # Approve HITL checkpoint
    approve_resp = api_client.post(
        f"/api/v1/jobs/{job_id}/approve",
        json={"approved": True, "feedback": "Looks good"},
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["status"] == "COMPLETED"

    # Fetch final results
    results_resp = api_client.get(f"/api/v1/jobs/{job_id}/results")
    assert results_resp.status_code == 200
    res = results_resp.json()
    assert res["status"] == "COMPLETED"
    assert res["ml_results"]["metrics"]["r2"] == 0.95
    assert len(res["charts"]) == 1
    assert "# API Benchmark Report" in res["final_report_md"]
