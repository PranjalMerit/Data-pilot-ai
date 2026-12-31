"""Integration tests for Day 13 HITL checkpoints, persistence, and resume_workflow."""

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from agents.checkpointer import get_checkpointer
from agents.graph import build_datapilot_graph, resume_workflow, run_datapilot_workflow
from agents.state import DataPilotState
from backend.app.db.models import AnalysisJob, Base, DatasetMetadata


class _StubManager:
    def plan_tasks(self, state: DataPilotState):
        return {
            "execution_plan": {
                "requires_cleaning": True,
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
            "cleaned_dataset_path": "cleaned.parquet",
            "analysis_results": {"key_metrics": {"total_revenue": 1000.0}},
            "current_step": "data_analyst_completed",
        }


class _StubML:
    def __init__(self):
        self.called = False

    def run(self, state: DataPilotState):
        self.called = True
        return {
            "ml_results": {"task_type": "forecasting", "metrics": {"r2": 0.92}},
            "current_step": "ml_completed",
        }


class _StubViz:
    def run(self, state: DataPilotState):
        return {
            "charts": [
                {
                    "chart_id": "forecast_chart",
                    "title": "Forecast",
                    "plotly_figure": {
                        "data": [{"type": "scatter", "x": ["2025-01", "2025-02"], "y": [100, 120]}],
                        "layout": {"title": "Forecast"},
                    },
                }
            ],
            "current_step": "visualization_completed",
        }


class _StubReport:
    def run(self, state: DataPilotState):
        return {
            "final_report_md": "# Executive Report\nForecast completed after HITL approval.",
            "current_step": "report_completed",
        }


def _make_graph(checkpointer, ml_stub=None):
    return build_datapilot_graph(
        manager_agent=_StubManager(),
        analyst_agent=_StubAnalyst(),
        ml_agent=ml_stub or _StubML(),
        viz_agent=_StubViz(),
        report_agent=_StubReport(),
        checkpointer=checkpointer,
        interrupt_before=["ml_engineer"],
    )


def test_hitl_pause_persists_across_restart_and_resumes_on_approval(tmp_path: Path):
    """Graph pauses before ml_engineer, survives simulated restart, and resumes on approval."""
    ckpt_file = str(tmp_path / "checkpoints.db")
    job_id = "job-hitl-approve"
    config = {"configurable": {"thread_id": job_id}}

    # Phase 1: Run until HITL interrupt before ml_engineer
    with get_checkpointer(sqlite_path=ckpt_file) as saver:
        graph_1 = _make_graph(saver)
        paused_state = run_datapilot_workflow(
            {
                "job_id": job_id,
                "user_prompt": "Forecast next month revenue",
                "dataset_path": "raw.csv",
                "eda_report": {"row_count": 50},
            },
            compiled_graph=graph_1,
            config=config,
        )
        snapshot = graph_1.get_state(config)
        assert snapshot.next == ("ml_engineer",)
        assert paused_state.get("ml_results") is None

    # Phase 2: Simulated process restart — new checkpointer & new compiled graph instance
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, future=True)

    with Session() as db, get_checkpointer(sqlite_path=ckpt_file) as saver_restarted:
        db.add(
            DatasetMetadata(
                id="ds-hitl",
                filename="sales.csv",
                storage_path="raw.csv",
                row_count=50,
                column_count=2,
                schema_json={},
            )
        )
        db.add(
            AnalysisJob(
                id=job_id,
                dataset_id="ds-hitl",
                status="PAUSED_FOR_APPROVAL",
                user_prompt="Forecast next month revenue",
            )
        )
        db.commit()

        graph_2 = _make_graph(saver_restarted)
        final_state = resume_workflow(
            compiled_graph=graph_2,
            job_id=job_id,
            approved=True,
            user_feedback="Proceed with Ridge forecasting",
            db_session=db,
        )

        assert final_state["human_approved"] is True
        assert final_state["human_feedback"] == "Proceed with Ridge forecasting"
        assert final_state["ml_results"]["metrics"]["r2"] == 0.92
        assert final_state["current_step"] == "completed"
        assert db.get(AnalysisJob, job_id).status == "COMPLETED"


def test_hitl_rejection_aborts_ml_and_marks_job_rejected(tmp_path: Path):
    """Rejecting at HITL checkpoint skips ml_engineer and sets REJECTED_BY_USER."""
    ckpt_file = str(tmp_path / "checkpoints_reject.db")
    job_id = "job-hitl-reject"
    config = {"configurable": {"thread_id": job_id}}
    ml_stub = _StubML()

    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, future=True)

    with Session() as db, get_checkpointer(sqlite_path=ckpt_file) as saver:
        db.add(
            DatasetMetadata(
                id="ds-rej",
                filename="sales.csv",
                storage_path="raw.csv",
                row_count=50,
                column_count=2,
                schema_json={},
            )
        )
        db.add(
            AnalysisJob(
                id=job_id,
                dataset_id="ds-rej",
                status="PAUSED_FOR_APPROVAL",
                user_prompt="Forecast",
            )
        )
        db.commit()

        graph = _make_graph(saver, ml_stub=ml_stub)
        run_datapilot_workflow(
            {
                "job_id": job_id,
                "user_prompt": "Forecast",
                "dataset_path": "raw.csv",
                "eda_report": {"row_count": 50},
            },
            compiled_graph=graph,
            config=config,
        )

        rejected_state = resume_workflow(
            compiled_graph=graph,
            job_id=job_id,
            approved=False,
            user_feedback="Skip ML training",
            db_session=db,
        )

        assert ml_stub.called is False
        assert rejected_state["human_approved"] is False
        assert rejected_state["current_step"] == "rejected_by_user"
        assert db.get(AnalysisJob, job_id).status == "REJECTED_BY_USER"
