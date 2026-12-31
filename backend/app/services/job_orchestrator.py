"""Asynchronous job orchestration, event streaming, and graph execution manager."""

import json
import threading
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy.orm import Session, sessionmaker

from agents.checkpointer import get_checkpointer
from agents.graph import build_datapilot_graph, resume_workflow
from agents.state import DataPilotState
from backend.app.db.models import AnalysisJob, DatasetMetadata


class JobEventStore:
    """Thread-safe per-job event log for Server-Sent Events (SSE) streaming."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: Dict[str, List[Dict[str, Any]]] = {}

    def emit(self, job_id: str, event_type: str, data: Dict[str, Any]) -> None:
        """Append a structured event for `job_id`."""
        with self._lock:
            self._events.setdefault(job_id, []).append(
                {"event": event_type, "data": data}
            )

    def get_events(self, job_id: str, start_idx: int = 0) -> List[Dict[str, Any]]:
        """Return events for `job_id` starting at `start_idx`."""
        with self._lock:
            return list(self._events.get(job_id, [])[start_idx:])


class JobOrchestrator:
    """Coordinates background LangGraph execution, checkpointing, and DB updates."""

    def __init__(
        self,
        graph_factory: Optional[Callable[[Any], Any]] = None,
        sqlite_checkpoint_path: Optional[str] = None,
        event_store: Optional[JobEventStore] = None,
    ) -> None:
        self._graph_factory = graph_factory
        self._sqlite_checkpoint_path = sqlite_checkpoint_path
        self.event_store = event_store or JobEventStore()

    def _build_graph(self, checkpointer: Any) -> Any:
        if self._graph_factory is not None:
            return self._graph_factory(checkpointer)
        return build_datapilot_graph(
            checkpointer=checkpointer,
            interrupt_before=["ml_engineer"],
        )

    def execute_job(self, job_id: str, session_factory: sessionmaker) -> None:
        """Run the LangGraph workflow for `job_id` up to completion or HITL pause."""
        with session_factory() as db:
            job = db.get(AnalysisJob, job_id)
            if job is None:
                return
            dataset = db.get(DatasetMetadata, job.dataset_id)
            if dataset is None:
                job.status = "FAILED"
                db.commit()
                return

            job.status = "RUNNING"
            db.commit()
            self.event_store.emit(job_id, "status", {"status": "RUNNING", "step": "starting"})

            initial_state: DataPilotState = {
                "job_id": job_id,
                "user_prompt": job.user_prompt,
                "dataset_path": dataset.storage_path,
                "eda_report": dataset.schema_json.get("eda_report", {}),
                "max_retries": 2,
            }

        config = {"configurable": {"thread_id": job_id}}

        try:
            with get_checkpointer(sqlite_path=self._sqlite_checkpoint_path) as saver:
                graph = self._build_graph(saver)
                for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
                    for node_name, update in chunk.items():
                        step_name = update.get("current_step", node_name) if isinstance(update, dict) else node_name
                        self.event_store.emit(
                            job_id,
                            "agent_update",
                            {"node": node_name, "current_step": step_name},
                        )

                snapshot = graph.get_state(config)
                values = snapshot.values or {}

                with session_factory() as db:
                    job = db.get(AnalysisJob, job_id)
                    if job is not None:
                        if snapshot.next:
                            job.status = "PAUSED_FOR_APPROVAL"
                            self.event_store.emit(
                                job_id,
                                "approval_required",
                                {"status": "PAUSED_FOR_APPROVAL", "next_node": list(snapshot.next)},
                            )
                        else:
                            step = values.get("current_step", "completed")
                            job.status = "FAILED" if step == "failed_validation" else "COMPLETED"
                            self.event_store.emit(
                                job_id,
                                "completed",
                                {"status": job.status, "current_step": step},
                            )
                        job.result_summary = self._extract_result_summary(values)
                        db.commit()
        except Exception as exc:
            with session_factory() as db:
                job = db.get(AnalysisJob, job_id)
                if job is not None:
                    job.status = "FAILED"
                    job.result_summary = {"error": str(exc)}
                    db.commit()
            self.event_store.emit(job_id, "job_error", {"status": "FAILED", "error": str(exc)})

    def approve_and_resume(
        self,
        job_id: str,
        approved: bool,
        feedback: Optional[str],
        db: Session,
    ) -> Dict[str, Any]:
        """Resume or reject a paused HITL job."""
        try:
            with get_checkpointer(sqlite_path=self._sqlite_checkpoint_path) as saver:
                graph = self._build_graph(saver)
                final_state = resume_workflow(
                    compiled_graph=graph,
                    job_id=job_id,
                    approved=approved,
                    user_feedback=feedback,
                    db_session=db,
                )
                job = db.get(AnalysisJob, job_id)
                if job is not None:
                    job.result_summary = self._extract_result_summary(final_state)
                    db.commit()
                    self.event_store.emit(
                        job_id,
                        "completed" if approved else "rejected",
                        {"status": job.status, "current_step": final_state.get("current_step", "")},
                    )
                return {
                    "job_id": job_id,
                    "status": job.status if job is not None else "UNKNOWN",
                    "current_step": final_state.get("current_step", ""),
                }
        except Exception as exc:
            job = db.get(AnalysisJob, job_id)
            if job is not None:
                job.status = "FAILED"
                job.result_summary = {"error": str(exc)}
                db.commit()
            self.event_store.emit(job_id, "job_error", {"status": "FAILED", "error": str(exc)})
            return {
                "job_id": job_id,
                "status": "FAILED",
                "current_step": f"failed: {exc}",
            }

    @staticmethod
    def _extract_result_summary(values: Dict[str, Any]) -> Dict[str, Any]:
        """Extract JSON-serializable summary fields from LangGraph state."""
        summary = {
            "execution_plan": values.get("execution_plan"),
            "analysis_results": values.get("analysis_results"),
            "ml_results": values.get("ml_results"),
            "charts": values.get("charts") or [],
            "final_report_md": values.get("final_report_md"),
            "cleaned_dataset_path": values.get("cleaned_dataset_path"),
            "validation_errors": values.get("validation_errors") or [],
        }
        # Guarantee JSON-safe round-trip
        return json.loads(json.dumps(summary, default=str))


default_orchestrator = JobOrchestrator()
