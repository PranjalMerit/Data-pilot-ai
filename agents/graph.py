"""LangGraph StateGraph wiring, conditional routing, validation gates, and bounded retries."""

from typing import Any, Callable, Dict, List, Optional

from langgraph.graph import END, START, StateGraph

from agents.analyst_agent import DataAnalystAgent
from agents.manager_agent import ManagerAgent
from agents.ml_agent import MLAgent
from agents.report_agent import ReportAgent
from agents.state import DataPilotState
from agents.validators import (
    validate_analysis_output,
    validate_charts,
    validate_ml_output,
    validate_report,
)
from agents.viz_agent import VisualizationAgent


class HandoffContractError(ValueError):
    """Raised when a required state input is missing at an agent node handoff."""


def _require_keys(state: DataPilotState, node_name: str, required_keys: List[str]) -> None:
    """Validate that all required keys are present and non-None in `state`."""
    missing = [k for k in required_keys if state.get(k) is None]
    if missing:
        raise HandoffContractError(
            f"Node '{node_name}' handoff contract violated; missing required state keys: {missing}"
        )


def _next_after_analyst(state: DataPilotState) -> str:
    plan = state.get("execution_plan") or {}
    if plan.get("requires_ml"):
        return "ml_engineer"
    if plan.get("requires_visualization", True):
        return "visualizer"
    if plan.get("requires_report", True):
        return "reporter"
    return "manager_finalize"


def _next_after_ml(state: DataPilotState) -> str:
    plan = state.get("execution_plan") or {}
    if plan.get("requires_visualization", True):
        return "visualizer"
    if plan.get("requires_report", True):
        return "reporter"
    return "manager_finalize"


def _next_after_viz(state: DataPilotState) -> str:
    plan = state.get("execution_plan") or {}
    if plan.get("requires_report", True):
        return "reporter"
    return "manager_finalize"


def build_datapilot_graph(
    manager_agent: Optional[ManagerAgent] = None,
    analyst_agent: Optional[DataAnalystAgent] = None,
    ml_agent: Optional[MLAgent] = None,
    viz_agent: Optional[VisualizationAgent] = None,
    report_agent: Optional[ReportAgent] = None,
    checkpointer: Any = None,
    interrupt_before: Optional[List[str]] = None,
    enable_validation_gates: bool = True,
):
    """Build and compile the stateful DataPilot AI LangGraph StateGraph."""
    manager = manager_agent or ManagerAgent()
    analyst = analyst_agent or DataAnalystAgent()
    ml = ml_agent or MLAgent()
    viz = viz_agent or VisualizationAgent()
    reporter = report_agent or ReportAgent()

    def manager_plan_node(state: DataPilotState) -> Dict[str, Any]:
        _require_keys(state, "manager_plan", ["user_prompt", "eda_report"])
        return manager.plan_tasks(state)

    def data_analyst_node(state: DataPilotState) -> Dict[str, Any]:
        _require_keys(state, "data_analyst", ["dataset_path", "execution_plan"])
        return analyst.run(state)

    def ml_engineer_node(state: DataPilotState) -> Dict[str, Any]:
        _require_keys(state, "ml_engineer", ["execution_plan"])
        if not (state.get("cleaned_dataset_path") or state.get("dataset_path")):
            raise HandoffContractError("Node 'ml_engineer' requires 'cleaned_dataset_path' or 'dataset_path'.")
        return ml.run(state)

    def visualizer_node(state: DataPilotState) -> Dict[str, Any]:
        if state.get("analysis_results") is None and state.get("ml_results") is None:
            raise HandoffContractError("Node 'visualizer' requires 'analysis_results' or 'ml_results'.")
        return viz.run(state)

    def reporter_node(state: DataPilotState) -> Dict[str, Any]:
        if state.get("eda_report") is None and state.get("analysis_results") is None:
            raise HandoffContractError("Node 'reporter' requires 'eda_report' or 'analysis_results'.")
        return reporter.run(state)

    def manager_finalize_node(state: DataPilotState) -> Dict[str, Any]:
        return manager.compile_final_response(state)

    def error_fallback_node(state: DataPilotState) -> Dict[str, Any]:
        return {"current_step": "failed_validation"}

    def _make_gate_node(
        stage: str,
        validator_fn: Callable[[DataPilotState], List[str]],
    ) -> Callable[[DataPilotState], Dict[str, Any]]:
        def gate_node(state: DataPilotState) -> Dict[str, Any]:
            if not enable_validation_gates:
                return {}
            # For append-only charts on retry, validate only the most recent chart batch
            if stage == "visualizer" and (state.get("stage_retries") or {}).get("visualizer", 0) > 0:
                charts = state.get("charts") or []
                check_state: DataPilotState = {**state, "charts": charts[-1:]}
                errors = validator_fn(check_state)
            else:
                errors = validator_fn(state)

            if not errors:
                return {}

            retries = dict(state.get("stage_retries") or {})
            retries[stage] = retries.get(stage, 0) + 1
            return {
                "validation_errors": errors,
                "stage_retries": retries,
                "retry_count": int(state.get("retry_count", 0)) + 1,
            }

        return gate_node

    def _make_gate_router(
        stage: str,
        success_router: Callable[[DataPilotState], str],
    ) -> Callable[[DataPilotState], str]:
        def gate_router(state: DataPilotState) -> str:
            retries = state.get("stage_retries") or {}
            stage_attempts = retries.get(stage, 0)
            max_r = int(state.get("max_retries", 2))
            # Check if this gate just incremented stage_attempts (meaning errors occurred)
            if enable_validation_gates and stage_attempts > 0:
                # Re-verify whether current output is now valid
                validator_map = {
                    "data_analyst": validate_analysis_output,
                    "ml_engineer": validate_ml_output,
                    "visualizer": lambda s: validate_charts({**s, "charts": (s.get("charts") or [])[-1:]}),
                    "reporter": validate_report,
                }
                current_errors = validator_map[stage](state)
                if current_errors:
                    if stage_attempts <= max_r:
                        return stage
                    return "error_fallback"
            return success_router(state)

        return gate_router

    workflow = StateGraph(DataPilotState)
    workflow.add_node("manager_plan", manager_plan_node)
    workflow.add_node("data_analyst", data_analyst_node)
    workflow.add_node("validate_analyst", _make_gate_node("data_analyst", validate_analysis_output))
    workflow.add_node("ml_engineer", ml_engineer_node)
    workflow.add_node("validate_ml", _make_gate_node("ml_engineer", validate_ml_output))
    workflow.add_node("visualizer", visualizer_node)
    workflow.add_node("validate_viz", _make_gate_node("visualizer", validate_charts))
    workflow.add_node("reporter", reporter_node)
    workflow.add_node("validate_report", _make_gate_node("reporter", validate_report))
    workflow.add_node("manager_finalize", manager_finalize_node)
    workflow.add_node("error_fallback", error_fallback_node)

    workflow.add_edge(START, "manager_plan")
    workflow.add_edge("manager_plan", "data_analyst")
    workflow.add_edge("data_analyst", "validate_analyst")

    workflow.add_conditional_edges(
        "validate_analyst",
        _make_gate_router("data_analyst", _next_after_analyst),
        {
            "data_analyst": "data_analyst",
            "ml_engineer": "ml_engineer",
            "visualizer": "visualizer",
            "reporter": "reporter",
            "manager_finalize": "manager_finalize",
            "error_fallback": "error_fallback",
        },
    )

    workflow.add_edge("ml_engineer", "validate_ml")
    workflow.add_conditional_edges(
        "validate_ml",
        _make_gate_router("ml_engineer", _next_after_ml),
        {
            "ml_engineer": "ml_engineer",
            "visualizer": "visualizer",
            "reporter": "reporter",
            "manager_finalize": "manager_finalize",
            "error_fallback": "error_fallback",
        },
    )

    workflow.add_edge("visualizer", "validate_viz")
    workflow.add_conditional_edges(
        "validate_viz",
        _make_gate_router("visualizer", _next_after_viz),
        {
            "visualizer": "visualizer",
            "reporter": "reporter",
            "manager_finalize": "manager_finalize",
            "error_fallback": "error_fallback",
        },
    )

    workflow.add_edge("reporter", "validate_report")
    workflow.add_conditional_edges(
        "validate_report",
        _make_gate_router("reporter", lambda _s: "manager_finalize"),
        {
            "reporter": "reporter",
            "manager_finalize": "manager_finalize",
            "error_fallback": "error_fallback",
        },
    )

    workflow.add_edge("manager_finalize", END)
    workflow.add_edge("error_fallback", END)

    return workflow.compile(checkpointer=checkpointer, interrupt_before=interrupt_before or [])


def run_datapilot_workflow(
    initial_state: DataPilotState,
    compiled_graph: Any = None,
    config: Optional[Dict[str, Any]] = None,
) -> DataPilotState:
    """Execute the compiled DataPilot AI StateGraph synchronously."""
    graph = compiled_graph or build_datapilot_graph()
    return graph.invoke(initial_state, config=config or {})


def resume_workflow(
    compiled_graph: Any,
    job_id: str,
    approved: bool,
    user_feedback: Optional[str] = None,
    db_session: Any = None,
    on_node_update: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> DataPilotState:
    """Resume or reject a paused HITL workflow using its persisted checkpoint."""
    from backend.app.db.models import AnalysisJob

    config = {"configurable": {"thread_id": job_id}}
    job_row = db_session.get(AnalysisJob, job_id) if db_session is not None else None

    if not approved:
        compiled_graph.update_state(
            config,
            {
                "human_approved": False,
                "human_feedback": user_feedback,
                "current_step": "rejected_by_user",
            },
        )
        if job_row is not None:
            job_row.status = "REJECTED_BY_USER"
            db_session.commit()
        snapshot = compiled_graph.get_state(config)
        return snapshot.values

    compiled_graph.update_state(
        config,
        {
            "human_approved": True,
            "human_feedback": user_feedback,
        },
    )
    if job_row is not None:
        job_row.status = "RUNNING"
        db_session.commit()

    if on_node_update is not None:
        for chunk in compiled_graph.stream(None, config=config, stream_mode="updates"):
            for node_name, update in chunk.items():
                on_node_update(node_name, update if isinstance(update, dict) else {})
        final_state = compiled_graph.get_state(config).values
    else:
        final_state = compiled_graph.invoke(None, config=config)

    if job_row is not None:
        job_row.status = (
            "COMPLETED"
            if final_state.get("current_step") in {"completed", "completed_with_warnings"}
            else "FAILED"
        )
        db_session.commit()

    return final_state
