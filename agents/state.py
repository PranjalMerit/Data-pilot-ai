"""Shared LangGraph state schema and task step models for DataPilot AI."""

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from pydantic import BaseModel, Field


class TaskStep(BaseModel):
    """Represents a single planned step in the Manager Agent's execution plan."""

    step_id: int = Field(ge=1)
    agent_name: str
    description: str
    status: str = Field(default="pending")


class TelemetryEntry(BaseModel):
    """Structured telemetry record for a single agent or LLM invocation."""

    agent_name: str
    model_name: str
    prompt_tokens: int = Field(ge=0, default=0)
    completion_tokens: int = Field(ge=0, default=0)
    total_tokens: int = Field(ge=0, default=0)
    estimated_cost_usd: float = Field(ge=0.0, default=0.0)
    latency_ms: int = Field(ge=0, default=0)
    status: str = Field(default="SUCCESS")
    error_message: Optional[str] = None


class DataPilotState(TypedDict, total=False):
    """Canonical shared LangGraph state passed across all five specialized agents."""

    job_id: str
    user_prompt: str
    dataset_path: str
    cleaned_dataset_path: Optional[str]
    eda_report: Optional[Dict[str, Any]]
    execution_plan: Optional[Dict[str, Any]]
    current_step: str
    analysis_results: Optional[Dict[str, Any]]
    ml_results: Optional[Dict[str, Any]]
    charts: Annotated[List[Dict[str, Any]], operator.add]
    final_report_md: Optional[str]
    validation_errors: Annotated[List[str], operator.add]
    retry_count: int
    max_retries: int
    stage_retries: Dict[str, int]
    human_approval_required: bool
    human_approved: Optional[bool]
    human_feedback: Optional[str]
    telemetry_logs: Annotated[List[Dict[str, Any]], operator.add]
