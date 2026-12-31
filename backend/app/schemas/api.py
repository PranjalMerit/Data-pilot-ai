"""Pydantic request and response models for FastAPI v1 endpoints."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from backend.app.schemas.dataset import DatasetProfileSummary
from backend.app.schemas.eda import EDAReport


class DatasetUploadResponse(BaseModel):
    """Response returned upon successful CSV/Excel upload and EDA profiling."""

    dataset_id: str
    profile: DatasetProfileSummary
    eda_report: EDAReport


class JobStartRequest(BaseModel):
    """Request payload to start an asynchronous multi-agent analysis job."""

    dataset_id: str
    user_prompt: str = Field(min_length=3, max_length=4000)


class JobStartResponse(BaseModel):
    """Response returned when an analysis job is accepted."""

    job_id: str
    status: str


class JobApprovalRequest(BaseModel):
    """Human-in-the-Loop (HITL) approval or rejection payload."""

    approved: bool
    feedback: Optional[str] = None


class JobApprovalResponse(BaseModel):
    """Response returned after submitting an HITL decision."""

    job_id: str
    status: str
    current_step: str
    completed_nodes: List[str] = Field(default_factory=list)


class JobResultsResponse(BaseModel):
    """Complete job state and analytical results payload."""

    job_id: str
    dataset_id: str
    status: str
    user_prompt: str
    execution_plan: Optional[Dict[str, Any]] = None
    analysis_results: Optional[Dict[str, Any]] = None
    ml_results: Optional[Dict[str, Any]] = None
    charts: List[Dict[str, Any]] = Field(default_factory=list)
    final_report_md: Optional[str] = None
    cleaned_dataset_path: Optional[str] = None
    validation_errors: List[str] = Field(default_factory=list)


class AgentTelemetryItem(BaseModel):
    """Per-agent execution telemetry record."""

    agent_name: str
    token_count: int
    estimated_cost_usd: float
    latency_ms: int
    status: str
    error_message: Optional[str] = None


class JobTelemetryResponse(BaseModel):
    """Aggregated cost, token, and latency observability payload for a job."""

    job_id: str
    total_tokens: int
    total_cost_usd: float
    total_latency_ms: int
    logs: List[AgentTelemetryItem] = Field(default_factory=list)
