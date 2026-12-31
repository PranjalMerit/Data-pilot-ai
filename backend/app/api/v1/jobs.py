"""Job orchestration, SSE streaming, HITL approval, and results endpoints."""

import asyncio
import json
import uuid
from pathlib import Path
from typing import AsyncIterator

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from fastapi.responses import Response, StreamingResponse
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.security import job_rate_limiter
from backend.app.db.models import AgentExecutionLog, AnalysisJob, DatasetMetadata
from backend.app.db.session import SessionLocal, get_db
from backend.app.schemas.api import (
    AgentTelemetryItem,
    JobApprovalRequest,
    JobApprovalResponse,
    JobResultsResponse,
    JobStartRequest,
    JobStartResponse,
    JobTelemetryResponse,
)
from backend.app.services.job_orchestrator import JobOrchestrator, default_orchestrator
from backend.app.services.pdf_exporter import PDFReportExporter

router = APIRouter(prefix="/jobs", tags=["jobs"])


def get_orchestrator() -> JobOrchestrator:
    """Dependency provider for JobOrchestrator."""
    return default_orchestrator


def get_session_factory() -> sessionmaker:
    """Dependency provider for SQLAlchemy sessionmaker used by background tasks."""
    return SessionLocal


@router.post(
    "/start",
    response_model=JobStartResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(job_rate_limiter.enforce)],
)
def start_job(
    payload: JobStartRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    orchestrator: JobOrchestrator = Depends(get_orchestrator),
    session_factory: sessionmaker = Depends(get_session_factory),
) -> JobStartResponse:
    """Create an AnalysisJob and launch the multi-agent LangGraph workflow asynchronously."""
    dataset = db.get(DatasetMetadata, payload.dataset_id)
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset '{payload.dataset_id}' not found.",
        )

    job_id = str(uuid.uuid4())
    job = AnalysisJob(
        id=job_id,
        dataset_id=payload.dataset_id,
        status="PENDING",
        user_prompt=payload.user_prompt,
    )
    db.add(job)
    db.commit()

    background_tasks.add_task(orchestrator.execute_job, job_id, session_factory)
    return JobStartResponse(job_id=job_id, status="PENDING")


@router.get("/{job_id}/stream")
async def stream_job_progress(
    job_id: str,
    db: Session = Depends(get_db),
    orchestrator: JobOrchestrator = Depends(get_orchestrator),
) -> StreamingResponse:
    """Stream real-time agent execution events via Server-Sent Events (SSE)."""
    job = db.get(AnalysisJob, job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )

    terminal_events = {"completed", "rejected", "job_error", "approval_required"}

    async def event_generator() -> AsyncIterator[str]:
        idx = 0
        idle_ticks = 0
        while idle_ticks < 1200:
            events = orchestrator.event_store.get_events(job_id, start_idx=idx)
            if events:
                idle_ticks = 0
                for evt in events:
                    idx += 1
                    payload = json.dumps(evt["data"])
                    yield f"event: {evt['event']}\ndata: {payload}\n\n"
                    if evt["event"] in terminal_events:
                        return
            else:
                idle_ticks += 1
                await asyncio.sleep(0.05)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/{job_id}/approve", response_model=JobApprovalResponse)
def approve_job(
    job_id: str,
    payload: JobApprovalRequest,
    db: Session = Depends(get_db),
    orchestrator: JobOrchestrator = Depends(get_orchestrator),
) -> JobApprovalResponse:
    """Submit a Human-in-the-Loop (HITL) approval or rejection for a paused job."""
    job = db.get(AnalysisJob, job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    if job.status != "PAUSED_FOR_APPROVAL":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Job '{job_id}' is not paused for approval (current status: {job.status}).",
        )

    result = orchestrator.approve_and_resume(
        job_id=job_id,
        approved=payload.approved,
        feedback=payload.feedback,
        db=db,
    )
    return JobApprovalResponse(**result)


@router.get("/{job_id}/results", response_model=JobResultsResponse)
def get_job_results(
    job_id: str,
    db: Session = Depends(get_db),
) -> JobResultsResponse:
    """Retrieve final or intermediate analytical results for a job."""
    job = db.get(AnalysisJob, job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )

    summary = job.result_summary or {}
    return JobResultsResponse(
        job_id=job.id,
        dataset_id=job.dataset_id,
        status=job.status,
        user_prompt=job.user_prompt,
        execution_plan=summary.get("execution_plan"),
        analysis_results=summary.get("analysis_results"),
        ml_results=summary.get("ml_results"),
        charts=summary.get("charts", []),
        final_report_md=summary.get("final_report_md"),
        cleaned_dataset_path=summary.get("cleaned_dataset_path"),
        validation_errors=summary.get("validation_errors", []),
    )


@router.get("/{job_id}/report/pdf")
def download_job_report_pdf(
    job_id: str,
    db: Session = Depends(get_db),
) -> Response:
    """Generate and download a PDF executive report for a completed job."""
    job = db.get(AnalysisJob, job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )

    dataset = db.get(DatasetMetadata, job.dataset_id)
    summary = job.result_summary or {}
    eda_report = (dataset.schema_json or {}).get("eda_report") if dataset else None
    pdf_bytes = PDFReportExporter().export_to_bytes(
        job_id=job.id,
        user_prompt=job.user_prompt,
        dataset_filename=dataset.filename if dataset else "dataset",
        row_count=dataset.row_count if dataset else 0,
        column_count=dataset.column_count if dataset else 0,
        result_summary=summary,
        eda_report=eda_report,
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="datapilot_report_{job_id}.pdf"'},
    )


@router.get("/{job_id}/dataset/cleaned")
def download_cleaned_dataset(
    job_id: str,
    format: str = Query(default="csv", pattern="^(csv|parquet)$"),
    db: Session = Depends(get_db),
) -> Response:
    """Download the cleaned dataset as CSV (default) or Parquet."""
    job = db.get(AnalysisJob, job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )

    summary = job.result_summary or {}
    cleaned_path_str = summary.get("cleaned_dataset_path")
    if not cleaned_path_str or not Path(cleaned_path_str).exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Cleaned dataset artifact not found for job '{job_id}'.",
        )

    cleaned_path = Path(cleaned_path_str)
    if format == "parquet" and cleaned_path.suffix.lower() == ".parquet":
        return Response(
            content=cleaned_path.read_bytes(),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="cleaned_{job_id}.parquet"'},
        )

    df = (
        pd.read_parquet(cleaned_path)
        if cleaned_path.suffix.lower() == ".parquet"
        else pd.read_csv(cleaned_path)
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="cleaned_{job_id}.csv"'},
    )


@router.get("/{job_id}/telemetry", response_model=JobTelemetryResponse)
def get_job_telemetry(
    job_id: str,
    db: Session = Depends(get_db),
) -> JobTelemetryResponse:
    """Return per-agent token usage, USD cost, latency, and error telemetry for a job."""
    job = db.get(AnalysisJob, job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )

    logs = (
        db.query(AgentExecutionLog)
        .filter(AgentExecutionLog.job_id == job_id)
        .order_by(AgentExecutionLog.created_at.asc())
        .all()
    )
    items = [
        AgentTelemetryItem(
            agent_name=row.agent_name,
            token_count=row.token_count,
            estimated_cost_usd=row.estimated_cost_usd,
            latency_ms=row.latency_ms,
            status=row.status,
            error_message=row.error_message,
        )
        for row in logs
    ]
    return JobTelemetryResponse(
        job_id=job_id,
        total_tokens=sum(i.token_count for i in items),
        total_cost_usd=round(sum(i.estimated_cost_usd for i in items), 8),
        total_latency_ms=sum(i.latency_ms for i in items),
        logs=items,
    )
