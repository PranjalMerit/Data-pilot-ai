"""Dataset upload and EDA profiling endpoints."""

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.core.security import upload_rate_limiter
from backend.app.db.models import DatasetMetadata
from backend.app.db.session import get_db
from backend.app.schemas.api import DatasetUploadResponse
from backend.app.services.eda_engine import EDAEngine
from backend.app.services.ingestion import DatasetIngestor, DatasetValidationError

router = APIRouter(prefix="/datasets", tags=["datasets"])


def get_ingestor() -> DatasetIngestor:
    """Dependency provider for DatasetIngestor."""
    return DatasetIngestor()


@router.post(
    "/upload",
    response_model=DatasetUploadResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(upload_rate_limiter.enforce)],
)
async def upload_dataset(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    ingestor: DatasetIngestor = Depends(get_ingestor),
) -> DatasetUploadResponse:
    """Accept a CSV or Excel file, validate it, profile EDA, and persist metadata."""
    file_bytes = await file.read()
    try:
        profile, df = ingestor.ingest(
            filename=file.filename or "",
            file_bytes=file_bytes,
            content_type=file.content_type,
        )
    except DatasetValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    eda_report = EDAEngine().analyze(df)

    record = DatasetMetadata(
        id=profile.dataset_id,
        filename=profile.filename,
        storage_path=profile.storage_path,
        row_count=profile.row_count,
        column_count=profile.column_count,
        schema_json={
            "profile": profile.model_dump(),
            "eda_report": eda_report.model_dump(),
        },
    )
    db.add(record)
    db.commit()

    return DatasetUploadResponse(
        dataset_id=profile.dataset_id,
        profile=profile,
        eda_report=eda_report,
    )
