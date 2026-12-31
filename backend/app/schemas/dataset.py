"""Pydantic schemas for dataset ingestion and metadata profiling."""

from typing import Any, Dict, List

from pydantic import BaseModel, Field


class ColumnSchemaInfo(BaseModel):
    """Schema metadata for a single dataset column."""

    name: str
    dtype: str
    null_count: int = Field(ge=0)


class DatasetProfileSummary(BaseModel):
    """Structured metadata summary extracted upon dataset ingestion."""

    dataset_id: str
    filename: str
    storage_path: str
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    memory_usage_mb: float = Field(ge=0.0)
    columns: List[ColumnSchemaInfo]
    preview_rows: List[Dict[str, Any]]
