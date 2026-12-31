"""Pydantic schemas for configurable data cleaning and audit logging."""

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class MissingStrategy(str, Enum):
    """Supported missing-value handling strategies per column."""

    DROP = "drop"
    MEAN = "mean"
    MEDIAN = "median"
    MODE = "mode"
    CONSTANT = "constant"


class OutlierMethod(str, Enum):
    """Supported outlier clipping strategies."""

    NONE = "none"
    IQR = "iqr"


class ImputationAction(BaseModel):
    """Audit record for a single column's missing-value imputation."""

    strategy: MissingStrategy
    missing_before: int = Field(ge=0)
    missing_after: int = Field(ge=0)
    fill_value: Optional[Any] = None


class CleaningConfig(BaseModel):
    """Declarative configuration for deterministic dataset cleaning."""

    drop_duplicates: bool = Field(default=True)
    drop_columns: List[str] = Field(default_factory=list)
    missing_strategies: Dict[str, MissingStrategy] = Field(default_factory=dict)
    constant_fill_values: Dict[str, Any] = Field(default_factory=dict)
    datetime_columns: List[str] = Field(default_factory=list)
    numeric_columns: List[str] = Field(default_factory=list)
    outlier_method: OutlierMethod = Field(default=OutlierMethod.NONE)
    outlier_columns: List[str] = Field(default_factory=list)


class CleaningAuditLog(BaseModel):
    """Auditable summary of every transformation applied during cleaning."""

    rows_before: int = Field(ge=0)
    rows_after: int = Field(ge=0)
    duplicates_removed: int = Field(ge=0)
    columns_dropped: List[str] = Field(default_factory=list)
    imputation_details: Dict[str, ImputationAction] = Field(default_factory=dict)
    type_coercions: Dict[str, str] = Field(default_factory=dict)
    outliers_clipped: Dict[str, int] = Field(default_factory=dict)
    cleaned_dataset_path: Optional[str] = None
