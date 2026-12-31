"""Pydantic schemas for Exploratory Data Analysis (EDA) reports."""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class NumericColumnStats(BaseModel):
    """Summary statistics for a numeric column."""

    column: str
    count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    p25: Optional[float] = None
    median: Optional[float] = None
    p75: Optional[float] = None
    max: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None
    iqr_outlier_count: int = Field(ge=0, default=0)


class ValueFrequency(BaseModel):
    """Frequency entry for a categorical value."""

    value: str
    count: int = Field(ge=0)
    percentage: float = Field(ge=0.0)


class CategoricalColumnStats(BaseModel):
    """Summary statistics for a categorical or text column."""

    column: str
    count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    unique_count: int = Field(ge=0)
    top_values: List[ValueFrequency] = Field(default_factory=list)


class DatetimeColumnStats(BaseModel):
    """Summary statistics for a datetime column."""

    column: str
    count: int = Field(ge=0)
    missing_count: int = Field(ge=0)
    min_timestamp: Optional[str] = None
    max_timestamp: Optional[str] = None
    inferred_granularity: Optional[str] = None


class CorrelationPair(BaseModel):
    """Pairwise Pearson correlation between two numeric columns."""

    column_a: str
    column_b: str
    correlation: float


class DataQualityMetrics(BaseModel):
    """Dataset-level data quality diagnostics."""

    duplicate_row_count: int = Field(ge=0)
    missing_counts: Dict[str, int] = Field(default_factory=dict)
    missing_percentages: Dict[str, float] = Field(default_factory=dict)
    constant_columns: List[str] = Field(default_factory=list)
    high_cardinality_id_columns: List[str] = Field(default_factory=list)


class EDAReport(BaseModel):
    """Complete deterministic Exploratory Data Analysis (EDA) report."""

    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    numeric_columns: List[NumericColumnStats] = Field(default_factory=list)
    categorical_columns: List[CategoricalColumnStats] = Field(default_factory=list)
    datetime_columns: List[DatetimeColumnStats] = Field(default_factory=list)
    data_quality: DataQualityMetrics
    top_positive_correlations: List[CorrelationPair] = Field(default_factory=list)
    top_negative_correlations: List[CorrelationPair] = Field(default_factory=list)
