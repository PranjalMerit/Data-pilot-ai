"""Unit and edge-case tests for Day 3 EDAEngine."""

import json

import numpy as np
import pandas as pd

from backend.app.services.eda_engine import EDAEngine


def test_eda_mixed_dataframe_and_json_serialization():
    """Verify full profiling, correlations, outliers, and JSON safety on mixed data."""
    df = pd.DataFrame(
        {
            "order_date": pd.to_datetime(
                ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-04", "2025-01-06"]
            ),
            "units": [10, 20, 30, 40, 40, 1000],  # 1000 is an IQR outlier
            "revenue": [100.0, 200.0, 300.0, np.inf, 400.0, np.nan],
            "region": ["North", "North", "South", "East", "East", "West"],
            "constant_flag": [1, 1, 1, 1, 1, 1],
        }
    )

    engine = EDAEngine()
    report = engine.analyze(df)

    # Must serialize cleanly without TypeError on NaN/Inf/Timestamp/NumPy scalars
    serialized = json.dumps(report.model_dump())
    assert len(serialized) > 0

    assert report.row_count == 6
    assert report.column_count == 5
    assert report.data_quality.duplicate_row_count == 0  # units/revenue differ on row 4 vs 5
    assert "constant_flag" in report.data_quality.constant_columns
    assert report.data_quality.missing_counts["revenue"] == 1  # np.nan (np.inf replaced in numeric)

    units_stats = next(c for c in report.numeric_columns if c.column == "units")
    assert units_stats.iqr_outlier_count >= 1
    assert units_stats.median == 35.0

    dt_stats = report.datetime_columns[0]
    assert dt_stats.inferred_granularity == "daily"

    assert len(report.top_positive_correlations) >= 1
    assert report.top_positive_correlations[0].correlation > 0.9


def test_eda_empty_dataframe():
    """Empty DataFrame with columns must not crash and returns zero counts."""
    df = pd.DataFrame({"a": pd.Series(dtype="float64"), "b": pd.Series(dtype="object")})
    report = EDAEngine().analyze(df)

    assert report.row_count == 0
    assert report.column_count == 2
    assert report.numeric_columns[0].count == 0
    assert report.categorical_columns[0].count == 0
    json.dumps(report.model_dump())


def test_eda_all_null_and_zero_numeric_columns():
    """DataFrame with all-null column and no numeric columns profiles cleanly."""
    df = pd.DataFrame(
        {
            "category": ["A", "B", "A", "A"],
            "empty_col": [None, None, None, None],
        }
    )
    report = EDAEngine().analyze(df)

    assert len(report.numeric_columns) == 0
    assert len(report.top_positive_correlations) == 0
    assert report.data_quality.missing_percentages["empty_col"] == 100.0
    cat_stats = next(c for c in report.categorical_columns if c.column == "category")
    assert cat_stats.top_values[0].value == "A"
    assert cat_stats.top_values[0].percentage == 75.0
    json.dumps(report.model_dump())
