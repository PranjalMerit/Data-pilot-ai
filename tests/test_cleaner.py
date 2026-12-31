"""Unit tests for Day 4 DataCleaner pipeline and Parquet persistence."""

from pathlib import Path

import pandas as pd

from backend.app.schemas.cleaning import CleaningConfig, MissingStrategy, OutlierMethod
from backend.app.services.cleaner import DataCleaner


def test_cleaner_full_pipeline_and_parquet_roundtrip(tmp_path: Path):
    """Verify duplicate removal, coercions, imputation, IQR clipping, and Parquet fidelity."""
    raw_df = pd.DataFrame(
        {
            "order_date": ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
            "amount": ["100.0", "100.0", None, "200.0", "5000.0"],
            "region": ["East", "East", None, "West", "West"],
            "unused_notes": ["a", "a", "b", "c", "d"],
        }
    )
    original_snapshot = raw_df.copy(deep=True)

    config = CleaningConfig(
        drop_duplicates=True,
        drop_columns=["unused_notes"],
        datetime_columns=["order_date"],
        numeric_columns=["amount"],
        missing_strategies={
            "amount": MissingStrategy.MEDIAN,
            "region": MissingStrategy.CONSTANT,
        },
        constant_fill_values={"region": "Unknown"},
        outlier_method=OutlierMethod.IQR,
        outlier_columns=["amount"],
    )

    parquet_path = tmp_path / "job_123" / "cleaned_dataset.parquet"
    cleaned_df, audit = DataCleaner().apply(raw_df, config, output_path=parquet_path)

    # Original DataFrame must remain completely untouched
    pd.testing.assert_frame_equal(raw_df, original_snapshot)

    # Audit log checks
    assert audit.rows_before == 5
    assert audit.duplicates_removed == 1
    assert audit.rows_after == 4
    assert audit.columns_dropped == ["unused_notes"]
    assert audit.type_coercions["order_date"] == "datetime64[ns]"
    assert audit.imputation_details["amount"].missing_before == 1
    assert audit.imputation_details["amount"].missing_after == 0
    assert audit.imputation_details["region"].fill_value == "Unknown"
    assert audit.outliers_clipped["amount"] == 1
    assert parquet_path.exists()

    # Parquet round-trip fidelity
    reloaded = pd.read_parquet(parquet_path)
    assert len(reloaded) == 4
    assert pd.api.types.is_datetime64_any_dtype(reloaded["order_date"])
    assert reloaded["amount"].isna().sum() == 0


def test_cleaner_idempotency():
    """Applying the same CleaningConfig twice produces identical output on second pass."""
    df = pd.DataFrame({"x": [1.0, 2.0, None, 2.0], "y": ["a", "b", "c", "b"]})
    config = CleaningConfig(
        drop_duplicates=True,
        missing_strategies={"x": MissingStrategy.MEAN},
    )
    cleaner = DataCleaner()
    first_df, first_audit = cleaner.apply(df, config)
    second_df, second_audit = cleaner.apply(first_df, config)

    pd.testing.assert_frame_equal(first_df, second_df)
    assert first_audit.duplicates_removed == 1
    assert second_audit.duplicates_removed == 0
    assert second_audit.imputation_details["x"].missing_before == 0


def test_cleaner_preserves_unconfigured_columns():
    """Columns not listed in drop_columns or strategies remain intact."""
    df = pd.DataFrame({"id": [1, 2], "keep_me": ["alpha", "beta"]})
    config = CleaningConfig(drop_duplicates=False)
    cleaned_df, audit = DataCleaner().apply(df, config)

    pd.testing.assert_frame_equal(cleaned_df, df)
    assert audit.rows_before == 2
    assert audit.rows_after == 2
