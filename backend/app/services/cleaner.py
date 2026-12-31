"""Deterministic, auditable data cleaning and Parquet persistence service."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from backend.app.schemas.cleaning import (
    CleaningAuditLog,
    CleaningConfig,
    ImputationAction,
    MissingStrategy,
    OutlierMethod,
)


class DataCleaner:
    """Applies CleaningConfig transformations on a DataFrame copy and logs an audit trail."""

    def apply(
        self,
        df: pd.DataFrame,
        config: CleaningConfig,
        output_path: Optional[Path] = None,
    ) -> Tuple[pd.DataFrame, CleaningAuditLog]:
        """Clean a copy of `df` according to `config`, optionally saving as Parquet."""
        cleaned = df.copy(deep=True)
        rows_before = int(len(cleaned))

        # 1. Drop explicitly requested columns (only those that exist)
        cols_to_drop: List[str] = [c for c in config.drop_columns if c in cleaned.columns]
        if cols_to_drop:
            cleaned = cleaned.drop(columns=cols_to_drop)

        # 2. Type coercions (datetime & numeric)
        type_coercions: Dict[str, str] = {}
        for col in config.datetime_columns:
            if col in cleaned.columns and not pd.api.types.is_datetime64_any_dtype(cleaned[col]):
                cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce")
                type_coercions[col] = "datetime64[ns]"

        for col in config.numeric_columns:
            if col in cleaned.columns and not pd.api.types.is_numeric_dtype(cleaned[col]):
                cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
                type_coercions[col] = str(cleaned[col].dtype)

        # 3. Duplicate removal
        duplicates_removed = 0
        if config.drop_duplicates and len(cleaned) > 0:
            before_dup = len(cleaned)
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            duplicates_removed = int(before_dup - len(cleaned))

        # 4. Missing value handling
        imputation_details: Dict[str, ImputationAction] = {}
        for col, strategy in config.missing_strategies.items():
            if col not in cleaned.columns:
                continue

            missing_before = int(cleaned[col].isna().sum())
            fill_val = None

            if strategy == MissingStrategy.DROP:
                if missing_before > 0:
                    cleaned = cleaned.dropna(subset=[col]).reset_index(drop=True)
            elif strategy == MissingStrategy.MEAN:
                if pd.api.types.is_numeric_dtype(cleaned[col]) and not cleaned[col].dropna().empty:
                    fill_val = float(cleaned[col].mean())
                    cleaned[col] = cleaned[col].fillna(fill_val)
            elif strategy == MissingStrategy.MEDIAN:
                if pd.api.types.is_numeric_dtype(cleaned[col]) and not cleaned[col].dropna().empty:
                    fill_val = float(cleaned[col].median())
                    cleaned[col] = cleaned[col].fillna(fill_val)
            elif strategy == MissingStrategy.MODE:
                modes = cleaned[col].dropna().mode()
                if not modes.empty:
                    raw_mode = modes.iloc[0]
                    fill_val = raw_mode.item() if hasattr(raw_mode, "item") else raw_mode
                    cleaned[col] = cleaned[col].fillna(raw_mode)
            elif strategy == MissingStrategy.CONSTANT:
                fill_val = config.constant_fill_values.get(col, "Unknown")
                cleaned[col] = cleaned[col].fillna(fill_val)

            missing_after = int(cleaned[col].isna().sum())
            imputation_details[col] = ImputationAction(
                strategy=strategy,
                missing_before=missing_before,
                missing_after=missing_after,
                fill_value=fill_val,
            )

        # 5. Outlier clipping (IQR)
        outliers_clipped: Dict[str, int] = {}
        if config.outlier_method == OutlierMethod.IQR:
            target_cols = config.outlier_columns or [
                c
                for c in cleaned.columns
                if pd.api.types.is_numeric_dtype(cleaned[c])
                and not pd.api.types.is_bool_dtype(cleaned[c])
            ]
            for col in target_cols:
                if col not in cleaned.columns or cleaned[col].dropna().empty:
                    continue
                q25 = float(cleaned[col].quantile(0.25))
                q75 = float(cleaned[col].quantile(0.75))
                iqr = q75 - q25
                lower = q25 - 1.5 * iqr
                upper = q75 + 1.5 * iqr
                clipped_count = int(((cleaned[col] < lower) | (cleaned[col] > upper)).sum())
                if clipped_count > 0:
                    cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)
                outliers_clipped[col] = clipped_count

        # 6. Persist cleaned dataset as Apache Parquet if output_path is provided
        saved_path_str: Optional[str] = None
        if output_path is not None:
            dest = Path(output_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Normalize mixed-type object columns (e.g., float + str after constant imputation) for PyArrow
            for col in cleaned.columns:
                if cleaned[col].dtype == object:
                    non_null_types = {type(v) for v in cleaned[col].dropna()}
                    if len(non_null_types) > 1:
                        cleaned[col] = cleaned[col].where(cleaned[col].isna(), cleaned[col].astype(str))
            cleaned.to_parquet(dest, index=False, engine="pyarrow")
            saved_path_str = str(dest)

        audit_log = CleaningAuditLog(
            rows_before=rows_before,
            rows_after=int(len(cleaned)),
            duplicates_removed=duplicates_removed,
            columns_dropped=cols_to_drop,
            imputation_details=imputation_details,
            type_coercions=type_coercions,
            outliers_clipped=outliers_clipped,
            cleaned_dataset_path=saved_path_str,
        )
        return cleaned, audit_log
