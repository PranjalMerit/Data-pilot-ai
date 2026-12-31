"""Deterministic Exploratory Data Analysis (EDA) profiling engine."""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.app.schemas.eda import (
    CategoricalColumnStats,
    CorrelationPair,
    DataQualityMetrics,
    DatetimeColumnStats,
    EDAReport,
    NumericColumnStats,
    ValueFrequency,
)


class EDAEngine:
    """Computes statistical profiles, data quality metrics, and correlations."""

    @staticmethod
    def _safe_float(value: Any) -> Optional[float]:
        """Convert scalar to finite Python float or None."""
        if value is None or pd.isna(value):
            return None
        val = float(value)
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, 6)

    @staticmethod
    def _infer_granularity(series: pd.Series) -> Optional[str]:
        """Infer approximate temporal granularity from sorted non-null timestamps."""
        clean = series.dropna().sort_values().drop_duplicates()
        if len(clean) < 2:
            return None
        diffs = clean.diff().dropna()
        median_seconds = diffs.median().total_seconds()
        if median_seconds < 60:
            return "sub-minute"
        if median_seconds < 3600:
            return "minute"
        if median_seconds < 86400:
            return "hourly"
        if median_seconds < 86400 * 7:
            return "daily"
        if median_seconds < 86400 * 28:
            return "weekly"
        if median_seconds < 86400 * 360:
            return "monthly"
        return "yearly"

    def _profile_numeric(self, df: pd.DataFrame, col: str) -> NumericColumnStats:
        """Compute summary statistics and IQR outlier count for a numeric column."""
        series = df[col].replace([np.inf, -np.inf], np.nan)
        non_null = series.dropna()
        missing_count = int(df[col].isna().sum())

        if non_null.empty:
            return NumericColumnStats(column=col, count=0, missing_count=missing_count)

        q25 = float(non_null.quantile(0.25))
        q50 = float(non_null.quantile(0.50))
        q75 = float(non_null.quantile(0.75))
        iqr = q75 - q25
        lower_bound = q25 - 1.5 * iqr
        upper_bound = q75 + 1.5 * iqr
        outliers = int(((non_null < lower_bound) | (non_null > upper_bound)).sum())

        return NumericColumnStats(
            column=col,
            count=int(non_null.count()),
            missing_count=missing_count,
            mean=self._safe_float(non_null.mean()),
            std=self._safe_float(non_null.std(ddof=1)) if len(non_null) > 1 else 0.0,
            min=self._safe_float(non_null.min()),
            p25=self._safe_float(q25),
            median=self._safe_float(q50),
            p75=self._safe_float(q75),
            max=self._safe_float(non_null.max()),
            skewness=self._safe_float(non_null.skew()) if len(non_null) > 2 else None,
            kurtosis=self._safe_float(non_null.kurt()) if len(non_null) > 3 else None,
            iqr_outlier_count=outliers,
        )

    def _profile_categorical(self, df: pd.DataFrame, col: str) -> CategoricalColumnStats:
        """Compute cardinality and top-5 frequencies for a categorical column."""
        series = df[col]
        missing_count = int(series.isna().sum())
        non_null = series.dropna()
        total_non_null = int(len(non_null))

        if total_non_null == 0:
            return CategoricalColumnStats(
                column=col,
                count=0,
                missing_count=missing_count,
                unique_count=0,
                top_values=[],
            )

        counts = non_null.astype(str).value_counts().head(5)
        top_values = [
            ValueFrequency(
                value=str(val),
                count=int(cnt),
                percentage=round((int(cnt) / total_non_null) * 100.0, 2),
            )
            for val, cnt in counts.items()
        ]

        return CategoricalColumnStats(
            column=col,
            count=total_non_null,
            missing_count=missing_count,
            unique_count=int(non_null.nunique()),
            top_values=top_values,
        )

    def _profile_datetime(self, df: pd.DataFrame, col: str) -> DatetimeColumnStats:
        """Compute min/max timestamps and inferred granularity for a datetime column."""
        series = df[col]
        missing_count = int(series.isna().sum())
        non_null = series.dropna()

        if non_null.empty:
            return DatetimeColumnStats(column=col, count=0, missing_count=missing_count)

        return DatetimeColumnStats(
            column=col,
            count=int(len(non_null)),
            missing_count=missing_count,
            min_timestamp=non_null.min().isoformat(),
            max_timestamp=non_null.max().isoformat(),
            inferred_granularity=self._infer_granularity(non_null),
        )

    def _compute_correlations(
        self, df: pd.DataFrame, numeric_cols: List[str]
    ) -> Tuple[List[CorrelationPair], List[CorrelationPair]]:
        """Compute top-5 positive and top-5 negative pairwise Pearson correlations."""
        if len(numeric_cols) < 2:
            return [], []

        clean_numeric = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        corr_matrix = clean_numeric.corr(method="pearson")

        pairs: List[CorrelationPair] = []
        cols = list(corr_matrix.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = self._safe_float(corr_matrix.iloc[i, j])
                if val is not None:
                    pairs.append(
                        CorrelationPair(column_a=cols[i], column_b=cols[j], correlation=val)
                    )

        positives = sorted(
            [p for p in pairs if p.correlation > 0],
            key=lambda p: p.correlation,
            reverse=True,
        )[:5]
        negatives = sorted(
            [p for p in pairs if p.correlation < 0],
            key=lambda p: p.correlation,
        )[:5]
        return positives, negatives

    def analyze(self, df: pd.DataFrame) -> EDAReport:
        """Run full deterministic EDA profiling on a Pandas DataFrame."""
        row_count = int(len(df))
        column_count = int(len(df.columns))

        numeric_stats: List[NumericColumnStats] = []
        categorical_stats: List[CategoricalColumnStats] = []
        datetime_stats: List[DatetimeColumnStats] = []
        numeric_col_names: List[str] = []

        missing_counts: Dict[str, int] = {}
        missing_percentages: Dict[str, float] = {}
        constant_columns: List[str] = []
        high_cardinality_ids: List[str] = []

        for col in df.columns:
            col_name = str(col)
            series = df[col]
            miss_cnt = int(series.isna().sum())
            missing_counts[col_name] = miss_cnt
            missing_percentages[col_name] = (
                round((miss_cnt / row_count) * 100.0, 2) if row_count > 0 else 0.0
            )

            non_null = series.dropna()
            nunique = int(non_null.nunique()) if not non_null.empty else 0
            if nunique <= 1 and row_count > 0:
                constant_columns.append(col_name)

            is_bool = pd.api.types.is_bool_dtype(series)
            is_num = pd.api.types.is_numeric_dtype(series) and not is_bool
            is_dt = pd.api.types.is_datetime64_any_dtype(series)

            if not is_num and not is_bool and len(non_null) >= 10:
                if (nunique / len(non_null)) >= 0.95:
                    high_cardinality_ids.append(col_name)
            elif pd.api.types.is_integer_dtype(series) and len(non_null) >= 10:
                if (nunique / len(non_null)) == 1.0 and "id" in col_name.lower():
                    high_cardinality_ids.append(col_name)

            if is_dt:
                datetime_stats.append(self._profile_datetime(df, col_name))
            elif is_num:
                numeric_col_names.append(col_name)
                numeric_stats.append(self._profile_numeric(df, col_name))
            else:
                categorical_stats.append(self._profile_categorical(df, col_name))

        duplicate_count = int(df.duplicated().sum()) if row_count > 0 else 0
        pos_corr, neg_corr = self._compute_correlations(df, numeric_col_names)

        quality = DataQualityMetrics(
            duplicate_row_count=duplicate_count,
            missing_counts=missing_counts,
            missing_percentages=missing_percentages,
            constant_columns=constant_columns,
            high_cardinality_id_columns=high_cardinality_ids,
        )

        return EDAReport(
            row_count=row_count,
            column_count=column_count,
            numeric_columns=numeric_stats,
            categorical_columns=categorical_stats,
            datetime_columns=datetime_stats,
            data_quality=quality,
            top_positive_correlations=pos_corr,
            top_negative_correlations=neg_corr,
        )
