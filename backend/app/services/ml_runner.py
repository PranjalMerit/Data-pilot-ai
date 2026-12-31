"""Deterministic, leak-free Scikit-learn and XGBoost training & evaluation runner."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class FeatureImportanceItem(BaseModel):
    """Feature importance entry extracted from a trained model."""

    feature: str
    importance: float


class PredictionPoint(BaseModel):
    """Single actual vs. predicted observation (or future forecast)."""

    label: str
    actual: Optional[float] = None
    predicted: float


class MLResults(BaseModel):
    """Standardized Machine Learning evaluation and prediction output."""

    task_type: str
    model_name: str
    target_column: str
    metrics: Dict[str, float] = Field(default_factory=dict)
    feature_importances: List[FeatureImportanceItem] = Field(default_factory=list)
    predictions: List[PredictionPoint] = Field(default_factory=list)
    next_period_forecast: Optional[float] = None


class MLRunner:
    """Executes leak-free regression, classification, and chronological forecasting."""

    @staticmethod
    def _build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
        """Build a ColumnTransformer fit strictly on training data."""
        num_cols = [
            c for c in X_train.columns
            if pd.api.types.is_numeric_dtype(X_train[c]) and not pd.api.types.is_bool_dtype(X_train[c])
        ]
        cat_cols = [c for c in X_train.columns if c not in num_cols]

        transformers = []
        if num_cols:
            num_pipe = Pipeline(
                [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
            )
            transformers.append(("num", num_pipe, num_cols))
        if cat_cols:
            cat_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]
            )
            transformers.append(("cat", cat_pipe, cat_cols))

        return ColumnTransformer(transformers=transformers, remainder="drop")

    @staticmethod
    def _extract_feature_importances(
        pipeline: Pipeline, top_k: int = 10
    ) -> List[FeatureImportanceItem]:
        """Extract top-K feature importances or absolute coefficients from a fitted pipeline."""
        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]

        try:
            feature_names = list(preprocessor.get_feature_names_out())
        except Exception:
            feature_names = []

        if hasattr(model, "feature_importances_"):
            raw_imp = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, dtype=float)
            raw_imp = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
        else:
            return []

        if len(feature_names) != len(raw_imp):
            feature_names = [f"feature_{i}" for i in range(len(raw_imp))]

        pairs = sorted(
            zip(feature_names, raw_imp),
            key=lambda x: float(x[1]),
            reverse=True,
        )[:top_k]

        return [
            FeatureImportanceItem(feature=str(name), importance=round(float(val), 6))
            for name, val in pairs
        ]

    @staticmethod
    def _select_regressor(model_choice: str):
        """Instantiate requested regression estimator."""
        choice = model_choice.lower()
        if choice == "xgboost":
            try:
                from xgboost import XGBRegressor
                return XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
            except ImportError:
                return RandomForestRegressor(n_estimators=100, random_state=42)
        if choice == "random_forest":
            return RandomForestRegressor(n_estimators=100, random_state=42)
        return Ridge(alpha=1.0)

    @staticmethod
    def _select_classifier(model_choice: str):
        """Instantiate requested classification estimator."""
        choice = model_choice.lower()
        if choice == "xgboost":
            try:
                from xgboost import XGBClassifier
                return XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
            except ImportError:
                return RandomForestClassifier(n_estimators=100, random_state=42)
        if choice == "random_forest":
            return RandomForestClassifier(n_estimators=100, random_state=42)
        return LogisticRegression(max_iter=1000, random_state=42)

    def run_regression(
        self,
        df: pd.DataFrame,
        target_column: str,
        feature_columns: Optional[List[str]] = None,
        model_choice: str = "random_forest",
    ) -> MLResults:
        """Train and evaluate a leak-free regression pipeline."""
        clean = df.dropna(subset=[target_column]).copy()
        features = [c for c in (feature_columns or list(clean.columns)) if c != target_column and c in clean.columns]
        X = clean[features]
        y = clean[target_column].astype(float)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        estimator = self._select_regressor(model_choice)
        pipeline = Pipeline([("preprocessor", self._build_preprocessor(X_train)), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))

        points = [
            PredictionPoint(label=f"test_{i}", actual=round(float(a), 4), predicted=round(float(p), 4))
            for i, (a, p) in enumerate(zip(y_test.iloc[:50], preds[:50]))
        ]

        return MLResults(
            task_type="regression",
            model_name=type(estimator).__name__,
            target_column=target_column,
            metrics={"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)},
            feature_importances=self._extract_feature_importances(pipeline),
            predictions=points,
        )

    def run_classification(
        self,
        df: pd.DataFrame,
        target_column: str,
        feature_columns: Optional[List[str]] = None,
        model_choice: str = "random_forest",
    ) -> MLResults:
        """Train and evaluate a leak-free stratified classification pipeline."""
        clean = df.dropna(subset=[target_column]).copy()
        features = [c for c in (feature_columns or list(clean.columns)) if c != target_column and c in clean.columns]
        X = clean[features]
        y = clean[target_column]

        stratify_arg = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify_arg
        )

        estimator = self._select_classifier(model_choice)
        pipeline = Pipeline([("preprocessor", self._build_preprocessor(X_train)), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
        metrics: Dict[str, float] = {"accuracy": round(acc, 4), "f1_weighted": round(f1, 4)}

        if hasattr(pipeline, "predict_proba") and y_test.nunique() == 2:
            probs = pipeline.predict_proba(X_test)[:, 1]
            metrics["roc_auc"] = round(float(roc_auc_score(y_test, probs)), 4)

        return MLResults(
            task_type="classification",
            model_name=type(estimator).__name__,
            target_column=target_column,
            metrics=metrics,
            feature_importances=self._extract_feature_importances(pipeline),
        )

    def run_forecasting(
        self,
        df: pd.DataFrame,
        date_column: str,
        target_column: str,
        model_choice: str = "ridge",
    ) -> MLResults:
        """Train a chronological time-series forecasting model without future data leakage."""
        ts_df = df[[date_column, target_column]].dropna().copy()
        ts_df[date_column] = pd.to_datetime(ts_df[date_column])
        ts_df = ts_df.sort_values(date_column).reset_index(drop=True)

        # Aggregate by date in case multiple transactions exist per timestamp
        ts_df = ts_df.groupby(date_column, as_index=False)[target_column].sum()
        ts_df["time_idx"] = np.arange(len(ts_df), dtype=float)
        ts_df["lag_1"] = ts_df[target_column].shift(1)
        ts_df["lag_2"] = ts_df[target_column].shift(2)
        ts_df = ts_df.dropna().reset_index(drop=True)

        feature_cols = ["time_idx", "lag_1", "lag_2"]
        split_idx = max(1, int(len(ts_df) * 0.8))
        train_df = ts_df.iloc[:split_idx]
        test_df = ts_df.iloc[split_idx:]

        X_train, y_train = train_df[feature_cols], train_df[target_column].astype(float)
        X_test, y_test = test_df[feature_cols], test_df[target_column].astype(float)

        estimator = self._select_regressor(model_choice)
        pipeline = Pipeline([("preprocessor", self._build_preprocessor(X_train)), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds)) if len(y_test) >= 2 else 0.0

        points = [
            PredictionPoint(
                label=pd.Timestamp(dt).strftime("%Y-%m-%d"),
                actual=round(float(a), 4),
                predicted=round(float(p), 4),
            )
            for dt, a, p in zip(test_df[date_column], y_test, preds)
        ]

        # Predict 1 step ahead beyond the last observed period
        last_row = ts_df.iloc[-1]
        next_features = pd.DataFrame(
            [
                {
                    "time_idx": float(last_row["time_idx"]) + 1.0,
                    "lag_1": float(last_row[target_column]),
                    "lag_2": float(last_row["lag_1"]),
                }
            ]
        )
        next_pred = float(pipeline.predict(next_features)[0])

        return MLResults(
            task_type="forecasting",
            model_name=type(estimator).__name__,
            target_column=target_column,
            metrics={"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)},
            feature_importances=self._extract_feature_importances(pipeline),
            predictions=points,
            next_period_forecast=round(next_pred, 4),
        )
