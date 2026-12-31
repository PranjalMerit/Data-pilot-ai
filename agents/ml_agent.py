"""Machine Learning (ML) Agent for automated model selection, training, and evaluation."""

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel, Field

from agents.llm_client import LLMClient
from agents.state import DataPilotState
from backend.app.services.ml_runner import MLResults, MLRunner

ML_SELECTION_SYSTEM_PROMPT = """You are the Machine Learning (ML) Agent for DataPilot AI.
Given the ExecutionPlan and dataset column schema, select the best model_choice ('ridge', 'random_forest', or 'xgboost'),
confirm the target_column, feature_columns, and date_column (required for forecasting).
Never invent column names not present in the dataset."""


class MLModelSelection(BaseModel):
    """Structured model configuration selected by the ML Agent."""

    model_choice: str = Field(default="random_forest")
    target_column: str
    feature_columns: List[str] = Field(default_factory=list)
    date_column: Optional[str] = None


class MLAgent:
    """Selects ML algorithms and executes leak-free training/evaluation via MLRunner."""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        ml_runner: Optional[MLRunner] = None,
    ) -> None:
        self.llm_client = llm_client or LLMClient(temperature=0.0)
        self.ml_runner = ml_runner or MLRunner()

    @staticmethod
    def _load_dataset(path_str: str) -> pd.DataFrame:
        path = Path(path_str)
        if path.suffix.lower() == ".parquet":
            return pd.read_parquet(path)
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        return pd.read_excel(path)

    @staticmethod
    def _find_datetime_column(df: pd.DataFrame, preferred: Optional[str] = None) -> Optional[str]:
        """Return a valid datetime or date-parseable column name, or None if unavailable."""
        def _is_parseable_datetime(series: pd.Series) -> bool:
            if pd.api.types.is_datetime64_any_dtype(series):
                return True
            if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
                return False
            sample = series.dropna().astype(str).head(20)
            if sample.empty:
                return False
            parsed = pd.to_datetime(sample, errors="coerce")
            return float(parsed.notna().mean()) >= 0.8

        if preferred and preferred in df.columns and _is_parseable_datetime(df[preferred]):
            return preferred

        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                return col

        date_hints = ("date", "time", "month", "year", "period", "day", "week", "quarter")
        for col in df.columns:
            if any(hint in col.lower() for hint in date_hints) and _is_parseable_datetime(df[col]):
                return col

        for col in df.columns:
            if _is_parseable_datetime(df[col]):
                return col

        return None

    def run(self, state: DataPilotState) -> Dict[str, Any]:
        """Select model family and run leak-free training via MLRunner."""
        job_id = state.get("job_id", "unassigned")
        plan = state.get("execution_plan") or {}
        task_type = plan.get("ml_task_type", "regression")
        dataset_path = state.get("cleaned_dataset_path") or state["dataset_path"]

        df = self._load_dataset(dataset_path)
        prompt = (
            f"USER REQUEST: {state.get('user_prompt', '')}\n"
            f"TASK TYPE: {task_type}\n"
            f"PLANNED TARGET: {plan.get('target_column')}\n"
            f"PLANNED FEATURES: {plan.get('feature_columns', [])}\n"
            f"AVAILABLE COLUMNS: {list(df.columns)}\n"
            "Select the optimal model_choice, target_column, feature_columns, and date_column (if forecasting)."
        )

        selection, telemetry = self.llm_client.generate_structured(
            prompt=prompt,
            schema=MLModelSelection,
            system_prompt=ML_SELECTION_SYSTEM_PROMPT,
            agent_name="ml_agent",
            job_id=job_id,
        )

        target_col = selection.target_column
        if target_col not in df.columns:
            planned_target = plan.get("target_column")
            if planned_target and planned_target in df.columns:
                target_col = planned_target
            else:
                num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
                target_col = num_cols[-1] if num_cols else str(df.columns[-1])

        valid_features = [c for c in selection.feature_columns if c in df.columns and c != target_col]

        if task_type == "forecasting":
            date_col = self._find_datetime_column(df, selection.date_column)
            if date_col is not None:
                ml_results: MLResults = self.ml_runner.run_forecasting(
                    df=df,
                    date_column=date_col,
                    target_column=target_col,
                    model_choice=selection.model_choice,
                )
            else:
                # Graceful fallback to regression when no datetime column exists
                ml_results = self.ml_runner.run_regression(
                    df=df,
                    target_column=target_col,
                    feature_columns=valid_features or None,
                    model_choice=selection.model_choice,
                )
        elif task_type == "classification":
            ml_results = self.ml_runner.run_classification(
                df=df,
                target_column=target_col,
                feature_columns=valid_features or None,
                model_choice=selection.model_choice,
            )
        else:
            ml_results = self.ml_runner.run_regression(
                df=df,
                target_column=target_col,
                feature_columns=valid_features or None,
                model_choice=selection.model_choice,
            )

        return {
            "ml_results": ml_results.model_dump(),
            "current_step": "ml_completed",
            "telemetry_logs": [telemetry.model_dump()],
        }
