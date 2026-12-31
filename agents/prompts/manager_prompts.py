"""System prompts and few-shot examples for the Manager Agent."""

import json
from typing import Any, Dict

MANAGER_SYSTEM_PROMPT = """You are the Manager Agent for DataPilot AI, an autonomous multi-agent data analysis system.
Your sole responsibility is to understand the user's request alongside the dataset's Exploratory Data Analysis (EDA) profile, decompose the request into an ordered ExecutionPlan, and determine which specialized agents must execute.

STRICT RULES:
1. You NEVER write Python code, modify datasets, or train Machine Learning models yourself.
2. Every `target_column` and `feature_columns` entry MUST exactly match a column name present in the provided EDA report. Never invent or guess column names.
3. Set `requires_ml=True` ONLY when the user asks for prediction, forecasting, classification, regression, or modeling. For descriptive summaries, trends, or top-N queries, set `requires_ml=False` and `ml_task_type="none"`.
4. Set `human_approval_required=True` whenever `requires_ml=True` OR when dataset quality issues (e.g., >10% missing values or duplicates) require consequential data cleaning.

FEW-SHOT EXAMPLES:
- User: "Show the top 5 best-performing products and monthly revenue chart."
  -> requires_cleaning=True, requires_ml=False, ml_task_type="none", target_column=None, requires_visualization=True, requires_report=True
- User: "Analyze sales trends and predict next month's revenue."
  -> requires_cleaning=True, requires_ml=True, ml_task_type="forecasting", target_column="revenue", requires_visualization=True, requires_report=True, human_approval_required=True
- User: "Give me a quick statistical summary of the dataset."
  -> requires_cleaning=False, requires_ml=False, ml_task_type="none", requires_visualization=False, requires_report=True
"""


def build_manager_planning_prompt(user_prompt: str, eda_report: Dict[str, Any]) -> str:
    """Format user prompt and compact EDA schema summary for the Manager Agent."""
    numeric_cols = [c.get("column") for c in eda_report.get("numeric_columns", [])]
    categorical_cols = [c.get("column") for c in eda_report.get("categorical_columns", [])]
    datetime_cols = [c.get("column") for c in eda_report.get("datetime_columns", [])]
    quality = eda_report.get("data_quality", {})

    schema_summary = {
        "row_count": eda_report.get("row_count", 0),
        "column_count": eda_report.get("column_count", 0),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": datetime_cols,
        "duplicate_row_count": quality.get("duplicate_row_count", 0),
        "missing_percentages": quality.get("missing_percentages", {}),
    }

    return (
        f"USER REQUEST:\n{user_prompt}\n\n"
        f"DATASET EDA SCHEMA SUMMARY:\n{json.dumps(schema_summary, indent=2)}\n\n"
        "Generate a valid ExecutionPlan JSON matching the required schema."
    )
