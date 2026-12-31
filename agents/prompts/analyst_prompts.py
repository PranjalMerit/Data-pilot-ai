"""System prompts for the Data Analyst Agent."""

import json
from typing import Any, Dict, Optional

ANALYST_CLEANING_SYSTEM_PROMPT = """You are the Data Analyst Agent for DataPilot AI.
Given an Exploratory Data Analysis (EDA) report and the Manager's ExecutionPlan, output a valid CleaningConfig JSON.

RULES:
1. Only reference column names that exist in the EDA report.
2. Choose `median` for skewed numeric columns, `mean` for symmetric numeric columns, and `mode` or `constant` ("Unknown") for categorical columns.
3. Include date/timestamp string columns in `datetime_columns` if they represent dates.
4. Set `drop_duplicates=True` unless duplicates are meaningful.
"""

ANALYST_CODE_SYSTEM_PROMPT = """You are the Data Analyst Agent for DataPilot AI.
Write clean, vectorized Python/Pandas code to answer the user's analytical request using the pre-loaded DataFrame `df`.

STRICT SANDBOX RULES:
1. `df`, `pd`, `np`, `math`, `datetime`, `json`, and `result` (an empty dict) are already in scope.
2. NEVER import `os`, `sys`, `subprocess`, `open`, or any dunder attributes (`__builtins__`, etc.).
3. Store all computed metrics in `result["key_metrics"]` (dict of scalar numbers/strings) and any summary tables in `result["grouped_tables"]` (dict of list-of-records or key->value dicts).
4. Store any notable anomalies in `result["anomalies_detected"]` (list of strings).
5. Always convert NumPy/Pandas scalars to native Python `float`/`int`/`str` so JSON serialization succeeds.
"""


def build_cleaning_prompt(user_prompt: str, eda_report: Dict[str, Any], execution_plan: Dict[str, Any]) -> str:
    """Build prompt for selecting CleaningConfig."""
    return (
        f"USER REQUEST: {user_prompt}\n\n"
        f"EXECUTION PLAN: {json.dumps(execution_plan, indent=2)}\n\n"
        f"EDA REPORT: {json.dumps(eda_report, indent=2)}\n\n"
        "Return a valid CleaningConfig JSON."
    )


def build_analysis_code_prompt(
    user_prompt: str,
    eda_report: Dict[str, Any],
    cleaning_audit: Dict[str, Any],
    previous_error: Optional[str] = None,
) -> str:
    """Build prompt for generating sandboxed Pandas analysis code."""
    cols = []
    for group in ("numeric_columns", "categorical_columns", "datetime_columns"):
        for item in eda_report.get(group, []):
            if item.get("column"):
                cols.append(item["column"])

    prompt = (
        f"USER REQUEST: {user_prompt}\n\n"
        f"AVAILABLE COLUMNS: {cols}\n\n"
        f"CLEANING AUDIT: {json.dumps(cleaning_audit, indent=2)}\n\n"
        "Write Python code that computes the requested aggregations and populates `result`."
    )
    if previous_error:
        prompt += (
            f"\n\nPREVIOUS EXECUTION FAILED WITH ERROR:\n{previous_error}\n"
            "Fix the code and avoid the error above."
        )
    return prompt
