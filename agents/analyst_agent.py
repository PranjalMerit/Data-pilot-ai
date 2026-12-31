"""Data Analyst Agent for tool-bound data cleaning and sandboxed Pandas EDA."""

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel, Field

from agents.llm_client import LLMClient
from agents.prompts.analyst_prompts import (
    ANALYST_CLEANING_SYSTEM_PROMPT,
    ANALYST_CODE_SYSTEM_PROMPT,
    build_analysis_code_prompt,
    build_cleaning_prompt,
)
from agents.state import DataPilotState
from backend.app.schemas.cleaning import CleaningAuditLog, CleaningConfig
from backend.app.services.cleaner import DataCleaner
from sandbox.ast_validator import SecurityViolationError
from sandbox.executor import SandboxExecutionResult, SandboxTimeoutError, SandboxedExecutor


class GeneratedAnalysisCode(BaseModel):
    """Structured code output from the Data Analyst Agent."""

    python_code: str
    rationale: str = ""


class AnalysisFindings(BaseModel):
    """Structured analytical output produced by the Data Analyst Agent."""

    key_metrics: Dict[str, Any] = Field(default_factory=dict)
    grouped_tables: Dict[str, Any] = Field(default_factory=dict)
    anomalies_detected: List[str] = Field(default_factory=list)
    cleaning_summary: Optional[CleaningAuditLog] = None
    generated_code: str = ""
    stdout: str = ""


class DataAnalystAgentError(RuntimeError):
    """Raised when the Data Analyst Agent exhausts retries without valid sandbox output."""


class DataAnalystAgent:
    """Executes deterministic data cleaning and sandboxed Pandas aggregations."""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        cleaner: Optional[DataCleaner] = None,
        sandbox: Optional[SandboxedExecutor] = None,
        max_code_retries: int = 2,
    ) -> None:
        self.llm_client = llm_client or LLMClient(temperature=0.0)
        self.cleaner = cleaner or DataCleaner()
        self.sandbox = sandbox or SandboxedExecutor()
        self.max_code_retries = max_code_retries

    @staticmethod
    def _load_raw_dataframe(dataset_path: str) -> pd.DataFrame:
        """Load CSV, Excel, or Parquet dataset from disk."""
        path = Path(dataset_path)
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            return pd.read_parquet(path)
        if suffix == ".csv":
            try:
                return pd.read_csv(path, encoding="utf-8")
            except UnicodeDecodeError:
                return pd.read_csv(path, encoding="latin-1")
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(path)
        raise ValueError(f"Unsupported dataset extension: {suffix}")

    def run_cleaning_pipeline(
        self,
        dataset_path: str,
        config: CleaningConfig,
        output_path: Path,
    ) -> CleaningAuditLog:
        """Controlled tool: clean raw dataset and persist as Parquet."""
        df = self._load_raw_dataframe(dataset_path)
        _, audit_log = self.cleaner.apply(df, config, output_path=output_path)
        return audit_log

    def execute_analysis_code(self, code: str, dataset_path: str) -> SandboxExecutionResult:
        """Controlled tool: execute Pandas code strictly inside SandboxedExecutor."""
        return self.sandbox.run(code=code, dataset_path=dataset_path)

    def run(self, state: DataPilotState) -> Dict[str, Any]:
        """Execute cleaning (if planned) and sandboxed Pandas analysis with bounded retries."""
        job_id = state.get("job_id", "unassigned")
        user_prompt = state.get("user_prompt", "")
        raw_path = state["dataset_path"]
        eda_report = state.get("eda_report") or {}
        execution_plan = state.get("execution_plan") or {}

        telemetry_entries: List[Dict[str, Any]] = []
        requires_cleaning = execution_plan.get("requires_cleaning", True)

        # Step 1: Data Cleaning
        cleaned_path = Path(raw_path).parent / "cleaned_dataset.parquet"
        if requires_cleaning:
            cleaning_prompt = build_cleaning_prompt(user_prompt, eda_report, execution_plan)
            cleaning_cfg, clean_tel = self.llm_client.generate_structured(
                prompt=cleaning_prompt,
                schema=CleaningConfig,
                system_prompt=ANALYST_CLEANING_SYSTEM_PROMPT,
                agent_name="data_analyst_cleaning",
                job_id=job_id,
            )
            telemetry_entries.append(clean_tel.model_dump())
            audit_log = self.run_cleaning_pipeline(raw_path, cleaning_cfg, cleaned_path)
            target_dataset_path = str(cleaned_path)
        else:
            audit_log = CleaningAuditLog(
                rows_before=int(eda_report.get("row_count", 0)),
                rows_after=int(eda_report.get("row_count", 0)),
                duplicates_removed=0,
                cleaned_dataset_path=raw_path,
            )
            target_dataset_path = raw_path

        # Step 2: Sandboxed Pandas Analysis with up to `max_code_retries` self-corrections
        last_error: Optional[str] = None
        last_code = ""
        exec_result: Optional[SandboxExecutionResult] = None

        for _ in range(self.max_code_retries + 1):
            code_prompt = build_analysis_code_prompt(
                user_prompt=user_prompt,
                eda_report=eda_report,
                cleaning_audit=audit_log.model_dump(),
                previous_error=last_error,
            )
            code_obj, code_tel = self.llm_client.generate_structured(
                prompt=code_prompt,
                schema=GeneratedAnalysisCode,
                system_prompt=ANALYST_CODE_SYSTEM_PROMPT,
                agent_name="data_analyst_code",
                job_id=job_id,
            )
            telemetry_entries.append(code_tel.model_dump())
            last_code = code_obj.python_code

            try:
                exec_result = self.execute_analysis_code(last_code, target_dataset_path)
                if exec_result.success:
                    break
                last_error = exec_result.error or exec_result.stderr or "Unknown sandbox execution error."
            except (SecurityViolationError, SandboxTimeoutError) as exc:
                last_error = str(exc)
                exec_result = None

        if exec_result is None or not exec_result.success:
            raise DataAnalystAgentError(
                f"DataAnalystAgent failed after {self.max_code_retries + 1} attempts. Last error: {last_error}"
            )

        raw_res = exec_result.result or {}
        findings = AnalysisFindings(
            key_metrics=raw_res.get("key_metrics", {}),
            grouped_tables=raw_res.get("grouped_tables", {}),
            anomalies_detected=raw_res.get("anomalies_detected", []),
            cleaning_summary=audit_log,
            generated_code=last_code,
            stdout=exec_result.stdout,
        )

        return {
            "cleaned_dataset_path": target_dataset_path,
            "analysis_results": findings.model_dump(),
            "current_step": "data_analyst_completed",
            "telemetry_logs": telemetry_entries,
        }
