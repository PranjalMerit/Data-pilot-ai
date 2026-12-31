"""Isolated subprocess Python executor with timeouts and restricted namespace."""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

from backend.app.core.config import settings
from sandbox.ast_validator import ASTSecurityValidator


class SandboxTimeoutError(TimeoutError):
    """Raised when sandboxed code exceeds the configured wall-clock timeout."""


class SandboxExecutionResult(BaseModel):
    """Structured output returned by SandboxedExecutor."""

    success: bool
    stdout: str = ""
    stderr: str = ""
    result: Optional[Dict[str, Any]] = None
    duration_ms: int = Field(ge=0)
    error: Optional[str] = None


_RUNNER_TEMPLATE = textwrap.dedent(
    """
    import json
    import math
    import datetime
    import sys
    import traceback
    import numpy as np
    import pandas as pd

    dataset_path = sys.argv[1]
    code_path = sys.argv[2]
    result_path = sys.argv[3]

    if dataset_path.endswith(".parquet"):
        df = pd.read_parquet(dataset_path)
    elif dataset_path.endswith(".csv"):
        df = pd.read_csv(dataset_path)
    elif dataset_path.endswith((".xlsx", ".xls")):
        df = pd.read_excel(dataset_path)
    else:
        raise ValueError(f"Unsupported dataset format: {dataset_path}")

    with open(code_path, "r", encoding="utf-8") as f:
        user_code = f.read()

    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "print": print,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "ValueError": ValueError,
        "KeyError": KeyError,
        "TypeError": TypeError,
        "__import__": __import__,
    }

    namespace = {
        "__builtins__": safe_builtins,
        "pd": pd,
        "np": np,
        "math": math,
        "datetime": datetime,
        "json": json,
        "df": df,
        "result": {},
    }

    try:
        exec(compile(user_code, "<sandbox>", "exec"), namespace, namespace)
        out = namespace.get("result", {})
        if not isinstance(out, dict):
            out = {"value": out}
        with open(result_path, "w", encoding="utf-8") as rf:
            json.dump(out, rf, default=str)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    """
).strip()


class SandboxedExecutor:
    """Executes AST-validated Python code in an isolated subprocess with strict timeouts."""

    def __init__(self, validator: Optional[ASTSecurityValidator] = None) -> None:
        self.validator = validator or ASTSecurityValidator()

    @staticmethod
    def _build_minimal_env() -> Dict[str, str]:
        """Create a minimal environment without leaking host API keys or secrets."""
        env: Dict[str, str] = {}
        for key in ("SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "TEMP", "TMP", "HOME"):
            if key in os.environ:
                env[key] = os.environ[key]
        site_paths = [p for p in sys.path if "site-packages" in p or "dist-packages" in p]
        if site_paths:
            env["PYTHONPATH"] = os.pathsep.join(site_paths)
        return env

    def run(
        self,
        code: str,
        dataset_path: str,
        timeout_sec: Optional[int] = None,
    ) -> SandboxExecutionResult:
        """Validate `code` via AST, then run it in an isolated subprocess against `dataset_path`."""
        self.validator.validate(code)

        resolved_dataset = str(Path(dataset_path).resolve())
        if not Path(resolved_dataset).exists():
            return SandboxExecutionResult(
                success=False,
                duration_ms=0,
                error=f"Dataset file not found: {resolved_dataset}",
            )

        timeout = timeout_sec or settings.SANDBOX_TIMEOUT_SECONDS
        start_time = time.perf_counter()

        with tempfile.TemporaryDirectory(prefix="datapilot_sbx_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            runner_file = tmp_path / "runner.py"
            code_file = tmp_path / "user_script.py"
            result_file = tmp_path / "result.json"

            runner_file.write_text(_RUNNER_TEMPLATE, encoding="utf-8")
            code_file.write_text(code, encoding="utf-8")

            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(runner_file),
                        resolved_dataset,
                        str(code_file),
                        str(result_file),
                    ],
                    cwd=tmp_dir,
                    env=self._build_minimal_env(),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as exc:
                duration_ms = int((time.perf_counter() - start_time) * 1000)
                raise SandboxTimeoutError(
                    f"Sandboxed execution exceeded timeout of {timeout} seconds."
                ) from exc

            duration_ms = int((time.perf_counter() - start_time) * 1000)

            parsed_result: Optional[Dict[str, Any]] = None
            if result_file.exists():
                try:
                    parsed_result = json.loads(result_file.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    parsed_result = None

            if proc.returncode != 0:
                return SandboxExecutionResult(
                    success=False,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    result=parsed_result,
                    duration_ms=duration_ms,
                    error=proc.stderr.strip() or f"Process exited with code {proc.returncode}",
                )

            return SandboxExecutionResult(
                success=True,
                stdout=proc.stdout,
                stderr=proc.stderr,
                result=parsed_result,
                duration_ms=duration_ms,
            )
