"""Adversarial security, timeout, and functional tests for Day 5 SandboxedExecutor."""

from pathlib import Path

import pandas as pd
import pytest

from sandbox.ast_validator import SecurityViolationError
from sandbox.executor import SandboxTimeoutError, SandboxedExecutor


@pytest.fixture()
def sample_parquet(tmp_path: Path) -> str:
    """Create a sample Parquet dataset for sandbox execution tests."""
    df = pd.DataFrame(
        {
            "product": ["Alpha", "Beta", "Alpha", "Gamma"],
            "revenue": [100.0, 200.0, 150.0, 300.0],
        }
    )
    path = tmp_path / "cleaned_dataset.parquet"
    df.to_parquet(path, index=False)
    return str(path)


def test_valid_pandas_aggregation(sample_parquet: str):
    """Valid Pandas code runs in the isolated subprocess and returns structured result."""
    code = """
grouped = df.groupby("product")["revenue"].sum().to_dict()
result["total_revenue"] = float(df["revenue"].sum())
result["by_product"] = grouped
print("Aggregation complete")
"""
    exec_result = SandboxedExecutor().run(code, sample_parquet, timeout_sec=10)

    assert exec_result.success is True
    assert "Aggregation complete" in exec_result.stdout
    assert exec_result.result["total_revenue"] == 750.0
    assert exec_result.result["by_product"]["Alpha"] == 250.0


def test_block_os_import(sample_parquet: str):
    """Importing os must be blocked by ASTSecurityValidator."""
    with pytest.raises(SecurityViolationError, match="Forbidden import 'os'"):
        SandboxedExecutor().run("import os\nresult['cwd'] = os.getcwd()", sample_parquet)


def test_block_subprocess_from_import(sample_parquet: str):
    """Importing from subprocess must be blocked."""
    with pytest.raises(SecurityViolationError, match="Forbidden import from 'subprocess'"):
        SandboxedExecutor().run("from subprocess import run\nrun(['whoami'])", sample_parquet)


def test_block_open_file_exfiltration(sample_parquet: str):
    """Calling open() to read host files must be blocked."""
    with pytest.raises(SecurityViolationError, match="Forbidden built-in call 'open\\(\\)'"):
        SandboxedExecutor().run("data = open('/etc/passwd').read()", sample_parquet)


def test_block_eval_and_exec(sample_parquet: str):
    """Calling eval() or exec() must be blocked."""
    with pytest.raises(SecurityViolationError, match="Forbidden built-in call 'eval\\(\\)'"):
        SandboxedExecutor().run("eval('1 + 1')", sample_parquet)

    with pytest.raises(SecurityViolationError, match="Forbidden built-in call 'exec\\(\\)'"):
        SandboxedExecutor().run("exec('x = 1')", sample_parquet)


def test_block_dunder_subclasses_bypass(sample_parquet: str):
    """Dunder attribute chains like ().__class__.__bases__ must be blocked."""
    code = "x = ().__class__.__bases__[0].__subclasses__()"
    with pytest.raises(SecurityViolationError, match="Forbidden dunder attribute"):
        SandboxedExecutor().run(code, sample_parquet)


def test_block_builtins_access(sample_parquet: str):
    """Direct __builtins__ identifier access must be blocked."""
    with pytest.raises(SecurityViolationError, match="Forbidden dunder identifier"):
        SandboxedExecutor().run("b = __builtins__", sample_parquet)


def test_block_getattr_bypass(sample_parquet: str):
    """Calling getattr() to dynamically resolve attributes must be blocked."""
    with pytest.raises(SecurityViolationError, match="Forbidden built-in call 'getattr\\(\\)'"):
        SandboxedExecutor().run("getattr(df, 'columns')", sample_parquet)


def test_infinite_loop_timeout(sample_parquet: str):
    """Infinite loops must be terminated and raise SandboxTimeoutError."""
    code = "while True:\n    pass"
    with pytest.raises(SandboxTimeoutError, match="exceeded timeout"):
        SandboxedExecutor().run(code, sample_parquet, timeout_sec=2)


def test_runtime_key_error_captured_cleanly(sample_parquet: str):
    """Runtime errors inside valid AST code return success=False with traceback."""
    code = "x = df['non_existent_column'].sum()"
    exec_result = SandboxedExecutor().run(code, sample_parquet, timeout_sec=10)

    assert exec_result.success is False
    assert "KeyError" in (exec_result.error or "")
