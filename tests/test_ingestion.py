"""Unit and security tests for Day 2 DatasetIngestor service."""

import io
import json
from pathlib import Path

import pandas as pd
import pytest

from backend.app.services.ingestion import DatasetIngestor, DatasetValidationError


@pytest.fixture()
def ingestor(tmp_path: Path) -> DatasetIngestor:
    """Create a DatasetIngestor isolated to a pytest temporary directory."""
    return DatasetIngestor(upload_root=tmp_path / "uploads", max_size_mb=1)


def test_ingest_valid_csv_and_normalize_columns(ingestor: DatasetIngestor):
    """Valid CSV ingests cleanly, normalizes headers, and returns JSON-safe preview."""
    csv_data = '"  Product \nName ", Revenue , Notes\nWidget A,120.5,\nWidget B,99.0,Promo\n'
    summary, df = ingestor.ingest("sales_data.csv", csv_data.encode("utf-8"))

    assert summary.row_count == 2
    assert summary.column_count == 3
    assert list(df.columns) == ["Product Name", "Revenue", "Notes"]
    assert len(summary.preview_rows) == 2
    assert summary.preview_rows[0]["Notes"] is None
    # Verify JSON serializability
    json.dumps(summary.model_dump())
    assert Path(summary.storage_path).exists()


def test_ingest_latin1_csv_fallback(ingestor: DatasetIngestor):
    """CSV encoded in Latin-1 (e.g., café) falls back cleanly from UTF-8."""
    csv_text = "Item,Price\nCafé Latte,4.50\nCrème Brûlée,7.25\n"
    summary, df = ingestor.ingest("menu.csv", csv_text.encode("latin-1"))

    assert summary.row_count == 2
    assert df.iloc[0]["Item"] == "Café Latte"


def test_ingest_valid_xlsx(ingestor: DatasetIngestor):
    """Valid .xlsx workbook ingests via openpyxl and extracts metadata."""
    df_src = pd.DataFrame({"OrderID": [101, 102], "Total": [250.0, 410.5]})
    buf = io.BytesIO()
    df_src.to_excel(buf, index=False, engine="openpyxl")

    summary, df = ingestor.ingest("orders.xlsx", buf.getvalue())

    assert summary.row_count == 2
    assert summary.column_count == 2
    assert list(df.columns) == ["OrderID", "Total"]
    assert Path(summary.storage_path).name == "raw_dataset.xlsx"


def test_reject_path_traversal_filename(ingestor: DatasetIngestor):
    """Path traversal attempts in filename must be rejected."""
    with pytest.raises(DatasetValidationError, match="path traversal"):
        ingestor.ingest("../../etc/passwd.csv", b"a,b\n1,2\n")


def test_reject_disguised_executable_as_csv(ingestor: DatasetIngestor):
    """Windows PE executable (.exe) renamed to .csv must be blocked by magic bytes."""
    fake_exe = b"MZ\x90\x00\x03\x00\x00\x00" + b"col1,col2\n"
    with pytest.raises(DatasetValidationError, match="signature"):
        ingestor.ingest("payload.csv", fake_exe)


def test_reject_corrupted_xlsx(ingestor: DatasetIngestor):
    """Corrupted bytes with .xlsx extension must fail ZIP/OOXML signature check."""
    with pytest.raises(DatasetValidationError, match="OOXML"):
        ingestor.ingest("broken.xlsx", b"not_a_real_excel_file")


def test_reject_oversized_payload(ingestor: DatasetIngestor):
    """Payloads exceeding max_size_mb (1 MB in fixture) must be rejected."""
    oversized = b"a,b\n" + (b"1,2\n" * 300_000)  # > 1 MB
    with pytest.raises(DatasetValidationError, match="exceeds maximum"):
        ingestor.ingest("huge.csv", oversized)


def test_reject_unsupported_extension(ingestor: DatasetIngestor):
    """Unsupported file extensions like .json or .txt must be rejected."""
    with pytest.raises(DatasetValidationError, match="Unsupported file extension"):
        ingestor.ingest("data.json", b'{"a": 1}')
