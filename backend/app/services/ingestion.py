"""Secure dataset ingestion and validation service for CSV and Excel files."""

import io
import math
import os
import stat
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from backend.app.core.config import settings
from backend.app.schemas.dataset import ColumnSchemaInfo, DatasetProfileSummary

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

# Known executable / binary magic headers to block disguised files (e.g., .exe renamed to .csv)
FORBIDDEN_MAGIC_PREFIXES = (
    b"MZ",        # Windows PE / DOS executable (.exe, .dll)
    b"\x7fELF",   # Linux ELF executable
    b"\xca\xfe\xba\xbe",  # Mach-O universal binary
    b"%PDF-",     # PDF document
    b"\x89PNG",   # PNG image
    b"\xff\xd8\xff",  # JPEG image
)


class DatasetValidationError(ValueError):
    """Raised when an uploaded dataset fails security, format, or size validation."""


class DatasetIngestor:
    """Validates, stores, loads, and profiles uploaded CSV and Excel datasets."""

    def __init__(
        self,
        upload_root: Optional[Path] = None,
        max_size_mb: Optional[int] = None,
    ) -> None:
        self.upload_root = Path(upload_root or settings.UPLOAD_DIR).resolve()
        self.max_size_bytes = (max_size_mb or settings.MAX_UPLOAD_SIZE_MB) * 1024 * 1024

    def validate_file(
        self,
        filename: str,
        file_bytes: bytes,
        content_type: Optional[str] = None,
    ) -> str:
        """Validate filename, extension, payload size, and magic bytes.

        Returns the sanitized lowercase file extension ('.csv', '.xlsx', or '.xls').
        """
        if not filename or not filename.strip():
            raise DatasetValidationError("Filename must not be empty.")

        # Reject path traversal sequences or directory separators explicitly
        if ".." in filename or "/" in filename or "\\" in filename:
            raise DatasetValidationError(
                "Invalid filename: path traversal characters are not permitted."
            )

        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise DatasetValidationError(
                f"Unsupported file extension '{ext}'. Allowed extensions: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
            )

        if not file_bytes:
            raise DatasetValidationError("Uploaded file is empty.")

        if len(file_bytes) > self.max_size_bytes:
            max_mb = self.max_size_bytes // (1024 * 1024)
            raise DatasetValidationError(
                f"File size ({len(file_bytes)} bytes) exceeds maximum allowed limit of {max_mb} MB."
            )

        for prefix in FORBIDDEN_MAGIC_PREFIXES:
            if file_bytes.startswith(prefix):
                raise DatasetValidationError(
                    "File content signature does not match a valid CSV or Excel dataset."
                )

        if ext == ".csv":
            self._validate_csv_content(file_bytes, content_type)
        elif ext == ".xlsx" and not file_bytes.startswith(b"PK\x03\x04"):
            raise DatasetValidationError("Invalid .xlsx file: missing ZIP/OOXML signature.")
        elif ext == ".xls" and not file_bytes.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
            raise DatasetValidationError("Invalid .xls file: missing OLE2 compound document signature.")

        return ext

    @staticmethod
    def _validate_csv_content(file_bytes: bytes, content_type: Optional[str]) -> None:
        """Verify CSV bytes are text-decodable and not binary garbage."""
        if content_type and content_type.lower() in {
            "application/x-msdownload",
            "application/x-executable",
            "application/octet-stream",
        }:
            # Allow octet-stream only if sample bytes look like clean text; reject executables
            if content_type.lower() != "application/octet-stream":
                raise DatasetValidationError(f"Forbidden content type '{content_type}' for CSV.")

        sample = file_bytes[:8192]
        if b"\x00" in sample:
            raise DatasetValidationError("Invalid CSV file: null bytes detected (binary content).")

    def save_raw_dataset(
        self,
        dataset_id: str,
        ext: str,
        file_bytes: bytes,
    ) -> Path:
        """Persist raw dataset in an isolated per-job directory with read-only permissions."""
        safe_id = str(uuid.UUID(dataset_id))  # Validates UUID format strictly
        job_dir = (self.upload_root / safe_id).resolve()
        if self.upload_root not in job_dir.parents:
            raise DatasetValidationError("Resolved storage path escapes upload root.")

        job_dir.mkdir(parents=True, exist_ok=True)
        dest_path = job_dir / f"raw_dataset{ext}"

        # If overwriting in tests, ensure writable first
        if dest_path.exists():
            os.chmod(dest_path, stat.S_IWRITE | stat.S_IREAD)

        dest_path.write_bytes(file_bytes)
        os.chmod(dest_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        return dest_path

    def load_dataframe(self, file_bytes: bytes, ext: str) -> pd.DataFrame:
        """Load CSV (UTF-8 with Latin-1 fallback) or Excel bytes into a normalized DataFrame."""
        buffer = io.BytesIO(file_bytes)
        df: Optional[pd.DataFrame] = None

        if ext == ".csv":
            for encoding in ("utf-8", "utf-8-sig", "latin-1"):
                try:
                    buffer.seek(0)
                    df = pd.read_csv(buffer, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
                except Exception as exc:
                    raise DatasetValidationError(f"Failed to parse CSV file: {exc}") from exc
            if df is None:
                raise DatasetValidationError("Unable to decode CSV file using UTF-8 or Latin-1.")
        elif ext == ".xlsx":
            try:
                df = pd.read_excel(buffer, engine="openpyxl")
            except Exception as exc:
                raise DatasetValidationError(f"Failed to parse .xlsx Excel file: {exc}") from exc
        elif ext == ".xls":
            try:
                df = pd.read_excel(buffer, engine="xlrd")
            except Exception as exc:
                raise DatasetValidationError(f"Failed to parse .xls Excel file: {exc}") from exc
        else:
            raise DatasetValidationError(f"Unsupported extension '{ext}'.")

        if df.empty or len(df.columns) == 0:
            raise DatasetValidationError("Dataset contains no rows or columns.")

        # Normalize column names: strip whitespace and replace newlines with spaces
        normalized_cols: List[str] = []
        for idx, col in enumerate(df.columns):
            clean_name = " ".join(str(col).replace("\r", " ").replace("\n", " ").split()).strip()
            normalized_cols.append(clean_name if clean_name else f"unnamed_col_{idx}")
        df.columns = normalized_cols

        return df

    @staticmethod
    def _to_json_safe(value: Any) -> Any:
        """Convert Pandas/NumPy scalars, NaN/Inf, and timestamps to JSON-safe Python primitives."""
        if value is None or pd.isna(value):
            return None
        if isinstance(value, (pd.Timestamp, datetime, date)):
            return value.isoformat()
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return value

    def extract_metadata(
        self,
        df: pd.DataFrame,
        dataset_id: str,
        filename: str,
        storage_path: Path,
    ) -> DatasetProfileSummary:
        """Extract row/column counts, memory footprint, schema info, and 5-row preview."""
        columns_info = [
            ColumnSchemaInfo(
                name=str(col),
                dtype=str(df[col].dtype),
                null_count=int(df[col].isna().sum()),
            )
            for col in df.columns
        ]

        raw_preview = df.head(5).to_dict(orient="records")
        preview_rows: List[Dict[str, Any]] = [
            {str(k): self._to_json_safe(v) for k, v in row.items()}
            for row in raw_preview
        ]

        memory_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 4)

        return DatasetProfileSummary(
            dataset_id=dataset_id,
            filename=Path(filename).name,
            storage_path=str(storage_path),
            row_count=int(len(df)),
            column_count=int(len(df.columns)),
            memory_usage_mb=memory_mb,
            columns=columns_info,
            preview_rows=preview_rows,
        )

    def ingest(
        self,
        filename: str,
        file_bytes: bytes,
        content_type: Optional[str] = None,
        dataset_id: Optional[str] = None,
    ) -> Tuple[DatasetProfileSummary, pd.DataFrame]:
        """Execute full validation, isolated storage, loading, and metadata extraction."""
        assigned_id = dataset_id or str(uuid.uuid4())
        ext = self.validate_file(filename=filename, file_bytes=file_bytes, content_type=content_type)
        df = self.load_dataframe(file_bytes=file_bytes, ext=ext)
        storage_path = self.save_raw_dataset(dataset_id=assigned_id, ext=ext, file_bytes=file_bytes)
        summary = self.extract_metadata(
            df=df,
            dataset_id=assigned_id,
            filename=filename,
            storage_path=storage_path,
        )
        return summary, df
