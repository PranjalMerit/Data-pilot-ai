"""Unit and HTTP endpoint tests for Day 16 PDFReportExporter and artifact downloads."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.db.models import AnalysisJob, Base, DatasetMetadata
from backend.app.db.session import get_db
from backend.app.main import app
from backend.app.services.pdf_exporter import PDFReportExporter


def test_pdf_exporter_generates_valid_pdf_with_and_without_ml(tmp_path: Path):
    """PDFReportExporter produces valid %PDF- bytes both with and without ML results."""
    exporter = PDFReportExporter()

    summary_no_ml = {
        "analysis_results": {"key_metrics": {"total_revenue": 12500.0, "orders": 45}},
        "ml_results": None,
        "charts": [
            {
                "chart_id": "rev_bar",
                "title": "Revenue by Product",
                "caption": "Widget A leads revenue.",
                "plotly_figure": {
                    "data": [{"type": "bar", "x": ["Widget A", "Widget B"], "y": [8000, 4500]}],
                    "layout": {"title": "Revenue by Product"},
                },
            }
        ],
        "final_report_md": "# Sales Summary\n\n## Key Insights\n- Widget A generated $8,000.",
    }
    pdf_bytes = exporter.export_to_bytes(
        job_id="job-no-ml",
        user_prompt="Summarize sales",
        dataset_filename="sales.csv",
        row_count=45,
        column_count=4,
        result_summary=summary_no_ml,
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 10000
    assert pdf_bytes.count(b"/Type /Page") >= 5
    png_bytes = exporter._render_plotly_png(summary_no_ml["charts"][0]["plotly_figure"])
    assert png_bytes is not None and png_bytes.startswith(b"\x89PNG")

    summary_with_ml = {
        **summary_no_ml,
        "ml_results": {
            "task_type": "forecasting",
            "model_name": "Ridge",
            "target_column": "Sales",
            "metrics": {"rmse": 120.5, "r2": 0.91},
            "next_period_forecast": 15200.0,
        },
    }
    out_file = exporter.export_to_file(
        output_path=tmp_path / "report.pdf",
        job_id="job-with-ml",
        user_prompt="Forecast sales",
        dataset_filename="sales.csv",
        row_count=45,
        column_count=4,
        result_summary=summary_with_ml,
    )
    assert out_file.exists()
    assert out_file.read_bytes().startswith(b"%PDF-")


def test_pdf_and_cleaned_dataset_http_endpoints(tmp_path: Path):
    """GET /report/pdf and /dataset/cleaned return 200 with attachment headers."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, future=True)

    cleaned_parquet = tmp_path / "cleaned.parquet"
    pd.DataFrame({"product": ["A", "B"], "revenue": [100.0, 200.0]}).to_parquet(
        cleaned_parquet, index=False
    )

    with TestingSessionLocal() as db:
        db.add(
            DatasetMetadata(
                id="ds-pdf",
                filename="sales.csv",
                storage_path=str(cleaned_parquet),
                row_count=2,
                column_count=2,
                schema_json={},
            )
        )
        db.add(
            AnalysisJob(
                id="job-pdf",
                dataset_id="ds-pdf",
                status="COMPLETED",
                user_prompt="Analyze sales",
                result_summary={
                    "analysis_results": {"key_metrics": {"total_revenue": 300.0}},
                    "cleaned_dataset_path": str(cleaned_parquet),
                    "final_report_md": "# Executive Report\nTotal revenue is $300.00.",
                    "charts": [],
                },
            )
        )
        db.commit()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            pdf_resp = client.get("/api/v1/jobs/job-pdf/report/pdf")
            assert pdf_resp.status_code == 200
            assert pdf_resp.headers["content-type"] == "application/pdf"
            assert "attachment" in pdf_resp.headers["content-disposition"]
            assert pdf_resp.content.startswith(b"%PDF-")

            csv_resp = client.get("/api/v1/jobs/job-pdf/dataset/cleaned")
            assert csv_resp.status_code == 200
            assert "text/csv" in csv_resp.headers["content-type"]
            assert "product,revenue" in csv_resp.text
    finally:
        app.dependency_overrides.clear()
