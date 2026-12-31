"""Publication-grade PDF report exporter for DataPilot AI analysis jobs."""

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import plotly.io as pio
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

NAVY = colors.HexColor("#0F172A")
SLATE_DARK = colors.HexColor("#1E293B")
SLATE_MID = colors.HexColor("#475569")
BORDER_GRAY = colors.HexColor("#CBD5E1")
BG_LIGHT = colors.HexColor("#F8FAFC")
BLUE_ACCENT = colors.HexColor("#2563EB")


class PDFReportExporter:
    """Converts job metadata, Markdown findings, ML metrics, and Plotly charts into a PDF."""

    def __init__(self) -> None:
        self._styles = self._build_styles()

    @staticmethod
    def _build_styles() -> Dict[str, ParagraphStyle]:
        base = getSampleStyleSheet()
        return {
            "Title": ParagraphStyle(
                "PDFTitle",
                parent=base["Title"],
                fontName="Helvetica-Bold",
                fontSize=20,
                leading=24,
                textColor=colors.white,
            ),
            "Subtitle": ParagraphStyle(
                "PDFSubtitle",
                parent=base["Normal"],
                fontName="Helvetica",
                fontSize=10,
                leading=14,
                textColor=colors.HexColor("#DBEAFE"),
            ),
            "H2": ParagraphStyle(
                "PDFH2",
                parent=base["Heading2"],
                fontName="Helvetica-Bold",
                fontSize=12.5,
                leading=16,
                textColor=BLUE_ACCENT,
                spaceBefore=10,
                spaceAfter=4,
            ),
            "Body": ParagraphStyle(
                "PDFBody",
                parent=base["Normal"],
                fontName="Helvetica",
                fontSize=9.5,
                leading=13.5,
                textColor=SLATE_DARK,
                spaceAfter=4,
            ),
            "Caption": ParagraphStyle(
                "PDFCaption",
                parent=base["Normal"],
                fontName="Helvetica-Oblique",
                fontSize=8.5,
                leading=11.5,
                textColor=SLATE_MID,
                spaceAfter=8,
            ),
            "TH": ParagraphStyle(
                "PDFTH",
                parent=base["Normal"],
                fontName="Helvetica-Bold",
                fontSize=8.8,
                leading=11.5,
                textColor=colors.white,
            ),
            "TD": ParagraphStyle(
                "PDFTD",
                parent=base["Normal"],
                fontName="Helvetica",
                fontSize=8.8,
                leading=11.5,
                textColor=SLATE_DARK,
            ),
        }

    @staticmethod
    def _render_plotly_png(plotly_figure: Dict[str, Any]) -> Optional[bytes]:
        """Render a Plotly figure dictionary to PNG bytes using Kaleido if available."""
        if not plotly_figure:
            return None
        try:
            fig = pio.from_json(json.dumps(plotly_figure))
            return fig.to_image(format="png", width=880, height=420, scale=2)
        except Exception:
            return None

    def _styled_kv_table(self, rows: List[List[str]], col_widths: List[float]) -> Table:
        formatted = []
        for idx, r in enumerate(rows):
            style = self._styles["TH"] if idx == 0 else self._styles["TD"]
            formatted.append([Paragraph(str(cell), style) for cell in r])
        tbl = Table(formatted, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        return tbl

    def export_to_bytes(
        self,
        job_id: str,
        user_prompt: str,
        dataset_filename: str,
        row_count: int,
        column_count: int,
        result_summary: Dict[str, Any],
    ) -> bytes:
        """Render complete executive report PDF and return raw PDF bytes."""
        buffer = io.BytesIO()
        margin = 0.65 * inch
        content_w = letter[0] - 2 * margin
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            leftMargin=margin,
            rightMargin=margin,
            topMargin=0.65 * inch,
            bottomMargin=0.65 * inch,
            title=f"DataPilot AI Report - {job_id}",
        )

        story: List[Any] = []

        # Cover Header Banner
        banner = Table(
            [
                [Paragraph("DataPilot AI — Executive Analytics Report", self._styles["Title"])],
                [Paragraph(f"Job ID: {job_id} | Dataset: {dataset_filename}", self._styles["Subtitle"])],
            ],
            colWidths=[content_w],
        )
        banner.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                    ("LEFTPADDING", (0, 0), (-1, -1), 14),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                    ("TOPPADDING", (0, 0), (0, 0), 12),
                    ("BOTTOMPADDING", (0, 1), (0, 1), 12),
                ]
            )
        )
        story.append(banner)
        story.append(Spacer(1, 10))

        # Dataset & Request Summary Table
        meta_rows = [
            ["Attribute", "Value"],
            ["User Request", user_prompt],
            ["Dataset Filename", dataset_filename],
            ["Dimensions", f"{row_count} rows × {column_count} columns"],
        ]
        story.append(self._styled_kv_table(meta_rows, [1.6 * inch, content_w - 1.6 * inch]))
        story.append(Spacer(1, 10))

        # Key Metrics Table (if present)
        analysis = result_summary.get("analysis_results") or {}
        key_metrics = analysis.get("key_metrics") or {}
        if key_metrics:
            story.append(Paragraph("Key Analytical Metrics", self._styles["H2"]))
            metric_rows = [["Metric", "Value"]] + [[str(k), str(v)] for k, v in key_metrics.items()]
            story.append(self._styled_kv_table(metric_rows, [2.4 * inch, content_w - 2.4 * inch]))
            story.append(Spacer(1, 8))

        # ML Evaluation Table (gracefully omitted if ML did not run)
        ml_res = result_summary.get("ml_results")
        if isinstance(ml_res, dict) and ml_res.get("metrics"):
            story.append(Paragraph("Machine Learning Model Performance", self._styles["H2"]))
            ml_rows = [
                ["Field", "Value"],
                ["Task Type", str(ml_res.get("task_type", ""))],
                ["Model", str(ml_res.get("model_name", ""))],
                ["Target Column", str(ml_res.get("target_column", ""))],
            ]
            for mk, mv in ml_res["metrics"].items():
                ml_rows.append([f"Metric: {mk}", str(mv)])
            if ml_res.get("next_period_forecast") is not None:
                ml_rows.append(["Next Period Forecast", str(ml_res["next_period_forecast"])])
            story.append(self._styled_kv_table(ml_rows, [2.4 * inch, content_w - 2.4 * inch]))
            story.append(Spacer(1, 8))

        # Executive Report Markdown Sections
        report_md = result_summary.get("final_report_md") or ""
        if report_md.strip():
            story.append(Paragraph("Executive Narrative", self._styles["H2"]))
            for raw_line in report_md.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("#"):
                    heading_text = line.lstrip("#").strip()
                    story.append(Paragraph(f"<b>{heading_text}</b>", self._styles["Body"]))
                elif line.startswith("- "):
                    story.append(Paragraph(f"• {line[2:]}", self._styles["Body"]))
                else:
                    story.append(Paragraph(line, self._styles["Body"]))
            story.append(Spacer(1, 8))

        # Embedded Charts
        charts = result_summary.get("charts") or []
        if charts:
            story.append(Paragraph("Visualizations", self._styles["H2"]))
            for chart in charts:
                title = chart.get("title", "Chart")
                caption = chart.get("caption", "")
                story.append(Paragraph(f"<b>{title}</b>", self._styles["Body"]))
                png_bytes = self._render_plotly_png(chart.get("plotly_figure"))
                if png_bytes:
                    img = Image(io.BytesIO(png_bytes), width=content_w, height=content_w * 0.48)
                    story.append(img)
                if caption:
                    story.append(Paragraph(caption, self._styles["Caption"]))

        doc.build(story)
        return buffer.getvalue()

    def export_to_file(
        self,
        output_path: Path,
        job_id: str,
        user_prompt: str,
        dataset_filename: str,
        row_count: int,
        column_count: int,
        result_summary: Dict[str, Any],
    ) -> Path:
        """Write generated PDF bytes to `output_path` and return the path."""
        pdf_bytes = self.export_to_bytes(
            job_id=job_id,
            user_prompt=user_prompt,
            dataset_filename=dataset_filename,
            row_count=row_count,
            column_count=column_count,
            result_summary=result_summary,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(pdf_bytes)
        return output_path
