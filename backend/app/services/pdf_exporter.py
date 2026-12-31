"""Publication-grade, multi-page PDF report exporter for DataPilot AI."""

from datetime import datetime, timezone
import html
import io
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.io as pio
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#0F172A")
SLATE_DARK = colors.HexColor("#1E293B")
SLATE_MID = colors.HexColor("#475569")
BORDER_GRAY = colors.HexColor("#CBD5E1")
BG_LIGHT = colors.HexColor("#F8FAFC")
BLUE_ACCENT = colors.HexColor("#2563EB")
BLUE_SOFT = colors.HexColor("#EFF6FF")
EMERALD_SOFT = colors.HexColor("#ECFDF5")


METRIC_EXPLANATIONS: Dict[str, str] = {
    "rmse": "Root Mean Squared Error — typical prediction error magnitude in target units (lower is better).",
    "mae": "Mean Absolute Error — average absolute difference between predicted and actual values (lower is better).",
    "r2": "R-Squared (Coefficient of Determination) — share of variance explained by the model (closer to 1.0 is better).",
    "mape": "Mean Absolute Percentage Error — average percentage error relative to actual values (lower is better).",
    "accuracy": "Proportion of total predictions that were exactly correct (closer to 1.0 is better).",
    "f1": "Harmonic mean of precision and recall, balancing false positives and false negatives (closer to 1.0 is better).",
    "roc_auc": "Area Under the ROC Curve — model's ability to distinguish between classes (closer to 1.0 is better).",
}


class PDFReportExporter:
    """Converts dataset profile, Markdown findings, ML metrics, and charts into a 5+ page PDF."""

    def __init__(self) -> None:
        self._styles = self._build_styles()

    @staticmethod
    def _build_styles() -> Dict[str, ParagraphStyle]:
        base = getSampleStyleSheet()
        return {
            "CoverTitle": ParagraphStyle(
                "PDFCoverTitle",
                parent=base["Title"],
                fontName="Helvetica-Bold",
                fontSize=22,
                leading=28,
                textColor=colors.white,
            ),
            "CoverSub": ParagraphStyle(
                "PDFCoverSub",
                parent=base["Normal"],
                fontName="Helvetica",
                fontSize=10.5,
                leading=15,
                textColor=colors.HexColor("#DBEAFE"),
            ),
            "H1": ParagraphStyle(
                "PDFH1",
                parent=base["Heading1"],
                fontName="Helvetica-Bold",
                fontSize=15,
                leading=20,
                textColor=NAVY,
                spaceBefore=4,
                spaceAfter=8,
            ),
            "H2": ParagraphStyle(
                "PDFH2",
                parent=base["Heading2"],
                fontName="Helvetica-Bold",
                fontSize=12,
                leading=16,
                textColor=BLUE_ACCENT,
                spaceBefore=10,
                spaceAfter=5,
            ),
            "H3": ParagraphStyle(
                "PDFH3",
                parent=base["Heading3"],
                fontName="Helvetica-Bold",
                fontSize=10.5,
                leading=14,
                textColor=SLATE_DARK,
                spaceBefore=8,
                spaceAfter=3,
            ),
            "Body": ParagraphStyle(
                "PDFBody",
                parent=base["Normal"],
                fontName="Helvetica",
                fontSize=9.5,
                leading=14,
                textColor=SLATE_DARK,
                spaceAfter=5,
            ),
            "Callout": ParagraphStyle(
                "PDFCallout",
                parent=base["Normal"],
                fontName="Helvetica",
                fontSize=9.5,
                leading=14,
                textColor=NAVY,
            ),
            "Caption": ParagraphStyle(
                "PDFCaption",
                parent=base["Normal"],
                fontName="Helvetica-Oblique",
                fontSize=8.5,
                leading=12,
                textColor=SLATE_MID,
                spaceAfter=10,
            ),
            "TH": ParagraphStyle(
                "PDFTH",
                parent=base["Normal"],
                fontName="Helvetica-Bold",
                fontSize=8.5,
                leading=11.5,
                textColor=colors.white,
            ),
            "TD": ParagraphStyle(
                "PDFTD",
                parent=base["Normal"],
                fontName="Helvetica",
                fontSize=8.5,
                leading=11.5,
                textColor=SLATE_DARK,
            ),
        }

    @staticmethod
    def _escape_and_format_inline(text: str) -> str:
        """Escape XML entities and convert inline markdown (**bold**, `code`) to ReportLab tags."""
        # Remove raw markdown image tags like ![Title](chart_id)
        cleaned = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text).strip()
        escaped = html.escape(cleaned, quote=False)
        escaped = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", escaped)
        escaped = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', escaped)
        return escaped

    @staticmethod
    def _render_matplotlib_png(plotly_figure: Dict[str, Any]) -> Optional[bytes]:
        """Render a Plotly figure specification to crisp PNG bytes via Matplotlib."""
        traces = plotly_figure.get("data") or []
        if not traces:
            return None

        layout = plotly_figure.get("layout") or {}
        raw_title = layout.get("title", "")
        title = raw_title.get("text", "") if isinstance(raw_title, dict) else str(raw_title or "")
        xaxis = layout.get("xaxis") or {}
        yaxis = layout.get("yaxis") or {}
        xlabel = xaxis.get("title", "")
        if isinstance(xlabel, dict):
            xlabel = xlabel.get("text", "")
        ylabel = yaxis.get("title", "")
        if isinstance(ylabel, dict):
            ylabel = ylabel.get("text", "")

        fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=180)
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#F8FAFC")
        palette = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]

        plotted = False
        for idx, trace in enumerate(traces):
            if not isinstance(trace, dict):
                continue
            t_type = str(trace.get("type") or "bar").lower()
            name = str(trace.get("name") or f"Series {idx + 1}")
            color = palette[idx % len(palette)]
            x_vals = trace.get("x") or []
            y_vals = trace.get("y") or []

            if t_type == "pie" and (trace.get("values") or []):
                vals = [float(v) for v in trace.get("values", [])]
                labels = [str(lb) for lb in (trace.get("labels") or range(len(vals)))]
                ax.pie(vals, labels=labels, autopct="%1.1f%%", startangle=140)
                ax.axis("equal")
                plotted = True
                break

            if t_type in ("scatter", "line") or "lines" in str(trace.get("mode", "")):
                if x_vals and y_vals:
                    x_labels = [str(v) for v in x_vals]
                    y_nums = [float(v) if v is not None else np.nan for v in y_vals]
                    ax.plot(range(len(x_labels)), y_nums, marker="o", linewidth=2, markersize=4.5, label=name, color=color)
                    step = max(1, len(x_labels) // 8)
                    ax.set_xticks(range(0, len(x_labels), step))
                    ax.set_xticklabels([x_labels[i] for i in range(0, len(x_labels), step)], rotation=25, ha="right", fontsize=8)
                    plotted = True
            elif t_type == "histogram" and x_vals:
                nums = [float(v) for v in x_vals if v is not None]
                if nums:
                    ax.hist(nums, bins=min(20, max(5, len(nums) // 3)), color=color, alpha=0.85, edgecolor="white")
                    plotted = True
            elif x_vals and y_vals:
                x_labels = [str(v)[:18] for v in x_vals]
                y_nums = [float(v) if v is not None else 0.0 for v in y_vals]
                positions = np.arange(len(x_labels))
                width = 0.7 / max(1, len(traces))
                offset = (idx - (len(traces) - 1) / 2.0) * width
                ax.bar(positions + offset, y_nums, width=width, label=name, color=color, alpha=0.9)
                step = max(1, len(x_labels) // 10)
                ax.set_xticks(positions[::step])
                ax.set_xticklabels([x_labels[i] for i in range(0, len(x_labels), step)], rotation=25, ha="right", fontsize=8)
                plotted = True

        if not plotted:
            plt.close(fig)
            return None

        if title:
            ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", pad=10)
        if xlabel:
            ax.set_xlabel(str(xlabel), fontsize=9, color="#334155")
        if ylabel:
            ax.set_ylabel(str(ylabel), fontsize=9, color="#334155")
        ax.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if len(traces) > 1:
            ax.legend(frameon=True, facecolor="white", fontsize=8)

        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=180)
        plt.close(fig)
        return buf.getvalue()

    @classmethod
    def _render_plotly_png(cls, plotly_figure: Optional[Dict[str, Any]]) -> Optional[bytes]:
        """Render a Plotly figure dictionary to PNG bytes via Kaleido or Matplotlib fallback."""
        if not plotly_figure:
            return None
        try:
            fig = pio.from_json(json.dumps(plotly_figure))
            return fig.to_image(format="png", width=880, height=420, scale=2)
        except Exception:
            return cls._render_matplotlib_png(plotly_figure)

    def _styled_table(
        self,
        rows: List[List[str]],
        col_widths: List[float],
        zebra: bool = True,
    ) -> Table:
        formatted = []
        for idx, r in enumerate(rows):
            style = self._styles["TH"] if idx == 0 else self._styles["TD"]
            formatted.append([Paragraph(self._escape_and_format_inline(str(cell)), style) for cell in r])
        tbl = Table(formatted, colWidths=col_widths, repeatRows=1)
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
        if zebra and len(rows) > 2:
            for r_idx in range(1, len(rows)):
                if r_idx % 2 == 0:
                    style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), BG_LIGHT))
        tbl.setStyle(TableStyle(style_cmds))
        return tbl

    def _callout_box(self, text: str, width: float, bg: colors.Color = BLUE_SOFT) -> Table:
        tbl = Table([[Paragraph(self._escape_and_format_inline(text), self._styles["Callout"])]], colWidths=[width])
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), bg),
                    ("BOX", (0, 0), (-1, -1), 0.75, BLUE_ACCENT),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        return tbl

    @staticmethod
    def _draw_footer(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(SLATE_MID)
        canvas.drawString(doc.leftMargin, 0.4 * inch, "DataPilot AI — Confidential Business & Analytics Report")
        canvas.drawRightString(letter[0] - doc.rightMargin, 0.4 * inch, f"Page {doc.page}")
        canvas.restoreState()

    def export_to_bytes(
        self,
        job_id: str,
        user_prompt: str,
        dataset_filename: str,
        row_count: int,
        column_count: int,
        result_summary: Dict[str, Any],
        eda_report: Optional[Dict[str, Any]] = None,
    ) -> bytes:
        """Render a complete, self-explanatory multi-page executive PDF report."""
        del job_id  # Keep internal job identifiers out of business-facing PDFs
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
            title=f"DataPilot AI Report - {dataset_filename}",
        )

        story: List[Any] = []
        generated_str = datetime.now(timezone.utc).strftime("%B %d, %Y at %H:%M UTC")
        analysis = result_summary.get("analysis_results") or {}
        key_metrics = analysis.get("key_metrics") or {}
        ml_res = result_summary.get("ml_results")
        charts = result_summary.get("charts") or []
        report_md = result_summary.get("final_report_md") or ""
        eda = eda_report or {}

        # ==================== PAGE 1: COVER & EXECUTIVE OVERVIEW ====================
        banner = Table(
            [
                [Paragraph("DataPilot AI — Executive Analytics Report", self._styles["CoverTitle"])],
                [Paragraph(f"Dataset: {html.escape(dataset_filename)}  |  Generated: {generated_str}", self._styles["CoverSub"])],
            ],
            colWidths=[content_w],
        )
        banner.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                    ("LEFTPADDING", (0, 0), (-1, -1), 16),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                    ("TOPPADDING", (0, 0), (0, 0), 16),
                    ("BOTTOMPADDING", (0, 1), (0, 1), 16),
                ]
            )
        )
        story.append(banner)
        story.append(Spacer(1, 14))

        story.append(Paragraph("1. Executive Overview & Analysis Scope", self._styles["H1"]))
        story.append(
            self._callout_box(
                f"<b>Business Question:</b> {user_prompt}",
                content_w,
            )
        )
        story.append(Spacer(1, 10))

        meta_rows = [
            ["Report Section", "Summary"],
            ["Source Dataset", dataset_filename],
            ["Dataset Dimensions", f"{row_count:,} rows × {column_count} columns"],
            ["Report Scope", "Automated Data Cleaning, Exploratory Analysis, Predictive Modeling & Visual Insights"],
            ["Predictive Modeling", f"{ml_res.get('model_name', 'N/A')} ({ml_res.get('task_type', 'N/A')})" if isinstance(ml_res, dict) else "Descriptive & Statistical Analysis"],
            ["Charts Included", f"{len(charts)} interactive visual diagram(s) rendered in Section 3"],
        ]
        story.append(self._styled_table(meta_rows, [1.8 * inch, content_w - 1.8 * inch]))
        story.append(Spacer(1, 14))

        if key_metrics:
            story.append(Paragraph("Key Performance Indicators (KPIs)", self._styles["H2"]))
            metric_rows = [["Metric", "Measured Value"]] + [
                [str(k).replace("_", " ").title(), f"{v:,.4f}" if isinstance(v, float) else str(v)]
                for k, v in key_metrics.items()
            ]
            story.append(self._styled_table(metric_rows, [2.6 * inch, content_w - 2.6 * inch]))

        # ==================== PAGE 2: DATASET PROFILE & DATA QUALITY ====================
        story.append(PageBreak())
        story.append(Paragraph("2. Dataset Profile, Data Quality & Exploratory Analysis", self._styles["H1"]))
        story.append(
            Paragraph(
                "Before any calculations or predictions are performed, DataPilot AI inspects every column for "
                "missing values, duplicate rows, constant fields, and data types to ensure reliable results.",
                self._styles["Body"],
            )
        )

        quality = eda.get("data_quality") or {}
        quality_rows = [
            ["Data Quality Check", "Result"],
            ["Total Records Analyzed", f"{eda.get('row_count', row_count):,}"],
            ["Total Columns", str(eda.get("column_count", column_count))],
            ["Duplicate Rows Detected", str(quality.get("duplicate_row_count", 0))],
            ["Constant (Zero-Variance) Columns", ", ".join(quality.get("constant_columns") or []) or "None"],
            ["High-Cardinality ID Columns", ", ".join(quality.get("high_cardinality_id_columns") or []) or "None"],
        ]
        story.append(self._styled_table(quality_rows, [2.5 * inch, content_w - 2.5 * inch]))
        story.append(Spacer(1, 10))

        num_cols = eda.get("numeric_columns") or []
        if num_cols:
            story.append(Paragraph("Numeric Column Statistics", self._styles["H2"]))
            num_rows = [["Column", "Mean", "Std Dev", "Min", "Max"]]
            for col in num_cols[:12]:
                num_rows.append(
                    [
                        str(col.get("name", "")),
                        f"{col.get('mean', 0):,.2f}" if isinstance(col.get("mean"), (int, float)) else str(col.get("mean", "-")),
                        f"{col.get('std', 0):,.2f}" if isinstance(col.get("std"), (int, float)) else str(col.get("std", "-")),
                        f"{col.get('min', 0):,.2f}" if isinstance(col.get("min"), (int, float)) else str(col.get("min", "-")),
                        f"{col.get('max', 0):,.2f}" if isinstance(col.get("max"), (int, float)) else str(col.get("max", "-")),
                    ]
                )
            w = content_w / 5.0
            story.append(self._styled_table(num_rows, [w * 1.4, w * 0.9, w * 0.9, w * 0.9, w * 0.9]))
            story.append(Spacer(1, 10))

        grouped_tables = analysis.get("grouped_tables") or {}
        if grouped_tables:
            story.append(Paragraph("Grouped Analytical Summaries", self._styles["H2"]))
            for t_name, t_rows in list(grouped_tables.items())[:3]:
                if isinstance(t_rows, list) and t_rows and isinstance(t_rows[0], dict):
                    headers = list(t_rows[0].keys())[:5]
                    story.append(Paragraph(f"<b>{t_name.replace('_', ' ').title()}</b>", self._styles["Body"]))
                    tbl_data = [headers] + [[str(r.get(h, "")) for h in headers] for r in t_rows[:10]]
                    col_w = content_w / len(headers)
                    story.append(self._styled_table(tbl_data, [col_w] * len(headers)))
                    story.append(Spacer(1, 8))

        # ==================== PAGE 3: VISUAL ANALYTICS & CHARTS ====================
        story.append(PageBreak())
        story.append(Paragraph("3. Visual Analytics & Charts", self._styles["H1"]))
        story.append(
            Paragraph(
                "All charts below are generated directly from verified dataset calculations and model outputs.",
                self._styles["Body"],
            )
        )
        if charts:
            for idx, chart in enumerate(charts, start=1):
                title = chart.get("title", f"Chart {idx}")
                caption = chart.get("caption", "")
                story.append(Paragraph(f"Figure {idx}: {title}", self._styles["H2"]))
                png_bytes = self._render_plotly_png(chart.get("plotly_figure"))
                if png_bytes:
                    img = Image(io.BytesIO(png_bytes), width=content_w, height=content_w * 0.5)
                    story.append(img)
                else:
                    story.append(Paragraph("<i>Chart data could not be rendered as an image.</i>", self._styles["Caption"]))
                if caption:
                    story.append(Paragraph(caption, self._styles["Caption"]))
        else:
            story.append(Paragraph("No visual charts were generated for this analysis.", self._styles["Body"]))

        # ==================== PAGE 4: MACHINE LEARNING & PREDICTIONS ====================
        story.append(PageBreak())
        story.append(Paragraph("4. Machine Learning Model, Accuracy & Predictions", self._styles["H1"]))

        if isinstance(ml_res, dict) and ml_res.get("metrics"):
            task_type = str(ml_res.get("task_type", "prediction"))
            model_name = str(ml_res.get("model_name", "ML Model"))
            target_col = str(ml_res.get("target_column", "target"))

            story.append(
                self._callout_box(
                    f"<b>Model Selected:</b> {model_name} ({task_type.title()}) predicting <b>{target_col}</b>.",
                    content_w,
                    bg=EMERALD_SOFT,
                )
            )
            story.append(Spacer(1, 8))

            if ml_res.get("next_period_forecast") is not None:
                story.append(
                    Paragraph(
                        f"<b>Next Period Forecast for {target_col}:</b> {ml_res['next_period_forecast']:,.2f}",
                        self._styles["H2"],
                    )
                )

            story.append(Paragraph("Model Accuracy & Evaluation Metrics Explained", self._styles["H2"]))
            metric_rows = [["Metric", "Score", "What This Means"]]
            for mk, mv in ml_res["metrics"].items():
                explanation = METRIC_EXPLANATIONS.get(mk.lower(), "Quantitative evaluation score on held-out test data.")
                metric_rows.append([mk.upper(), str(mv), explanation])
            story.append(self._styled_table(metric_rows, [1.1 * inch, 0.9 * inch, content_w - 2.0 * inch]))
            story.append(Spacer(1, 10))

            importances = ml_res.get("feature_importances") or []
            if importances:
                story.append(Paragraph("Top Drivers (Feature Importances)", self._styles["H2"]))
                imp_rows = [["Feature / Column", "Importance Score"]] + [
                    [str(item.get("feature", "")), str(item.get("importance", ""))]
                    for item in importances[:10]
                ]
                story.append(self._styled_table(imp_rows, [content_w * 0.65, content_w * 0.35]))
                story.append(Spacer(1, 10))

            predictions = ml_res.get("predictions") or []
            if predictions:
                story.append(Paragraph("Actual vs. Predicted Comparison (Sample)", self._styles["H2"]))
                pred_rows = [["Period / Observation", "Actual Value", "Predicted Value"]]
                for p in predictions[:15]:
                    actual_v = f"{p['actual']:,.2f}" if isinstance(p.get("actual"), (int, float)) else "—"
                    pred_v = f"{p['predicted']:,.2f}" if isinstance(p.get("predicted"), (int, float)) else str(p.get("predicted", ""))
                    pred_rows.append([str(p.get("label", "")), actual_v, pred_v])
                story.append(self._styled_table(pred_rows, [content_w * 0.4, content_w * 0.3, content_w * 0.3]))
        else:
            story.append(
                Paragraph(
                    "This analysis focused on descriptive statistics and trend summarization rather than "
                    "training a predictive Machine Learning model. To generate forecasts or predictive models, "
                    "submit a prompt asking to predict or forecast a specific target column.",
                    self._styles["Body"],
                )
            )

        # ==================== PAGE 5: EXECUTIVE NARRATIVE, RECOMMENDATIONS & METHODOLOGY ====================
        story.append(PageBreak())
        story.append(Paragraph("5. Executive Narrative, Recommendations & Methodology", self._styles["H1"]))

        if report_md.strip():
            for raw_line in report_md.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                if re.match(r"^!\[.*\]\(.*\)$", line):
                    continue
                if line.startswith("#"):
                    heading_text = line.lstrip("#").strip()
                    story.append(Paragraph(self._escape_and_format_inline(heading_text), self._styles["H2"]))
                elif re.match(r"^[-*+]\s+", line):
                    bullet_text = re.sub(r"^[-*+]\s+", "", line)
                    story.append(Paragraph(f"• {self._escape_and_format_inline(bullet_text)}", self._styles["Body"]))
                else:
                    story.append(Paragraph(self._escape_and_format_inline(line), self._styles["Body"]))
            story.append(Spacer(1, 10))

        story.append(Paragraph("Analytical Methodology & Safeguards", self._styles["H2"]))
        methodology_points = [
            "Data Cleaning: Duplicate records, inconsistent types, and missing values are standardized prior to modeling.",
            "Leak-Free Modeling: Preprocessing scalers and encoders are fit strictly on training splits before evaluating on test data.",
            "Grounded Reporting: Every statistic, forecast, and chart in this report is derived directly from verified computation outputs.",
        ]
        for pt in methodology_points:
            story.append(Paragraph(f"• {pt}", self._styles["Body"]))

        doc.build(story, onFirstPage=self._draw_footer, onLaterPages=self._draw_footer)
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
        eda_report: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Render complete executive report PDF and write it to `output_path`."""
        pdf_bytes = self.export_to_bytes(
            job_id=job_id,
            user_prompt=user_prompt,
            dataset_filename=dataset_filename,
            row_count=row_count,
            column_count=column_count,
            result_summary=result_summary,
            eda_report=eda_report,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(pdf_bytes)
        return output_path
