"""End-to-end pipeline benchmark tests for Day 14 (Online Retail & Sales Forecasting)."""

from pathlib import Path

from agents.analyst_agent import DataAnalystAgent, GeneratedAnalysisCode
from agents.checkpointer import get_checkpointer
from agents.graph import build_datapilot_graph, resume_workflow, run_datapilot_workflow
from agents.llm_client import LLMClient
from agents.manager_agent import ExecutionPlan, ManagerAgent
from agents.ml_agent import MLAgent, MLModelSelection
from agents.report_agent import ExecutiveReport, ReportAgent
from agents.viz_agent import ChartBatchOutput, VisualizationAgent
from backend.app.schemas.cleaning import CleaningConfig
from backend.app.services.eda_engine import EDAEngine
from backend.app.services.ingestion import DatasetIngestor
from scripts.download_samples import generate_benchmark_samples


def _build_e2e_llm_client(scenario: str) -> LLMClient:
    """Create a deterministic LLMClient executing real schemas for Scenario A or B."""

    def responder(prompt, system_prompt, schema):
        if schema is ExecutionPlan:
            if scenario == "retail":
                return (
                    {
                        "intent_summary": "Identify top 5 products by revenue and monthly trends.",
                        "requires_cleaning": True,
                        "requires_ml": False,
                        "ml_task_type": "none",
                        "target_column": None,
                        "feature_columns": [],
                        "requires_visualization": True,
                        "requires_report": True,
                        "human_approval_required": False,
                        "steps": [{"step_id": 1, "agent_name": "data_analyst", "description": "Clean & aggregate"}],
                    },
                    200,
                    80,
                )
            return (
                {
                    "intent_summary": "Analyze sales trends and forecast next month revenue.",
                    "requires_cleaning": True,
                    "requires_ml": True,
                    "ml_task_type": "forecasting",
                    "target_column": "Sales",
                    "feature_columns": ["Order Date", "Quantity"],
                    "requires_visualization": True,
                    "requires_report": True,
                    "human_approval_required": True,
                    "steps": [
                        {"step_id": 1, "agent_name": "data_analyst", "description": "Clean sales data"},
                        {"step_id": 2, "agent_name": "ml_engineer", "description": "Forecast Sales"},
                    ],
                },
                210,
                85,
            )

        if schema is CleaningConfig:
            if scenario == "retail":
                return (
                    {
                        "drop_duplicates": True,
                        "missing_strategies": {"CustomerID": "constant"},
                        "constant_fill_values": {"CustomerID": "Guest"},
                    },
                    140,
                    45,
                )
            return (
                {
                    "drop_duplicates": True,
                    "datetime_columns": ["Order Date"],
                },
                130,
                40,
            )

        if schema is GeneratedAnalysisCode:
            if scenario == "retail":
                code = """
valid = df[df["Quantity"] > 0].copy()
valid["Revenue"] = valid["Quantity"] * valid["UnitPrice"]
top_products = valid.groupby("Description")["Revenue"].sum().sort_values(ascending=False).head(5).to_dict()
result["key_metrics"] = {"total_revenue": round(float(valid["Revenue"].sum()), 2), "valid_orders": int(len(valid))}
result["grouped_tables"] = {"top_5_products": {str(k): round(float(v), 2) for k, v in top_products.items()}}
result["anomalies_detected"] = [f"Excluded {int((df['Quantity'] <= 0).sum())} cancelled/negative rows."]
"""
                return ({"python_code": code, "rationale": "Compute top 5 products revenue"}, 190, 90)
            code = """
result["key_metrics"] = {"total_sales": round(float(df["Sales"].sum()), 2), "avg_monthly_sales": round(float(df["Sales"].mean()), 2)}
result["grouped_tables"] = {"sales_by_region": {str(k): round(float(v), 2) for k, v in df.groupby("Region")["Sales"].sum().to_dict().items()}}
result["anomalies_detected"] = []
"""
            return ({"python_code": code, "rationale": "Compute regional sales summary"}, 180, 80)

        if schema is MLModelSelection:
            return (
                {
                    "model_choice": "ridge",
                    "target_column": "Sales",
                    "feature_columns": ["Order Date", "Quantity"],
                    "date_column": "Order Date",
                },
                150,
                50,
            )

        if schema is ChartBatchOutput:
            if scenario == "retail":
                return (
                    {
                        "charts": [
                            {
                                "chart_id": "top_products_bar",
                                "title": "Top 5 Products by Revenue",
                                "chart_type": "bar",
                                "caption": "Top 5 revenue-generating products from Online Retail.",
                                "plotly_figure": {
                                    "data": [{"type": "bar", "x": ["Prod A", "Prod B"], "y": [500.0, 350.0]}],
                                    "layout": {"title": "Top 5 Products by Revenue"},
                                },
                            }
                        ]
                    },
                    170,
                    95,
                )
            return (
                {
                    "charts": [
                        {
                            "chart_id": "sales_forecast_line",
                            "title": "Monthly Sales Forecast",
                            "chart_type": "line",
                            "caption": "Actual vs predicted monthly sales trajectory.",
                            "plotly_figure": {
                                "data": [{"type": "scatter", "mode": "lines", "x": ["2025-07-01", "2025-08-01"], "y": [25000.0, 26000.0]}],
                                "layout": {"title": "Monthly Sales Forecast"},
                            },
                        }
                    ]
                },
                175,
                95,
            )

        if schema is ExecutiveReport:
            return (
                {
                    "title": f"DataPilot AI Benchmark Report ({scenario})",
                    "executive_summary": "End-to-end multi-agent analysis completed cleanly.",
                    "key_insights": ["All pipeline stages validated."],
                    "methodology": "Ingested, profiled, cleaned, analyzed in sandbox, and visualized.",
                    "model_performance_summary": "Ridge chronological forecasting evaluated." if scenario == "forecast" else None,
                    "recommendations": ["Continue monitoring monthly revenue trends."],
                    "markdown_report": f"# DataPilot AI Report ({scenario})\n\n## Executive Summary\nCompleted end-to-end benchmark.",
                },
                210,
                130,
            )

        raise AssertionError(f"Unexpected schema requested: {schema}")

    return LLMClient(mock_responder=responder)


def test_e2e_scenario_a_online_retail_xlsx(tmp_path: Path):
    """Scenario A: Ingest .xlsx, profile EDA, clean duplicates, run sandboxed Pandas, viz & report."""
    samples_dir = tmp_path / "samples"
    generate_benchmark_samples(samples_dir)
    xlsx_bytes = (samples_dir / "online_retail_sample.xlsx").read_bytes()

    ingestor = DatasetIngestor(upload_root=tmp_path / "uploads")
    profile, raw_df = ingestor.ingest("online_retail_sample.xlsx", xlsx_bytes)
    eda_report = EDAEngine().analyze(raw_df).model_dump()

    llm = _build_e2e_llm_client("retail")
    graph = build_datapilot_graph(
        manager_agent=ManagerAgent(llm_client=llm),
        analyst_agent=DataAnalystAgent(llm_client=llm),
        ml_agent=MLAgent(llm_client=llm),
        viz_agent=VisualizationAgent(llm_client=llm),
        report_agent=ReportAgent(llm_client=llm),
    )

    final_state = run_datapilot_workflow(
        {
            "job_id": "e2e-retail",
            "user_prompt": "Identify top 5 products by revenue and monthly trends.",
            "dataset_path": profile.storage_path,
            "eda_report": eda_report,
        },
        compiled_graph=graph,
    )

    assert final_state["current_step"] == "completed"
    assert final_state.get("ml_results") is None
    assert final_state["analysis_results"]["cleaning_summary"]["duplicates_removed"] == 3
    assert final_state["analysis_results"]["key_metrics"]["total_revenue"] > 0
    assert len(final_state["charts"]) == 1
    assert "# DataPilot AI Report (retail)" in final_state["final_report_md"]
    assert len(final_state["telemetry_logs"]) == 5


def test_e2e_scenario_b_sales_forecasting_csv_with_hitl(tmp_path: Path):
    """Scenario B: Ingest .csv, clean, pause for HITL, approve, train forecasting ML, viz & report."""
    samples_dir = tmp_path / "samples"
    generate_benchmark_samples(samples_dir)
    csv_bytes = (samples_dir / "sales_forecasting_sample.csv").read_bytes()

    ingestor = DatasetIngestor(upload_root=tmp_path / "uploads")
    profile, raw_df = ingestor.ingest("sales_forecasting_sample.csv", csv_bytes)
    eda_report = EDAEngine().analyze(raw_df).model_dump()

    llm = _build_e2e_llm_client("forecast")
    ckpt_file = str(tmp_path / "e2e_ckpt.db")
    job_id = "e2e-forecast"
    config = {"configurable": {"thread_id": job_id}}

    with get_checkpointer(sqlite_path=ckpt_file) as saver:
        graph = build_datapilot_graph(
            manager_agent=ManagerAgent(llm_client=llm),
            analyst_agent=DataAnalystAgent(llm_client=llm),
            ml_agent=MLAgent(llm_client=llm),
            viz_agent=VisualizationAgent(llm_client=llm),
            report_agent=ReportAgent(llm_client=llm),
            checkpointer=saver,
            interrupt_before=["ml_engineer"],
        )

        # Run until HITL pause before ML
        run_datapilot_workflow(
            {
                "job_id": job_id,
                "user_prompt": "Analyze sales trends and predict next month's revenue.",
                "dataset_path": profile.storage_path,
                "eda_report": eda_report,
            },
            compiled_graph=graph,
            config=config,
        )
        assert graph.get_state(config).next == ("ml_engineer",)

        # Approve and resume through ML -> Viz -> Report -> Finalize
        final_state = resume_workflow(compiled_graph=graph, job_id=job_id, approved=True)

    assert final_state["current_step"] == "completed"
    assert final_state["ml_results"]["task_type"] == "forecasting"
    assert final_state["ml_results"]["metrics"]["r2"] > 0.70
    assert final_state["ml_results"]["next_period_forecast"] is not None
    assert len(final_state["charts"]) == 1
    assert "# DataPilot AI Report (forecast)" in final_state["final_report_md"]
    total_tokens = sum(log["total_tokens"] for log in final_state["telemetry_logs"])
    assert total_tokens > 0
