# DataPilot AI — Autonomous Multi-Agent Data Analyst

DataPilot AI is an autonomous multi-agent data analysis platform that accepts Comma-Separated Values (CSV) and Microsoft Excel (`.xlsx`, `.xls`) datasets alongside natural language instructions, orchestrates five specialized AI agents via **LangGraph**, executes validated Python code inside an isolated sandbox, trains leak-free **Scikit-learn / XGBoost** models, renders interactive **Plotly** visualizations, and exports downloadable **PDF** executive reports.

## Architecture & Agent Team

1. **Manager Agent** (`agents/manager_agent.py`): Parses user intent, decomposes requests into a validated `ExecutionPlan`, and compiles final outputs.
2. **Data Analyst Agent** (`agents/analyst_agent.py`): Runs deterministic cleaning (`DataCleaner` -> Apache Parquet) and sandboxed Pandas aggregations (`SandboxedExecutor`).
3. **Machine Learning (ML) Agent** (`agents/ml_agent.py`): Selects regression, stratified classification, or chronological forecasting pipelines via `MLRunner`.
4. **Visualization Agent** (`agents/viz_agent.py`): Generates and validates declarative Plotly JSON chart specifications (`PlotlySchemaValidator`).
5. **Report Agent** (`agents/report_agent.py`): Synthesizes grounded executive narratives and exports publication-ready PDFs (`PDFReportExporter`).

## Tech Stack

- **Programming Language:** Python 3.9+
- **Agent Orchestration:** LangGraph (`StateGraph`, conditional routing, `PostgresSaver` / `SqliteSaver` checkpointer, HITL interrupts)
- **Data & ML:** Pandas, NumPy, PyArrow, Scikit-learn, XGBoost
- **Visualization & Reporting:** Plotly, ReportLab
- **Backend:** FastAPI, Uvicorn, SQLAlchemy 2.0, PostgreSQL 16
- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, `react-plotly.js`
- **Deployment:** Docker, Docker Compose, Nginx, GitHub Actions

## Quick Start (Local Development)

### 1. Backend
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your LLM API key and PostgreSQL settings
uvicorn backend.app.main:app --reload
```

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` (Vite proxies `/api` requests to `http://localhost:8000`).

### 3. Production Docker Stack
```bash
cp .env.example .env
docker compose up --build -d
```
Access the full application at `http://localhost:80`.

## Sample Benchmark Datasets

Generate reproducible Online Retail (`.xlsx`) and Sales Forecasting (`.csv`) sample datasets:
```bash
python scripts/download_samples.py
```

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service healthcheck |
| `POST` | `/api/v1/datasets/upload` | Upload CSV/Excel, validate, and run EDA |
| `POST` | `/api/v1/jobs/start` | Launch asynchronous LangGraph workflow |
| `GET` | `/api/v1/jobs/{job_id}/stream` | Stream live agent progress via SSE |
| `POST` | `/api/v1/jobs/{job_id}/approve` | Submit HITL approval or rejection |
| `GET` | `/api/v1/jobs/{job_id}/results` | Retrieve charts, ML metrics, and report |
| `GET` | `/api/v1/jobs/{job_id}/report/pdf` | Download executive PDF report |
| `GET` | `/api/v1/jobs/{job_id}/dataset/cleaned` | Download cleaned CSV or Parquet |
| `GET` | `/api/v1/jobs/{job_id}/telemetry` | Inspect per-agent tokens, cost, and latency |

## Testing
```bash
pytest tests/ -v
cd frontend && npm run build
```

