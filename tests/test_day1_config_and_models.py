"""Day 1 verification tests for configuration and SQLAlchemy ORM models."""

from backend.app.core.config import Settings, settings
from backend.app.db.models import AgentExecutionLog, AnalysisJob, Base, DatasetMetadata


def test_settings_defaults():
    """Verify Pydantic Settings loads defaults without requiring secrets."""
    assert settings.APP_NAME == "DataPilot AI"
    assert settings.MAX_UPLOAD_SIZE_MB == 50
    assert settings.SANDBOX_TIMEOUT_SECONDS == 30
    assert "postgresql+psycopg2://" in settings.resolved_database_url


def test_settings_explicit_database_url():
    """Verify explicit DATABASE_URL overrides component assembly."""
    custom = Settings(DATABASE_URL="postgresql+psycopg2://u:p@db:5432/custom")
    assert custom.resolved_database_url == "postgresql+psycopg2://u:p@db:5432/custom"


def test_sqlalchemy_models_registered():
    """Verify all Day 1 tables are registered in Base.metadata."""
    tables = set(Base.metadata.tables.keys())
    assert {"dataset_metadata", "analysis_jobs", "agent_execution_logs"}.issubset(tables)
    assert AnalysisJob.__tablename__ == "analysis_jobs"
    assert DatasetMetadata.__tablename__ == "dataset_metadata"
    assert AgentExecutionLog.__tablename__ == "agent_execution_logs"
