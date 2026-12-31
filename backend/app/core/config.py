"""Application configuration loaded and validated via Pydantic BaseSettings."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for DataPilot AI (Python 3.9+ compatible)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # Application
    APP_ENV: str = Field(default="development")
    APP_NAME: str = Field(default="DataPilot AI")
    DEBUG: bool = Field(default=True)

    # Database
    POSTGRES_USER: str = Field(default="datapilot")
    POSTGRES_PASSWORD: str = Field(default="datapilot_dev_password")
    POSTGRES_DB: str = Field(default="datapilot_db")
    POSTGRES_HOST: str = Field(default="localhost")
    POSTGRES_PORT: int = Field(default=5432, ge=1, le=65535)
    DATABASE_URL: Optional[str] = Field(default=None)

    # Large Language Model (LLM)
    LLM_PROVIDER: str = Field(default="openai")
    LLM_MODEL: str = Field(default="gpt-4o-mini")
    OPENAI_API_KEY: Optional[str] = Field(default=None)
    ANTHROPIC_API_KEY: Optional[str] = Field(default=None)
    GEMINI_API_KEY: Optional[str] = Field(default=None)
    OPENROUTER_API_KEY: Optional[str] = Field(default=None)

    # Sandbox & File Upload Limits
    MAX_UPLOAD_SIZE_MB: int = Field(default=50, ge=1, le=500)
    SANDBOX_TIMEOUT_SECONDS: int = Field(default=30, ge=5, le=300)
    SANDBOX_MEMORY_LIMIT_MB: int = Field(default=1024, ge=128, le=8192)
    UPLOAD_DIR: Path = Field(default=Path("data/uploads"))

    @property
    def resolved_database_url(self) -> str:
        """Return explicit DATABASE_URL or assemble from PostgreSQL components."""
        if self.DATABASE_URL:
            return self.DATABASE_URL
        return (
            f"postgresql+psycopg2://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


@lru_cache()
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()


settings = get_settings()
