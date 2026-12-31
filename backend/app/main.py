"""FastAPI application entrypoint for DataPilot AI."""

from contextlib import asynccontextmanager
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.v1 import datasets, jobs
from backend.app.core.config import settings
from backend.app.core.logging import configure_structured_logging
from backend.app.db.models import Base
from backend.app.db.session import engine

logger = configure_structured_logging()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Ensure database tables exist on application startup."""
    try:
        Base.metadata.create_all(bind=engine)
    except Exception as exc:
        logger.warning("Database table initialization skipped or failed: %s", exc)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    description="Autonomous Multi-Agent Data Analyst REST & Streaming API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://localhost"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_and_logging_middleware(request: Request, call_next):
    """Attach security headers and emit structured JSON request logs."""
    request_id = str(uuid.uuid4())
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = int((time.perf_counter() - start) * 1000)

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline';"

    logger.info(
        "HTTP request completed",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": duration_ms,
        },
    )
    return response


@app.get("/health", tags=["system"])
def health_check():
    """Return service health status."""
    return {"status": "ok", "app": settings.APP_NAME, "env": settings.APP_ENV}


app.include_router(datasets.router, prefix="/api/v1")
app.include_router(jobs.router, prefix="/api/v1")
