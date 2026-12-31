"""Security hardening, rate limiting, telemetry, and TTL cleanup tests for Day 19."""

import os
import stat
import time
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.core.security import SlidingWindowRateLimiter, job_rate_limiter, upload_rate_limiter
from backend.app.db.models import AgentExecutionLog, AnalysisJob, Base, DatasetMetadata
from backend.app.db.session import get_db
from backend.app.main import app
from backend.app.services.cleanup import cleanup_expired_uploads


def test_security_headers_present_on_responses():
    """All HTTP responses must include hardened security and request-ID headers."""
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert resp.headers["x-frame-options"] == "DENY"
        assert "default-src 'self'" in resp.headers["content-security-policy"]
        assert "x-request-id" in resp.headers


def test_rate_limiter_enforces_429_with_retry_after():
    """Rate limiter returns 429 Too Many Requests with Retry-After when limit is exceeded."""
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
    assert limiter.check("client-1")[0] is True
    assert limiter.check("client-1")[0] is True
    allowed, retry_after = limiter.check("client-1")
    assert allowed is False
    assert retry_after >= 1

    # Also test live HTTP 429 on /api/v1/jobs/start
    upload_rate_limiter.reset()
    job_rate_limiter.reset()
    orig_max = job_rate_limiter.max_requests
    job_rate_limiter.max_requests = 1

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, future=True)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            r1 = client.post("/api/v1/jobs/start", json={"dataset_id": "missing", "user_prompt": "Test 1"})
            assert r1.status_code == 404  # Allowed through limiter, dataset missing
            r2 = client.post("/api/v1/jobs/start", json={"dataset_id": "missing", "user_prompt": "Test 2"})
            assert r2.status_code == 429
            assert "retry-after" in r2.headers
    finally:
        job_rate_limiter.max_requests = orig_max
        job_rate_limiter.reset()
        app.dependency_overrides.clear()


def test_job_telemetry_endpoint():
    """GET /api/v1/jobs/{job_id}/telemetry returns aggregated tokens, cost, and latency."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, future=True)

    with TestingSessionLocal() as db:
        db.add(
            DatasetMetadata(
                id="ds-tel",
                filename="sales.csv",
                storage_path="raw.csv",
                row_count=10,
                column_count=2,
                schema_json={},
            )
        )
        db.add(AnalysisJob(id="job-tel", dataset_id="ds-tel", status="COMPLETED", user_prompt="Analyze"))
        db.add(
            AgentExecutionLog(
                job_id="job-tel",
                agent_name="manager_agent",
                token_count=300,
                estimated_cost_usd=0.0002,
                latency_ms=120,
                status="SUCCESS",
            )
        )
        db.add(
            AgentExecutionLog(
                job_id="job-tel",
                agent_name="data_analyst",
                token_count=500,
                estimated_cost_usd=0.0004,
                latency_ms=450,
                status="SUCCESS",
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
            resp = client.get("/api/v1/jobs/job-tel/telemetry")
            assert resp.status_code == 200
            body = resp.json()
            assert body["total_tokens"] == 800
            assert body["total_latency_ms"] == 570
            assert len(body["logs"]) == 2
    finally:
        app.dependency_overrides.clear()


def test_cleanup_expired_uploads_handles_readonly_files(tmp_path: Path):
    """Expired upload folders (even with read-only files) are removed while fresh ones stay."""
    old_dir = tmp_path / "old-job"
    old_dir.mkdir()
    old_file = old_dir / "raw_dataset.csv"
    old_file.write_text("a,b\n1,2\n", encoding="utf-8")
    os.chmod(old_file, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    stale_ts = time.time() - (48 * 3600)
    os.utime(old_dir, (stale_ts, stale_ts))

    fresh_dir = tmp_path / "fresh-job"
    fresh_dir.mkdir()
    (fresh_dir / "raw_dataset.csv").write_text("a,b\n3,4\n", encoding="utf-8")

    removed = cleanup_expired_uploads(tmp_path, ttl_hours=24.0)
    assert len(removed) == 1
    assert not old_dir.exists()
    assert fresh_dir.exists()
