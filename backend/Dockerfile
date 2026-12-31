FROM python:3.9-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install runtime dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy application source (never bake .env secrets)
COPY backend/ ./backend/
COPY agents/ ./agents/
COPY sandbox/ ./sandbox/
COPY scripts/ ./scripts/
COPY alembic.ini ./alembic.ini

# Create non-root user and writable upload directory
RUN useradd --create-home --shell /bin/bash datapilot \
    && mkdir -p /app/data/uploads /app/data/samples \
    && chown -R datapilot:datapilot /app

USER datapilot

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]

