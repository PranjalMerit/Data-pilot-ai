"""LangGraph checkpointer factory supporting PostgreSQL 16 and local SQLite persistence."""

import sqlite3
from contextlib import contextmanager
from typing import Iterator, Optional

from langgraph.checkpoint.sqlite import SqliteSaver

from backend.app.core.config import settings


@contextmanager
def get_checkpointer(sqlite_path: Optional[str] = None) -> Iterator[object]:
    """Yield a LangGraph checkpointer (SqliteSaver for tests/local, PostgresSaver for Postgres).

    If `sqlite_path` is provided, uses `SqliteSaver` backed by that file (or `:memory:`).
    Otherwise connects to PostgreSQL via `langgraph-checkpoint-postgres`.
    """
    if sqlite_path is not None or settings.resolved_database_url.startswith("sqlite"):
        resolved_sqlite_path = sqlite_path if sqlite_path is not None else "datapilot_checkpoints.db"
        conn = sqlite3.connect(resolved_sqlite_path, check_same_thread=False)
        try:
            saver = SqliteSaver(conn)
            saver.setup()
            yield saver
        finally:
            conn.close()
        return

    from langgraph.checkpoint.postgres import PostgresSaver

    db_url = settings.resolved_database_url.replace("postgresql+psycopg2://", "postgresql://")
    with PostgresSaver.from_conn_string(db_url) as saver:
        saver.setup()
        yield saver
