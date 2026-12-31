"""Cost, token, latency, and failure telemetry tracker for DataPilot AI agents."""

from typing import Dict, Optional, Tuple

from sqlalchemy.orm import Session

from agents.state import TelemetryEntry
from backend.app.db.models import AgentExecutionLog

# Approximate USD pricing per 1,000 tokens: (input_per_1k, output_per_1k)
MODEL_PRICING_PER_1K: Dict[str, Tuple[float, float]] = {
    "gpt-4o-mini": (0.00015, 0.00060),
    "gpt-4o": (0.00250, 0.01000),
    "claude-3-5-sonnet": (0.00300, 0.01500),
    "gemini-2.0-flash": (0.00010, 0.00040),
    "gemini-2.5-pro": (0.00125, 0.00500),
}


class TelemetryTracker:
    """Computes token costs and persists agent execution telemetry to PostgreSQL."""

    def __init__(self, db_session: Optional[Session] = None) -> None:
        self.db_session = db_session

    @staticmethod
    def estimate_cost_usd(
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        """Estimate USD cost from model name and token counts."""
        in_rate, out_rate = MODEL_PRICING_PER_1K.get(model_name, (0.0005, 0.0015))
        cost = (prompt_tokens / 1000.0) * in_rate + (completion_tokens / 1000.0) * out_rate
        return round(cost, 8)

    def record(
        self,
        job_id: str,
        agent_name: str,
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: int,
        status: str = "SUCCESS",
        error_message: Optional[str] = None,
    ) -> TelemetryEntry:
        """Create a TelemetryEntry and optionally persist it to AgentExecutionLog."""
        total_tokens = max(0, prompt_tokens) + max(0, completion_tokens)
        cost = self.estimate_cost_usd(model_name, prompt_tokens, completion_tokens)

        entry = TelemetryEntry(
            agent_name=agent_name,
            model_name=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost,
            latency_ms=max(0, latency_ms),
            status=status,
            error_message=error_message,
        )

        if self.db_session is not None:
            log_row = AgentExecutionLog(
                job_id=job_id,
                agent_name=agent_name,
                token_count=total_tokens,
                estimated_cost_usd=cost,
                latency_ms=entry.latency_ms,
                status=status,
                error_message=error_message,
            )
            self.db_session.add(log_row)
            self.db_session.commit()

        return entry
