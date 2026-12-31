"""Unified LLM client wrapper with structured JSON output, retries, and telemetry."""

import json
import time
from typing import Any, Callable, Dict, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel

from agents.state import TelemetryEntry
from agents.telemetry import TelemetryTracker
from backend.app.core.config import settings

T = TypeVar("T", bound=BaseModel)
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class LLMClientError(RuntimeError):
    """Raised when an LLM invocation fails after exhausting retries."""


class LLMClient:
    """Unified LLM wrapper supporting structured Pydantic outputs and automatic telemetry."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        provider: Optional[str] = None,
        temperature: float = 0.0,
        max_retries: int = 2,
        telemetry_tracker: Optional[TelemetryTracker] = None,
        mock_responder: Optional[Callable[[str, str, Optional[Type[BaseModel]]], Tuple[Any, int, int]]] = None,
    ) -> None:
        self.model_name = model_name or settings.LLM_MODEL
        self.provider = provider or settings.LLM_PROVIDER
        self.temperature = temperature
        self.max_retries = max_retries
        self.telemetry_tracker = telemetry_tracker or TelemetryTracker()
        self._mock_responder = mock_responder

    def _invoke_provider(
        self,
        prompt: str,
        system_prompt: str,
        schema: Optional[Type[BaseModel]] = None,
    ) -> Tuple[Any, int, int]:
        """Dispatch call to mock responder or configured LangChain/provider SDK."""
        if self._mock_responder is not None:
            return self._mock_responder(prompt, system_prompt, schema)

        if self.provider in ("openai", "openrouter"):
            if self.provider == "openrouter":
                api_key = settings.OPENROUTER_API_KEY
                if not api_key or api_key == "your_openrouter_api_key_here":
                    raise LLMClientError(
                        "OPENROUTER_API_KEY is not configured in .env. Please add a valid OpenRouter API key."
                    )
                base_url = OPENROUTER_BASE_URL
            else:
                api_key = settings.OPENAI_API_KEY
                if not api_key or api_key == "your_openai_api_key_here":
                    raise LLMClientError(
                        "OPENAI_API_KEY is not configured in .env. Please add a valid OpenAI API key."
                    )
                base_url = OPENROUTER_BASE_URL if api_key.startswith("sk-or-") else None

            from langchain_openai import ChatOpenAI

            llm_kwargs: Dict[str, Any] = {
                "model": self.model_name,
                "temperature": self.temperature,
                "api_key": api_key,
            }
            if base_url:
                llm_kwargs["base_url"] = base_url
            llm = ChatOpenAI(**llm_kwargs)
        else:
            raise LLMClientError(f"Unsupported LLM provider '{self.provider}'.")

        messages = []
        if system_prompt:
            messages.append(("system", system_prompt))
        messages.append(("human", prompt))

        if schema is not None:
            # OpenAI/Azure/OpenRouter strict json_schema or function_calling can
            # reject Dict[str, Any] fields on some providers with 400 errors.
            # Try function_calling first, then fall back to JSON-prompt extraction.
            try:
                structured_llm = llm.with_structured_output(
                    schema,
                    method="function_calling",
                    include_raw=True,
                )
                response = structured_llm.invoke(messages)
                parsed = response["parsed"]
                if parsed is None and response.get("parsing_error") is not None:
                    raise response["parsing_error"]
                raw = response.get("raw")
                usage = getattr(raw, "usage_metadata", None) or {}
                return (
                    parsed,
                    int(usage.get("input_tokens", 0)),
                    int(usage.get("output_tokens", 0)),
                )
            except Exception:
                schema_json = json.dumps(schema.model_json_schema(), indent=2)
                json_instruction = (
                    f"{system_prompt}\n\n"
                    "Respond ONLY with a valid JSON object matching this JSON Schema "
                    "(no markdown fences, no commentary):\n"
                    f"{schema_json}"
                ).strip()
                fallback_messages = [("system", json_instruction), ("human", prompt)]
                raw = llm.invoke(fallback_messages)
                text = str(raw.content).strip()
                if text.startswith("```"):
                    lines = text.splitlines()
                    if lines and lines[0].startswith("```"):
                        lines = lines[1:]
                    if lines and lines[-1].strip().startswith("```"):
                        lines = lines[:-1]
                    text = "\n".join(lines).strip()
                parsed = schema.model_validate(json.loads(text))
                usage = getattr(raw, "usage_metadata", None) or {}
                return (
                    parsed,
                    int(usage.get("input_tokens", 0)),
                    int(usage.get("output_tokens", 0)),
                )

        raw = llm.invoke(messages)
        usage = getattr(raw, "usage_metadata", None) or {}
        return (
            raw.content,
            int(usage.get("input_tokens", 0)),
            int(usage.get("output_tokens", 0)),
        )

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_prompt: str = "",
        agent_name: str = "unknown",
        job_id: str = "unassigned",
    ) -> Tuple[T, TelemetryEntry]:
        """Invoke LLM and validate response into Pydantic `schema`, tracking telemetry."""
        last_exc: Optional[Exception] = None
        start = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                raw_out, p_tokens, c_tokens = self._invoke_provider(
                    prompt=prompt, system_prompt=system_prompt, schema=schema
                )
                if isinstance(raw_out, schema):
                    parsed = raw_out
                elif isinstance(raw_out, dict):
                    parsed = schema.model_validate(raw_out)
                elif isinstance(raw_out, str):
                    parsed = schema.model_validate(json.loads(raw_out))
                else:
                    parsed = schema.model_validate(raw_out)

                latency_ms = int((time.perf_counter() - start) * 1000)
                telemetry = self.telemetry_tracker.record(
                    job_id=job_id,
                    agent_name=agent_name,
                    model_name=self.model_name,
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                    latency_ms=latency_ms,
                    status="SUCCESS",
                )
                return parsed, telemetry
            except LLMClientError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.2 * (2 ** attempt))

        latency_ms = int((time.perf_counter() - start) * 1000)
        self.telemetry_tracker.record(
            job_id=job_id,
            agent_name=agent_name,
            model_name=self.model_name,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=latency_ms,
            status="FAILED",
            error_message=str(last_exc),
        )
        raise LLMClientError(
            f"LLM structured generation failed for {agent_name} after {self.max_retries + 1} attempts: {last_exc}"
        ) from last_exc

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        agent_name: str = "unknown",
        job_id: str = "unassigned",
    ) -> Tuple[str, TelemetryEntry]:
        """Invoke LLM for plain-text/Markdown output while tracking telemetry."""
        last_exc: Optional[Exception] = None
        start = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                text_out, p_tokens, c_tokens = self._invoke_provider(
                    prompt=prompt, system_prompt=system_prompt, schema=None
                )
                latency_ms = int((time.perf_counter() - start) * 1000)
                telemetry = self.telemetry_tracker.record(
                    job_id=job_id,
                    agent_name=agent_name,
                    model_name=self.model_name,
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                    latency_ms=latency_ms,
                    status="SUCCESS",
                )
                return str(text_out), telemetry
            except LLMClientError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.2 * (2 ** attempt))

        latency_ms = int((time.perf_counter() - start) * 1000)
        self.telemetry_tracker.record(
            job_id=job_id,
            agent_name=agent_name,
            model_name=self.model_name,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=latency_ms,
            status="FAILED",
            error_message=str(last_exc),
        )
        raise LLMClientError(
            f"LLM text generation failed for {agent_name} after {self.max_retries + 1} attempts: {last_exc}"
        ) from last_exc
