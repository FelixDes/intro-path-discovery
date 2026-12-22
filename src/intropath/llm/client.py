"""Thin client over any OpenAI-compatible chat completions API.

Pipeline stages depend on the StructuredLLM protocol, not on this class, so tests can pass
a fake and the provider can be swapped without touching them.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from typing import Protocol, TypeVar

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ValidationError

from intropath.config import Settings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class StructuredLLM(Protocol):
    def structured(self, system: str, user: str, schema: type[T], *, task: str) -> T: ...


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        if not settings.llm_model:
            raise LLMError("LLM не настроена: задайте INTROPATH_LLM_MODEL (см. .env.example)")
        self.model = settings.llm_model
        self._client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key or "not-needed",  # local servers accept any key
            timeout=settings.llm_timeout_s,
            max_retries=2,
        )
        self._trace_file = settings.llm_trace_file

    def structured(self, system: str, user: str, schema: type[T], *, task: str) -> T:
        """Ask for a JSON object matching `schema`; retry once with the validation error."""
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        messages = [
            {
                "role": "system",
                "content": f"{system}\n\nReply with one JSON object that matches this "
                f"JSON schema, and nothing else:\n{schema_json}",
            },
            {"role": "user", "content": user},
        ]
        for attempt in range(2):
            text, latency, usage = self._complete(messages, task=task, attempt=attempt + 1)
            try:
                parsed = schema.model_validate_json(_strip_code_fence(text))
            except ValidationError as err:
                log.warning("%s: invalid JSON from LLM (attempt %d)", task, attempt + 1)
                self._trace(task, latency, usage, status="validation_error", attempt=attempt + 1)
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"Invalid JSON: {err}. Send the fixed JSON."},
                ]
                continue
            self._trace(task, latency, usage, status="ok", attempt=attempt + 1)
            return parsed
        raise LLMError(f"{task}: LLM не вернула корректный JSON")

    def _complete(
        self, messages: list[dict[str, str]], *, task: str, attempt: int = 1
    ) -> tuple[str, float, dict | None]:
        started = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                response_format={"type": "json_object"},
            )
        except OpenAIError as err:
            latency = time.perf_counter() - started
            log.warning("llm error task=%s model=%s attempt=%d", task, self.model, attempt)
            self._trace(task, latency, None, status="error", attempt=attempt)
            raise LLMError(f"{task}: ошибка соединения или ответа провайдера") from err
        latency = time.perf_counter() - started
        if not response.choices:
            log.warning("llm empty choices task=%s model=%s attempt=%d", task, self.model, attempt)
            self._trace(task, latency, None, status="error", attempt=attempt)
            raise LLMError(f"{task}: провайдер вернул пустой список ответов")
        text = response.choices[0].message.content or ""
        usage = response.usage
        usage_dict = usage.model_dump() if usage else None
        log.info(
            "llm task=%s model=%s attempt=%d latency=%.2fs prompt_tokens=%s completion_tokens=%s",
            task,
            self.model,
            attempt,
            latency,
            usage.prompt_tokens if usage else None,
            usage.completion_tokens if usage else None,
        )
        return text, latency, usage_dict

    def _trace(
        self,
        task: str,
        latency: float,
        usage: dict | None,
        *,
        status: str = "ok",
        attempt: int = 1,
    ) -> None:
        if self._trace_file is None:
            return
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "task": task,
            "model": self.model,
            "status": status,
            "attempt": attempt,
            "latency_s": round(latency, 3),
            "usage": usage,
        }
        try:
            self._trace_file.parent.mkdir(parents=True, exist_ok=True)
            with self._trace_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as err:
            log.warning("llm trace write failed path=%s err=%s", self._trace_file, err)


def _strip_code_fence(text: str) -> str:
    # Some models wrap JSON in ```json fences even in JSON mode.
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.removesuffix("```").strip()
    return text
