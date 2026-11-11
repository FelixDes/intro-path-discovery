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
            raise LLMError("LLM is not configured: set INTROPATH_LLM_MODEL (see .env.example)")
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
            text = self._complete(messages, task=task)
            try:
                return schema.model_validate_json(_strip_code_fence(text))
            except ValidationError as err:
                log.warning("%s: invalid JSON from LLM (attempt %d): %s", task, attempt + 1, err)
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"Invalid JSON: {err}. Send the fixed JSON."},
                ]
        raise LLMError(f"{task}: LLM did not return valid JSON")

    def _complete(self, messages: list[dict[str, str]], *, task: str) -> str:
        started = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                response_format={"type": "json_object"},
            )
        except OpenAIError as err:
            raise LLMError(f"{task}: {err}") from err
        latency = time.perf_counter() - started
        text = response.choices[0].message.content or ""
        usage = response.usage
        log.info(
            "llm task=%s model=%s latency=%.2fs prompt_tokens=%s completion_tokens=%s",
            task,
            self.model,
            latency,
            usage.prompt_tokens if usage else None,
            usage.completion_tokens if usage else None,
        )
        self._trace(task, messages, text, latency, usage.model_dump() if usage else None)
        return text

    def _trace(
        self,
        task: str,
        messages: list[dict[str, str]],
        answer: str,
        latency: float,
        usage: dict | None,
    ) -> None:
        if self._trace_file is None:
            return
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "task": task,
            "model": self.model,
            "latency_s": round(latency, 3),
            "usage": usage,
            "messages": messages,
            "answer": answer,
        }
        self._trace_file.parent.mkdir(parents=True, exist_ok=True)
        with self._trace_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _strip_code_fence(text: str) -> str:
    # Some models wrap JSON in ```json fences even in JSON mode.
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.removesuffix("```").strip()
    return text
