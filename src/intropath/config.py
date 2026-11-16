"""Runtime settings, read from environment variables or a local .env file."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INTROPATH_", env_file=".env", extra="ignore")

    # Any OpenAI-compatible chat completions endpoint (OpenRouter, YandexGPT, vLLM, Ollama).
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str | None = None
    llm_model: str | None = None
    llm_timeout_s: float = 60.0
    # Every LLM call (prompt, answer, latency, tokens) is appended here for debugging and eval.
    llm_trace_file: Path | None = Path("data/logs/llm_calls.jsonl")

    log_level: str = "INFO"
    openalex_api_key: str | None = None

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_model)
