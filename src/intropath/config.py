"""Runtime settings, read from environment variables or a local .env file."""

from __future__ import annotations

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INTROPATH_", env_file=".env", extra="ignore")

    # Any OpenAI-compatible chat completions endpoint (OpenRouter, YandexGPT, vLLM, Ollama).
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str | None = None
    llm_model: str | None = None
    llm_timeout_s: float = 60.0
    # Optional UI access code and caps for public deployments.
    llm_access_code: str | None = None
    llm_session_limit: int = 20
    llm_rate_limit_per_min: int = 20
    llm_rate_limit_per_hour: int = 120
    external_rate_limit_per_min: int = 15
    auth_fail_limit: int = 10
    auth_fail_window_s: int = 300
    max_upload_mb: int = 5
    # Only operational metadata is recorded. Never persist prompts, answers or credentials.
    llm_trace_file: Path | None = Path("data/logs/llm_calls.jsonl")

    log_level: str = "INFO"
    openalex_api_key: str | None = None

    @field_validator("llm_trace_file", mode="before")
    @classmethod
    def _empty_trace_file_to_none(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().lower() in {"", "none", "off", "false"}:
            return None
        return value

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_model)

    @property
    def llm_requires_code(self) -> bool:
        return bool((self.llm_access_code or "").strip())
