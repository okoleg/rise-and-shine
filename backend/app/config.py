"""Application settings loaded from the environment / .env (never committed).

Secrets are SecretStr, so they are masked in repr, logs and str(); and
hide_input_in_errors keeps raw values out of validation error messages.
"""

import re

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_TELEGRAM_TOKEN_FORMAT = re.compile(r"\d{8,10}:[A-Za-z0-9_-]{35}")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    database_url: str = "sqlite:///./rise_and_shine.db"
    telegram_bot_token: SecretStr | None = None
    telegram_allowed_chat_ids: list[int] = []

    # LLM: any OpenAI-compatible endpoint. Default is local Ollama, which is the
    # only place kids' data may go; a cloud URL triggers redaction + a warning.
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: SecretStr | None = None  # not needed for Ollama
    llm_model: str = "qwen2.5:7b"
    llm_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    llm_max_tokens: int = Field(default=400, ge=16, le=4000)

    # RAG embeddings (local Ollama only). The vector table is created with this
    # size; changing the model means a new migration + full re-index (ADR 0002).
    embedding_model: str = "nomic-embed-text"
    embedding_dimensions: int = Field(default=768, ge=8, le=4096)

    @field_validator("telegram_bot_token")
    @classmethod
    def _check_telegram_token(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and not _TELEGRAM_TOKEN_FORMAT.fullmatch(
            value.get_secret_value()
        ):
            raise ValueError("TELEGRAM_BOT_TOKEN has an invalid format")
        return value
