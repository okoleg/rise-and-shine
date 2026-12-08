"""Application settings loaded from the environment / .env (never committed).

Secrets are SecretStr, so they are masked in repr, logs and str(); and
hide_input_in_errors keeps raw values out of validation error messages.
"""

import re

from pydantic import SecretStr, field_validator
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
    ollama_base_url: str = "http://localhost:11434"
    telegram_bot_token: SecretStr | None = None
    telegram_allowed_chat_ids: list[int] = []
    cloud_llm_api_key: SecretStr | None = None

    @field_validator("telegram_bot_token")
    @classmethod
    def _check_telegram_token(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and not _TELEGRAM_TOKEN_FORMAT.fullmatch(
            value.get_secret_value()
        ):
            raise ValueError("TELEGRAM_BOT_TOKEN has an invalid format")
        return value
