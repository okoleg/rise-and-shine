import pytest
from pydantic import ValidationError

from backend.app.config import Settings

VALID_TOKEN = "123456789:AAH" + "x" * 32
BAD_TOKEN = "not-a-token-but-still-SECRET-value-42"


def load_settings(monkeypatch: pytest.MonkeyPatch, token: str) -> Settings:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", token)
    return Settings(_env_file=None)  # type: ignore[call-arg]


def test_token_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load_settings(monkeypatch, VALID_TOKEN)
    assert settings.telegram_bot_token is not None
    assert settings.telegram_bot_token.get_secret_value() == VALID_TOKEN


def test_secrets_are_masked_in_repr_and_str(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load_settings(monkeypatch, VALID_TOKEN)
    assert VALID_TOKEN not in repr(settings)
    assert VALID_TOKEN not in str(settings)
    assert "**********" in repr(settings)


def test_validation_error_does_not_contain_the_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValidationError) as caught:
        load_settings(monkeypatch, BAD_TOKEN)
    assert "invalid format" in str(caught.value)
    assert BAD_TOKEN not in str(caught.value)
    assert BAD_TOKEN not in repr(caught.value)
