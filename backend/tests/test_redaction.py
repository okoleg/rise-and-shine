from hypothesis import given, settings
from hypothesis import strategies as st

from backend.app.core.redaction import redact_secrets

FAKE_API_KEY = "sk-test-1234567890abcdef"  # gitleaks:allow (fake test fixture)
FAKE_TELEGRAM_TOKEN = "123456789:AAH" + "x" * 32
FAKE_PEM = (
    "-----BEGIN RSA PRIVATE KEY-----\n"  # gitleaks:allow (fake test fixture)
    "MIIEowIBAAKCAQEAfakefakefakefake\n"
    "-----END RSA PRIVATE KEY-----"
)
SECRETS = [FAKE_API_KEY, FAKE_TELEGRAM_TOKEN, "hunter2", FAKE_PEM]


def test_api_key_is_masked() -> None:
    assert redact_secrets(f"key is {FAKE_API_KEY}.") == "key is [REDACTED:api_key]."


def test_telegram_token_is_masked() -> None:
    text = f"bot {FAKE_TELEGRAM_TOKEN} ready"
    assert redact_secrets(text) == "bot [REDACTED:telegram_token] ready"


def test_password_value_is_masked() -> None:
    assert redact_secrets("password=hunter2") == "password=[REDACTED:secret]"
    assert redact_secrets("API_KEY: abc123") == "API_KEY: [REDACTED:secret]"


def test_bearer_token_is_masked() -> None:
    text = "Authorization: Bearer abc.def.ghi123"
    assert redact_secrets(text) == "Authorization: Bearer [REDACTED:token]"


def test_private_key_block_is_masked() -> None:
    text = f"before\n{FAKE_PEM}\nafter"
    assert redact_secrets(text) == "before\n[REDACTED:private_key]\nafter"


def test_normal_text_is_unchanged() -> None:
    for text in [
        "Good morning, Sam! Time to get up — pancakes are waiting!",
        "Did you know T-Rex had teeth as big as bananas?",
        "Screens off in 10 minutes. Meeting at 07:30, room 12:00.",
        "Remember your password and your token for the bus.",
        "",
    ]:
        assert redact_secrets(text) == text


fragments = st.sampled_from(
    SECRETS
    + ["password=", "token: ", "Bearer ", "sk-", "secret=", "[REDACTED", "]"]
    + ["Sam", " ", "\n", "=", ":", "pancakes", "07:00", "🦖"]
)
texts = st.one_of(
    st.text(max_size=80),
    st.lists(fragments, max_size=12).map("".join),
)


@settings(max_examples=300)
@given(texts)
def test_redaction_is_idempotent(text: str) -> None:
    once = redact_secrets(text)
    assert redact_secrets(once) == once


@settings(max_examples=300)
@given(prefix=st.text(max_size=20), suffix=st.text(max_size=20))
def test_injected_secret_never_survives(prefix: str, suffix: str) -> None:
    for secret in [FAKE_API_KEY, FAKE_TELEGRAM_TOKEN, FAKE_PEM]:
        result = redact_secrets(f"{prefix} {secret} {suffix}")
        assert secret not in result
