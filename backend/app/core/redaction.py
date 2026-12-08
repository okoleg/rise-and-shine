"""Secret redactor: masks credentials before text is saved or sent to an LLM.

Pure function, standard library only. See docs/security/threat-model.md.
"""

import re

_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_API_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")
_TELEGRAM_TOKEN = re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])")
_BEARER = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}")
_KEY_VALUE = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|token)"
    r"(\s*[:=]\s*)(?!\[REDACTED)([^\s,;&]+)"
)


def redact_secrets(text: str) -> str:
    """Return text with API keys, bot tokens, passwords and private keys masked.

    Idempotent: redact_secrets(redact_secrets(x)) == redact_secrets(x).
    """
    text = _PRIVATE_KEY.sub("[REDACTED:private_key]", text)
    text = _API_KEY.sub("[REDACTED:api_key]", text)
    text = _TELEGRAM_TOKEN.sub("[REDACTED:telegram_token]", text)
    text = _BEARER.sub(r"\1 [REDACTED:token]", text)
    return _KEY_VALUE.sub(r"\1\2[REDACTED:secret]", text)
