"""Retry with exponential backoff + jitter, only for transient errors."""

import logging
import secrets
import time
from collections.abc import Callable

import openai

from backend.app.core.phrases import LLMUnavailableError

logger = logging.getLogger("rise_and_shine.llm")

MAX_ATTEMPTS = 3
BASE_DELAY_SECONDS = 0.5
MAX_DELAY_SECONDS = 8.0
_random = secrets.SystemRandom()


def is_transient(error: Exception) -> bool:
    """429, 5xx and network/timeout errors are worth retrying; 4xx are not."""
    if isinstance(error, openai.APIConnectionError):  # includes APITimeoutError
        return True
    if isinstance(error, openai.APIStatusError):
        return error.status_code == 429 or error.status_code >= 500
    return False


def backoff_delay(attempt: int) -> float:
    """Full-jitter exponential backoff for attempt 1, 2, ..."""
    cap = min(MAX_DELAY_SECONDS, BASE_DELAY_SECONDS * 2 ** (attempt - 1))
    return _random.uniform(0, cap)


def call_with_retry[T](
    call: Callable[[], T],
    sleep: Callable[[float], None] = time.sleep,
    max_attempts: int = MAX_ATTEMPTS,
) -> T:
    for attempt in range(1, max_attempts + 1):
        try:
            return call()
        except openai.OpenAIError as error:
            if not is_transient(error):
                raise
            if attempt == max_attempts:
                raise LLMUnavailableError(
                    f"LLM unavailable after {max_attempts} attempts: {type(error).__name__}"
                ) from error
            delay = backoff_delay(attempt)
            logger.warning(
                "llm transient error %s, retry %d/%d in %.2fs",
                type(error).__name__, attempt, max_attempts - 1, delay,
            )
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
