"""Shared OpenAI-compatible transport + structured-output loop.

Used by every LLM adapter (phrases, grounded answers). It owns:
- one openai client with explicit timeouts and our own transient-only retries,
- usage logging (model, latency_ms, tokens; never prompts or secrets),
- the structured-output loop: json_schema response format, refusal and
  finish_reason == "length" handling, and validation retries that send the
  error text back to the model before raising LLMContractError.
"""

import logging
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import openai
from pydantic import BaseModel, ValidationError

from backend.app.config import Settings
from backend.app.core.phrases import LLMContractError, LLMUnavailableError
from backend.app.core.redaction import redact_secrets
from backend.app.services.llm.retry import call_with_retry

logger = logging.getLogger("rise_and_shine.llm")

CONNECT_TIMEOUT_SECONDS = 5.0
TEMPERATURE = 0.2
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

Message = dict[str, Any]


def is_local_url(base_url: str) -> bool:
    return (urlparse(base_url).hostname or "") in _LOCAL_HOSTS


def json_schema_format(model: type[BaseModel]) -> dict[str, Any]:
    """OpenAI-style json_schema response format (Ollama maps it to `format`)."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": model.__name__,
            "strict": True,
            "schema": model.model_json_schema(),
        },
    }


def build_openai_client(
    settings: Settings, http_client: openai.DefaultHttpxClient | None = None
) -> openai.OpenAI:
    api_key = (
        settings.llm_api_key.get_secret_value() if settings.llm_api_key else "ollama"
    )
    return openai.OpenAI(
        api_key=api_key,
        base_url=settings.llm_base_url,
        max_retries=0,  # retries are ours: transient errors only
        timeout=openai.Timeout(
            settings.llm_timeout_seconds, connect=CONNECT_TIMEOUT_SECONDS
        ),
        http_client=http_client,
    )


class StructuredLLM:
    def __init__(
        self,
        settings: Settings,
        http_client: openai.DefaultHttpxClient | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = build_openai_client(settings, http_client)
        self.model = settings.llm_model
        self.max_tokens = settings.llm_max_tokens
        self.sleep = sleep
        self.local = is_local_url(settings.llm_base_url)
        self.host = urlparse(settings.llm_base_url).hostname

    def chat(self, messages: list[Message], **extra: Any) -> Any:
        outgoing = messages if self.local else [_redacted(m) for m in messages]

        def call() -> Any:
            return self.client.chat.completions.create(
                model=self.model,
                messages=outgoing,  # type: ignore[arg-type]
                max_tokens=self.max_tokens,
                temperature=TEMPERATURE,
                **extra,
            )

        started = time.perf_counter()
        try:
            response = call_with_retry(call, sleep=self.sleep)
        except openai.APIStatusError as error:
            raise LLMUnavailableError(
                f"LLM request rejected: HTTP {error.status_code} {type(error).__name__}"
            ) from error
        latency_ms = round((time.perf_counter() - started) * 1000)
        usage = response.usage
        logger.info(
            "llm call model=%s latency_ms=%d input_tokens=%s output_tokens=%s finish_reason=%s",
            response.model or self.model,
            latency_ms,
            usage.prompt_tokens if usage else None,
            usage.completion_tokens if usage else None,
            response.choices[0].finish_reason if response.choices else None,
        )
        if not response.choices:
            raise LLMContractError("model returned no choices")
        return response

    def structured[M: BaseModel](
        self,
        messages: list[Message],
        schema: type[M],
        context: dict[str, Any],
        max_validation_retries: int,
    ) -> M:
        attempts = 1 + max_validation_retries
        last_problem = ""
        for attempt in range(1, attempts + 1):
            choice = self.chat(
                messages, response_format=json_schema_format(schema)
            ).choices[0]
            message = choice.message
            if message.refusal:
                raise LLMContractError(f"model refused to write the {schema.__name__}")
            content = message.content or ""
            if choice.finish_reason == "length":
                last_problem = (
                    "Your answer was cut off (max tokens reached). "
                    "Reply again with a shorter JSON object."
                )
            else:
                try:
                    return schema.model_validate_json(content, context=context)
                except ValidationError as error:
                    last_problem = (
                        "Your JSON did not pass validation. Fix these errors and "
                        f"reply with the full JSON object only:\n{_describe(error)}"
                    )
            logger.warning(
                "llm invalid structured output, attempt %d/%d", attempt, attempts
            )
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": last_problem})
        raise LLMContractError(
            f"model output broke the {schema.__name__} contract after {attempts} attempts: "
            f"{last_problem.splitlines()[0]}"
        )


def _describe(error: ValidationError) -> str:
    return "\n".join(
        f"- {'.'.join(str(p) for p in e['loc']) or 'json'}: {e['msg']}"
        for e in error.errors()
    )


def _redacted(message: Message) -> Message:
    content = message.get("content")
    if isinstance(content, str):
        return {**message, "content": redact_secrets(content)}
    return message
