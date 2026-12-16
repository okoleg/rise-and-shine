"""Offline fakes for the OpenAI-compatible API (no network, no API key)."""

import json
from collections.abc import Callable
from typing import Any

import httpx2
import openai

from backend.app.config import Settings


def completion(
    content: str | None = None,
    *,
    finish_reason: str = "stop",
    tool_calls: list[dict[str, Any]] | None = None,
    refusal: str | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content, "refusal": refusal}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "qwen2.5:7b",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 17, "total_tokens": 59},
    }


def phrase_json(phrase: str = "Good morning, Max! Dinosaurs are waking up too!", **extra: Any) -> str:
    body = {
        "reasoning": "Max likes dinosaurs.",
        "phrase": phrase,
        "tone": "cheerful",
        "fun_fact": "T-Rex had teeth as big as bananas.",
        "kid_name_used": "Max",
    }
    body.update(extra)
    return json.dumps(body)


def tool_call(name: str, arguments: str, call_id: str = "call_1") -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


class FakeLLMServer:
    """Replays queued (status, body) responses and records every request body."""

    def __init__(self, *responses: tuple[int, dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        if not self._responses:
            raise AssertionError("FakeLLMServer: no more queued responses")
        status, body = self._responses.pop(0)
        return httpx2.Response(status, json=body)

    def http_client(self) -> openai.DefaultHttpxClient:
        handler: Callable[[httpx2.Request], httpx2.Response] = self
        return openai.DefaultHttpxClient(transport=httpx2.MockTransport(handler))


def ok(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    return 200, body


def error(status: int) -> tuple[int, dict[str, Any]]:
    return status, {"error": {"message": f"fake {status}", "type": "fake"}}


def settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]
