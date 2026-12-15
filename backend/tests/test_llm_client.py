import logging
from datetime import datetime

import pytest

from backend.app.core.phrases import (
    GeneratedPhrase,
    LLMContractError,
    LLMUnavailableError,
    PhraseRequest,
)
from backend.app.services.llm.client import OpenAICompatiblePhraseGenerator
from backend.tests.llm_fakes import (
    FakeLLMServer,
    completion,
    error,
    ok,
    phrase_json,
    settings,
)

REQUEST = PhraseRequest(
    kid_name="Max",
    reminder="Time to get up",
    scheduled_at=datetime(2026, 12, 7, 7, 0),
    other_kid_names=frozenset({"Mia"}),
)


def make_generator(
    server: FakeLLMServer, sleeps: list[float] | None = None, **settings_overrides: object
) -> OpenAICompatiblePhraseGenerator:
    delays = sleeps if sleeps is not None else []
    return OpenAICompatiblePhraseGenerator(
        settings(**settings_overrides),
        http_client=server.http_client(),
        sleep=delays.append,
    )


# a) valid structured output -> domain result
def test_valid_structured_output_maps_to_domain_result() -> None:
    server = FakeLLMServer(ok(completion(phrase_json())))
    result = make_generator(server).generate(REQUEST)

    assert result == GeneratedPhrase(
        text="Good morning, Max! Dinosaurs are waking up too!",
        tone="cheerful",
        fun_fact="T-Rex had teeth as big as bananas.",
    )
    sent = server.requests[0]
    assert sent["model"] == "qwen2.5:7b"
    assert sent["max_tokens"] == 400
    assert sent["temperature"] == 0.2
    assert sent["response_format"]["type"] == "json_schema"
    schema = sent["response_format"]["json_schema"]["schema"]
    assert next(iter(schema["properties"])) == "reasoning"


# b) validation retry: first bad, second good -> success, error text sent back
def test_validation_retry_sends_the_error_back_and_succeeds() -> None:
    server = FakeLLMServer(
        ok(completion(phrase_json("Good morning, Mia!"))),  # wrong kid
        ok(completion(phrase_json())),
    )
    result = make_generator(server).generate(REQUEST)

    assert result.text.startswith("Good morning, Max!")
    feedback = server.requests[1]["messages"][-1]
    assert feedback["role"] == "user"
    assert "must contain the kid's name 'Max'" in feedback["content"]


def test_emoji_answer_is_retried_with_a_plain_text_hint() -> None:
    server = FakeLLMServer(
        ok(completion(phrase_json("Good morning, Max! \U0001f996"))),
        ok(completion(phrase_json())),
    )
    assert make_generator(server).generate(REQUEST).text.startswith("Good morning, Max!")
    assert "must not contain emoji" in server.requests[1]["messages"][-1]["content"]


def test_prompt_asks_for_plain_words_and_one_call_per_tool() -> None:
    server = FakeLLMServer(ok(completion(phrase_json())))
    make_generator(server).generate(REQUEST)
    system = server.requests[0]["messages"][0]["content"]
    assert "no emoji" in system
    assert "at most once" in system


def test_invalid_json_is_retried() -> None:
    server = FakeLLMServer(ok(completion("not json {")), ok(completion(phrase_json())))
    assert make_generator(server).generate(REQUEST).tone == "cheerful"
    assert "did not pass validation" in server.requests[1]["messages"][-1]["content"]


# c) retries exhausted -> LLMContractError
def test_validation_retries_exhausted_raise_contract_error() -> None:
    bad = ok(completion(phrase_json("Good morning, Max and Mia!")))
    server = FakeLLMServer(bad, bad, bad)
    with pytest.raises(LLMContractError, match="after 3 attempts"):
        make_generator(server).generate(REQUEST)
    assert len(server.requests) == 3


# d) finish_reason "length" and refusal
def test_length_cut_off_is_retried_with_a_shorter_answer_hint() -> None:
    server = FakeLLMServer(
        ok(completion('{"reasoning": "Max li', finish_reason="length")),
        ok(completion(phrase_json())),
    )
    assert make_generator(server).generate(REQUEST).text.startswith("Good morning, Max!")
    assert "cut off" in server.requests[1]["messages"][-1]["content"]


def test_refusal_fails_immediately_without_retry() -> None:
    server = FakeLLMServer(ok(completion(None, refusal="I can't help with that.")))
    with pytest.raises(LLMContractError, match="refused"):
        make_generator(server).generate(REQUEST)
    assert len(server.requests) == 1


# f) 429 retried, 401 not retried, 5xx exhausted
def test_rate_limit_is_retried_with_backoff() -> None:
    sleeps: list[float] = []
    server = FakeLLMServer(error(429), ok(completion(phrase_json())))
    assert make_generator(server, sleeps).generate(REQUEST).tone == "cheerful"
    assert len(server.requests) == 2
    assert len(sleeps) == 1
    assert 0 <= sleeps[0] <= 0.5


@pytest.mark.parametrize("status", [400, 401, 403])
def test_client_errors_fail_immediately(status: int) -> None:
    sleeps: list[float] = []
    server = FakeLLMServer(error(status))
    with pytest.raises(LLMUnavailableError, match=f"HTTP {status}"):
        make_generator(server, sleeps).generate(REQUEST)
    assert len(server.requests) == 1
    assert sleeps == []


def test_server_errors_give_up_after_three_attempts() -> None:
    sleeps: list[float] = []
    server = FakeLLMServer(error(500), error(502), error(503))
    with pytest.raises(LLMUnavailableError, match="after 3 attempts"):
        make_generator(server, sleeps).generate(REQUEST)
    assert len(server.requests) == 3
    assert len(sleeps) == 2


def test_logs_usage_but_not_the_prompt(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="rise_and_shine.llm")
    server = FakeLLMServer(ok(completion(phrase_json())))
    make_generator(server).generate(REQUEST)
    log = caplog.text
    assert "model=qwen2.5:7b" in log
    assert "latency_ms=" in log
    assert "input_tokens=42 output_tokens=17" in log
    assert "Time to get up" not in log


def test_cloud_url_warns_and_redacts_outgoing_text(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="rise_and_shine.llm")
    server = FakeLLMServer(ok(completion(phrase_json())))
    generator = make_generator(
        server, llm_base_url="https://api.example.com/v1", llm_api_key="sk-cloudkey1234567890"
    )
    request = PhraseRequest("Max", "wifi password=hunter2", datetime(2026, 12, 7, 7, 0))
    generator.generate(request)

    assert "not local" in caplog.text
    user_message = server.requests[0]["messages"][1]["content"]
    assert "hunter2" not in user_message
    assert "password=[REDACTED:secret]" in user_message
    assert "sk-cloudkey1234567890" not in caplog.text
