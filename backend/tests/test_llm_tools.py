import json
from collections.abc import Iterator
from datetime import date, datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.app.core.phrases import PhraseRequest
from backend.app.models import Alarm, Base, Kid
from backend.app.services.llm.client import OpenAICompatiblePhraseGenerator
from backend.app.services.llm.tools import ToolRegistry, truncate
from backend.tests.llm_fakes import (
    FakeLLMServer,
    completion,
    ok,
    phrase_json,
    settings,
    tool_call,
)

MONDAY = date(2026, 12, 7)


@pytest.fixture
def session() -> Iterator[Session]:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add_all(
            [
                Kid(id=1, name="Sam", interests="dinosaurs, space"),
                Kid(id=2, name="Mia", interests="football"),
                Alarm(kid_id=1, time="07:00", message="Wake up", repeat_days="0,1,2,3,4"),
                Alarm(kid_id=1, time="12:30", message="Lunch", repeat_days=""),
                Alarm(kid_id=1, time="09:00", message="Weekend", repeat_days="5,6"),
                Alarm(kid_id=1, time="08:00", message="Off", repeat_days="", enabled=False),
            ]
        )
        db.commit()
        yield db


def test_get_kid_profile_reads_through_the_repository(session: Session) -> None:
    result = json.loads(ToolRegistry(session, MONDAY).call("get_kid_profile", '{"kid_id": 1}'))
    assert result == {"name": "Sam", "interests": ["dinosaurs", "space"]}


def test_get_today_schedule_filters_weekday_and_disabled(session: Session) -> None:
    result = json.loads(ToolRegistry(session, MONDAY).call("get_today_schedule", '{"kid_id": 1}'))
    assert result == {
        "date": "2026-12-07",
        "items": [{"time": "07:00", "message": "Wake up"}, {"time": "12:30", "message": "Lunch"}],
    }


@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        ("delete_kid", '{"kid_id": 1}', "unknown tool 'delete_kid'"),
        ("get_kid_profile", '{"kid_id": "abc"}', "invalid arguments"),
        ("get_kid_profile", "not json", "invalid arguments"),
        ("get_kid_profile", '{"kid_id": 99}', "kid 99 not found"),
    ],
)
def test_bad_calls_return_structured_errors(
    session: Session, name: str, arguments: str, error: str
) -> None:
    result = json.loads(ToolRegistry(session, MONDAY).call(name, arguments))
    assert set(result) == {"error"}
    assert error in result["error"]


def test_long_output_is_truncated() -> None:
    assert truncate("x" * 2500) == "x" * 2000 + "...[truncated 500 chars]"
    assert truncate("short") == "short"


def test_registry_exposes_only_read_only_tools(session: Session) -> None:
    names = [spec["function"]["name"] for spec in ToolRegistry(session, MONDAY).specs()]
    assert names == ["get_kid_profile", "get_today_schedule"]


REQUEST = PhraseRequest("Sam", "Wake up", datetime(2026, 12, 7, 7, 0), kid_id=1)


def test_model_tool_call_result_is_sent_back(session: Session) -> None:
    server = FakeLLMServer(
        ok(completion(None, tool_calls=[tool_call("get_kid_profile", '{"kid_id": 1}')])),
        ok(completion("I know enough.")),
        ok(completion(phrase_json())),
    )
    generator = OpenAICompatiblePhraseGenerator(
        settings(), tools=ToolRegistry(session, MONDAY), http_client=server.http_client()
    )
    assert generator.generate(REQUEST).text.startswith("Good morning, Sam!")

    tool_message = server.requests[1]["messages"][-1]
    assert tool_message["role"] == "tool"
    assert json.loads(tool_message["content"])["interests"] == ["dinosaurs", "space"]
    assert "tools" in server.requests[0]
    assert "tools" not in server.requests[2]


def test_unknown_tool_is_blocked_not_crashing(session: Session) -> None:
    server = FakeLLMServer(
        ok(completion(None, tool_calls=[tool_call("send_email", "{}")])),
        ok(completion("ok")),
        ok(completion(phrase_json())),
    )
    generator = OpenAICompatiblePhraseGenerator(
        settings(), tools=ToolRegistry(session, MONDAY), http_client=server.http_client()
    )
    generator.generate(REQUEST)
    assert "unknown tool 'send_email'" in server.requests[1]["messages"][-1]["content"]


def test_max_tool_rounds_is_enforced(session: Session) -> None:
    loop = ok(completion(None, tool_calls=[tool_call("get_kid_profile", '{"kid_id": 1}')]))
    # The model would keep calling tools forever; the client stops after 4 rounds.
    server = FakeLLMServer(loop, loop, loop, loop, ok(completion(phrase_json())))
    generator = OpenAICompatiblePhraseGenerator(
        settings(), tools=ToolRegistry(session, MONDAY), http_client=server.http_client()
    )
    generator.generate(REQUEST)

    tool_requests = [r for r in server.requests if "tools" in r]
    assert len(tool_requests) == 4
    assert len(server.requests) == 5  # 4 tool rounds + 1 structured answer
