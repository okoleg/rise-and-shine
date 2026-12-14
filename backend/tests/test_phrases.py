from datetime import datetime

import pytest

from backend.app.core.phrases import (
    EmptyPhraseError,
    GeneratedPhrase,
    PhraseRequest,
    phrase_for_event,
)
from backend.app.core.scheduler import AlarmEvent
from backend.tests.fakes import FakePhraseGenerator

AT = datetime(2026, 12, 7, 7, 0)


def test_phrase_comes_from_the_generator_port() -> None:
    generator = FakePhraseGenerator("Good morning, Sam!")
    event = AlarmEvent(1, "Sam", "Pancakes are waiting", AT)
    assert phrase_for_event(event, generator) == GeneratedPhrase(
        "Good morning, Sam!", "cheerful"
    )
    assert generator.requests == [PhraseRequest("Sam", "Pancakes are waiting", AT)]


def test_secrets_in_the_message_never_reach_the_generator() -> None:
    generator = FakePhraseGenerator()
    event = AlarmEvent(1, "Sam", "wifi password=hunter2", AT)
    phrase_for_event(event, generator)
    assert generator.requests[0].reminder == "wifi password=[REDACTED:secret]"


@pytest.mark.parametrize("empty", ["", "   \n"])
def test_empty_phrase_fails_fast(empty: str) -> None:
    with pytest.raises(EmptyPhraseError, match="no text for alarm 1"):
        phrase_for_event(AlarmEvent(1, "Sam", "", AT), FakePhraseGenerator(empty))
