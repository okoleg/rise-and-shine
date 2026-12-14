import pytest
from pydantic import ValidationError

from backend.app.services.llm.schemas import WakeUpPhrase, response_format
from backend.tests.llm_fakes import phrase_json

CONTEXT = {"kid_name": "Sam", "other_kid_names": frozenset({"Sam", "Mia"})}


def parse(text: str) -> WakeUpPhrase:
    return WakeUpPhrase.model_validate_json(text, context=CONTEXT)


def test_valid_phrase_is_normalized_and_mapped() -> None:
    parsed = parse(phrase_json("  Good   morning,\n Sam!  "))
    assert parsed.phrase == "Good morning, Sam!"
    assert parsed.to_domain().text == "Good morning, Sam!"


@pytest.mark.parametrize(
    ("phrase", "error"),
    [
        ("Good morning, sunshine!", "must contain the kid's name"),
        ("Good morning, Sammy!", "must contain the kid's name"),
        ("Sam, wake Mia up too!", "must not name another kid"),
        ("", "at least 1 character"),
        ("Sam " + "x" * 200, "at most 200 characters"),
    ],
)
def test_invariant_and_limits_are_enforced(phrase: str, error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        parse(phrase_json(phrase))


def test_bad_tone_extra_keys_and_wrong_name_used_are_rejected() -> None:
    with pytest.raises(ValidationError, match="tone"):
        parse(phrase_json(tone="angry"))
    with pytest.raises(ValidationError, match="Extra inputs"):
        parse(phrase_json(extra="nope"))
    with pytest.raises(ValidationError, match="kid_name_used must be 'Sam'"):
        parse(phrase_json(kid_name_used="Mia"))


def test_schema_puts_reasoning_first_and_forbids_extra_keys() -> None:
    schema = response_format()["json_schema"]["schema"]
    assert next(iter(schema["properties"])) == "reasoning"
    assert schema["additionalProperties"] is False
