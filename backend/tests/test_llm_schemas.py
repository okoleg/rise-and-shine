import pytest
from pydantic import ValidationError

from backend.app.services.llm.schemas import WakeUpPhrase, response_format
from backend.tests.llm_fakes import phrase_json

CONTEXT = {"kid_name": "Max", "other_kid_names": frozenset({"Max", "Mia"})}


def parse(text: str) -> WakeUpPhrase:
    return WakeUpPhrase.model_validate_json(text, context=CONTEXT)


def test_valid_phrase_is_normalized_and_mapped() -> None:
    parsed = parse(phrase_json("  Good   morning,\n Max!  "))
    assert parsed.phrase == "Good morning, Max!"
    assert parsed.to_domain().text == "Good morning, Max!"


@pytest.mark.parametrize(
    ("phrase", "error"),
    [
        ("Good morning, sunshine!", "must contain the kid's name"),
        ("Good morning, Maxie!", "must contain the kid's name"),
        ("Max, wake Mia up too!", "must not name another kid"),
        ("", "at least 1 character"),
        ("Max " + "x" * 200, "at most 200 characters"),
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
    with pytest.raises(ValidationError, match="kid_name_used must be 'Max'"):
        parse(phrase_json(kid_name_used="Mia"))


def test_schema_puts_reasoning_first_and_forbids_extra_keys() -> None:
    schema = response_format()["json_schema"]["schema"]
    assert next(iter(schema["properties"])) == "reasoning"
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize(
    "field",
    [
        {"phrase": "Good morning, Max! \U0001f996"},
        {"fun_fact": "Rockets go fast \U0001f680"},
        {"phrase": "Good morning, Max \u2600\ufe0f"},
    ],
)
def test_emoji_is_rejected_because_text_is_spoken(field: dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="must not contain emoji"):
        parse(phrase_json(**field))


def test_plain_unicode_letters_are_fine() -> None:
    assert parse(phrase_json("Bonjour Max, \u00e7a va? \u041f\u0440\u0438\u0432\u0435\u0442!")).tone == "cheerful"
