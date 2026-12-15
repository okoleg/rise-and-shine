"""Wire schema for structured LLM output, and its mapping to domain types.

Only this package sees Pydantic/SDK types; core receives GeneratedPhrase.
"""

import re
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from backend.app.core.phrases import GeneratedPhrase

# Emoji and pictographs (plus the joiner/variation selector that glue them):
# the phrase is read aloud by text-to-speech, where these sound wrong.
_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _mentions(text: str, name: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE) is not None


class WakeUpPhrase(BaseModel):
    """What the model must return. `reasoning` comes first so it thinks before writing.

    Every key is required (fun_fact may be null) and extra keys are forbidden, so
    the same schema also works with strict json_schema on cloud providers.
    """

    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(description="Short private reasoning; never spoken.")
    phrase: str = Field(min_length=1, max_length=200, description="Spoken to the kid.")
    tone: Literal["cheerful", "calm", "urgent"]
    fun_fact: str | None = Field(max_length=200)
    kid_name_used: str

    @field_validator("phrase", "kid_name_used", "fun_fact", mode="before")
    @classmethod
    def _normalize(cls, value: Any) -> Any:
        return normalize_whitespace(value) if isinstance(value, str) else value

    @field_validator("phrase", "fun_fact")
    @classmethod
    def _no_emoji(cls, value: str | None) -> str | None:
        if value is not None and _EMOJI.search(value):
            raise ValueError("must not contain emoji: the text is read aloud by text-to-speech")
        return value

    @model_validator(mode="after")
    def _names_match_the_requested_kid(self, info: ValidationInfo) -> "WakeUpPhrase":
        context = info.context or {}
        kid_name: str | None = context.get("kid_name")
        other_names: frozenset[str] = context.get("other_kid_names", frozenset())
        if kid_name is None:
            return self
        if not _mentions(self.phrase, kid_name):
            raise ValueError(f"phrase must contain the kid's name {kid_name!r}")
        if normalize_whitespace(self.kid_name_used).casefold() != kid_name.casefold():
            raise ValueError(f"kid_name_used must be {kid_name!r}")
        wrong = sorted(n for n in other_names if n != kid_name and _mentions(self.phrase, n))
        if wrong:
            raise ValueError(f"phrase must not name another kid: {wrong}")
        return self

    def to_domain(self) -> GeneratedPhrase:
        return GeneratedPhrase(text=self.phrase, tone=self.tone, fun_fact=self.fun_fact)


def response_format() -> dict[str, Any]:
    """OpenAI-style json_schema response format (Ollama maps it to `format`)."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "WakeUpPhrase",
            "strict": True,
            "schema": WakeUpPhrase.model_json_schema(),
        },
    }
