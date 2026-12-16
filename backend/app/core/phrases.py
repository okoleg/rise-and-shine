"""AI port: core asks for a phrase without knowing which LLM produces it.

Adapters (e.g. the OpenAI-compatible client in backend/app/services/llm/)
implement PhraseGeneratorPort. Core never imports an LLM SDK or Pydantic and
only sees the domain types below. See docs/adr/0001-architecture-and-ai-boundary.md.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol

from backend.app.core.redaction import redact_secrets
from backend.app.core.scheduler import AlarmEvent

Tone = Literal["cheerful", "calm", "urgent"]


class EmptyPhraseError(ValueError):
    """Raised when a phrase generator returns no usable text."""


class LLMContractError(RuntimeError):
    """The model's answer broke the contract (schema, invariants, refusal, limits)."""


class LLMUnavailableError(RuntimeError):
    """The model could not be reached or kept failing after retries."""


@dataclass(frozen=True)
class PhraseRequest:
    kid_name: str
    reminder: str
    scheduled_at: datetime
    kid_id: int | None = None
    other_kid_names: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class GeneratedPhrase:
    text: str
    tone: Tone
    fun_fact: str | None = None


class PhraseGeneratorPort(Protocol):
    def generate(self, request: PhraseRequest) -> GeneratedPhrase: ...


def phrase_for_event(
    event: AlarmEvent,
    generator: PhraseGeneratorPort,
    kid_id: int | None = None,
    other_kid_names: frozenset[str] = frozenset(),
) -> GeneratedPhrase:
    """Build the spoken phrase for an event; secrets never reach the generator."""
    request = PhraseRequest(
        kid_name=event.kid_name,
        reminder=redact_secrets(event.message),
        scheduled_at=event.scheduled_at,
        kid_id=kid_id,
        other_kid_names=other_kid_names,
    )
    result = generator.generate(request)
    if not result.text.strip():
        raise EmptyPhraseError(f"Phrase generator returned no text for alarm {event.alarm_id}")
    return result
