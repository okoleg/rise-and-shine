"""AI port: core asks for a phrase without knowing which LLM produces it.

Adapters (e.g. a local Ollama client) live in backend/app/services/ and
implement PhraseGeneratorPort. Core never imports an LLM SDK.
See docs/adr/0001-architecture-and-ai-boundary.md.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from backend.app.core.redaction import redact_secrets
from backend.app.core.scheduler import AlarmEvent


class EmptyPhraseError(ValueError):
    """Raised when a phrase generator returns no usable text."""


@dataclass(frozen=True)
class PhraseRequest:
    kid_name: str
    reminder: str
    scheduled_at: datetime


class PhraseGeneratorPort(Protocol):
    def generate(self, request: PhraseRequest) -> str: ...


def phrase_for_event(event: AlarmEvent, generator: PhraseGeneratorPort) -> str:
    """Build the spoken phrase for an event; secrets never reach the generator."""
    request = PhraseRequest(
        kid_name=event.kid_name,
        reminder=redact_secrets(event.message),
        scheduled_at=event.scheduled_at,
    )
    phrase = generator.generate(request).strip()
    if not phrase:
        raise EmptyPhraseError(f"Phrase generator returned no text for alarm {event.alarm_id}")
    return phrase
