"""Grounded question answering over retrieved chunks. Standard library only.

The answer generator (services/llm/answering.py) must cite only chunks it was
given; an empty search short-circuits to insufficient_evidence without a model call.
"""

from dataclasses import dataclass, field
from typing import Protocol

from backend.app.core.retrieval import RetrievedChunk, RetrieverPort, SearchQuery


@dataclass(frozen=True)
class Citation:
    chunk_id: int
    quote: str


@dataclass(frozen=True)
class GroundedAnswer:
    answer: str
    citations: tuple[Citation, ...] = field(default_factory=tuple)
    insufficient_evidence: bool = False


class AnswerGeneratorPort(Protocol):
    def answer(self, question: str, chunks: list[RetrievedChunk]) -> GroundedAnswer: ...


NO_EVIDENCE = GroundedAnswer(answer="", citations=(), insufficient_evidence=True)


def answer_question(
    query: SearchQuery, retriever: RetrieverPort, generator: AnswerGeneratorPort
) -> tuple[GroundedAnswer, list[RetrievedChunk]]:
    chunks = retriever.retrieve(query)
    if not chunks:
        return NO_EVIDENCE, chunks
    return generator.answer(query.text, chunks), chunks
