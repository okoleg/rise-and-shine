"""Retrieval ports and Reciprocal Rank Fusion. Standard library only.

Adapters (SQLite FTS5 + sqlite-vec search, Ollama embeddings) live in
backend/app/services/rag/ and backend/app/services/llm/ and implement these ports.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

RRF_K = 60


@dataclass(frozen=True)
class SearchFilters:
    topic: str | None = None
    source_type: str | None = None
    kid_id: int | None = None  # that kid's documents plus shared (kid_id NULL) ones


@dataclass(frozen=True)
class SearchQuery:
    text: str
    top_k: int = 5
    filters: SearchFilters = field(default_factory=SearchFilters)

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("search text must not be empty")
        if not 1 <= self.top_k <= 50:
            raise ValueError(f"top_k must be between 1 and 50, got {self.top_k}")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    doc_id: int
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class RetrieverPort(Protocol):
    def retrieve(self, query: SearchQuery) -> list[RetrievedChunk]: ...


class EmbeddingPort(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def rrf_scores(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(id) = sum over lists of 1 / (k + rank), rank from 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


def rrf_fuse(
    rankings: Sequence[Sequence[int]], top_k: int, k: int = RRF_K
) -> list[tuple[int, float]]:
    """Fused (id, score) list, best first; ties broken by id for determinism."""
    scores = rrf_scores(rankings, k)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]


_TERM = re.compile(r"[^\W_]+(?:['\-][^\W_]+)*", re.UNICODE)
MAX_QUERY_TERMS = 32


def fts_match_expression(user_text: str) -> str | None:
    """Turn free user text into a safe FTS5 MATCH expression.

    Every term is wrapped in double quotes (inner quotes doubled), so FTS5
    operators such as AND, OR, NOT, NEAR, ``-``, ``:`` or ``*`` in user text
    are searched as plain words and never parsed as query syntax. Terms are
    joined with OR so any matching word counts; bm25 ranks chunks with more
    matches higher. Returns None when the text has no searchable words.
    """
    terms = _TERM.findall(user_text)[:MAX_QUERY_TERMS]
    if not terms:
        return None
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
