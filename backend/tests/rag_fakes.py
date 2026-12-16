"""Offline RAG fakes: deterministic embeddings and an in-memory retriever."""

import hashlib
import math
import re
from collections.abc import Sequence

from backend.app.core.retrieval import RetrievedChunk, SearchQuery

DIMENSIONS = 768


class FakeEmbedding:
    """Deterministic bag-of-words vectors: each word hashes to one dimension.

    Texts sharing words get a small cosine distance, so the vector channel
    behaves sensibly without Ollama. `overrides` pins exact vectors for tests.
    """

    def __init__(
        self,
        dimensions: int = DIMENSIONS,
        overrides: dict[str, list[float]] | None = None,
    ):
        self.dimensions = dimensions
        self.overrides = overrides or {}
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self.overrides.get(text) or self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"\w+", text.lower()):
            digest = hashlib.sha256(word.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dimensions] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return (
            [v / norm for v in vector]
            if any(vector)
            else [1.0] + [0.0] * (self.dimensions - 1)
        )


class FakeRetriever:
    """Returns fixed chunks, filtered by topic metadata, and records queries."""

    def __init__(self, chunks: list[RetrievedChunk]):
        self.chunks = chunks
        self.queries: list[SearchQuery] = []

    def retrieve(self, query: SearchQuery) -> list[RetrievedChunk]:
        self.queries.append(query)
        topic = query.filters.topic
        found = [
            c for c in self.chunks if topic is None or c.metadata.get("topic") == topic
        ]
        return found[: query.top_k]


def unit_vector(dimension: int, dimensions: int = DIMENSIONS) -> list[float]:
    vector = [0.0] * dimensions
    vector[dimension] = 1.0
    return vector
