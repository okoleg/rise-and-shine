"""Hybrid search: FTS5 bm25 + sqlite-vec KNN, fused with Reciprocal Rank Fusion."""

from dataclasses import dataclass

from sqlalchemy.orm import Session

from backend.app.core.retrieval import (
    RRF_K,
    EmbeddingPort,
    RetrievedChunk,
    SearchQuery,
    fts_match_expression,
    rrf_fuse,
)
from backend.app.repository import rag as rag_repo

CANDIDATES_PER_CHANNEL = 20


@dataclass(frozen=True)
class SearchTrace:
    keyword: list[tuple[int, float]]  # (chunk_id, bm25) lower is better
    vector: list[tuple[int, float]]  # (chunk_id, cosine distance) lower is better
    fused: list[RetrievedChunk]  # RRF score, higher is better


class HybridRetriever:
    """Implements RetrieverPort on the single SQLite file."""

    def __init__(
        self,
        session: Session,
        embedder: EmbeddingPort,
        candidates: int = CANDIDATES_PER_CHANNEL,
        rrf_k: int = RRF_K,
    ) -> None:
        self._session = session
        self._embedder = embedder
        self._candidates = candidates
        self._rrf_k = rrf_k

    def retrieve(self, query: SearchQuery) -> list[RetrievedChunk]:
        return self.search(query).fused

    def search(self, query: SearchQuery) -> SearchTrace:
        filters = query.filters
        limit = max(self._candidates, query.top_k)
        match = fts_match_expression(query.text)
        keyword = (
            rag_repo.keyword_search(
                self._session,
                match,
                topic=filters.topic,
                source_type=filters.source_type,
                kid_id=filters.kid_id,
                limit=limit,
            )
            if match is not None
            else []
        )
        [query_vector] = self._embedder.embed([query.text])
        vector = rag_repo.vector_search(
            self._session,
            query_vector,
            topic=filters.topic,
            source_type=filters.source_type,
            kid_id=filters.kid_id,
            limit=limit,
        )
        fused_ids = rrf_fuse(
            [[cid for cid, _ in keyword], [cid for cid, _ in vector]],
            top_k=query.top_k,
            k=self._rrf_k,
        )
        rows = rag_repo.get_chunk_rows(self._session, [cid for cid, _ in fused_ids])
        keyword_rank = {cid: rank for rank, (cid, _) in enumerate(keyword, start=1)}
        vector_rank = {cid: rank for rank, (cid, _) in enumerate(vector, start=1)}
        fused = [
            RetrievedChunk(
                chunk_id=cid,
                doc_id=rows[cid].doc_id,
                content=f"{rows[cid].header}\n{rows[cid].content}",
                score=score,
                metadata={
                    "title": rows[cid].title,
                    "topic": rows[cid].topic,
                    "source_type": rows[cid].source_type,
                    "source": rows[cid].source_uri,
                    "keyword_rank": keyword_rank.get(cid),
                    "vector_rank": vector_rank.get(cid),
                },
            )
            for cid, score in fused_ids
            if cid in rows
        ]
        return SearchTrace(keyword=keyword, vector=vector, fused=fused)
