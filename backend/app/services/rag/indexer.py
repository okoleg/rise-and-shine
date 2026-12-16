"""Idempotent indexing: SHA-256 content hash decides skip / replace / delete."""

import hashlib
import logging
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from backend.app.core.redaction import redact_secrets
from backend.app.core.retrieval import EmbeddingPort
from backend.app.repository import rag as rag_repo
from backend.app.services.rag.sources import LoadedSource

logger = logging.getLogger("rise_and_shine.rag")


@dataclass(frozen=True)
class IndexResult:
    source_uri: str
    status: str  # "indexed", "replaced" or "unchanged"
    chunks: int


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def index_source(
    session: Session,
    source: LoadedSource,
    *,
    topic: str,
    embedder: EmbeddingPort,
    embedding_model: str,
    kid_id: int | None = None,
) -> IndexResult:
    """Index a loaded source. Same content (and model, topic, kid) -> no new rows;
    anything changed -> old chunks are replaced in chunks, FTS and vec tables."""
    topic = topic.strip().lower()
    if not topic:
        raise ValueError("topic must not be empty")
    # Sources are untrusted: secrets are redacted before anything is saved or embedded.
    source = replace(source, text=redact_secrets(source.text))
    digest = content_hash(source.text)
    existing = rag_repo.get_document(session, source.uri)
    if (
        existing is not None
        and existing.content_hash == digest
        and existing.embedding_model == embedding_model
        and existing.topic == topic
        and existing.kid_id == kid_id
    ):
        logger.info("rag index unchanged uri=%s", source.uri)
        return IndexResult(source.uri, "unchanged", 0)

    text_chunks = source.chunks(topic)
    vectors = embedder.embed([chunk.text_for_index for chunk in text_chunks])
    if len(vectors) != len(text_chunks):
        raise ValueError("embedder returned a different number of vectors than chunks")
    rag_repo.replace_document(
        session,
        source_uri=source.uri,
        source_type=source.source_type,
        topic=topic,
        title=source.title,
        content_hash=digest,
        embedding_model=embedding_model,
        kid_id=kid_id,
        indexed_at=datetime.now(UTC),
        chunks=[
            rag_repo.NewChunk(chunk.index, chunk.header, chunk.content, vector)
            for chunk, vector in zip(text_chunks, vectors, strict=True)
        ],
    )
    session.commit()
    status = "indexed" if existing is None else "replaced"
    logger.info("rag index %s uri=%s chunks=%d", status, source.uri, len(text_chunks))
    return IndexResult(source.uri, status, len(text_chunks))


def delete_source(session: Session, source_uri: str) -> bool:
    deleted = rag_repo.delete_document(session, source_uri)
    session.commit()
    return deleted
