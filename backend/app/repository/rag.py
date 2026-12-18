"""RAG storage: documents, chunks, FTS5 (keyword) and sqlite-vec (vector) tables.

The only place that runs SQL for retrieval. All user values are bound
parameters; filters are applied inside each SQL query, before LIMIT.
"""

from dataclasses import dataclass
from datetime import datetime

import sqlite_vec
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from backend.app.models import Chunk, Document

SHARED_KID_ID = 0  # sqlite-vec metadata value for kid_id NULL (shared facts)


@dataclass(frozen=True)
class NewChunk:
    index: int
    header: str
    content: str
    embedding: list[float]


@dataclass(frozen=True)
class ChunkRow:
    chunk_id: int
    doc_id: int
    header: str
    content: str
    title: str
    topic: str
    source_type: str
    source_uri: str


def get_document(session: Session, source_uri: str) -> Document | None:
    return session.scalars(
        select(Document).where(Document.source_uri == source_uri)
    ).first()


def delete_document(session: Session, source_uri: str) -> bool:
    """Delete a document; ON DELETE CASCADE + trigger clear chunks, FTS and vec."""
    document = get_document(session, source_uri)
    if document is None:
        return False
    session.delete(document)
    session.flush()
    return True


def replace_document(
    session: Session,
    *,
    source_uri: str,
    source_type: str,
    topic: str,
    title: str,
    content_hash: str,
    embedding_model: str,
    kid_id: int | None,
    indexed_at: datetime,
    chunks: list[NewChunk],
) -> Document:
    """Insert a document with its chunks, replacing any previous version."""
    delete_document(session, source_uri)
    document = Document(
        source_uri=source_uri,
        source_type=source_type,
        topic=topic,
        title=title,
        content_hash=content_hash,
        embedding_model=embedding_model,
        indexed_at=indexed_at,
        kid_id=kid_id,
    )
    session.add(document)
    session.flush()
    for new in chunks:
        row = Chunk(
            doc_id=document.id,
            chunk_index=new.index,
            content=new.content,
            header=new.header,
        )
        session.add(row)
        session.flush()
        session.execute(
            text(
                "INSERT INTO chunks_fts (header, content, chunk_id) VALUES (:h, :c, :id)"
            ),
            {"h": new.header, "c": new.content, "id": row.id},
        )
        session.execute(
            text(
                "INSERT INTO chunks_vec (chunk_id, embedding, topic, source_type, kid_id) "
                "VALUES (:id, :embedding, :topic, :source_type, :kid_id)"
            ),
            {
                "id": row.id,
                "embedding": sqlite_vec.serialize_float32(new.embedding),
                "topic": topic,
                "source_type": source_type,
                "kid_id": kid_id if kid_id is not None else SHARED_KID_ID,
            },
        )
    return document


def count_rows(session: Session) -> dict[str, int]:
    tables = ("documents", "chunks", "chunks_fts", "chunks_vec")
    queries = {
        "documents": "SELECT count(*) FROM documents",
        "chunks": "SELECT count(*) FROM chunks",
        "chunks_fts": "SELECT count(*) FROM chunks_fts",
        "chunks_vec": "SELECT count(*) FROM chunks_vec",
    }
    return {
        name: int(session.execute(text(queries[name])).scalar_one()) for name in tables
    }


def keyword_search(
    session: Session,
    match_expression: str,
    *,
    topic: str | None,
    source_type: str | None,
    kid_id: int | None,
    limit: int,
) -> list[tuple[int, float]]:
    """FTS5 bm25 ranking (lower is better). Filters are part of the WHERE clause."""
    clauses = [
        "SELECT chunks_fts.chunk_id, bm25(chunks_fts) AS score",
        "FROM chunks_fts",
        "JOIN chunks ON chunks.id = chunks_fts.chunk_id",
        "JOIN documents ON documents.id = chunks.doc_id",
        "WHERE chunks_fts MATCH :match",
    ]
    params: dict[str, object] = {"match": match_expression, "limit": limit}
    if topic is not None:
        clauses.append("AND documents.topic = :topic")
        params["topic"] = topic
    if source_type is not None:
        clauses.append("AND documents.source_type = :source_type")
        params["source_type"] = source_type
    if kid_id is not None:
        clauses.append("AND (documents.kid_id IS NULL OR documents.kid_id = :kid_id)")
        params["kid_id"] = kid_id
    clauses.append("ORDER BY score LIMIT :limit")
    rows = session.execute(text(" ".join(clauses)), params).all()
    return [(int(row[0]), float(row[1])) for row in rows]


def vector_search(
    session: Session,
    embedding: list[float],
    *,
    topic: str | None,
    source_type: str | None,
    kid_id: int | None,
    limit: int,
) -> list[tuple[int, float]]:
    """sqlite-vec KNN (cosine distance, lower is better). Filters are metadata
    constraints inside the KNN query, so they apply before the k nearest are picked."""
    clauses = [
        "SELECT chunk_id, distance FROM chunks_vec",
        "WHERE embedding MATCH :embedding AND k = :limit",
    ]
    params: dict[str, object] = {
        "embedding": sqlite_vec.serialize_float32(embedding),
        "limit": limit,
    }
    if topic is not None:
        clauses.append("AND topic = :topic")
        params["topic"] = topic
    if source_type is not None:
        clauses.append("AND source_type = :source_type")
        params["source_type"] = source_type
    if kid_id is not None:
        clauses.append("AND kid_id IN (:shared, :kid_id)")
        params["shared"] = SHARED_KID_ID
        params["kid_id"] = kid_id
    clauses.append("ORDER BY distance")
    rows = session.execute(text(" ".join(clauses)), params).all()
    return [(int(row[0]), float(row[1])) for row in rows]


def get_chunk_rows(session: Session, chunk_ids: list[int]) -> dict[int, ChunkRow]:
    if not chunk_ids:
        return {}
    query = (
        select(Chunk, Document)
        .join(Document, Document.id == Chunk.doc_id)
        .where(Chunk.id.in_(chunk_ids))
    )
    return {
        chunk.id: ChunkRow(
            chunk_id=chunk.id,
            doc_id=document.id,
            header=chunk.header,
            content=chunk.content,
            title=document.title,
            topic=document.topic,
            source_type=document.source_type,
            source_uri=document.source_uri,
        )
        for chunk, document in session.execute(query)
    }
