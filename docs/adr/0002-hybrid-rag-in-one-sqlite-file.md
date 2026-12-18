# ADR 0002: Hybrid RAG in one SQLite file (FTS5 + sqlite-vec + RRF)

**Status:** Accepted · **Date:** 2026-12-16

## Context

Rise & Shine needs to answer kids' questions ("what did T-Rex eat?") from facts
the family saved: local text/markdown notes and YouTube transcripts. Answers
must be grounded in those facts, run on a family laptop, keep kids' data local,
and be testable offline in `make check`. Keyword search alone misses
paraphrases; vector search alone misses exact names like "Edmontosaurus".

## Decision

- **One SQLite file** holds everything: `documents`, `chunks`, an FTS5 table
  `chunks_fts` (bm25 keyword search) and a sqlite-vec `vec0` table `chunks_vec`
  (cosine KNN). One Alembic migration creates them. No separate vector server.
- **Delete everywhere:** `chunks.doc_id` cascades on delete, and the
  `chunks_after_delete` trigger removes the matching FTS and vec rows.
- **Ports in core** (`core/retrieval.py`, `core/answering.py`, stdlib only):
  `RetrieverPort`, `EmbeddingPort`, `AnswerGeneratorPort`, RRF and FTS escaping.
  Adapters live in `services/`, all SQL in `repository/rag.py`.
- **Filters inside SQL:** topic, source_type and kid_id are WHERE conditions of
  the FTS query and metadata constraints of the vec0 KNN query, so they apply
  before LIMIT / k. Results are never post-filtered in Python.
- **Fusion:** Reciprocal Rank Fusion, `score = sum(1 / (60 + rank))`, top_k.
- **Idempotent indexing:** SHA-256 of the (redacted) content. Same hash, model,
  topic and kid -> no new rows; anything changed -> the document's chunks are
  replaced in all three tables.
- **Embeddings:** Ollama `nomic-embed-text` (768 dimensions) behind
  `EmbeddingPort`; the model name is stored per document (`embedding_model`).
- **Local only:** embeddings and grounded answers refuse a non-local
  `LLM_BASE_URL`, because saved facts can be kids' data.
- **Grounding:** chunks are sent as `<retrieved_chunk ... trust="untrusted">`
  (text escaped); the reply is strict JSON (answer, citations, insufficient_evidence);
  a citation to a chunk_id that was not sent gets one retry, then
  `LLMContractError`. An empty search returns insufficient_evidence with no model call.

## Changing the embedding model requires re-indexing

Vectors from different models (or sizes) are not comparable, and `chunks_vec`
has a fixed `FLOAT[768]` column. To switch models:

1. Add a migration that recreates `chunks_vec` with the new dimension.
2. Set `EMBEDDING_MODEL` / `EMBEDDING_DIMENSIONS` in `.env`.
3. Re-index every source. The indexer treats a different `embedding_model` as
   changed content, so re-running `backend.scripts.index` for each source
   replaces its vectors.

The embedder checks the vector size and fails with a "requires re-indexing"
error instead of storing mismatched vectors.

## Consequences

- Plus: one file to back up, no extra service, real SQL filters, offline tests
  against the real schema (sqlite-vec loads in CI from its PyPI wheel).
- Plus: exact terms (FTS) and meaning (vectors) both count; RRF needs no score tuning.
- Minus: sqlite-vec is brute-force KNN; fine for a family's few thousand chunks,
  not for millions.
- Minus: FTS virtual tables are created by hand in migrations, and autogenerate
  is told to ignore them (`include_object` in `migrations/env.py`).
