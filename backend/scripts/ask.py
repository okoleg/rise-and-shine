"""Ask a question: hybrid search (keyword + vector + RRF) and a grounded answer.

Run:  uv run python -m backend.scripts.ask "what did T-Rex eat?" --topic dinosaurs
"""

import argparse
import json
import logging
from dataclasses import asdict

from backend.app.config import Settings
from backend.app.core.answering import NO_EVIDENCE
from backend.app.core.retrieval import SearchFilters, SearchQuery
from backend.app.db import SessionLocal
from backend.app.services.llm.answering import LocalGroundedAnswerer
from backend.app.services.llm.embeddings import OllamaEmbedding
from backend.app.services.rag.search import HybridRetriever


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--topic")
    parser.add_argument("--source-type", choices=["file", "youtube"])
    parser.add_argument("--kid-id", type=int)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    settings = Settings()
    query = SearchQuery(
        text=args.question,
        top_k=args.top_k,
        filters=SearchFilters(
            topic=args.topic, source_type=args.source_type, kid_id=args.kid_id
        ),
    )
    with SessionLocal() as session:
        retriever = HybridRetriever(session, OllamaEmbedding(settings))
        trace = retriever.search(query)
        print("== keyword (FTS5 bm25, lower is better) ==")
        for rank, (chunk_id, score) in enumerate(
            trace.keyword[: args.top_k * 2], start=1
        ):
            print(f"{rank:2}. chunk {chunk_id:4}  bm25={score:.3f}")
        print("== vector (sqlite-vec cosine distance, lower is better) ==")
        for rank, (chunk_id, distance) in enumerate(
            trace.vector[: args.top_k * 2], start=1
        ):
            print(f"{rank:2}. chunk {chunk_id:4}  distance={distance:.4f}")
        print("== fused (RRF k=60, higher is better) ==")
        for rank, chunk in enumerate(trace.fused, start=1):
            first_line = chunk.content.splitlines()[0]
            print(
                f"{rank:2}. chunk {chunk.chunk_id:4}  rrf={chunk.score:.5f}  "
                f"kw#{chunk.metadata['keyword_rank']} vec#{chunk.metadata['vector_rank']}  "
                f"{first_line}"
            )

    # Same rule as core.answer_question: no chunks -> no model call.
    if trace.fused:
        answer = LocalGroundedAnswerer(settings).answer(query.text, trace.fused)
    else:
        answer = NO_EVIDENCE
    print("== grounded answer ==")
    print(json.dumps(asdict(answer), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
