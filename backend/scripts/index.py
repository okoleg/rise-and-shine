"""Index a local .md/.txt file or a YouTube link into the RAG tables.

Run:
  uv run python -m backend.scripts.index data/samples/dinosaurs.md --topic dinosaurs
  uv run python -m backend.scripts.index "https://www.youtube.com/watch?v=<id>" --topic dinosaurs
  uv run python -m backend.scripts.index --delete data/samples/dinosaurs.md
Needs `alembic upgrade head` and a local Ollama with nomic-embed-text.
"""

import argparse
import logging
import sys

from backend.app.config import Settings
from backend.app.db import SessionLocal
from backend.app.services.llm.embeddings import OllamaEmbedding
from backend.app.services.rag.indexer import delete_source, index_source
from backend.app.services.rag.sources import SourceError, load_source, source_uri


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", nargs="?", help="path to .md/.txt or a YouTube link")
    parser.add_argument("--topic", help="topic label, e.g. dinosaurs")
    parser.add_argument(
        "--title", help="optional title (default: file heading / video id)"
    )
    parser.add_argument(
        "--kid-id", type=int, help="private to this kid (default: shared)"
    )
    parser.add_argument(
        "--delete", metavar="SOURCE", help="remove a source and its chunks"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    with SessionLocal() as session:
        if args.delete:
            uri = source_uri(args.delete)
            print(
                f"deleted {uri}"
                if delete_source(session, uri)
                else f"not indexed: {uri}"
            )
            return 0
        if not args.source or not args.topic:
            parser.error("give a source and --topic (or --delete SOURCE)")
        settings = Settings()
        try:
            source = load_source(args.source, title=args.title)
        except SourceError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        result = index_source(
            session,
            source,
            topic=args.topic,
            embedder=OllamaEmbedding(settings),
            embedding_model=settings.embedding_model,
            kid_id=args.kid_id,
        )
        print(f"{result.status}: {result.source_uri} ({result.chunks} chunks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
