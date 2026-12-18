"""Indexing idempotency, delete everywhere, pre-filtered hybrid search (real SQLite + sqlite-vec)."""

from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.core.retrieval import SearchFilters, SearchQuery
from backend.app.models import Kid
from backend.app.repository import rag as rag_repo
from backend.app.services.rag.indexer import IndexResult, delete_source, index_source
from backend.app.services.rag.search import HybridRetriever
from backend.app.services.rag.sources import (
    LoadedSource,
    SourceError,
    load_source,
    youtube_video_id,
)
from backend.tests.rag_fakes import FakeEmbedding, unit_vector

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"
MODEL = "fake-embed"


def _index(
    session: Session,
    source: LoadedSource,
    topic: str,
    embedder: FakeEmbedding | None = None,
) -> IndexResult:
    return index_source(
        session,
        source,
        topic=topic,
        embedder=embedder or FakeEmbedding(),
        embedding_model=MODEL,
    )


def _source(uri: str, body: str, source_type: str = "file") -> LoadedSource:
    return LoadedSource(uri=uri, source_type=source_type, title=uri, text=body)


def test_indexing_twice_adds_no_rows(rag_session: Session) -> None:
    source = load_source(str(SAMPLES / "dinosaurs.md"))
    first = _index(rag_session, source, "dinosaurs")
    counts = rag_repo.count_rows(rag_session)
    second = _index(rag_session, source, "dinosaurs")
    assert first.status == "indexed" and first.chunks > 0
    assert second.status == "unchanged"
    assert rag_repo.count_rows(rag_session) == counts
    assert (
        counts["chunks"] == counts["chunks_fts"] == counts["chunks_vec"] == first.chunks
    )


def test_edit_replaces_chunks_everywhere(rag_session: Session) -> None:
    _index(
        rag_session,
        _source("mem://a", "# A\n\nOld fact about Stegosaurus."),
        "dinosaurs",
    )
    result = _index(
        rag_session,
        _source("mem://a", "# A\n\nNew fact about Velociraptor."),
        "dinosaurs",
    )
    assert result.status == "replaced"
    counts = rag_repo.count_rows(rag_session)
    assert counts == {"documents": 1, "chunks": 1, "chunks_fts": 1, "chunks_vec": 1}
    hits = rag_session.execute(
        text("SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH 'Stegosaurus'")
    ).scalar_one()
    assert hits == 0


def test_delete_removes_from_chunks_fts_and_vec(rag_session: Session) -> None:
    keep = _source("mem://keep", "# K\n\nThe Moon is bright.")
    gone = _source(
        "mem://gone", "# G\n\nT-Rex ate meat.\n\n## More\n\nTriceratops ate ferns."
    )
    _index(rag_session, keep, "space")
    _index(rag_session, gone, "dinosaurs")
    assert delete_source(rag_session, "mem://gone") is True
    assert rag_repo.count_rows(rag_session) == {
        "documents": 1,
        "chunks": 1,
        "chunks_fts": 1,
        "chunks_vec": 1,
    }
    assert delete_source(rag_session, "mem://gone") is False


def test_topic_filter_is_applied_inside_both_queries(rag_session: Session) -> None:
    query_text = "what did the big animal eat"
    # The space chunk gets EXACTLY the query vector (closest possible) and shares words.
    space = _source(
        "mem://space", "# S\n\nThe big animal on the Moon did eat moon rocks."
    )
    dino = _source("mem://dino", "# D\n\nT-Rex ate other dinosaurs.")
    embedder = FakeEmbedding(
        overrides={
            query_text: unit_vector(0),
            space.chunks("space")[0].text_for_index: unit_vector(0),
            dino.chunks("dinosaurs")[0].text_for_index: unit_vector(1),
        }
    )
    _index(rag_session, space, "space", embedder)
    _index(rag_session, dino, "dinosaurs", embedder)
    retriever = HybridRetriever(rag_session, embedder)

    unfiltered = retriever.search(SearchQuery(query_text))
    assert unfiltered.fused[0].metadata["topic"] == "space"  # it really is closer

    trace = retriever.search(
        SearchQuery(query_text, filters=SearchFilters(topic="dinosaurs"))
    )
    assert [c.metadata["topic"] for c in trace.fused] == ["dinosaurs"]
    assert len(trace.vector) == 1  # the KNN itself never saw the space chunk
    nothing = retriever.search(
        SearchQuery(query_text, filters=SearchFilters(topic="football"))
    )
    assert nothing.fused == [] and nothing.vector == [] and nothing.keyword == []


def test_source_type_and_kid_filters(rag_session: Session) -> None:
    embedder = FakeEmbedding()
    _index(
        rag_session, _source("mem://f", "# F\n\nT-Rex ran fast."), "dinosaurs", embedder
    )
    _index(
        rag_session,
        _source("yt://v", "T-Rex ran fast in the video.", "youtube"),
        "dinosaurs",
        embedder,
    )
    retriever = HybridRetriever(rag_session, embedder)
    only_video = retriever.retrieve(
        SearchQuery("T-Rex", filters=SearchFilters(source_type="youtube"))
    )
    assert {c.metadata["source_type"] for c in only_video} == {"youtube"}
    shared = retriever.retrieve(SearchQuery("T-Rex", filters=SearchFilters(kid_id=7)))
    assert len(shared) == 2  # kid filter keeps shared (kid_id NULL) facts



def test_kid_private_facts_are_isolated(rag_session: Session) -> None:
    rag_session.add_all([Kid(id=1, name="Max"), Kid(id=2, name="Mia")])
    rag_session.commit()
    embedder = FakeEmbedding()
    for uri, kid_id in (("mem://max", 1), ("mem://mia", 2), ("mem://shared", None)):
        index_source(
            rag_session,
            _source(uri, f"# {uri}\n\nT-Rex fact saved at {uri}."),
            topic="dinosaurs",
            embedder=embedder,
            embedding_model=MODEL,
            kid_id=kid_id,
        )
    retriever = HybridRetriever(rag_session, embedder)
    trace = retriever.search(SearchQuery("T-Rex fact", filters=SearchFilters(kid_id=2)))
    sources = {c.metadata["source"] for c in trace.fused}
    assert sources == {"mem://mia", "mem://shared"}  # never Max's private fact
    # isolation holds inside each SQL channel, not only after fusion
    assert len(trace.keyword) == 2 and len(trace.vector) == 2

def test_exact_term_found_by_keyword_channel(rag_session: Session) -> None:
    embedder = FakeEmbedding()
    for name in ("dinosaurs.md", "space.md", "football.md"):
        topic = name.removesuffix(".md")
        _index(rag_session, load_source(str(SAMPLES / name)), topic, embedder)
    trace = HybridRetriever(rag_session, embedder).search(
        SearchQuery("Edmontosaurus", top_k=3)
    )
    assert trace.keyword, "keyword channel must find the exact term"
    assert "Edmontosaurus" in trace.fused[0].content
    assert trace.fused[0].metadata["keyword_rank"] == 1


@pytest.mark.parametrize(
    "query",
    [
        'T-Rex: "big" teeth',
        "dinosaurs AND space",
        "NOT",
        'a"b"c',
        "NEAR(rex moon)",
        "^*-:",
        "-rex",
    ],
)
def test_fts_special_characters_do_not_raise(rag_session: Session, query: str) -> None:
    embedder = FakeEmbedding()
    _index(
        rag_session,
        _source("mem://d", "# D\n\nT-Rex had big teeth."),
        "dinosaurs",
        embedder,
    )
    HybridRetriever(rag_session, embedder).search(SearchQuery(query))


@pytest.mark.parametrize(
    ("link", "expected"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=5", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://evil.example/watch?v=dQw4w9WgXcQ", None),
        ("https://www.youtube.com/watch?v=short", None),
        ("javascript:alert(1)", None),
    ],
)
def test_youtube_link_parsing(link: str, expected: str | None) -> None:
    assert youtube_video_id(link) == expected


def test_load_youtube_uses_injected_fetcher_and_rejects_bad_sources(
    tmp_path: Path,
) -> None:
    loaded = load_source(
        "https://youtu.be/dQw4w9WgXcQ", fetch_transcript=lambda vid: "T-Rex roared."
    )
    assert loaded.source_type == "youtube"
    assert loaded.uri == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    with pytest.raises(SourceError):
        load_source("https://example.com/page")
    with pytest.raises(SourceError):
        load_source(str(tmp_path / "missing.md"))
    (tmp_path / "x.pdf").write_text("nope")
    with pytest.raises(SourceError):
        load_source(str(tmp_path / "x.pdf"))


def test_secrets_in_sources_are_redacted_before_saving(rag_session: Session) -> None:
    fake_token = "sk-" + "a" * 40  # deliberately fake secret for the redaction test
    _index(rag_session, _source("mem://s", f"# S\n\nT-Rex key {fake_token} here."), "dinosaurs")
    stored = rag_session.execute(text("SELECT content FROM chunks")).scalar_one()
    assert fake_token not in stored and "T-Rex" in stored
