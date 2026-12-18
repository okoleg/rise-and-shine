"""Pure core: RRF, FTS escaping, query validation, chunking, answer short-circuit."""

import pytest

from backend.app.core.answering import NO_EVIDENCE, GroundedAnswer, answer_question
from backend.app.core.chunking import (
    OVERLAP_RATIO,
    chunk_markdown,
    chunk_transcript,
    make_header,
    recursive_split,
)
from backend.app.core.retrieval import (
    RetrievedChunk,
    SearchFilters,
    SearchQuery,
    fts_match_expression,
    rrf_fuse,
    rrf_scores,
)
from backend.tests.rag_fakes import FakeEmbedding, FakeRetriever


def test_rrf_formula_values() -> None:
    scores = rrf_scores([[10, 20], [20, 30]])
    assert scores[10] == pytest.approx(1 / 61)
    assert scores[20] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[30] == pytest.approx(1 / 62)


def test_rrf_chunk_in_both_channels_beats_single_channel_top_hits() -> None:
    keyword = [1, 2, 3, 7]
    vector = [4, 5, 6, 7]
    fused = rrf_fuse([keyword, vector], top_k=3)
    assert fused[0][0] == 7  # rank 4 twice beats rank 1 once
    assert fused[0][1] == pytest.approx(2 / 64)
    assert [cid for cid, _ in fused[1:]] == [1, 4]  # ties broken by id


def test_rrf_top_k_and_empty() -> None:
    assert rrf_fuse([[], []], top_k=5) == []
    assert len(rrf_fuse([[1, 2, 3], [4, 5]], top_k=2)) == 2


@pytest.mark.parametrize(
    "text",
    ['T-Rex: "big" teeth', "dinosaurs AND space", "NOT OR NEAR", 'a"b', "x*", "(", "-"],
)
def test_fts_expression_quotes_every_term(text: str) -> None:
    expression = fts_match_expression(text)
    if expression is not None:
        for part in expression.split(" OR "):
            assert part.startswith('"') and part.endswith('"')


def test_fts_expression_keeps_hyphenated_words_and_drops_punctuation() -> None:
    assert (
        fts_match_expression("what did T-Rex eat?")
        == '"what" OR "did" OR "T-Rex" OR "eat"'
    )
    assert fts_match_expression("?!:-") is None


@pytest.mark.parametrize(
    "bad", [{"text": "  "}, {"text": "x", "top_k": 0}, {"text": "x", "top_k": 51}]
)
def test_search_query_rejects_invalid(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SearchQuery(**bad)  # type: ignore[arg-type]


def test_markdown_chunks_follow_headings_and_carry_header() -> None:
    text = "# Dinos\n\nIntro.\n\n## T-Rex\n\nT-Rex ate meat.\n\n### Teeth\n\nBig teeth."
    chunks = chunk_markdown(text, title="Dino facts", topic="dinosaurs")
    assert [c.content for c in chunks] == ["Intro.", "T-Rex ate meat.", "Big teeth."]
    assert all("Topic: dinosaurs" in c.header for c in chunks)
    assert "Section: T-Rex" in chunks[1].header
    assert chunks[2].text_for_index.startswith(chunks[2].header + "\n")


def test_long_section_is_split_with_overlap() -> None:
    words = [f"w{i}" for i in range(450)]
    pieces = recursive_split(" ".join(words), max_words=200)
    assert len(pieces) == 3
    first, second = pieces[0].split(), pieces[1].split()
    overlap = round(200 * OVERLAP_RATIO)
    assert first[-overlap:] == second[:overlap]
    assert all(len(p.split()) <= 200 for p in pieces)


def test_transcript_chunks_are_about_300_words_with_video_header() -> None:
    sentence = "The T-Rex walked through the forest looking for food today."  # 10 words
    chunks = chunk_transcript(
        " ".join([sentence] * 80), title="T-Rex facts", topic="dinosaurs"
    )
    assert len(chunks) >= 3
    assert all(len(c.content.split()) <= 300 for c in chunks)
    assert chunks[1].header == "[Video: T-Rex facts | Topic: dinosaurs | Part 2]"


def test_make_header_for_article() -> None:
    header = make_header("Article", "Space", "space", 1, "Moon")
    assert header == "[Article: Space | Section: Moon | Topic: space | Part 1]"


def test_empty_search_returns_insufficient_evidence_without_model_call() -> None:
    class ExplodingGenerator:
        def answer(self, question: str, chunks: list[RetrievedChunk]) -> GroundedAnswer:
            raise AssertionError("model must not be called")

    retriever = FakeRetriever([])
    answer, chunks = answer_question(
        SearchQuery("what is a T-Rex?"), retriever, ExplodingGenerator()
    )
    assert answer == NO_EVIDENCE and answer.insufficient_evidence
    assert chunks == [] and len(retriever.queries) == 1


def test_fake_retriever_filters_and_fake_embedding_is_deterministic() -> None:
    chunks = [
        RetrievedChunk(1, 1, "rex", 1.0, {"topic": "dinosaurs"}),
        RetrievedChunk(2, 2, "moon", 1.0, {"topic": "space"}),
    ]
    found = FakeRetriever(chunks).retrieve(
        SearchQuery("x", filters=SearchFilters(topic="space"))
    )
    assert [c.chunk_id for c in found] == [2]
    embedder = FakeEmbedding()
    assert embedder.embed(["T-Rex"]) == embedder.embed(["t-rex"])
    assert len(embedder.embed([""])[0]) == 768
