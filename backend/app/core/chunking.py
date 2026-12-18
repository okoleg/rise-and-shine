"""Chunking for RAG: pure text functions, standard library only.

- Markdown / web text: split by headings (#, ##, ###); long sections are split
  recursively (paragraphs -> sentences -> words) with ~12% word overlap.
- Transcripts: split by sentences into ~300-word pieces with sentence overlap.
- Every chunk gets a contextual header, e.g.
  "[Video: T-Rex facts | Topic: dinosaurs | Part 2]".
"""

import re
from dataclasses import dataclass

SECTION_MAX_WORDS = 200
TRANSCRIPT_TARGET_WORDS = 300
OVERLAP_RATIO = 0.12

_HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_PARAGRAPH = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class TextChunk:
    index: int
    header: str
    content: str

    @property
    def text_for_index(self) -> str:
        """Header + content: what gets embedded and keyword-indexed."""
        return f"{self.header}\n{self.content}"


def _words(text: str) -> list[str]:
    return text.split()


def _overlap_words(max_words: int) -> int:
    return max(1, round(max_words * OVERLAP_RATIO))


def split_sections(markdown: str) -> list[tuple[str | None, str]]:
    """(heading, body) pairs; text before the first heading has heading None."""
    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    for line in markdown.splitlines():
        match = _HEADING.match(line)
        if match:
            sections.append((match.group(2).strip(), []))
        else:
            sections[-1][1].append(line)
    result = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if body:
            result.append((heading, body))
    return result


def _atomic_units(text: str, max_words: int) -> list[str]:
    """Recursively split until every unit has at most max_words words."""
    if len(_words(text)) <= max_words:
        return [text.strip()] if text.strip() else []
    for separator in (_PARAGRAPH, _SENTENCE_END):
        parts = [p for p in separator.split(text) if p.strip()]
        if len(parts) > 1:
            return [unit for part in parts for unit in _atomic_units(part, max_words)]
    words = _words(text)
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def recursive_split(text: str, max_words: int = SECTION_MAX_WORDS) -> list[str]:
    """Pack units into pieces of <= max_words, each starting with ~12% overlap."""
    overlap = _overlap_words(max_words)
    pieces: list[str] = []
    current: list[str] = []
    fresh = 0  # words in `current` not already emitted in the previous piece
    # Units leave room for the carried overlap so no piece exceeds max_words.
    for unit in _atomic_units(text, max_words - overlap):
        unit_words = _words(unit)
        if fresh and len(current) + len(unit_words) > max_words:
            pieces.append(" ".join(current))
            current, fresh = current[-overlap:], 0
        current.extend(unit_words)
        fresh += len(unit_words)
    if fresh:
        pieces.append(" ".join(current))
    return pieces


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(" ".join(text.split())) if s.strip()]


def split_transcript(
    text: str, target_words: int = TRANSCRIPT_TARGET_WORDS
) -> list[str]:
    """~target_words pieces made of whole sentences; next piece repeats the last
    sentences (up to ~12% of the target) for overlap."""
    overlap_budget = _overlap_words(target_words)
    sentences = [
        u for s in split_sentences(text) for u in _atomic_units(s, target_words)
    ]
    pieces: list[str] = []
    current: list[str] = []
    count = 0
    fresh = 0  # sentences in `current` not already emitted
    for sentence in sentences:
        n = len(_words(sentence))
        if fresh and count + n > target_words:
            pieces.append(" ".join(current))
            carried: list[str] = []
            carried_words = 0
            for previous in reversed(current):
                m = len(_words(previous))
                if carried and carried_words + m > overlap_budget:
                    break
                if m > overlap_budget:
                    break
                carried.insert(0, previous)
                carried_words += m
            current, count, fresh = carried, carried_words, 0
        current.append(sentence)
        count += n
        fresh += 1
    if fresh:
        pieces.append(" ".join(current))
    return pieces


def make_header(
    kind: str, title: str, topic: str, part: int, section: str | None = None
) -> str:
    fields = [f"{kind}: {title}"]
    if section:
        fields.append(f"Section: {section}")
    fields += [f"Topic: {topic}", f"Part {part}"]
    return "[" + " | ".join(fields) + "]"


def chunk_markdown(text: str, title: str, topic: str) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for section, body in split_sections(text):
        for piece in recursive_split(body):
            part = len(chunks) + 1
            header = make_header("Article", title, topic, part, section)
            chunks.append(TextChunk(len(chunks), header, piece))
    return chunks


def chunk_transcript(text: str, title: str, topic: str) -> list[TextChunk]:
    return [
        TextChunk(i, make_header("Video", title, topic, i + 1), piece)
        for i, piece in enumerate(split_transcript(text))
    ]
