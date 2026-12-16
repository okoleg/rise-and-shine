"""Load a source (local text/markdown file or YouTube transcript) as plain text."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from backend.app.core.chunking import TextChunk, chunk_markdown, chunk_transcript

MAX_FILE_BYTES = 1_000_000
TEXT_SUFFIXES = {".md", ".markdown", ".txt"}
_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
}

TranscriptFetcher = Callable[[str], str]


class SourceError(ValueError):
    """The source can't be loaded (bad path, unsupported type, bad link)."""


@dataclass(frozen=True)
class LoadedSource:
    uri: str
    source_type: str  # "file" or "youtube"
    title: str
    text: str

    def chunks(self, topic: str) -> list[TextChunk]:
        if self.source_type == "youtube":
            return chunk_transcript(self.text, self.title, topic)
        return chunk_markdown(self.text, self.title, topic)


def youtube_video_id(link: str) -> str | None:
    """Video id from a youtube.com / youtu.be link, or None if it isn't one."""
    parsed = urlparse(link.strip())
    if parsed.scheme not in {"http", "https"}:
        return None
    host = (parsed.hostname or "").lower()
    candidate: str | None = None
    if host == "youtu.be":
        candidate = parsed.path.lstrip("/").split("/")[0]
    elif host in _YOUTUBE_HOSTS:
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [""])[0]
        else:
            parts = parsed.path.strip("/").split("/")
            if len(parts) == 2 and parts[0] in {"shorts", "embed", "live"}:
                candidate = parts[1]
    if candidate and _VIDEO_ID.fullmatch(candidate):
        return candidate
    return None


def fetch_youtube_transcript(video_id: str) -> str:
    """Fetch the transcript text with youtube-transcript-api (network)."""
    from youtube_transcript_api import YouTubeTranscriptApi

    transcript = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
    return " ".join(snippet.text.replace("\n", " ") for snippet in transcript)


def youtube_uri(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def load_source(
    source: str,
    title: str | None = None,
    fetch_transcript: TranscriptFetcher = fetch_youtube_transcript,
) -> LoadedSource:
    """Load a YouTube link or a local .md/.txt file. Content is untrusted data."""
    video_id = youtube_video_id(source)
    if video_id is not None:
        text = fetch_transcript(video_id)
        if not text.strip():
            raise SourceError(f"empty transcript for video {video_id}")
        return LoadedSource(
            uri=youtube_uri(video_id),
            source_type="youtube",
            title=title or f"YouTube {video_id}",
            text=text,
        )
    if source.startswith(("http://", "https://")):
        raise SourceError("only YouTube links are supported for URLs")
    path = Path(source)
    if path.suffix.lower() not in TEXT_SUFFIXES:
        raise SourceError(f"unsupported file type {path.suffix!r}; use .md or .txt")
    if not path.is_file():
        raise SourceError(f"file not found: {source}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise SourceError(f"file is larger than {MAX_FILE_BYTES} bytes")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise SourceError(f"file is empty: {source}")
    return LoadedSource(
        uri=source_uri_for_path(path),
        source_type="file",
        title=title or _title_from(text, path),
        text=text,
    )


def source_uri_for_path(path: Path) -> str:
    return path.resolve().as_uri()


def source_uri(source: str) -> str:
    """Stable document key for a link or path (used by --delete)."""
    video_id = youtube_video_id(source)
    if video_id is not None:
        return youtube_uri(video_id)
    return source_uri_for_path(Path(source))


def _title_from(text: str, path: Path) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()[:300]
    return path.stem.replace("-", " ").replace("_", " ").title()
