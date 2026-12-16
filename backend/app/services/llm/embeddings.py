"""EmbeddingPort adapter: Ollama's OpenAI-compatible /v1/embeddings (local only)."""

from collections.abc import Sequence

import openai

from backend.app.config import Settings
from backend.app.services.llm.retry import call_with_retry
from backend.app.services.llm.structured import build_openai_client, is_local_url

BATCH_SIZE = 32


class OllamaEmbedding:
    """Embeds with a local model. Indexed facts may be kids' data, so a cloud
    URL is refused instead of redacted."""

    def __init__(
        self, settings: Settings, http_client: openai.DefaultHttpxClient | None = None
    ):
        if not is_local_url(settings.llm_base_url):
            raise ValueError(
                "RAG embeddings must use a local model (LLM_BASE_URL is not local)"
            )
        self._client = build_openai_client(settings, http_client)
        self.model = settings.embedding_model
        self.dimensions = settings.embedding_dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = list(texts[start : start + BATCH_SIZE])

            def call(batch: list[str] = batch) -> openai.types.CreateEmbeddingResponse:
                return self._client.embeddings.create(model=self.model, input=batch)

            response = call_with_retry(call)
            ordered = sorted(response.data, key=lambda item: item.index)
            if len(ordered) != len(batch):
                raise ValueError("embedding API returned a different number of vectors")
            for item in ordered:
                if len(item.embedding) != self.dimensions:
                    raise ValueError(
                        f"embedding has {len(item.embedding)} dimensions, expected "
                        f"{self.dimensions}; changing the model requires re-indexing"
                    )
                vectors.append(list(item.embedding))
        return vectors
