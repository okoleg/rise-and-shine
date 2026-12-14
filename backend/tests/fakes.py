from backend.app.core.phrases import GeneratedPhrase, PhraseRequest


class FakePhraseGenerator:
    """Test double for PhraseGeneratorPort: records requests, returns a fixed phrase."""

    def __init__(self, phrase: str = "Good morning! Time to get up!") -> None:
        self.phrase = phrase
        self.requests: list[PhraseRequest] = []

    def generate(self, request: PhraseRequest) -> GeneratedPhrase:
        self.requests.append(request)
        return GeneratedPhrase(text=self.phrase, tone="cheerful")
