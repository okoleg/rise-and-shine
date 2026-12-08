from backend.app.core.phrases import PhraseRequest


class FakePhraseGenerator:
    """Test double for PhraseGeneratorPort: records requests, returns a fixed phrase."""

    def __init__(self, phrase: str = "Good morning! Time to get up!") -> None:
        self.phrase = phrase
        self.requests: list[PhraseRequest] = []

    def generate(self, request: PhraseRequest) -> str:
        self.requests.append(request)
        return self.phrase
