import pytest

from superswarm import sentiment


@pytest.fixture(autouse=True)
def fake_sentiment(monkeypatch):
    """Tests never load the real model: messages mentioning cracks are negative, the rest neutral."""

    def classify(texts):
        return [{"label": "negative" if "Cracks" in t else "neutral", "score": 0.9} for t in texts]

    monkeypatch.setattr(sentiment, "classify", classify)
