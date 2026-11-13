"""Message sentiment from finiteautomata/bertweet-base-sentiment-analysis, run locally on CPU."""

import logging
import threading
from functools import cache

log = logging.getLogger(__name__)

MODEL = "finiteautomata/bertweet-base-sentiment-analysis"
LABELS = {"POS": "positive", "NEU": "neutral", "NEG": "negative"}
_lock = threading.Lock()  # one inference at a time; the pipeline is not thread-safe


@cache
def _pipeline():
    from transformers import pipeline  # slow import, so only when the first message arrives

    return pipeline("text-classification", model=MODEL, device="cpu")


def classify(texts: list[str]) -> list[dict]:
    """[{"label": "positive"|"neutral"|"negative", "score": 0..1}] per text, in order."""
    with _lock:
        results = _pipeline()(texts, truncation=True, max_length=128)
    return [{"label": LABELS[r["label"]], "score": round(r["score"], 3)} for r in results]
