"""Message sentiment from finiteautomata/bertweet-base-sentiment-analysis, run locally on CPU."""

import logging
import threading
from functools import cache

log = logging.getLogger(__name__)

MODEL = "finiteautomata/bertweet-base-sentiment-analysis"
# The repo's main branch only has pickle weights (pytorch_model.bin). Loading main downloads those
# and then, in a background thread, Hugging Face's converted model.safetensors as well (~1 GB in all),
# and asks the Hub again on every start. Pin the official conversion commit instead (refs/pr/7 by
# SFconvertbot): the same weights as safetensors, one download, and nothing else fetched once cached.
REVISION = "6d7c035ded1ded48763ec4701d34412c0607c34f"
LABELS = {"POS": "positive", "NEU": "neutral", "NEG": "negative"}
_lock = threading.Lock()  # one inference at a time; the pipeline is not thread-safe


@cache
def _pipeline():
    from transformers import pipeline  # slow import, so only when the first message arrives

    return pipeline(
        "text-classification",
        model=MODEL,
        revision=REVISION,
        model_kwargs={"use_safetensors": True},
        device="cpu",
    )


def classify(texts: list[str]) -> list[dict]:
    """[{"label": "positive"|"neutral"|"negative", "score": 0..1}] per text, in order."""
    with _lock:
        results = _pipeline()(texts, truncation=True, max_length=128)
    return [{"label": LABELS[r["label"]], "score": round(r["score"], 3)} for r in results]
