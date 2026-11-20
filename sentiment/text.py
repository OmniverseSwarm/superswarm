"""
Text processing for the sentiment SVM. The Rust app reimplements this exactly
(crates/sentiment), and test_vectors.json pins the two together, so keep every step
simple and ASCII-only: no backreferences, no lookbehind, no Unicode normalization.

    message --sentences()--> sentences --tokens()--> tokens --features()--> unigrams + bigrams
"""

import re

URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@[A-Za-z0-9_]+")
TOKEN = re.compile(r"[a-z0-9']+|[!?]")
SENTENCE_END = ".!?"


def collapse_repeats(text: str) -> str:
    """Cap runs of the same character at two: 'soooo goooood!!!' -> 'soo good!!'."""
    out = []
    for ch in text:
        if len(out) >= 2 and out[-1] == ch and out[-2] == ch:
            continue
        out.append(ch)
    return "".join(out)


def sentences(text: str) -> list[str]:
    """
    Split on newlines, and after a run of . ! ? that is followed by whitespace or the end.
    Returns stripped, non-empty sentences.
    """
    result, current, i = [], [], 0
    while i < len(text):
        ch = text[i]
        if ch in "\r\n":
            result.append("".join(current))
            current = []
            i += 1
            continue
        current.append(ch)
        if ch in SENTENCE_END:
            j = i + 1
            while j < len(text) and text[j] in SENTENCE_END:
                current.append(text[j])
                j += 1
            if j == len(text) or text[j].isspace():
                result.append("".join(current))
                current = []
            i = j
            continue
        i += 1
    result.append("".join(current))
    return [s.strip() for s in result if s.strip()]


def tokens(text: str) -> list[str]:
    text = text.lower()
    text = URL.sub(" xurlx ", text)
    text = MENTION.sub(" xuserx ", text)
    text = text.replace("`", "'").replace("’", "'").replace("‘", "'")
    text = collapse_repeats(text)
    out = []
    for token in TOKEN.findall(text):
        token = token.strip("'")
        if token:
            out.append(token)
    return out


def features(toks: list[str]) -> list[str]:
    """Unigrams and adjacent bigrams ('not good' becomes 'not', 'good', 'not good')."""
    return toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
