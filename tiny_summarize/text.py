"""Text cleanup, sentence splitting, and tokenization helpers."""

from __future__ import annotations

import re

_ABBREVIATIONS = (
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "fig",
    "no", "inc", "ltd", "co", "corp", "e\\.g", "i\\.e", "u\\.s", "a\\.m",
    "p\\.m", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec",
)

_PLACEHOLDER = "\u0000"

_ABBREV_RE = re.compile(
    r"\b(?:" + "|".join(_ABBREVIATIONS) + r")\.",
    re.IGNORECASE,
)
_DECIMAL_RE = re.compile(r"(?<=\d)\.(?=\d)")
_SENTENCE_CHUNK_RE = re.compile(r".+?(?:[.!?]+[\"')\]]*(?=\s|$)|$)", re.DOTALL)
_WORD_RE = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)?", re.UNICODE)

STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are aren't as at be
    because been before being below between both but by can can't cannot could
    couldn't did didn't do does doesn't doing don't down during each few for
    from further had hadn't has hasn't have haven't having he her here hers
    herself him himself his how i if in into is isn't it its itself just me
    more most mustn't my myself no nor not now of off on once only or other
    our ours ourselves out over own same shan't she should shouldn't so some
    such than that the their theirs them themselves then there these they this
    those through to too under until up very was wasn't we were weren't what
    when where which while who whom why will with won't would wouldn't you your
    yours yourself yourselves s t d ll m re ve
    """.split()
)


def normalize_whitespace(text: str) -> str:
    """Collapse all runs of whitespace into single spaces."""
    return " ".join(text.split())


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, protecting common abbreviations and decimals."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    protected = _DECIMAL_RE.sub(_PLACEHOLDER, cleaned)
    protected = _ABBREV_RE.sub(lambda m: m.group(0)[:-1] + _PLACEHOLDER, protected)

    sentences = []
    for match in _SENTENCE_CHUNK_RE.finditer(protected):
        sentence = match.group(0).replace(_PLACEHOLDER, ".").strip()
        if sentence:
            sentences.append(sentence)
    return sentences


def tokenize(sentence: str) -> list[str]:
    """Lowercase word tokens; drops possessive endings such as 's."""
    tokens = []
    for raw in _WORD_RE.findall(sentence.lower()):
        if raw.endswith("'s") or raw.endswith("\u2019s"):
            raw = raw[:-2]
        if raw:
            tokens.append(raw)
    return tokens


def content_tokens(sentence: str, extra_stopwords: frozenset[str] | None = None) -> list[str]:
    """Tokens without stopwords, keeping digits and multi-letter words."""
    stop = STOPWORDS if extra_stopwords is None else STOPWORDS | extra_stopwords
    return [
        token
        for token in tokenize(sentence)
        if token not in stop and (len(token) > 1 or token.isdigit())
    ]
