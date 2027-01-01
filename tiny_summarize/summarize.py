"""Extractive summarizers: TextRank, TF-IDF, and lead baselines with MMR."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .text import content_tokens, split_sentences

METHODS = ("textrank", "tfidf", "lead")
_DAMPING = 0.85
_MAX_ITERATIONS = 100
_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Summary:
    """Result of summarizing a document."""

    text: str
    sentences: list[str]
    indices: list[int]
    scores: list[float]
    method: str
    total_sentences: int


def _build_vectors(token_lists: list[list[str]]) -> list[dict[str, float]]:
    n = len(token_lists)
    df: dict[str, int] = {}
    for tokens in token_lists:
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1

    vectors: list[dict[str, float]] = []
    for tokens in token_lists:
        vector: dict[str, float] = {}
        if tokens:
            counts: dict[str, int] = {}
            for term in tokens:
                counts[term] = counts.get(term, 0) + 1
            for term, count in counts.items():
                tf = 1.0 + math.log(count)
                idf = math.log((1 + n) / (1 + df[term])) + 1.0
                vector[term] = tf * idf
        vectors.append(vector)
    return vectors


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(weight * b.get(term, 0.0) for term, weight in a.items())
    if dot == 0.0:
        return 0.0
    norm_a = math.sqrt(sum(weight * weight for weight in a.values()))
    norm_b = math.sqrt(sum(weight * weight for weight in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _similarity_matrix(vectors: list[dict[str, float]]) -> list[list[float]]:
    n = len(vectors)
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            value = _cosine(vectors[i], vectors[j])
            sim[i][j] = value
            sim[j][i] = value
    return sim


def _normalize(scores: list[float]) -> list[float]:
    peak = max(scores, default=0.0)
    if peak <= 0.0:
        return [0.0 for _ in scores]
    return [score / peak for score in scores]


def _textrank_scores(sim: list[list[float]]) -> list[float]:
    n = len(sim)
    if n == 0:
        return []
    outgoing = [sum(row) for row in sim]
    scores = [1.0 / n] * n
    for _ in range(_MAX_ITERATIONS):
        updated = []
        for i in range(n):
            rank = 0.0
            for j in range(n):
                if i != j and outgoing[j] > 0.0:
                    rank += sim[i][j] / outgoing[j] * scores[j]
            updated.append((1.0 - _DAMPING) / n + _DAMPING * rank)
        delta = max(abs(a - b) for a, b in zip(updated, scores))
        scores = updated
        if delta < _TOLERANCE:
            break
    return _normalize(scores)


def _tfidf_scores(vectors: list[dict[str, float]]) -> list[float]:
    return _normalize([sum(vector.values()) for vector in vectors])


def _lead_scores(n: int) -> list[float]:
    return _normalize([1.0 / (i + 1) for i in range(n)])


def _mmr_select(
    scores: list[float],
    sim: list[list[float]],
    count: int,
    diversity: float,
) -> list[int]:
    selected: list[int] = []
    remaining = set(range(len(scores)))
    while remaining and len(selected) < count:
        best_index = None
        best_value = -math.inf
        for i in sorted(remaining):
            overlap = max((sim[i][j] for j in selected), default=0.0)
            value = diversity * scores[i] - (1.0 - diversity) * overlap
            if value > best_value:
                best_value = value
                best_index = i
        selected.append(best_index)
        remaining.remove(best_index)
    return selected


def _validate(
    ratio: float,
    max_sentences: int | None,
    max_words: int | None,
    method: str,
    diversity: float,
) -> None:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {', '.join(METHODS)}")
    if not (0.0 < ratio <= 1.0):
        raise ValueError("ratio must be in (0, 1]")
    if max_sentences is not None and (not isinstance(max_sentences, int) or isinstance(max_sentences, bool) or max_sentences < 1):
        raise ValueError("max_sentences must be a positive integer")
    if max_words is not None and (not isinstance(max_words, int) or isinstance(max_words, bool) or max_words < 1):
        raise ValueError("max_words must be a positive integer")
    if not (0.0 <= diversity <= 1.0):
        raise ValueError("diversity must be in [0, 1]")


def summarize(
    text: str,
    *,
    ratio: float = 0.3,
    max_sentences: int | None = None,
    max_words: int | None = None,
    method: str = "textrank",
    diversity: float = 0.7,
    stopwords: frozenset[str] | None = None,
) -> Summary:
    """Summarize ``text`` by selecting whole sentences.

    ``method`` picks the sentence importance scorer (``textrank``, ``tfidf``,
    or ``lead``). Selected sentences are always returned in document order.
    """
    _validate(ratio, max_sentences, max_words, method, diversity)

    sentences = split_sentences(text)
    n = len(sentences)
    if n == 0:
        return Summary("", [], [], [], method, 0)

    if method == "lead":
        if max_sentences is not None:
            count = min(n, max_sentences)
        elif n <= 2:
            count = n
        else:
            count = max(1, min(n, int(math.floor(n * ratio + 0.5))))
        scores = _lead_scores(n)
        order = list(range(count))
    else:
        token_lists = [content_tokens(sentence, stopwords) for sentence in sentences]
        vectors = _build_vectors(token_lists)
        sim = _similarity_matrix(vectors)
        scores = _textrank_scores(sim) if method == "textrank" else _tfidf_scores(vectors)
        if max_sentences is not None:
            count = min(n, max_sentences)
        elif n <= 2:
            count = n
        else:
            count = max(1, min(n, int(math.floor(n * ratio + 0.5))))
        order = _mmr_select(scores, sim, count, diversity)

    if max_words is not None:
        kept: list[int] = []
        used = 0
        for index in order:
            words = len(sentences[index].split())
            if not kept or used + words <= max_words:
                kept.append(index)
                used += words
        order = kept

    indices = sorted(order)
    return Summary(
        text=" ".join(sentences[i] for i in indices),
        sentences=[sentences[i] for i in indices],
        indices=indices,
        scores=[round(scores[i], 6) for i in indices],
        method=method,
        total_sentences=n,
    )
