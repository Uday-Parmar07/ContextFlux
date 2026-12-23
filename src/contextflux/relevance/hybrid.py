"""Deterministic score fusion over independently optional local retrieval signals."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from contextflux.relevance.bm25 import BM25, identifiers, rank_order, tokenize, validate_inputs
from contextflux.relevance.embeddings import EmbeddingBackend, SemanticScores, semantic_scores


@dataclass(frozen=True)
class Ranking:
    scores: tuple[float, ...]
    semantic: SemanticScores = SemanticScores("disabled")

    @property
    def order(self) -> list[int]:
        return rank_order(self.scores)


class RelevanceScorer(Protocol):
    def score(self, query: str, documents: Sequence[str]) -> Ranking: ...


def normalize_scores(scores: Sequence[float]) -> tuple[float, ...]:
    """Clip negatives and scale the largest positive score to one."""
    high = max(scores, default=0)
    return tuple(max(0.0, s) / high if high > 0 else 0.0 for s in scores)


def reciprocal_rank_fusion(channels: Sequence[Sequence[float]], k: int = 60) -> tuple[float, ...]:
    """Positive hits receive competition ranks. A tied score gets the same rank."""
    if k < 1 or not channels or len({len(x) for x in channels}) != 1:
        raise ValueError("Invalid RRF configuration")
    combined = [0.0] * len(channels[0])
    for channel in channels:
        previous = None
        for position, i in enumerate(rank_order(channel), 1):
            if channel[i] <= 0:
                break
            if previous != channel[i]:
                rank = position
                previous = channel[i]
            combined[i] += 1 / (k + rank)
    return normalize_scores(combined)


@dataclass(frozen=True)
class HybridScorer:
    method: Literal["bm25", "semantic", "weighted", "rrf"] = "weighted"
    backend: EmbeddingBackend | None = field(default=None, repr=False)
    weights: tuple[float, float, float] = (0.5, 0.35, 0.15)
    rrf_k: int = 60
    bm25: BM25 = BM25()
    batch_size: int = 16

    def __post_init__(self) -> None:
        if (
            self.method not in ("bm25", "semantic", "weighted", "rrf")
            or len(self.weights) != 3
            or not all(0 <= w <= 1 for w in self.weights)
            or not sum(self.weights)
            or self.rrf_k < 1
            or not 1 <= self.batch_size <= 64
        ):
            raise ValueError("Invalid relevance configuration")

    def score(self, query: str, documents: Sequence[str]) -> Ranking:
        validate_inputs(query, documents)
        if self.method == "semantic":
            semantic = semantic_scores(query, documents, self.backend, self.batch_size)
            scores = (
                semantic.scores
                if semantic.status == "available"
                else self.bm25.score(query, documents)
            )
            return Ranking(normalize_scores(scores), semantic)
        lexical = normalize_scores(self.bm25.score(query, documents))
        if self.method == "bm25" or not query.strip() or not documents:
            return Ranking(lexical)
        semantic = semantic_scores(query, documents, self.backend, self.batch_size)
        ids = identifiers(query)
        exact = [
            len(ids.intersection(tokenize(doc))) / len(ids) if ids else 0.0 for doc in documents
        ]
        channels = (lexical, normalize_scores(semantic.scores) or (0.0,) * len(documents), exact)
        if self.method == "rrf":
            return Ranking(reciprocal_rank_fusion(channels, self.rrf_k), semantic)
        weights = list(self.weights)
        if semantic.status != "available":
            weights[1] = 0
        if not ids:
            weights[2] = 0
        total = sum(weights)
        if not total:
            return Ranking(lexical, semantic)
        return Ranking(
            tuple(math.sumprod(weights, values) / total for values in zip(*channels, strict=True)),
            semantic,
        )
