"""Incremental maximal marginal relevance under a token and pairwise work bound."""

from collections.abc import Callable, Sequence

from contextflux.relevance.bm25 import tokenize, validate_inputs
from contextflux.relevance.embeddings import Vector, dot

MAX_CANDIDATES = 256
Similarity = Callable[[int, int], float]


def redundancy(texts: Sequence[str], vectors: Sequence[Vector] = ()) -> Similarity:
    """Use local cosine when available, otherwise token-set Jaccard."""
    validate_inputs("", texts)
    if len(texts) > MAX_CANDIDATES:
        raise ValueError("Candidate limit exceeded")
    if vectors:
        return lambda i, j: max(0.0, dot(vectors[i], vectors[j]))
    tokens = [set(tokenize(t)) for t in texts]

    def similarity(i: int, j: int) -> float:
        overlap = len(tokens[i] & tokens[j])
        return overlap / max(1, len(tokens[i]) + len(tokens[j]) - overlap)

    return similarity


def mmr_select(
    scores: Sequence[float],
    costs: Sequence[int],
    budget: int,
    similarity: Similarity,
    *,
    mandatory: frozenset[int] = frozenset(),
    lambda_: float = 0.75,
    limit: int = MAX_CANDIDATES,
) -> list[int]:
    """Return mandatory positions first, then greedy selection order. Fail on overflow."""
    n = len(scores)
    if (
        n > MAX_CANDIDATES
        or n != len(costs)
        or not 0 <= lambda_ <= 1
        or budget < 0
        or any(not 0 <= v <= 1 for v in scores)
        or any(c < 0 for c in costs)
        or not mandatory.issubset(range(n))
        or len(mandatory) > limit
    ):
        raise ValueError("Invalid MMR inputs")
    chosen = sorted(mandatory)
    remaining = budget - sum(costs[i] for i in chosen)
    if remaining < 0:
        raise ValueError("Mandatory evidence exceeds budget")
    pool = set(range(n)) - mandatory
    penalties = [0.0] * n
    updated = 0
    while pool and len(chosen) < limit:
        pool = {i for i in pool if costs[i] <= remaining}
        if not pool:
            break
        if lambda_ < 1:
            for previous in chosen[updated:]:
                for i in pool:
                    value = similarity(i, previous)
                    if not 0 <= value <= 1:
                        raise ValueError("Invalid redundancy")
                    penalties[i] = max(penalties[i], value)
        updated = len(chosen)
        best = max(
            pool, key=lambda i: (lambda_ * scores[i] - (1 - lambda_) * penalties[i], scores[i], -i)
        )
        chosen.append(best)
        remaining -= costs[best]
        pool.remove(best)
    return chosen
