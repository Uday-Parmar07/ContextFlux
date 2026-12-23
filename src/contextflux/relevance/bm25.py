"""Request-local BM25 scoring with technical terms and positive smoothed IDF."""

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

# Retain compound tokens as units, including signed scientific notation and paths.
_TERM = re.compile(
    r"(?<!\w)[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?%?(?!\w|[./:-]\w)"
    r"|(?:[a-z]:)?[/\\]?\w+(?:[./:\\+-]\w+)*",
    re.I,
)


def tokenize(text: str) -> list[str]:
    """Normalize Unicode composition and case without splitting compound identifiers."""
    if len(text) > 65536:
        raise ValueError("Document limit exceeded")
    return _TERM.findall(unicodedata.normalize("NFC", text).casefold())


def identifiers(text: str) -> set[str]:
    return {t for t in tokenize(text) if any(c.isdigit() or c in r"./\_-:" for c in t)}


def validate_inputs(query: str, documents: Sequence[str]) -> None:
    if (
        isinstance(documents, str)
        or len(query) > 4096
        or len(documents) > 4096
        or any(len(doc) > 65536 for doc in documents)
        or sum(map(len, documents)) > 1_048_576
    ):
        raise ValueError("Relevance input limit exceeded")


def rank_order(scores: Sequence[float]) -> list[int]:
    """Highest first with stable positional ties."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


@dataclass(frozen=True)
class BM25:
    k1: float = 1.2
    b: float = 0.75

    def __post_init__(self) -> None:
        if not 0 < self.k1 <= 100 or not 0 <= self.b <= 1:
            raise ValueError("Invalid BM25 parameters")

    @staticmethod
    def idf(n: int, df: int) -> float:
        return math.log1p((n - df + 0.5) / (df + 0.5))

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Score each document in input order. Repeated query tokens count once."""
        validate_inputs(query, documents)
        words = set(tokenize(query))
        n = len(documents)
        if not words or not n:
            return [0.0] * n
        frequencies = []
        lengths = []
        df = Counter()
        for doc in documents:
            tokens = tokenize(doc)
            lengths.append(len(tokens))
            counts = Counter(token for token in tokens if token in words)
            df.update(counts.keys())
            frequencies.append(counts)
        average = sum(lengths) / n or 1
        scores = []
        for length, counts in zip(lengths, frequencies, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / average)
            scores.append(
                math.fsum(
                    self.idf(n, df[word]) * (self.k1 + 1) * tf / (tf + norm)
                    for word, tf in counts.items()
                )
            )
        return scores

    def rank(self, query: str, documents: Sequence[str]) -> list[int]:
        return rank_order(self.score(query, documents))
