"""Conservative duplicate analysis. No storage or deletion occurs in this module."""

import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from contextflux.relevance.bm25 import identifiers, validate_inputs
from contextflux.relevance.embeddings import Vector, dot
from contextflux.relevance.mmr import MAX_CANDIDATES

_NEGATION = re.compile(
    r"\b(?:not|no|none|never|without|cannot|neither|nor|false|denied|forbidden|"
    r"disabled|disallowed|prohibited|unavailable)\b|n['’]t\b",
    re.I,
)
_QUOTE = re.compile(r"""["“”‘’«»「」\x60]|(?<!\w)'[^'\n]+'|^\s*>""", re.M)


def has_negation(text: str) -> bool:
    return bool(_NEGATION.search(text))


def sensitive_evidence(text: str) -> bool:
    """Preserve literal evidence, polarity, numbers, dates and technical identifiers."""
    return bool(_QUOTE.search(text) or has_negation(text) or identifiers(text))


def _normalized(text: str) -> str:
    # Keep punctuation, case, order, indentation, tabs and newlines significant.
    if "\n" in text or "\t" in text or text.startswith(" "):
        return text
    return re.sub(" +", " ", unicodedata.normalize("NFC", text))


@dataclass(frozen=True)
class DuplicateGroup:
    representative: int
    members: tuple[int, ...]
    kind: Literal["exact", "normalized"]


@dataclass(frozen=True)
class DuplicateAnalysis:
    groups: tuple[DuplicateGroup, ...]
    near_pairs: tuple[tuple[int, int], ...]
    protected: frozenset[int]


def duplicate_buckets(texts: Sequence[str]) -> tuple[tuple[int, ...], ...]:
    """Index equivalent spellings before ranking. No approximate matches here."""
    validate_inputs("", texts)
    if len(texts) > MAX_CANDIDATES:
        raise ValueError("Duplicate analysis limit exceeded")
    buckets = defaultdict(list)
    for i, text in enumerate(texts):
        buckets[_normalized(text)].append(i)
    return tuple(tuple(group) for group in buckets.values() if len(group) > 1)


def analyze_duplicates(
    texts: Sequence[str],
    scores: Sequence[float],
    *,
    protected: frozenset[int] = frozenset(),
    vectors: Sequence[Vector] = (),
    threshold: float = 0.94,
    buckets: tuple[tuple[int, ...], ...] | None = None,
) -> DuplicateAnalysis:
    """Report semantic candidates separately. Distinct near matches are protected."""
    if (
        len(texts) > MAX_CANDIDATES
        or len(scores) != len(texts)
        or (vectors and len(vectors) != len(texts))
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Invalid duplicate inputs")
    validate_inputs("", texts)
    if buckets is None:
        buckets = duplicate_buckets(texts)
    keep = set(protected)
    keep.update(i for i, text in enumerate(texts) if sensitive_evidence(text))
    pairs = []
    if vectors:
        keys = [_normalized(t) for t in texts]
        for i, j in combinations(range(len(texts)), 2):
            if keys[i] != keys[j] and dot(vectors[i], vectors[j]) >= threshold:
                pairs.append((i, j))
                keep.update((i, j))
    groups = []
    for members in buckets:
        if len({_normalized(texts[i]) for i in members}) != 1:
            raise ValueError("Incompatible duplicate group")
        if keep.intersection(members):
            keep.update(members)
            continue
        representative = max(members, key=lambda i: (scores[i], -i))
        kind = "exact" if all(texts[i] == texts[representative] for i in members) else "normalized"
        groups.append(DuplicateGroup(representative, members, kind))
    return DuplicateAnalysis(tuple(groups), tuple(pairs), frozenset(keep))
