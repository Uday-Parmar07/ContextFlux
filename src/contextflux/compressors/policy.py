"""Explicit sampling permissions, bounded analysis settings and exact query matching."""

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Weight = Annotated[float, Field(ge=0, le=1)]
Index = Annotated[int, Field(ge=0)]


class ScoreWeights(BaseModel):
    """Relative weights for soft signals. Hard requirements always take precedence."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    numeric: Weight = 0.3
    rarity: Weight = 0.2
    query: Weight = 0.2
    uniqueness: Weight = 0.1
    position: Weight = 0.1
    preference: Weight = 0.1

    def combine(
        self,
        *,
        numeric: float,
        rarity: float,
        query: float,
        uniqueness: float,
        position: float,
        preference: float,
    ) -> float:
        total = sum(self.model_dump().values())
        return (
            self.numeric * numeric
            + self.rarity * rarity
            + self.query * query
            + self.uniqueness * uniqueness
            + self.position * position
            + self.preference * preference
        ) / (total or 1)


_COMPLETE = re.compile(
    r"\b(?:all|each|every|everything|entire|complete|exhaustive|exact|compare|comparison|"
    r"enumerate|list|count|counts|sum|total|average|mean|median|min|max|minimum|maximum|"
    r"aggregate|aggregation|percentile|distribution|histogram|distinct|unique|rank|sort|"
    r"top|bottom|highest|lowest|largest|smallest|how\s+(?:many|much|often)|audit|reconcile|"
    r"comparisons?|comparing|compared|versus|vs|difference[s]?|totals?|sums?|exactly|"
    r"averages?|frequency|frequencies|variance|standard\s+deviation|calculate|compute|"
    r"missing|duplicates?|enumeration|summation|full|across|percentages?|ratio|p\d{2,3}|"
    r"number\s+of|most|least|fewest|more\s+than|fewer\s+than|any|none|always|never)\b",
    re.I,
)
_WORD = re.compile(r"\w+(?:[./-]\w+)*")


def terms(text: str) -> set[str]:
    """Match whole tokens, preserving identifier punctuation and case-folding words."""
    return {match.group().casefold() for match in _WORD.finditer(text)}


class CompressionPolicy(BaseModel):
    """Per-call immutable policy. Only an explicit mode enables subset selection."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, hide_input_in_errors=True)
    mode: Literal["lossless_only", "recoverable_lossy"] = "lossless_only"
    target_tokens: int | None = Field(default=None, gt=0)
    retention_ratio: float = Field(default=0.5, gt=0, le=1)
    min_savings_tokens: int = Field(default=2, gt=0)
    max_payload_bytes: int = Field(default=1_048_576, gt=0, le=4_194_304)
    max_records: int = Field(default=4096, ge=1, le=16384)
    max_fields: int = Field(default=64, ge=1, le=128)
    min_samples: int = Field(default=8, ge=3)
    min_presence: float = Field(default=0.8, gt=0, le=1)
    z_threshold: float = Field(default=3.0, gt=0, le=100)
    mad_threshold: float = Field(default=3.5, gt=0, le=100)
    max_categories: int = Field(default=32, gt=0)
    max_category_ratio: float = Field(default=0.25, gt=0, le=1)
    rarity_threshold: float = Field(default=0.05, gt=0, lt=1)
    preserve_anomalies: bool = True
    first_records: int = Field(default=1, ge=0)
    last_records: int = Field(default=1, ge=0)
    context_lines: int = Field(default=2, ge=0, le=100)
    preserve_indices: frozenset[Index] = Field(default=frozenset(), repr=False, exclude=True)
    preferred_indices: frozenset[Index] = Field(default=frozenset(), repr=False, exclude=True)
    preserve_fields: frozenset[str] = Field(default=frozenset(), repr=False, exclude=True)
    query: str = Field(default="", max_length=4096, repr=False, exclude=True)
    require_complete: bool = False
    weights: ScoreWeights = ScoreWeights()

    @property
    def allows_subset(self) -> bool:
        return (
            self.mode == "recoverable_lossy"
            and not self.require_complete
            and not _COMPLETE.search(self.query)
        )

    def budget(self, original_tokens: int) -> int:
        return self.target_tokens or int(self.retention_ratio * original_tokens)

    def mandatory_indices(self, count: int) -> set[int]:
        if any(i >= count for i in self.preserve_indices):
            raise ValueError("Preservation index outside payload")
        return (
            set(self.preserve_indices)
            | set(range(min(count, self.first_records)))
            | set(range(max(0, count - self.last_records), count))
        )


DEFAULT_POLICY = CompressionPolicy()
