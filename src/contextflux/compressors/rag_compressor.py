"""Complete-passage RAG selection with source attribution and transactional CCR."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from contextflux.compressors.base import CompressionResult, CompressionStrategy
from contextflux.compressors.deduplication import analyze_duplicates, duplicate_buckets
from contextflux.compressors.json_codec import validate_json
from contextflux.compressors.recoverable import RecoverableCompressor, SelectionPlan, passthrough
from contextflux.core.tokenizer import Tokenizer
from contextflux.relevance.bm25 import tokenize
from contextflux.relevance.hybrid import HybridScorer, RelevanceScorer
from contextflux.relevance.mmr import MAX_CANDIDATES, Similarity, mmr_select, redundancy
from contextflux.retrieval.schemas import ContextScope

_Label = Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
_EVENTS = re.compile(
    r"\b(?:occurrences?|repeated|repetitions?|timeline|sequence|"
    r"chronology|events?|history|times|instances?|logs?)\b",
    re.I,
)


class Attribution(BaseModel):
    """Private source fields enter the wire format only through explicit access."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)
    document_id: _Label = Field(repr=False, exclude=True)
    source: dict[_Label, _Label] = Field(min_length=1, max_length=16, repr=False, exclude=True)
    citation_id: _Label | None = Field(default=None, repr=False, exclude=True)

    def wire(self) -> dict:
        data = {"document_id": self.document_id, "source": self.source}
        if self.citation_id is not None:
            data["citation_id"] = self.citation_id
        return data


class RAGDocument(Attribution):
    content: str = Field(min_length=1, max_length=16384, pattern=r"\S", repr=False, exclude=True)
    relevance: float | None = Field(default=None, ge=0, le=1)
    protected: bool = False

    def wire(self) -> dict:
        data = super().wire() | {"content": self.content}
        if self.relevance is not None:
            data["relevance"] = self.relevance
        if self.protected:
            data["protected"] = True
        return data


class DuplicateSource(Attribution):
    index: int = Field(ge=0)


class SelectedDocument(RAGDocument):
    reason: Literal["protected", "representative", "ranked", "mmr"]
    duplicates: list[DuplicateSource] = Field(default_factory=list, repr=False, exclude=True)
    duplicate_kind: Literal["exact", "normalized"] | None = None


def _dump(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def serialize_documents(documents: Sequence[RAGDocument]) -> str:
    """Define the exact original string for a typed input."""
    if len(documents) > MAX_CANDIDATES:
        raise ValueError("Too many RAG documents")
    return _dump([doc.wire() for doc in documents])


def selected_documents(result: CompressionResult) -> list[SelectedDocument]:
    """Read a trusted, published subset without treating text as an access grant."""
    if result.strategy != CompressionStrategy.RAG_SUBSET:
        raise ValueError("Expected a selected RAG result")
    return [
        SelectedDocument.model_validate(row)
        for row in json.loads(result.optimized_content)["records"]
    ]


@dataclass(frozen=True, repr=False)
class _RAGPlan(SelectionPlan):
    similarity: Similarity
    lambda_: float

    def choose(self, tokenizer: Tokenizer, budget: int) -> list[int]:
        """Use per-entry estimates, then verify the complete provisional envelope."""

        def count(text: str) -> int:
            measurement = tokenizer.count_text(text)
            if measurement.kind != "exact_text":
                raise ValueError("Exact counts required")
            return measurement.tokens

        keys = sorted(self.entries)
        hard = frozenset(j for j, i in enumerate(keys) if i in self.mandatory)
        overhead = count(self.render([], "")) + 75
        if overhead >= budget or len(hard) >= self.total:
            return []
        costs = [count(self.entries[i]) + count(str(i)) + 2 for i in keys]
        try:
            ranked = mmr_select(
                [self.scores[i] for i in keys],
                costs,
                budget - overhead,
                lambda j, k: self.similarity(keys[j], keys[k]),
                mandatory=hard,
                lambda_=self.lambda_,
                limit=min(self.total - 1, len(keys)),
            )
        except ValueError:
            return []
        while ranked:
            selected = sorted(keys[j] for j in ranked)
            if count(self.render(selected, "")) + 75 <= budget:
                return selected
            if len(ranked) <= len(hard):
                break
            ranked.pop()
        return []


@dataclass(frozen=True)
class RAGCompressor(RecoverableCompressor):
    """Select from typed documents or an original JSON array supplied as text."""

    scorer: RelevanceScorer = field(default_factory=HybridScorer, repr=False)
    mmr_lambda: float = 0.75
    similarity_threshold: float = 0.94

    def __post_init__(self) -> None:
        if not 0 <= self.mmr_lambda <= 1 or not 0 <= self.similarity_threshold <= 1:
            raise ValueError("Invalid RAG selection configuration")

    async def compress_documents(
        self, documents: Sequence[RAGDocument], *, scope: ContextScope
    ) -> CompressionResult:
        return await self.compress(serialize_documents(documents), scope=scope)

    def _baseline(self, content: str, start: int) -> CompressionResult:
        try:
            doc = validate_json(content)
            if doc.duplicates or not doc.compact.startswith("["):
                raise ValueError("Ambiguous document list")
        except ValueError:
            return passthrough(content, "invalid_rag", start)
        return passthrough(content, "complete_context", start, self.tokenizer.count_text(content))

    def _plan(self, content: str) -> SelectionPlan | None:
        policy = self.policy
        if not policy.query.strip() or _EVENTS.search(policy.query) or policy.preserve_fields:
            return None
        raw = json.loads(content)
        if not 2 <= len(raw) <= min(policy.max_records, MAX_CANDIDATES):
            return None
        docs = [RAGDocument.model_validate(row) for row in raw]
        if len(set(d.document_id for d in docs)) != len(docs):
            return None
        texts = [d.content for d in docs]
        buckets = duplicate_buckets(texts)
        query_terms = set(tokenize(policy.query))
        if not query_terms:
            return None
        mandatory = policy.mandatory_indices(len(docs))
        protected = {
            i
            for i, d in enumerate(docs)
            if d.protected
            or any(
                label
                and (
                    label.casefold() in query_terms
                    or re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", policy.query, re.I)
                )
                for label in (d.document_id, d.citation_id, *d.source.values())
            )
        }
        ranking = self.scorer.score(policy.query, texts)
        scores = [
            s if doc.relevance is None else 0.8 * s + 0.2 * doc.relevance
            for doc, s in zip(docs, ranking.scores, strict=True)
        ]
        if not any(scores):
            return None
        analysis = analyze_duplicates(
            texts,
            scores,
            protected=frozenset(mandatory | protected),
            vectors=ranking.semantic.vectors,
            threshold=self.similarity_threshold,
            buckets=buckets,
        )
        mandatory.update(analysis.protected)
        groups = {g.representative: g for g in analysis.groups}
        mandatory.update(groups)
        merged = {i for g in analysis.groups for i in g.members if i != g.representative}
        # A subset of boundaries alone can fit while excluding the best query hit.
        # Anchor the strongest remaining passage before any diversity or cost decisions.
        anchor = max(
            (i for i in range(len(docs)) if i not in merged), key=lambda i: (scores[i], -i)
        )
        mandatory.add(anchor)
        entries = {}
        for i, doc in enumerate(docs):
            if i in merged:
                continue
            record = doc.wire()
            if i in groups:
                group = groups[i]
                record.update(
                    reason="representative",
                    duplicate_kind=group.kind,
                    duplicates=[
                        Attribution.wire(docs[j]) | {"index": j} for j in group.members if j != i
                    ],
                )
            elif i in mandatory:
                record["reason"] = "protected"
            else:
                record["reason"] = "mmr" if self.mmr_lambda < 1 else "ranked"
            SelectedDocument.model_validate(record)
            entries[i] = _dump(record)
        return _RAGPlan(
            CompressionStrategy.RAG_SUBSET,
            len(docs),
            entries,
            mandatory,
            dict(enumerate(scores)),
            {"semantic": ranking.semantic.status, "near_pairs": len(analysis.near_pairs)},
            redundancy(texts, ranking.semantic.vectors),
            self.mmr_lambda,
        )
