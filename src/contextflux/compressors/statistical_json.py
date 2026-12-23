"""Rank flat JSON records while emitting original compact record lexemes."""

import json
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal

from contextflux.compressors.base import CompressionResult, CompressionStrategy
from contextflux.compressors.json_codec import array_elements, validate_json
from contextflux.compressors.json_compressor import JSONCompressor
from contextflux.compressors.policy import CompressionPolicy, terms
from contextflux.compressors.recoverable import RecoverableCompressor, SelectionPlan
from contextflux.compressors.statistics import (
    Row,
    analyze,
    is_identifier,
    modified_z_score,
    number,
    rarity,
    z_score,
)
from contextflux.relevance.hybrid import RelevanceScorer
from contextflux.relevance.mmr import MAX_CANDIDATES, mmr_select, redundancy

_FAILURE = re.compile(
    r"\b(?:errors?|failed|failures?|fatal|critical|exceptions?|panic|fail|"
    r"timeout|denied|aborted|unhealthy|\w+(?:error|exception))\b",
    re.I,
)


def _failed(key: str, value: object) -> bool:
    name = key.casefold()
    if name in {"success", "ok", "passed"} and value is False:
        return True
    if (
        name
        in {
            "failed",
            "failure",
            "error",
            "exception",
            "errors",
            "critical",
            "fatal",
            "error_code",
            "errorcode",
            "has_error",
            "is_error",
            "is_failed",
            "exit_code",
        }
        and value
    ):
        return True
    if name in {"status", "status_code", "http_status", "http_code", "statuscode", "code"}:
        if re.fullmatch(r"[45]\d\d", str(value)):
            return True
    return isinstance(value, str) and bool(_FAILURE.search(value.replace("_", " ")))


def _score(rows: list[Row], raw: list[str], policy: CompressionPolicy) -> SelectionPlan | None:
    summary = analyze(rows, policy)
    if not summary.fields or any(
        field.present / len(rows) < policy.min_presence or len(field.types.keys() - {"null"}) > 1
        for field in summary.fields.values()
    ):
        return None
    mandatory = policy.mandatory_indices(len(rows))
    query = terms(policy.query)
    duplicates = Counter(raw)
    scores = {}
    for i, row in enumerate(rows):
        numeric = category = 0.0
        matches = set()
        if policy.preserve_fields.intersection(row) or len(row) != len(summary.fields):
            mandatory.add(i)
        for key, value in row.items():
            stats = summary.fields[key]
            if value is None or _failed(key, value):
                mandatory.add(i)
            if query and value is not None:
                text = str(value).casefold()
                hits = terms(text) & query
                matches.update(hits)
                if hits and (
                    is_identifier(key)
                    or any(any(c.isdigit() or c in "-_./" for c in word) for word in hits)
                ):
                    mandatory.add(i)
            if isinstance(value, Decimal) and stats.numeric and not is_identifier(key):
                z = z_score(value, stats.numeric, min_samples=policy.min_samples)
                mad = modified_z_score(value, stats.numeric, min_samples=policy.min_samples)
                if policy.preserve_anomalies and (
                    z.copy_abs() >= Decimal(str(policy.z_threshold))
                    or mad.copy_abs() >= Decimal(str(policy.mad_threshold))
                ):
                    mandatory.add(i)
                numeric = max(
                    numeric,
                    min(1.0, float(abs(z)) / policy.z_threshold),
                    min(1.0, float(abs(mad)) / policy.mad_threshold),
                )
            category = max(category, rarity(value, stats))
        if policy.preserve_anomalies and category >= 1 - policy.rarity_threshold:
            mandatory.add(i)
        scores[i] = policy.weights.combine(
            numeric=numeric,
            rarity=category,
            query=len(matches) / max(1, len(query)),
            uniqueness=1 / duplicates[raw[i]],
            position=abs(2 * i / (len(rows) - 1) - 1),
            preference=float(i in policy.preferred_indices),
        )
    return SelectionPlan(
        CompressionStrategy.JSON_SUBSET, len(rows), dict(enumerate(raw)), mandatory, scores, {}
    )


@dataclass(frozen=True)
class StatisticalJSONCompressor(RecoverableCompressor):
    """Use Phase 3 as the default and as the cost baseline for opt-in sampling."""

    scorer: RelevanceScorer | None = None
    mmr_lambda: float | None = None

    def _baseline(self, content: str, start: int) -> CompressionResult:
        return JSONCompressor(
            self.tokenizer, min_savings_tokens=self.policy.min_savings_tokens
        ).compress(content)

    def _plan(self, content: str) -> SelectionPlan | None:
        document = validate_json(content)
        if document.duplicates or not document.compact.startswith("[{"):
            return None
        rows = []
        raw = []
        for record in array_elements(document):
            if len(raw) >= self.policy.max_records or not record.startswith("{"):
                return None
            row = json.loads(record, parse_float=number, parse_int=number)
            if (
                not row
                or len(row) > self.policy.max_fields
                or any(isinstance(v, (list, dict)) for v in row.values())
            ):
                return None
            rows.append(row)
            raw.append(record)
        if len(rows) < self.policy.min_samples:
            return None
        plan = _score(rows, raw, self.policy)
        if plan is None or self.scorer is None or not self.policy.query.strip():
            return plan
        texts = [" ".join(f"{key} {value}" for key, value in row.items()) for row in rows]
        ranking = self.scorer.score(self.policy.query, texts)
        for i, relevance in zip(range(len(rows)), ranking.scores, strict=True):
            plan.scores[i] = 0.5 * plan.scores[i] + 0.5 * relevance
        if self.mmr_lambda is not None and len(rows) <= MAX_CANDIDATES:
            order = mmr_select(
                [plan.scores[i] for i in range(len(rows))],
                [1] * len(rows),
                len(rows),
                redundancy(texts, ranking.semantic.vectors),
                mandatory=frozenset(plan.mandatory),
                lambda_=self.mmr_lambda,
            )
            for rank, i in enumerate(order):
                plan.scores[i] = 1 - rank / len(order)
        return plan
