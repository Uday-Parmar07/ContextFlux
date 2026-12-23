"""Conservative paired evidence for shadow decisions after all compatibility checks."""

import re
import time
from dataclasses import dataclass
from typing import get_args

from contextflux.evaluation.evidence import MAX_AGE, Snapshot
from contextflux.routing.complexity import Assessment, Task
from contextflux.routing.policies import EvidenceAudit, Objective, Reason
from contextflux.routing.registry import Experiment, ModelMetadata, ModelRegistry

MIN_PAIRS = 4
MIN_REDUCTION = 0.05


def _category(task: Task, assessment: Assessment) -> str | None:
    """Do not transfer a simple-task average to arbitrary tasks of similar complexity."""
    text = " ".join(task.text.casefold().split()).removeprefix("please ")
    if "tools" in assessment.required - task.required:
        return None
    if assessment.category == "simple":
        if text.startswith("extract ") and re.search(r"\d", text):
            return "extraction"
        if re.match(r"(?:sort|format|reformat)\b", text) and re.search(r"\d", text):
            return "formatting"
    if assessment.category == "routine" and "python" in text:
        if re.match(r"(?:explain|describe|what does)\b", text):
            return "explanation"
        if re.match(r"(?:fix|correct|repair)\b", text):
            return "debugging"
    return None


def reduction(before: Experiment, after: Experiment, objective: Objective) -> float | None:
    """Fractional reduction in matched totals or mean latency. Never a price estimate."""
    if objective == "latency":
        a, b = before.mean_latency_ms, after.mean_latency_ms
    elif objective == "token-efficiency":
        if None in (
            before.input_tokens,
            before.output_tokens,
            after.input_tokens,
            after.output_tokens,
        ):
            return None
        a = before.input_tokens + before.output_tokens
        b = after.input_tokens + after.output_tokens
    else:
        return None
    return (a - b) / a if a else None


def verdict(audit: EvidenceAudit) -> Reason:
    """Exploratory unanimity rule over unique paired tasks, never a quality guarantee."""
    if audit.pairs < MIN_PAIRS:
        return "insufficient_evidence"
    if audit.measured_pairs != audit.pairs:
        return "incomplete_coverage"
    if audit.objective == "quality-preservation":
        if not audit.accuracy_gain or audit.accuracy_gain < 0:
            return "no_demonstrated_benefit"
    elif audit.relative_reduction is None or audit.relative_reduction < MIN_REDUCTION:
        return "no_demonstrated_benefit"
    if audit.wins != audit.pairs:
        return "uncertain_benefit"
    return "empirical_advantage"


@dataclass(frozen=True, slots=True)
class EvidencePolicy:
    snapshot: Snapshot
    objective: Objective

    def __post_init__(self):
        if self.objective not in get_args(Objective):
            raise ValueError("Unknown objective")

    def choose(
        self,
        catalog: ModelRegistry,
        requested: str,
        candidates: list[ModelMetadata],
        task: Task,
        assessment: Assessment,
        effort: str | None,
    ) -> tuple[ModelMetadata | None, Reason, EvidenceAudit]:
        age = int(time.time()) - self.snapshot.measured_at
        audit = EvidenceAudit(
            objective=self.objective, category=_category(task, assessment), age_seconds=max(age, 0)
        )
        if not 0 <= age <= MAX_AGE:
            return None, "evidence_expired", audit
        if not audit.category:
            return None, "evidence_task_mismatch", audit
        if effort != self.snapshot.effort:
            return None, "evidence_effort_mismatch", audit
        # Native comparisons stop at the first operational failure. Never use a
        # favorable prefix of an aborted run or ignore a failure on the last trial.
        if any(row.failure for row in self.snapshot.trials):
            return None, "evidence_failure", audit
        view = self.snapshot.registry(catalog)
        experiments = {
            model.model_id: exp
            for model in view
            for exp in view.profile(model.model_id).experiments
            if exp.category == audit.category
        }
        if requested not in experiments:
            return None, "insufficient_evidence", audit
        ranked = []
        for candidate in sorted(candidates, key=lambda m: m.model_id):
            if candidate.model_id not in experiments:
                continue
            result = self._compare(
                requested,
                candidate.model_id,
                experiments[requested],
                experiments[candidate.model_id],
                audit,
            )
            reason, detail = result
            score = (
                detail.accuracy_gain
                if self.objective == "quality-preservation"
                else detail.relative_reduction
            )
            ranked.append((candidate, reason, detail, score))
        if not ranked:
            return None, "insufficient_evidence", audit
        # Report the strongest fully observed comparison even on abstention.
        model, reason, detail, _ = max(
            ranked,
            key=lambda r: (
                r[1] == "empirical_advantage",
                r[2].measured_pairs,
                r[3] if r[3] is not None else float("-inf"),
            ),
        )
        return model if reason == "empirical_advantage" else None, reason, detail

    def _compare(self, requested, candidate, before, after, audit):
        rows = [r for r in self.snapshot.trials if r.category == audit.category]
        left = {r.task: r for r in rows if r.model == requested}
        pairs = [(left[r.task], r) for r in rows if r.model == candidate]
        measured = wins = 0
        for a, b in pairs:
            if not a.model_confirmed or not b.model_confirmed or a.tool_calls or b.tool_calls:
                continue
            if self.objective == "token-efficiency":
                if None in (a.input_tokens, a.output_tokens, b.input_tokens, b.output_tokens):
                    continue
                wins += (b.input_tokens + b.output_tokens) < (a.input_tokens + a.output_tokens)
            elif self.objective == "latency":
                wins += b.latency_ms < a.latency_ms
            else:
                wins += b.correct and not a.correct
            measured += 1
        detail = EvidenceAudit(
            objective=self.objective,
            category=audit.category,
            age_seconds=audit.age_seconds,
            pairs=len(pairs),
            measured_pairs=measured,
            wins=wins,
            relative_reduction=reduction(before, after, self.objective),
            accuracy_gain=after.correct / after.trials - before.correct / before.trials,
        )
        if after.correct != after.trials:
            return "quality_risk", detail
        return verdict(detail), detail
