"""Paired, independent evaluations. No path from measurements to dispatch."""

import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from statistics import fmean
from typing import Literal

from contextflux.core.config import MAX_REQUEST_BYTES, MIN_REQUEST_BYTES, MODEL_PATTERN
from contextflux.evaluation.workload import VERSION, workload
from contextflux.metrics.gateway import RequestSize
from contextflux.routing.registry import Experiment, ModelRegistry

MAX_CALLS = 3
Source = Literal["mock", "subscription"]


@dataclass(frozen=True)
class Plan:
    baseline: str
    candidates: tuple[str, ...]
    tasks: int
    effort: str
    max_request_bytes: int = MAX_REQUEST_BYTES

    def __post_init__(self):
        if type(self.max_request_bytes) is not int or not (
            MIN_REQUEST_BYTES <= self.max_request_bytes <= MAX_REQUEST_BYTES
        ):
            raise ValueError(
                f"Evaluation body limit must be {MIN_REQUEST_BYTES} to {MAX_REQUEST_BYTES} bytes."
            )
        if not 1 <= len(self.candidates) <= 3 or len(set(self.models)) != len(self.models):
            raise ValueError("Choose one to three distinct alternatives to the baseline.")
        if any(
            not re.fullmatch(MODEL_PATTERN, m) or m.lower().startswith(("sk-", "bearer."))
            for m in self.models
        ):
            raise ValueError("Expected native model identifiers.")
        if not 1 <= self.tasks <= len(workload()) or self.effort not in ("low", "medium", "high"):
            raise ValueError("Unsupported task count or reasoning effort.")

    @property
    def models(self):
        return (self.baseline, *self.candidates)

    def schedule(self):
        for i, case in enumerate(workload()[: self.tasks]):
            start = i % len(self.models)
            for model in self.models[start:] + self.models[:start]:
                yield model, case

    def preview(self):
        return {
            "workload": VERSION,
            "baseline": self.baseline,
            "candidates": self.candidates,
            "effort": self.effort,
            "tasks_per_model": self.tasks,
            "categories": dict(Counter(c.category for c in workload()[: self.tasks])),
            "planned_sessions": self.tasks * len(self.models),
            "max_inference_requests": self.tasks * len(self.models) * MAX_CALLS,
            "max_request_bytes": self.max_request_bytes,
            "switching_enabled": False,
        }


@dataclass(slots=True)
class NativeDiagnostics:
    """Counts and fixed labels only. Never retain JSONL payloads or native IDs."""

    exit_code: int | None = None
    terminated_by_harness: bool = False
    event_counts: dict[str, int] = field(default_factory=dict)
    item_counts: dict[str, int] = field(default_factory=dict)
    warning_items: int = 0
    terminal_event: Literal["turn.completed", "turn.failed"] | None = None
    answer_status: Literal["missing", "empty", "extracted", "invalid"] = "missing"
    failure_stage: str | None = None


@dataclass(frozen=True)
class Result:
    model: str
    task: str
    category: str
    failure: str | None
    correct: bool | None
    latency_ms: float
    tool_calls: int | None
    upstream_calls: int
    input_tokens: int | None
    output_tokens: int | None
    cached_input_tokens: int | None
    codex_rollout_budget_units: float | None
    model_confirmed: bool
    request_sizes: tuple[RequestSize, ...] = ()
    native: NativeDiagnostics | None = None

    @property
    def cache_ratio(self):
        if self.input_tokens and self.cached_input_tokens is not None:
            return self.cached_input_tokens / self.input_tokens
        return None


def _total(rows, field):
    values = [getattr(row, field) for row in rows]
    return None if None in values else sum(values)


def _observed(rows, field):
    values = [getattr(row, field) for row in rows if getattr(row, field) is not None]
    return {"samples": len(values), "total": sum(values) if values else None}


def summarize(rows, effort, source, category):
    """Aggregate only fully covered measurements for a single model and cohort."""
    return Experiment(
        source=source,
        workload=VERSION,
        category=category,
        effort=effort,
        trials=len(rows),
        correct=sum(row.correct is True for row in rows),
        failures=sum(row.failure is not None for row in rows),
        mean_latency_ms=round(fmean(row.latency_ms for row in rows), 3),
        input_tokens=_total(rows, "input_tokens"),
        output_tokens=_total(rows, "output_tokens"),
        cached_input_tokens=_total(rows, "cached_input_tokens"),
        codex_rollout_budget_units=_total(rows, "codex_rollout_budget_units"),
        tool_calls=_total(rows, "tool_calls"),
    )


def _pairs(reference, rows):
    matched = [(reference[r.task], r) for r in rows if r.task in reference]
    valid = [(a, b) for a, b in matched if not a.failure and not b.failure]
    result = {
        "paired": len(matched),
        "both_completed": len(valid),
        "both_correct": sum(a.correct and b.correct for a, b in valid),
        "baseline_only_correct": sum(a.correct and not b.correct for a, b in valid),
        "candidate_only_correct": sum(b.correct and not a.correct for a, b in valid),
        "both_incorrect": sum(not a.correct and not b.correct for a, b in valid),
        "failed_pairs": len(matched) - len(valid),
    }
    for key in (
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "tool_calls",
        "cache_ratio",
        "codex_rollout_budget_units",
    ):
        changes = [
            getattr(b, key) - getattr(a, key)
            for a, b in valid
            if getattr(a, key) is not None and getattr(b, key) is not None
        ]
        result[key] = {
            "pairs": len(changes),
            "mean_candidate_minus_baseline": round(fmean(changes), 6) if changes else None,
        }
    return result


def report(plan: Plan, results: list[Result], profiles: ModelRegistry, source: Source):
    """Report only measured subsets, with failures and partial runs visible."""
    summaries = {}
    evidence = ModelRegistry()
    comparisons = {}
    reference = {r.task: r for r in results if r.model == plan.baseline}
    for model in plan.models:
        rows = [r for r in results if r.model == model]
        if not rows:
            continue
        summary = summarize(rows, plan.effort, source, "all")
        complete = summary.trials - summary.failures
        ratios = [r for r in rows if r.cache_ratio is not None]
        profile = profiles.profile(model)
        if profile:
            evidence.register_profile(profile)
            for category in sorted({r.category for r in rows}):
                subset = [r for r in rows if r.category == category]
                evidence.record(model, summarize(subset, plan.effort, source, category))
            profile = evidence.profile(model)
        summaries[model] = {
            **summary.model_dump(),
            "correct_per_attempt": summary.correct / summary.trials,
            "accuracy_completed": summary.correct / complete if complete else None,
            "usage_coverage": sum(None not in (r.input_tokens, r.output_tokens) for r in rows),
            "confirmed_sessions": sum(r.model_confirmed for r in rows),
            "observed_usage": {
                key: _observed(rows, key)
                for key in (
                    "input_tokens",
                    "cached_input_tokens",
                    "output_tokens",
                    "codex_rollout_budget_units",
                )
            },
            "cache_coverage": len(ratios),
            "cached_input_ratio": sum(r.cached_input_tokens for r in ratios)
            / sum(r.input_tokens for r in ratios)
            if ratios
            else None,
            "failure_counts": dict(Counter(r.failure for r in rows if r.failure)),
            "profile": profile.inventory() if profile else None,
        }
        if model != plan.baseline:
            comparisons[model] = _pairs(reference, rows)
    return {
        **plan.preview(),
        "source": source,
        "models": summaries,
        "comparisons": comparisons,
        "trials": [asdict(row) for row in results],
        "finished_schedule": len(results) == len(plan.models) * plan.tasks,
    }
