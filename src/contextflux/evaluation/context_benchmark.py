"""Paired Codex context-optimization runs with private, numerical reports only."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import re
import secrets
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

import httpx

from contextflux.core.config import MAX_REQUEST_BYTES, MIN_REQUEST_BYTES, Settings
from contextflux.core.schemas import RoutingMode
from contextflux.evaluation.comparison import MAX_CALLS, MODEL_PATTERN
from contextflux.evaluation.context_workload import (
    EXEC_RESULT_HEADER,
    EXTRACTION_CLOSE,
    EXTRACTION_OPEN,
    VERSION,
    ContextCase,
    workload,
)
from contextflux.evaluation.exposure import FixtureExposure
from contextflux.evaluation.native import _execute
from contextflux.integrations.catalog import CodexCatalog
from contextflux.integrations.codex import SESSION_HEADER, Codex
from contextflux.metrics.gateway import GatewayMetrics, ToolDiagnostics
from contextflux.metrics.session import SessionStats
from contextflux.providers.base import GatewayError, encode
from contextflux.routing.complexity import extract_task
from contextflux.routing.registry import ModelProfile

Mode = Literal["passthrough", "optimized"]
USAGE_FIELDS = (
    "input_tokens",
    "base_input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
    "codex_rollout_budget_units",
)
MAX_TRIAL_REQUESTS = 12
REQUEST_LIMITS = {"trial_limit", "benchmark_request_limit"}


@dataclass(frozen=True, slots=True)
class ContextPlan:
    """Bounded pair plan. One model and one effort are shared by both modes."""

    model: str = "gpt-6.3-astra"
    tasks: int = 8
    effort: str = "medium"
    tokenizer_policy: str = "strict"
    max_request_bytes: int = MAX_REQUEST_BYTES
    max_inference_requests: int | None = None
    seed: int = 713
    max_trial_requests: int = MAX_CALLS
    exposure_key: bytes = field(
        default_factory=lambda: secrets.token_bytes(32), init=False, repr=False, compare=False
    )

    def __post_init__(self):
        if not re.fullmatch(MODEL_PATTERN, self.model):
            raise ValueError("Expected one native model identifier.")
        if type(self.tasks) is not int or not 1 <= self.tasks <= len(workload()):
            raise ValueError(f"Tasks must be 1 to {len(workload())}.")
        if self.effort not in ("low", "medium", "high"):
            raise ValueError("Reasoning effort must be low, medium or high.")
        if self.tokenizer_policy not in ("strict", "conservative-estimate"):
            raise ValueError("Unsupported tokenizer policy.")
        if type(self.max_request_bytes) is not int or not (
            MIN_REQUEST_BYTES <= self.max_request_bytes <= MAX_REQUEST_BYTES
        ):
            raise ValueError("Request limit must be 256 to 4,194,304 bytes.")
        if type(self.max_trial_requests) is not int or not (
            1 <= self.max_trial_requests <= MAX_TRIAL_REQUESTS
        ):
            raise ValueError(f"Per-trial request cap must be 1 to {MAX_TRIAL_REQUESTS}.")
        minimum = self.tasks * 2
        maximum = minimum * self.max_trial_requests
        if self.max_inference_requests is None:
            object.__setattr__(self, "max_inference_requests", min(maximum, minimum * MAX_CALLS))
        if type(self.max_inference_requests) is not int or not (
            minimum <= self.max_inference_requests <= maximum
        ):
            raise ValueError(f"Inference request cap must be {minimum} to {maximum}.")
        if type(self.seed) is not int or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("Seed must be an unsigned 32-bit integer.")

    def schedule(self):
        """Pair every selected case and deterministically alternate execution order."""
        rng = random.Random(self.seed)
        cases = workload()[: self.tasks]
        first_optimized = rng.getrandbits(1)
        for index, case in enumerate(cases):
            modes: list[Mode] = ["passthrough", "optimized"]
            if (index + first_optimized) % 2:
                modes.reverse()
            yield case, tuple(modes)

    def preview(self) -> dict:
        return {
            "schema": "contextflux-context-pairs-v1",
            "workload": VERSION,
            "model": self.model,
            "effort": self.effort,
            "tokenizer_policy": self.tokenizer_policy,
            "tasks": self.tasks,
            "planned_trials": self.tasks * 2,
            "max_calls_per_trial": self.max_trial_requests,
            "max_inference_requests": self.max_inference_requests,
            "max_request_bytes": self.max_request_bytes,
            "seed": self.seed,
            "switching_enabled": False,
        }


@dataclass
class _Budget:
    maximum: int
    upstream_admissions: int = 0

    def admit(self) -> None:
        if self.upstream_admissions >= self.maximum:
            raise GatewayError(429, "benchmark_request_limit")
        self.upstream_admissions += 1


def _reasoning(body: dict) -> list[str]:
    values = []
    top = body.get("reasoning")
    if isinstance(top, dict) and isinstance(top.get("effort"), str):
        values.append(top["effort"])
    items = body.get("input")
    if isinstance(items, list):
        values.extend(
            item["reasoning"]["effort"]
            for item in items
            if isinstance(item, dict)
            and item.get("type") == "configuration_update"
            and isinstance(item.get("reasoning"), dict)
            and isinstance(item["reasoning"].get("effort"), str)
        )
    return values


class _CatalogBinding:
    """Bind live trials to one ephemeral account and stable advertised model profile."""

    def __init__(self, plan: ContextPlan):
        self.plan = plan
        self._salt = secrets.token_bytes(32)
        self._account: bytes | None = None
        self._profile: ModelProfile | None = None

    def check(self, catalog: CodexCatalog | None, account: str) -> str | None:
        if catalog is None:
            return "fresh_catalog_required"
        identity = hashlib.blake2b(account.encode(), key=self._salt, digest_size=24).digest()
        if self._account is not None and identity != self._account:
            return "account_changed"
        current = catalog.for_account(account)
        if not current:
            return "fresh_catalog_required"
        model = current.get(self.plan.model)
        if model is None:
            return "model_unavailable"
        if "effort:" + self.plan.effort not in model.capabilities:
            return "effort_unavailable"
        profile = current.profile(self.plan.model)
        if self._profile is not None and profile != self._profile:
            return "catalog_changed"
        self._account = identity
        self._profile = profile
        return None


class ContextTrial:
    """Per-mode admission guard and numeric accumulator for one synthetic task."""

    def __init__(
        self,
        plan: ContextPlan,
        case: ContextCase,
        mode: Mode,
        budget: _Budget,
        binding: _CatalogBinding | None = None,
    ):
        self.plan = plan
        self.batch = self
        self.case = case
        self.model = plan.model
        self.effort = plan.effort
        self.mode = mode
        self.optimization_enabled = mode == "optimized"
        self.budget = budget
        self.binding = binding
        self.failure: str | None = None
        self.failure_source: str | None = None
        self.calls = 0
        self.identical_request_repeats = 0
        self._request_digests: set[bytes] = set()
        self.native = None
        self.tool_calls: int | None = None
        self.stats = SessionStats(auth_mode="subscription", integration="codex")
        self.complete_usage_samples = 0
        self.byte_samples = 0
        self.original_bytes = 0
        self.forwarded_bytes = 0
        self.techniques: Counter[str] = Counter()
        self.tool_output_diagnostics: list[dict] = []
        self.extra_diagnostic_attempts = 0
        self.prefix_stable: bool | None = None
        self.preservation_checks = 0
        self.exposure = FixtureExposure(case, plan.exposure_key)

    def fail(self, reason: str, source: str) -> None:
        if self.failure is None:
            self.failure, self.failure_source = reason, source

    def admit(self, catalog: CodexCatalog | None, account: str, body: dict) -> None:
        """Enforce model, effort, task, account and global request bounds before dispatch."""
        reason = self.failure
        if reason is None and self.binding:
            reason = self.binding.check(catalog, account)
        if reason is None and self.calls >= self.plan.max_trial_requests:
            reason = "trial_limit"
        if reason is None and body.get("model") != self.model:
            reason = "model_mismatch"
        efforts = _reasoning(body)
        if reason is None and (
            (self.calls == 0 and not efforts) or any(value != self.effort for value in efforts)
        ):
            reason = "effort_mismatch"
        if reason is None and self.calls == 0:
            try:
                task = extract_task(body, 1, protocol="responses")
            except (ValueError, TypeError, RecursionError):
                reason = "task_mismatch"
            else:
                if task.text != self.case.prompt:
                    reason = "task_mismatch"
        if reason is None:
            try:
                self.budget.admit()
            except GatewayError:
                reason = "benchmark_request_limit"
        if reason:
            self.fail(reason, "local_limit" if reason in REQUEST_LIMITS else "admission")
            raise GatewayError(403 if reason != "benchmark_request_limit" else 429, reason)
        digest = hashlib.blake2b(encode(body), digest_size=16).digest()
        if digest in self._request_digests:
            self.identical_request_repeats += 1
        self._request_digests.add(digest)
        self.calls += 1
        self.exposure.inspect(body)

    def observe(self, metrics: GatewayMetrics) -> None:
        if metrics.operation != "responses" or metrics.error == "unauthorized":
            return
        self.stats.record(metrics)
        if len(self.tool_output_diagnostics) <= self.plan.max_trial_requests:
            size = metrics.request_size
            self.tool_output_diagnostics.append(
                {
                    "request": self.stats.inference_requests,
                    "eligible": metrics.optimization_eligible,
                    "skip_reason": metrics.skip_reason,
                    "request_error": metrics.error,
                    "validation_stage": metrics.validation_stage,
                    "validation_category": metrics.validation_category,
                    "body_read_complete": size.complete if size else None,
                    "capture_enabled": metrics.tool_diagnostics is not None,
                    "tool_outputs": (metrics.tool_diagnostics or ToolDiagnostics()).model_dump(),
                }
            )
        else:
            # The cap covers every admitted inference plus the first rejected attempt.
            self.extra_diagnostic_attempts += 1
        self.techniques.update(metrics.strategies)
        if metrics.calls:
            self.complete_usage_samples += int(
                metrics.input_tokens is not None and metrics.output_tokens is not None
            )
            if metrics.original_bytes is not None and metrics.optimized_bytes is not None:
                self.byte_samples += 1
                self.original_bytes += metrics.original_bytes
                self.forwarded_bytes += metrics.optimized_bytes
        if metrics.actual_model and metrics.actual_model != self.model:
            self.fail("model_mismatch", "provider")
        if metrics.outcome != "completed":
            self.fail(
                next(iter(self.stats.failures), "upstream_error"),
                "provider" if metrics.calls else "gateway",
            )

    def result(self, elapsed_ms: float, answer: str | None) -> dict:
        if not self.calls or self.calls != self.stats.completed_requests:
            self.fail("unverified_transport", "gateway")
        if not answer or not answer.strip():
            self.fail("missing_answer", "native" if self.binding else "mock")
        correct = self.case.correct(answer) if self.failure is None else None
        stats = self.stats
        total_samples = stats.inference_requests
        usage = {
            name: {
                "samples": stats.usage_samples.get(name, 0),
                "total": getattr(stats.usage, name),
            }
            for name in USAGE_FIELDS
        }
        total_task_tokens = None
        if self.failure is None and self.complete_usage_samples == stats.upstream_requests:
            total_task_tokens = (stats.usage.input_tokens or 0) + (stats.usage.output_tokens or 0)
        return {
            "case": self.case.key,
            "category": self.case.category,
            "mode": self.mode,
            "outcome": "completed" if self.failure is None else "failed",
            "failure": self.failure,
            "failure_source": self.failure_source,
            "correct": correct,
            "fixture_exposure": self.exposure.report(),
            "optimizer_outcome": (
                "operational_failure"
                if self.failure
                else "disabled"
                if not self.optimization_enabled
                else "optimized"
                if self.techniques
                else "abstained"
            ),
            "expected_fixture_stdout_bytes": self.case.expected_stdout_bytes,
            "request_count": total_samples,
            "inference_admissions": self.calls,
            "upstream_requests": stats.upstream_requests,
            "identical_request_repeats": self.identical_request_repeats,
            "native_tool_calls": self.tool_calls,
            "provider_usage_source": "mock_provider" if self.binding is None else "provider",
            "provider_usage": usage,
            "provider_usage_scope": (
                "completed_task"
                if total_task_tokens is not None
                else "partial"
                if any(field["samples"] for field in usage.values())
                else "missing"
            ),
            "provider_total_task_tokens": total_task_tokens,
            "provider_total_task_tokens_coverage": self.complete_usage_samples,
            "request_bytes": {
                "samples": self.byte_samples,
                "original": self.original_bytes if self.byte_samples else None,
                "forwarded": self.forwarded_bytes if self.byte_samples else None,
                "reduced": (
                    self.original_bytes - self.forwarded_bytes if self.byte_samples else None
                ),
            },
            "local_estimates": {
                name: {
                    "requests": bucket.requests,
                    "original": bucket.original,
                    "optimized": bucket.optimized,
                    "saved": bucket.saved,
                }
                for name, bucket in stats.by_method.items()
            },
            "optimization_ms": round(stats.optimization_ms, 3),
            "retrieval_ms": round(stats.retrieval_ms, 3),
            "techniques": dict(self.techniques),
            "abstention_reasons": dict(stats.skip_counts),
            "tool_output_diagnostics": self.tool_output_diagnostics,
            "extra_diagnostic_attempts": self.extra_diagnostic_attempts,
            "failure_categories": dict(stats.failures),
            "stream_counts": dict(stats.stream_counts),
            "completed_requests": stats.completed_requests,
            "failed_requests": stats.inference_requests - stats.completed_requests,
            "latency_ms": round(elapsed_ms, 3),
            "preservation_checks": self.preservation_checks if self.binding is None else None,
            "cache_prefix_stable": self.prefix_stable,
            "cache_replayed_items": stats.cache_replayed_items,
            "native": (
                {
                    "exit_code": self.native.exit_code,
                    "failure_stage": self.native.failure_stage,
                    "terminal_event": self.native.terminal_event,
                    "warning_items": self.native.warning_items,
                }
                if self.native
                else None
            ),
        }


def _usage(response_body: bytes, model: str, case: ContextCase) -> dict:
    """Create explicitly synthetic usage fields for the offline mock provider."""
    input_tokens = max(1, math.ceil(len(response_body) / 4))
    cached = min(input_tokens, int(input_tokens * case.cache_read_fraction))
    output_tokens = max(1, math.ceil(len(case.expected.encode()) / 4))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_tokens_details": {
            "cached_tokens": cached,
            "cache_write_tokens": input_tokens - cached,
        },
        "output_tokens_details": {"reasoning_tokens": 0},
        "model": model,
    }


def _mock_sse(
    model: str, case: ContextCase, request_body: bytes, *, tool_call: dict | None = None
) -> bytes:
    response = {
        "id": "resp-synthetic",
        "object": "response",
        "status": "completed",
        "model": model,
        "output": [tool_call]
        if tool_call is not None
        else [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": case.expected}],
            }
        ],
        "usage": _usage(request_body, model, case),
    }
    data = encode({"type": "response.completed", "response": response})
    return b"event: response.completed\ndata: " + data + b"\n\n"


_JSON_STRING_OR_SPACE = re.compile(r'"(?:[^"\\]|\\.)*"|[ \t\r\n]+')


def _only_json_whitespace(before: str, after: str) -> bool:
    # The mock workload has one known native command envelope. Check its metadata
    # and trailing newline explicitly instead of searching for arbitrary JSON.
    if before.startswith(EXEC_RESULT_HEADER):
        if not after.startswith(EXEC_RESULT_HEADER) or not after.endswith("\n"):
            return False
        before = before[len(EXEC_RESULT_HEADER) : -1]
        after = after[len(EXEC_RESULT_HEADER) : -1]
    if before.startswith(EXTRACTION_OPEN):
        closing = "\n" + EXTRACTION_CLOSE.rstrip("\n")
        if not after.startswith(EXTRACTION_OPEN) or not after.endswith(closing):
            return False
        if not before.endswith(closing):
            return False
        before = before[len(EXTRACTION_OPEN) : -len(closing)]
        after = after[len(EXTRACTION_OPEN) : -len(closing)]
    try:
        if not isinstance(json.loads(before), (list, dict)):
            return False
    except (ValueError, RecursionError):
        return False
    # Independent of the production minifier. Compare lexemes to preserve key
    # order, duplicate occurrences, numeric spelling and string escapes.
    return after == _JSON_STRING_OR_SPACE.sub(
        lambda match: match[0] if match[0].startswith('"') else "", before
    )


def _preserved(original: bytes, forwarded: bytes, *, optimized: bool) -> bool:
    """Verify actual mock wires; allow only complete JSON whitespace removal."""
    if original == forwarded or not optimized:
        return original == forwarded
    before, after = json.loads(original), json.loads(forwarded)
    if encode(after) != forwarded or len(before["input"]) != len(after.get("input", ())):
        return False
    for old, new in zip(before["input"], after["input"], strict=True):
        if (
            old.get("type") == new.get("type") == "function_call_output"
            and isinstance(old.get("output"), str)
            and isinstance(new.get("output"), str)
            and old["output"] != new["output"]
        ):
            if not _only_json_whitespace(old["output"], new["output"]):
                return False
            new["output"] = old["output"]
    return encode(after) == original


def _prefixes_stable(wires: list[bytes]) -> bool:
    previous: list[dict] | None = None
    for wire in wires:
        items = json.loads(wire).get("input")
        if not isinstance(items, list):
            return False
        if previous is not None and encode(items[: len(previous)]) != encode(previous):
            return False
        previous = items
    return True


def _pair(
    case: ContextCase,
    passthrough: dict | None,
    optimized: dict | None,
    profiles: dict[tuple[str, Mode], tuple | None],
) -> dict:
    complete = bool(
        passthrough
        and optimized
        and passthrough["failure"] is None
        and optimized["failure"] is None
    )
    exposures = {
        mode: row["fixture_exposure"]["status"] if row else None
        for mode, row in (("passthrough", passthrough), ("optimized", optimized))
    }
    left, right = (profiles.get((case.key, mode)) for mode in ("passthrough", "optimized"))
    opportunity = (
        "execution_incomplete"
        if not complete
        else "exposure_incomplete"
        if set(exposures.values()) != {"complete"}
        else "comparable"
        if left is not None and left == right
        else "different_opportunities"
    )

    def delta(field: str, path: tuple[str, ...] = ()) -> int | float | None:
        if opportunity != "comparable":
            return None
        rows = (passthrough, optimized)
        values = []
        for row in rows:
            value = row
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
            if (
                path
                and path[0] == "provider_usage"
                and (value["samples"] != row["upstream_requests"])
            ):
                return None
            values.append(value.get(field) if isinstance(value, dict) else None)
        if all(isinstance(value, (int, float)) for value in values):
            return values[1] - values[0]
        return None

    return {
        "case": case.key,
        "category": case.category,
        "complete": complete,
        "fixture_exposure": exposures,
        "opportunity": opportunity,
        "comparable_optimization_opportunities": opportunity == "comparable",
        "correctness": {
            "passthrough": passthrough.get("correct") if passthrough else None,
            "optimized": optimized.get("correct") if optimized else None,
        },
        "correctness_changed": (
            passthrough["correct"] != optimized["correct"]
            if complete and passthrough["correct"] is not None and optimized["correct"] is not None
            else None
        ),
        "provider_total_task_tokens_delta_optimized_minus_passthrough": delta(
            "provider_total_task_tokens"
        ),
        "input_tokens_delta": delta("total", ("provider_usage", "input_tokens")),
        "output_tokens_delta": delta("total", ("provider_usage", "output_tokens")),
        "cached_input_tokens_delta": delta("total", ("provider_usage", "cached_input_tokens")),
        "cache_creation_tokens_delta": delta(
            "total", ("provider_usage", "cache_write_input_tokens")
        ),
        "latency_ms_delta": delta("latency_ms"),
        "optimization_ms": optimized.get("optimization_ms") if optimized else None,
        "retrieval_ms_delta": delta("retrieval_ms"),
        "bytes_saved": delta("reduced", ("request_bytes",)),
        "measurement_coverage": {
            mode: row.get("provider_total_task_tokens_coverage", 0) if row else 0
            for mode, row in (("passthrough", passthrough), ("optimized", optimized))
        },
    }


def _summary(rows: list[dict], mode: Mode) -> dict:
    selected = [row for row in rows if row["mode"] == mode]
    successes = [row for row in selected if row["failure"] is None]

    def field_total(name: str) -> dict:
        samples = [row["provider_usage"][name]["total"] for row in selected]
        observed = [value for value in samples if value is not None]
        return {"samples": len(observed), "total": sum(observed) if observed else None}

    return {
        "trials": len(selected),
        "completed": len(successes),
        "failed": len(selected) - len(successes),
        "correct": sum(row["correct"] is True for row in selected),
        "accuracy_completed": (
            sum(row["correct"] is True for row in successes) / len(successes) if successes else None
        ),
        "mean_latency_ms": (
            round(sum(row["latency_ms"] for row in selected) / len(selected), 3)
            if selected
            else None
        ),
        "provider_usage": {name: field_total(name) for name in USAGE_FIELDS},
        "provider_usage_scopes": dict(Counter(row["provider_usage_scope"] for row in selected)),
        "completed_task_tokens": (
            sum(
                row["provider_total_task_tokens"]
                for row in selected
                if row["provider_total_task_tokens"] is not None
            )
            if any(row["provider_total_task_tokens"] is not None for row in selected)
            else None
        ),
        "total_task_tokens_coverage": sum(
            row["provider_total_task_tokens"] is not None for row in selected
        ),
        "bytes": {
            "original": sum(row["request_bytes"]["original"] or 0 for row in selected),
            "forwarded": sum(row["request_bytes"]["forwarded"] or 0 for row in selected),
            "saved": sum(row["request_bytes"]["reduced"] or 0 for row in selected),
        },
        "optimization_ms": round(sum(row["optimization_ms"] for row in selected), 3),
        "retrieval_ms": round(sum(row["retrieval_ms"] for row in selected), 3),
        "techniques": dict(sum((Counter(row["techniques"]) for row in selected), Counter())),
        "abstention_reasons": dict(
            sum((Counter(row["abstention_reasons"]) for row in selected), Counter())
        ),
        "failure_categories": dict(
            sum((Counter(row["failure_categories"]) for row in selected), Counter())
        ),
        "cache_prefix_stable_trials": sum(row["cache_prefix_stable"] is True for row in selected),
        "cache_prefix_trials": sum(row["cache_prefix_stable"] is not None for row in selected),
        "usage_source": selected[0]["provider_usage_source"] if selected else None,
    }


def build_report(
    plan: ContextPlan,
    rows: list[dict],
    *,
    source: str,
    schedule: list[dict],
    profiles: dict[tuple[str, Mode], tuple | None],
) -> dict:
    """Build a prompt-free report with incomplete pair and per-field coverage visible."""
    indexed = {(row["case"], row["mode"]): row for row in rows}
    pairs = []
    for case in workload()[: plan.tasks]:
        pairs.append(
            _pair(
                case,
                indexed.get((case.key, "passthrough")),
                indexed.get((case.key, "optimized")),
                profiles,
            )
        )
    return {
        **plan.preview(),
        "source": source,
        "provider_usage_semantics": (
            "Synthetic values returned by HTTPX MockTransport; not provider measurements."
            if source == "mock"
            else "Provider-reported usage observed from the native Codex session."
        ),
        "correctness_semantics": (
            "Offline mock emits the fixture oracle after a successful request; this validates "
            "transport, accounting and preservation only, not model answer quality."
            if source == "mock"
            else "Native answer compared with the deterministic fixture oracle."
        ),
        "cache_comparison_conditions": (
            "Synthetic cached-token fractions are fixture-controlled; they are not "
            "provider cache hits."
            if source == "mock"
            else "Native account cache state is uncontrolled; pairs are order-balanced "
            "but not cache-isolated."
        ),
        "schedule": schedule,
        "modes": {mode: _summary(rows, mode) for mode in ("passthrough", "optimized")},
        "pairs": pairs,
        "trials": rows,
        "completed_pairs": sum(pair["complete"] for pair in pairs),
        "comparable_pairs": sum(pair["comparable_optimization_opportunities"] for pair in pairs),
        "finished_schedule": len(rows) == plan.tasks * 2,
        "all_trials_complete": len(rows) == plan.tasks * 2
        and all(row["failure"] is None for row in rows),
        "incomplete_trials": sum(row["failure"] is not None for row in rows),
        "inference_requests": sum(row["upstream_requests"] for row in rows),
        "inference_admissions": sum(row["inference_admissions"] for row in rows),
        "remaining_request_budget": max(
            0, plan.max_inference_requests - sum(row["inference_admissions"] for row in rows)
        ),
    }


def terminal_summary(data: dict) -> str:
    """Render a compact table. No task or repository content is included."""
    lines = [
        f"Context benchmark {data['workload']} · source={data['source']} · model={data['model']}",
        "mode         trials completed correct failed bytes-saved observed-tokens",
    ]
    for mode in ("passthrough", "optimized"):
        row = data["modes"][mode]
        usage = row["provider_usage"]["input_tokens"]["total"]
        output = row["provider_usage"]["output_tokens"]["total"]
        tokens = "unavailable" if usage is None or output is None else str(usage + output)
        lines.append(
            f"{mode:<12} {row['trials']:>6} {row['completed']:>9} {row['correct']:>7} "
            f"{row['failed']:>6} {row['bytes']['saved']:>11} {tokens:>15}"
        )
    lines.append(
        f"paired={data['completed_pairs']}/{data['tasks']} · "
        f"comparable={data['comparable_pairs']} · "
        f"requests={data['inference_requests']}/{data['max_inference_requests']}"
    )
    if data["source"] == "mock":
        lines.append("Usage fields are synthetic mock values; no provider was contacted.")
    for pair in data["pairs"]:
        if pair["complete"] and not pair["comparable_optimization_opportunities"]:
            baseline = pair["fixture_exposure"]["passthrough"]
            optimized = pair["fixture_exposure"]["optimized"]
            lines.append(
                f"{pair['case']} {pair['opportunity']} · fixture exposure {baseline}/{optimized}"
            )
    for row in data["trials"]:
        if row["failure"]:
            lines.append(f"{row['case']} {row['mode']}: {row['failure']} ({row['failure_source']})")
        if row["provider_usage_scope"] == "partial":
            lines.append(
                f"{row['case']} {row['mode']}: observed usage is partial. "
                "Completed-task token total unavailable."
            )
    return "\n".join(lines)


async def run_offline(
    plan: ContextPlan, *, faults: dict[tuple[str, Mode, int], str] | None = None
) -> dict:
    """Run deterministic paired requests through the real gateway and mocked provider."""
    from contextflux.gateway.app import create_app

    faults = faults or {}
    rows = []
    schedule = []
    profiles = {}
    budget = _Budget(plan.max_inference_requests)
    stop = False
    for case, modes in plan.schedule():
        schedule.append({"case": case.key, "order": list(modes)})
        for mode in modes:
            guard = ContextTrial(plan, case, mode, budget)
            token = secrets.token_hex(32)
            sent: list[bytes] = []
            call_number = 0
            fixtures = case.bodies(plan.model, plan.effort)
            first_call = (
                next(
                    (item for item in fixtures[-1]["input"] if item["type"] == "function_call"),
                    None,
                )
                if not case.turns[0]
                else None
            )

            def upstream(
                request: httpx.Request, *, case=case, mode=mode, sent=sent, first_call=first_call
            ):
                nonlocal call_number
                index = call_number
                call_number += 1
                sent.append(request.content)
                failure = faults.get((case.key, mode, index))
                if failure == "rate_limit":
                    return httpx.Response(429, json={"error": {"type": "rate_limit_error"}})
                if failure == "interrupted":
                    return httpx.Response(
                        200,
                        content=(
                            b"event: response.in_progress\n"
                            b'data: {"type":"response.in_progress"}\n\n'
                        ),
                        headers={"content-type": "text/event-stream"},
                    )
                return httpx.Response(
                    200,
                    content=_mock_sse(
                        plan.model,
                        case,
                        request.content,
                        tool_call=first_call if index == 0 else None,
                    ),
                    headers={"content-type": "text/event-stream"},
                )

            settings = Settings(
                gateway_keys={"session": token},
                models=[],
                openai_api_key=None,
                anthropic_api_key=None,
                gemini_api_key=None,
                routing_mode=RoutingMode.STRICT,
                responses_optimize=mode == "optimized",
                tokenizer_policy=plan.tokenizer_policy,
                max_request_bytes=plan.max_request_bytes,
            )
            app = create_app(
                settings,
                responses_only=True,
                subscription=True,
                diagnostics=True,
                observe=guard.observe,
                trial=guard,
                transport=httpx.MockTransport(upstream),
            )
            bodies = tuple(encode(body) for body in fixtures)
            elapsed = 0.0
            answer = None
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://127.0.0.1",
                    headers={
                        SESSION_HEADER: token,
                        "authorization": "Bearer " + secrets.token_hex(32),
                        "chatgpt-account-id": "synthetic-account",
                        "content-type": "application/json",
                    },
                ) as client,
            ):
                for index, body in enumerate(bodies):
                    start = perf_counter()
                    reply = await client.post(
                        "/v1/responses",
                        content=body,
                        headers={"thread-id": f"synthetic-{case.key}-{mode}"},
                    )
                    elapsed += (perf_counter() - start) * 1000
                    if reply.status_code != 200 or guard.failure:
                        break
                    if index != len(bodies) - 1:
                        continue
                    # MockTransport supplies exactly one completion frame per successful reply.
                    try:
                        event = json.loads(reply.content.splitlines()[1].removeprefix(b"data: "))
                        answer = event["response"]["output"][0]["content"][0]["text"]
                        if not isinstance(answer, str):
                            raise ValueError("Invalid mock answer")
                    except (IndexError, KeyError, ValueError, TypeError):
                        guard.fail("mock_completion_invalid", "mock")
                        break
            inputs = bodies[: len(sent)]
            guard.byte_samples = len(sent)
            guard.original_bytes = sum(map(len, inputs))
            guard.forwarded_bytes = sum(map(len, sent))
            for original, forwarded in zip(inputs, sent, strict=True):
                if not _preserved(original, forwarded, optimized=mode == "optimized"):
                    guard.fail("wire_preservation_failed", "mock")
                    break
                guard.preservation_checks += 1
            if len(sent) > 1:
                guard.prefix_stable = _prefixes_stable(sent)
                if not guard.prefix_stable:
                    guard.fail("cache_prefix_changed", "mock")
            rows.append(guard.result(elapsed, answer))
            profiles[case.key, mode] = guard.exposure.comparison_key()
            if guard.failure:
                stop = True
                break
        if stop:
            break
    return build_report(plan, rows, source="mock", schedule=schedule, profiles=profiles)


async def _run_live_trial(adapter, plan, case, mode, budget, binding) -> tuple[dict, tuple | None]:
    from contextflux.cli import settings_for
    from contextflux.proxy import serve

    trial = ContextTrial(plan, case, mode, budget, binding)
    token = secrets.token_urlsafe(32)
    settings = settings_for(token, subscription=True).model_copy(
        update={
            "routing_mode": RoutingMode.STRICT,
            "responses_optimize": mode == "optimized",
            "responses_log_runs": False,
            "tokenizer_policy": plan.tokenizer_policy,
            "max_request_bytes": plan.max_request_bytes,
        }
    )
    with TemporaryDirectory(prefix="contextflux-context-eval-") as root:
        directory = Path(root)
        for relative, content in case.snapshot:
            target = directory / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        async with serve(
            settings, 0, private=True, subscription=True, diagnostics=True, trial=trial
        ) as listener:
            start = perf_counter()
            answer, tools, failure = "", None, None
            try:
                async with asyncio.timeout(180):
                    answer, tools, failure = await _execute(
                        adapter,
                        trial,
                        listener,
                        token,
                        directory,
                    )
            except TimeoutError:
                failure = "timeout"
            except (ValueError, TypeError, RecursionError):
                failure = "native_protocol"
            except (OSError, httpx.HTTPError):
                failure = "launch_failure"
            elapsed = (perf_counter() - start) * 1000
    if failure:
        trial.fail(failure, "native")
    trial.tool_calls = tools
    return trial.result(elapsed, answer if answer else None), trial.exposure.comparison_key()


async def run_subscription(plan: ContextPlan, *, authorized: bool = False) -> dict:
    """Run paired native trials only after explicit subscription authorization."""
    if authorized is not True:
        raise ValueError("Live context benchmark requires explicit subscription authorization.")
    from dataclasses import replace

    from contextflux.cli import select_auth

    adapter = replace(select_auth(Codex.discover(), "subscription"), diagnostics=True)
    budget = _Budget(plan.max_inference_requests)
    binding = _CatalogBinding(plan)
    rows: list[dict] = []
    schedule = []
    profiles = {}
    for case, modes in plan.schedule():
        schedule.append({"case": case.key, "order": list(modes)})
        for mode in modes:
            row, profile = await _run_live_trial(adapter, plan, case, mode, budget, binding)
            rows.append(row)
            profiles[case.key, mode] = profile
            print(
                f"Context trial {len(rows)} · {case.key} · {mode} · "
                f"{row['failure'] or 'completed'}",
                file=sys.stderr,
                flush=True,
            )
            if row["failure"]:
                return build_report(
                    plan, rows, source="subscription", schedule=schedule, profiles=profiles
                )
    return build_report(plan, rows, source="subscription", schedule=schedule, profiles=profiles)


def run_live(plan: ContextPlan, *, authorized: bool = False) -> dict:
    """Synchronous CLI boundary for the explicitly authorized native runner."""
    return asyncio.run(run_subscription(plan, authorized=authorized))
