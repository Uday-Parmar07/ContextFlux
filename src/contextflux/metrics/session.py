"""Fixed-size aggregates for one wrapped process, independent of prompt contents."""

from decimal import Decimal
from secrets import token_hex
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from contextflux.integrations.catalog import CatalogDiagnostics
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.metrics.tokens import ProviderUsage
from contextflux.routing.complexity import Category, Protection
from contextflux.routing.policies import CatalogStatus, Decision, EvaluationStage, Reason
from contextflux.routing.registry import Tier

_SKIP = {
    "no_tool_outputs",
    "unpaired_output",
    "ambiguous_call",
    "unsupported_envelope",
    "unfinished_or_failed",
    "non_json_output",
    "mixed_text",
    "ambiguous_json_frame",
    "integrity_protected",
    "unsupported_output_metadata",
    "duplicate_keys",
    "reserved_marker",
    "truncated_output",
    "invalid_json",
    "output_limit",
    "no_eligible_content",
    "below_threshold",
    "protected_content",
    "unsupported_format",
    "optimization_disabled",
    "missing_tokenizer",
    "safety_rejection",
    "optimizer_unavailable",
    "not_evaluated",
    "cache_prefix",
    "no_tool_results",
    "missing_session_identity",
    "session_capacity",
    "mixed_or_unsupported_output",
    "unrecognized_continuation",
    "changed_request_envelope",
    "historical_tool_result",
    "explicit_cache_protection",
    "format_sensitive_instruction",
    "lineage_capacity",
    "ambiguous_lineage",
    "missing_agent_identity",
    "request_class_protection",
    "prefix_replay_unverified",
    "unverified_tool_result",
    "historical_prefix_replay",
    "protected_tool_result",
    "estimators_unavailable",
    "estimator_disagreement",
}

_FAILURES = {
    "cancelled",
    "disconnected",
    "response_cancelled",
    "response_failed",
    "response_incomplete",
    "upstream_protocol",
    "upstream_stream_protocol",
    "upstream_connection",
    "timeout",
    "upstream_error",
    "rate_limit_exceeded",
    "trial_limit",
    "benchmark_request_limit",
    "usage_limit_reached",
    "stream_interrupted",
    "concurrency_limit",
    "native_auth_expired",
    "request_size_limit",
    "upstream_size_limit",
    "invalid_request",
    "other",
    "http_4xx",
    "http_5xx",
}
_METHODS = {
    category + ":" + name
    for category in ("verified", "configured")
    for name in (
        "cl100k_base",
        "o200k_base",
        "p50k_base",
        "r50k_base",
        "p50k_edit",
        "gpt2",
        "o200k_harmony",
    )
} | {"heuristic:utf8-bytes/4", "proxy:o200k_base", "proxy:cl100k_base", "injected", "other"}


class EstimateTotals(BaseModel):
    """Local request estimates in a single accounting unit."""

    model_config = ConfigDict(extra="forbid", strict=True)
    requests: int = 0
    original: int = 0
    optimized: int = 0
    saved: int = 0


class ShadowStats(BaseModel):
    """Fixed labels only. Count one hypothetical dispatch per observed attempt."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    pre_session: Decision | None = None
    last_discovery: CatalogDiagnostics | None = None
    first_lookup: CatalogDiagnostics | None = None
    first_gateway: Decision | None = None
    classification_stages: dict[EvaluationStage, int] = Field(default_factory=dict)
    catalog_statuses: dict[CatalogStatus, int] = Field(default_factory=dict)
    protections: dict[Protection, int] = Field(default_factory=dict)
    evaluated: int = 0
    abstentions: int = 0
    capability_rejections: int = 0
    context_rejections: int = 0
    requested_tiers: dict[Tier | Literal["unknown"], int] = Field(default_factory=dict)
    recommended_tiers: dict[Tier, int] = Field(default_factory=dict)
    counterfactual_tiers: dict[Tier | Literal["unknown"], int] = Field(default_factory=dict)
    complexity: dict[Category, int] = Field(default_factory=dict)
    reasons: dict[Reason, int] = Field(default_factory=dict)
    recommendation_confidence_sum: float = 0
    routing_ms: float = 0

    def record(self, request: GatewayMetrics) -> None:
        decision = request.shadow
        if decision is None:
            return
        if request.attempt == 1 and request.operation == "responses":
            self.first_lookup = request.catalog
            self.first_gateway = decision.model_copy(update={"recommended_model": None})
        for flag in decision.protections:
            self.protections[flag] = self.protections.get(flag, 0) + 1
        self.evaluated += 1
        self.abstentions += int(decision.abstained)
        self.capability_rejections += decision.capability_rejections
        self.context_rejections += decision.context_rejections
        self.routing_ms += request.routing_ms
        current = decision.requested_tier or "unknown"
        for counts, key in (
            (self.requested_tiers, current),
            (self.counterfactual_tiers, decision.recommended_tier or current),
            (self.complexity, decision.category),
            (self.reasons, decision.reason),
            (self.classification_stages, decision.classification_stage),
            (self.catalog_statuses, decision.catalog_status),
        ):
            counts[key] = counts.get(key, 0) + 1
        if tier := decision.recommended_tier:
            self.recommended_tiers[tier] = self.recommended_tiers.get(tier, 0) + 1
            self.recommendation_confidence_sum += decision.confidence

    def report(self) -> dict:
        recommended = self.evaluated - self.abstentions
        return self.model_dump() | {
            "recommendations": recommended,
            "counterfactual_lower_tier_share": recommended / self.evaluated
            if self.evaluated
            else None,
            "mean_recommendation_confidence": self.recommendation_confidence_sum / recommended
            if recommended
            else None,
        }


class SessionStats(BaseModel):
    """Only counters and fixed categories cross the persistence boundary."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    session_id: str = Field(default_factory=lambda: token_hex(16), pattern=r"^[0-9a-f]{32}$")
    auth_mode: Literal["subscription", "api-key"]
    integration: Literal["codex", "claude"] = "codex"
    token_count_requests: int = 0
    stream_counts: dict[
        Literal["completed", "failed", "interrupted", "cancelled", "incomplete"], int
    ] = Field(default_factory=dict)
    shadow: ShadowStats = Field(default_factory=ShadowStats)
    duration_ms: float = 0
    discovery_requests: int = 0
    inference_requests: int = 0
    completed_requests: int = 0
    optimized_requests: int = 0
    eligible_requests: int = 0
    skip_counts: dict[str, int] = Field(default_factory=dict)
    estimated_requests: int = 0
    heuristic_requests: int = 0
    unknown_tokenizer_requests: int = 0
    verified_requests: int = 0
    proxy_requests: int = 0
    by_method: dict[str, EstimateTotals] = Field(default_factory=dict)
    failures: dict[str, int] = Field(default_factory=dict)
    original_bytes: int = 0
    optimized_bytes: int = 0
    byte_samples: int = 0
    cache_protected_items: int = 0
    cache_replayed_items: int = 0
    cache_samples: int = 0
    paired_input_tokens: int = 0
    paired_cached_input_tokens: int = 0
    original_estimated_input: int | None = None
    optimized_estimated_input: int | None = None
    tool_overhead_estimate: int = 0
    continuation_estimated_input: int = 0
    retrieval_calls: int = 0
    retrieval_ms: float = 0
    optimization_ms: float = 0
    tokenization_ms: float = 0
    provider_ms: float = 0
    upstream_requests: int = 0
    usage: ProviderUsage = Field(default_factory=ProviderUsage)
    usage_samples: dict[str, int] = Field(default_factory=dict)
    priced_requests: int = 0
    estimated_input_savings_usd: Decimal | None = None

    @field_validator("skip_counts", "usage_samples", "failures", "by_method")
    @classmethod
    def known_keys(cls, value, info):
        allowed = {
            "skip_counts": _SKIP,
            "usage_samples": ProviderUsage.model_fields.keys(),
            "failures": _FAILURES,
            "by_method": _METHODS,
        }[info.field_name]
        if not value.keys() <= allowed:
            raise ValueError("Unknown metric category")
        return value

    def record(self, request: GatewayMetrics) -> None:
        """One middleware completion per HTTP attempt, including failures and retries."""
        if request.operation == "models":
            self.discovery_requests += 1
            if request.catalog and request.catalog.publication != "superseded":
                self.shadow.last_discovery = request.catalog
            return
        if request.operation == "count_tokens":
            self.token_count_requests += 1
            return
        if request.operation not in {"responses", "chat", "messages"}:
            return
        self.inference_requests += 1
        if request.stream_status in {
            "completed",
            "failed",
            "interrupted",
            "cancelled",
            "incomplete",
        }:
            status = request.stream_status
            self.stream_counts[status] = self.stream_counts.get(status, 0) + 1
        self.shadow.record(request)
        self.completed_requests += int(request.outcome == "completed")
        if request.outcome != "completed":
            reason = request.error or request.outcome
            if reason not in _FAILURES:
                reason = {4: "http_4xx", 5: "http_5xx"}.get(
                    (request.http_status or 0) // 100, "other"
                )
            self.failures[reason] = self.failures.get(reason, 0) + 1
        self.unknown_tokenizer_requests += int(request.unknown_tokenizer)
        self.cache_protected_items += request.cache_protected
        self.cache_replayed_items += request.cache_replayed
        if request.original_bytes is not None and request.optimized_bytes is not None:
            self.byte_samples += 1
            self.original_bytes += request.original_bytes
            self.optimized_bytes += request.optimized_bytes
        cached = request.total("cached_input_tokens")
        if (
            request.input_tokens is not None
            and cached is not None
            and 0 <= cached <= request.input_tokens
        ):
            self.cache_samples += 1
            self.paired_input_tokens += request.input_tokens
            self.paired_cached_input_tokens += cached
        self.optimized_requests += int(bool(request.strategies))
        self.eligible_requests += int(request.optimization_eligible is True)
        # A prefix replay reapplies an accepted compact representation. It has a
        # strategy, but still needs a visible non-fresh decision count.
        if not request.strategies or request.skip_reason == "historical_prefix_replay":
            reason = request.skip_reason if request.skip_reason in _SKIP else "not_evaluated"
            self.skip_counts[reason] = self.skip_counts.get(reason, 0) + 1
        if (
            request.original_estimated_input is not None
            and request.optimized_estimated_input is not None
        ):
            self.estimated_requests += 1
            self.verified_requests += int(request.confidence == "verified")
            self.proxy_requests += int(request.confidence == "proxy")
            if request.proxy_counts:
                counts = {"proxy:" + k: v for k, v in request.proxy_counts.items()}
            else:
                name = request.estimate_basis or ""
                if request.confidence in ("verified", "configured"):
                    name = request.confidence + ":" + name
                elif request.confidence == "injected":
                    name = "injected"
                elif request.confidence != "heuristic":
                    name = "other"
                counts = {
                    name: (request.original_estimated_input, request.optimized_estimated_input)
                }
            for name, (before, after) in counts.items():
                key = name if name in _METHODS else "other"
                bucket = self.by_method.setdefault(key, EstimateTotals())
                bucket.requests += 1
                bucket.original += before
                bucket.optimized += after
                bucket.saved += before - after - request.continuation_estimated_input
            self.heuristic_requests += int((request.estimate_basis or "").startswith("heuristic:"))
            # Never sum across methods or count both proxies as separate requests.
            single = next(iter(self.by_method.values())) if len(self.by_method) == 1 else None
            self.original_estimated_input = single.original if single else None
            self.optimized_estimated_input = single.optimized if single else None
        self.tool_overhead_estimate += request.tool_overhead_estimate
        self.continuation_estimated_input += request.continuation_estimated_input
        self.retrieval_calls += request.retrieval_calls
        self.retrieval_ms += request.retrieval_ms
        self.optimization_ms += request.compression_ms
        self.tokenization_ms += request.tokenization_ms
        self.provider_ms += request.provider_ms
        self.upstream_requests += int(request.calls > 0)
        totals = self.usage.model_dump()
        for field in ProviderUsage.model_fields:
            value = request.total(field)
            if value is not None:
                totals[field] = (totals[field] or 0) + value
                self.usage_samples[field] = self.usage_samples.get(field, 0) + 1
        self.usage = ProviderUsage(**totals)
        if (
            self.auth_mode == "api-key"
            and request.estimated_input_savings_usd is not None
            and request.outcome == "completed"
        ):
            self.priced_requests += 1
            self.estimated_input_savings_usd = (
                self.estimated_input_savings_usd or Decimal(0)
            ) + request.estimated_input_savings_usd

    def report(self) -> dict:
        """Ratios use sums of comparable pairs. Never impute unmeasured requests."""
        mixed = len(self.by_method) > 1
        original = None if mixed else self.original_estimated_input
        optimized = None if mixed else self.optimized_estimated_input
        saved = None
        if original is not None and optimized is not None:
            saved = original - optimized - self.continuation_estimated_input
        n = self.inference_requests
        result = self.model_dump(mode="json")
        result["provider"] = "anthropic" if self.integration == "claude" else "openai"
        result["shadow"] = self.shadow.report()
        if self.auth_mode == "subscription":
            del result["estimated_input_savings_usd"], result["priced_requests"]
        return result | {
            "original_estimated_input": original,
            "optimized_estimated_input": optimized,
            "bytes_saved": self.original_bytes - self.optimized_bytes
            if self.byte_samples
            else None,
            "non_cached_input_tokens": self.paired_input_tokens - self.paired_cached_input_tokens
            if self.cache_samples
            else None,
            "cached_input_ratio": self.paired_cached_input_tokens / self.paired_input_tokens
            if self.paired_input_tokens
            else None,
            "failed_requests": n - self.completed_requests,
            "unmodified_requests": n - self.optimized_requests,
            "estimated_input_saved": saved,
            "compression_percentage": 100 * saved / original
            if original and saved is not None
            else None,
            "average_optimization_ms": self.optimization_ms / n if n else None,
            "average_upstream_ms": self.provider_ms / self.upstream_requests
            if self.upstream_requests
            else None,
        }

    def summary(self) -> str:
        data = self.report()
        n = self.inference_requests
        lines = [
            f"ContextFlux {self.session_id} · {self.auth_mode} · {self.duration_ms / 1000:.2f}s",
            f"{n} inference · {self.completed_requests} completed"
            f" · {data['failed_requests']} failed"
            f" · {self.optimized_requests} optimized · {data['unmodified_requests']} unchanged"
            f" · {self.discovery_requests} discovery",
        ]
        if self.integration == "claude":
            lines.insert(
                1, f"Claude Code · Anthropic passthrough · {self.token_count_requests} token counts"
            )
        if self.skip_counts:
            lines.append(
                "Skipped " + ", ".join(f"{k}={v}" for k, v in sorted(self.skip_counts.items()))
            )
        if pre := self.shadow.pre_session:
            lines.append(f"Pre-session · {pre.category} ({pre.confidence:.2f}) · {pre.reason}")
        if first := self.shadow.first_gateway:
            lines.append(
                f"First gateway · catalog {first.catalog_status} · "
                f"{first.requested_tier or 'unknown'} → {first.recommended_tier or 'abstain'}"
                f" · {first.reason}"
            )
            if readiness := first.readiness:
                lines.append(
                    f"Readiness · {readiness.candidates} alternatives · "
                    f"{readiness.context_matches} context · "
                    f"{readiness.initialization_matches} initialization · "
                    f"{readiness.tool_matches} tools · "
                    f"{readiness.reasoning_matches} reasoning · "
                    f"{readiness.joint_matches} joint"
                )
            if audit := first.evidence:
                lines.append(
                    f"Evidence · {audit.objective} · {audit.category or 'unmatched'} · "
                    f"{audit.measured_pairs}/{audit.pairs} measured · {audit.wins} wins"
                )
        if self.shadow.evaluated:
            routing = self.shadow.report()
            lines.append(
                f"Shadow · {routing['recommendations']} lower-tier suggestions · "
                f"{self.shadow.abstentions} abstentions · no switches"
            )
            lines.append(
                "Routing reasons "
                + ", ".join(f"{k}={v}" for k, v in sorted(self.shadow.reasons.items()))
            )
        if self.failures:
            lines.append(
                "Failures " + ", ".join(f"{k}={v}" for k, v in sorted(self.failures.items()))
            )
        if self.by_method:
            for name, bucket in sorted(self.by_method.items()):
                pct = f" ({100 * bucket.saved / bucket.original:.2f}%)" if bucket.original else ""
                lines.append(
                    f"Est. {name} [{bucket.requests}/{n}] "
                    f"{bucket.original} → {bucket.optimized} · net saved {bucket.saved}{pct}"
                )
        elif self.estimated_requests:
            pct = data["compression_percentage"]
            change = f" ({pct:.2f}%)" if pct is not None else ""
            lines.append(
                f"Est. input [{self.estimated_requests}/{n}, {self.heuristic_requests} heuristic] "
                f"{self.original_estimated_input} → {self.optimized_estimated_input}"
                f" + {self.continuation_estimated_input} recovery"
                f" · net saved {data['estimated_input_saved']}{change}"
            )
        else:
            lines.append("Est. input savings unavailable")
        observed = []
        for field, value in self.usage.model_dump(exclude_none=True).items():
            samples = self.usage_samples[field]
            label = field.removesuffix("_tokens").removeprefix("codex_rollout_")
            observed.append(f"{label}={value}" + (f" [{samples}/{n}]" if samples != n else ""))
        lines.append("Provider " + (" · ".join(observed) if observed else "usage unavailable"))
        if self.cache_samples:
            lines.append(
                f"Cache coverage [{self.cache_samples}/{n}] · non-cached input "
                f"{data['non_cached_input_tokens']}"
            )
        if self.byte_samples:
            lines.append(
                f"Bytes saved {data['bytes_saved']} · unknown tokenizer "
                f"{self.unknown_tokenizer_requests} · protected {self.cache_protected_items}"
            )
        if n:
            upstream = data["average_upstream_ms"]
            delay = f"{upstream:.2f}ms" if upstream is not None else "unavailable"
            lines.append(
                f"Mean optimization {data['average_optimization_ms']:.2f}ms · upstream {delay}"
            )
        if self.auth_mode == "api-key" and self.estimated_input_savings_usd is not None:
            lines.append(
                f"Est. input savings USD {self.estimated_input_savings_usd:f}"
                f" [{self.priced_requests}/{n}]"
            )
        return "\n".join(lines)
