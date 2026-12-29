"""Request-local, content-free accounting for inference and optimization."""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from secrets import token_hex
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field, computed_field

from contextflux.integrations.catalog import CatalogDiagnostics
from contextflux.metrics.tokens import ProviderUsage
from contextflux.routing.policies import Decision
from contextflux.routing.registry import ModelMetadata


class ToolDiagnostics(BaseModel):
    """Transient, opt-in diagnostics. Labels come from the local parser only."""

    detection_performed: bool = False
    analysis_stage: Literal["not_run", "structural_probe", "optimizer"] = "not_run"
    json_candidate_count: int | None = None
    structural_probe_ms: float = 0
    received_tool_text_bytes: int = 0
    measured_tool_results: int = 0
    items: Counter[str] = Field(default_factory=Counter)
    representations: Counter[str] = Field(default_factory=Counter)
    block_types: Counter[str] = Field(default_factory=Counter)
    envelope_headers: Counter[str] = Field(default_factory=Counter)
    formats: Counter[str] = Field(default_factory=Counter)
    sizes: Counter[str] = Field(default_factory=Counter)
    payload_shapes: Counter[str] = Field(default_factory=Counter)
    payload_sizes: Counter[str] = Field(default_factory=Counter)
    candidate_sizes: Counter[str] = Field(default_factory=Counter)
    payload_completeness: Counter[str] = Field(default_factory=Counter)
    truncation: Counter[str] = Field(default_factory=Counter)
    decisions: Counter[str] = Field(default_factory=Counter)
    rejected: Counter[str] = Field(default_factory=Counter)
    thresholds: Counter[str] = Field(default_factory=Counter)

    def threshold(self, reason: str | None, replay: bool) -> None:
        label = "replay" if replay else "passed"
        if reason:
            known = {
                "below_threshold",
                "already_compact",
                "estimator_disagreement",
                "no_token_savings",
            }
            label = reason if reason in known else "rejected"
        self.thresholds[label] += 1


@dataclass(slots=True)
class RequestSize:
    """Size at the inbound HTTP boundary. Only a complete read gives an exact body size."""

    limit_bytes: int
    declared_bytes: int | None = None
    received_bytes: int = 0
    complete: bool = False
    rejection_stage: Literal["content_length", "body_read"] | None = None


class GatewayMetrics(BaseModel):
    request_size: RequestSize | None = None
    catalog: CatalogDiagnostics | None = None
    shadow: Decision | None = None
    routing_ms: float = 0
    tool_diagnostics: ToolDiagnostics | None = Field(default=None, exclude=True, repr=False)
    request_id: str = Field(default_factory=lambda: token_hex(16))
    session_id: str | None = None
    auth_mode: str | None = None
    provider: str | None = None
    stream_status: str | None = None
    optimization_eligible: bool | None = None
    skip_reason: str | None = None
    tokenization_ms: float = 0
    estimated_input_savings_usd: Decimal | None = None
    # Transport observations are independent of usage and model accounting.
    operation: str | None = None
    attempt: int = 0
    http_status: int | None = None
    upstream_status: int | None = None
    destination: str | None = None
    limit_signal: str | None = None
    content_type: str | None = None
    content_encoding: str | None = None
    http_version: str | None = None
    stream_requested: bool | None = None
    failure_stage: str | None = None
    validation_stage: str | None = None
    validation_category: str | None = None
    exception_class: str | None = None
    first_sse_event: bool = False
    premature_close: bool = False
    requested_model: str | None = None
    actual_model: str | None = None
    response_models: list[str | None] = Field(default_factory=list)
    original_estimated_input: int | None = None
    optimized_estimated_input: int | None = None
    estimate_basis: str | None = None
    confidence: str | None = None
    unknown_tokenizer: bool = False
    proxy_counts: dict[str, tuple[int, int]] = Field(default_factory=dict)
    original_bytes: int | None = None
    optimized_bytes: int | None = None
    cache_protected: int = 0
    cache_replayed: int = 0
    optimization_diagnostics: dict[str, str | int | bool] = Field(default_factory=dict)
    continuation_estimated_input: int = 0
    tool_overhead_estimate: int = 0
    strategies: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    calls: int = 0
    usages: list[ProviderUsage] = Field(default_factory=list)
    retrieval_calls: int = 0
    compression_ms: float = 0
    retrieval_ms: float = 0
    provider_ms: float = 0
    elapsed_ms: float = 0
    error: str | None = None
    estimated_cost_usd: Decimal | None = None
    started: float = Field(default_factory=perf_counter, exclude=True, repr=False)

    def fail_at(self, stage: str, exc: BaseException | None = None) -> None:
        """Keep the innermost classification without retaining exceptions or their text."""
        if self.failure_stage is None:
            self.failure_stage = stage
            if exc is not None:
                self.exception_class = type(exc).__name__

    @computed_field
    @property
    def effective_model(self) -> str | None:
        """Prefer provider acknowledgement, otherwise show the strict dispatch target."""
        return self.actual_model or (self.requested_model if self.calls else None)

    @computed_field
    @property
    def outcome(self) -> str:
        if self.error in ("cancelled", "disconnected", "response_cancelled"):
            return "cancelled"
        if self.error == "response_incomplete":
            return "incomplete"
        if self.error or self.http_status is None or not 200 <= self.http_status < 300:
            return "failed"
        if self.stream_requested and self.stream_status != "completed":
            return self.stream_status or "incomplete"
        return "completed"

    @computed_field
    @property
    def estimated_input_saved(self) -> int | None:
        """The initial optimized estimate already includes tool definitions."""
        if self.original_estimated_input is None or self.optimized_estimated_input is None:
            return None
        return (
            self.original_estimated_input
            - self.optimized_estimated_input
            - self.continuation_estimated_input
        )

    @computed_field
    @property
    def compression_ratio(self) -> float | None:
        saved = self.estimated_input_saved
        return (
            saved / self.original_estimated_input
            if self.original_estimated_input and saved is not None
            else None
        )

    def total(self, field: str) -> int | float | None:
        values = [getattr(v, field) for v in self.usages]
        if not values or len(values) != self.calls or None in values:
            return None
        return sum(values)

    @computed_field
    @property
    def input_tokens(self) -> int | None:
        return self.total("input_tokens")

    @computed_field
    @property
    def output_tokens(self) -> int | None:
        return self.total("output_tokens")

    @computed_field
    @property
    def total_tokens(self) -> int | None:
        """Do not infer totals when providers count additional token categories."""
        return self.total("total_tokens")

    def price(self, model: ModelMetadata) -> None:
        if self.auth_mode == "subscription":
            return
        a, b = self.total("input_tokens"), self.total("output_tokens")
        x, y = model.input_usd_per_million_tokens, model.output_usd_per_million_tokens
        if (
            self.auth_mode == "api-key"
            and not self.unknown_tokenizer
            and self.strategies
            and self.estimated_input_saved is not None
            and self.actual_model == self.requested_model == model.model_id
            and all(name == model.model_id for name in self.response_models)
            and x is not None
            and a is not None
            and b is not None
            and all(u.total_tokens in (None, u.input_tokens + u.output_tokens) for u in self.usages)
            and not any(u.cached_input_tokens or u.cache_write_input_tokens for u in self.usages)
        ):
            self.estimated_input_savings_usd = self.estimated_input_saved * x / 1_000_000
        if (
            None not in (a, b, x, y)
            and self.actual_model == model.model_id
            and all(name == model.model_id for name in self.response_models)
            and all(u.total_tokens in (None, u.input_tokens + u.output_tokens) for u in self.usages)
        ):
            self.estimated_cost_usd = (a * x + b * y) / 1_000_000

    def headers(self) -> dict[str, str]:
        """Stream headers can only describe work completed before the first event."""
        fields = {
            "original-estimate": self.original_estimated_input,
            "optimized-estimate": self.optimized_estimated_input,
            "estimate-basis": self.estimate_basis,
            "estimate-confidence": self.confidence,
            "tool-overhead": self.tool_overhead_estimate,
            "continuation-estimate": self.continuation_estimated_input,
            "input-tokens": self.total("input_tokens"),
            "output-tokens": self.total("output_tokens"),
            "total-tokens": self.total_tokens,
            "calls": self.calls,
            "retrievals": self.retrieval_calls,
            "strategies": ",".join(sorted(set(self.strategies))) or "none",
            "reasons": ",".join(sorted(set(self.reasons))) or "none",
            "compression-ms": round(self.compression_ms, 3),
            "retrieval-ms": round(self.retrieval_ms, 3),
            "provider-ms": round(self.provider_ms, 3),
            "estimated-usd": self.estimated_cost_usd,
        }
        if self.shadow:
            fields.update(
                {
                    "shadow-category": self.shadow.category,
                    "shadow-confidence": self.shadow.confidence,
                    "shadow-reason": self.shadow.reason,
                    "shadow-classification-stage": self.shadow.classification_stage,
                    "shadow-catalog": self.shadow.catalog_status,
                    "shadow-requested-tier": self.shadow.requested_tier or "unknown",
                    "shadow-recommended-tier": self.shadow.recommended_tier or "abstain",
                }
            )
        return {"x-contextflux-" + k: str(v) for k, v in fields.items() if v is not None}
