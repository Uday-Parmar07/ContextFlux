"""Shadow constraints are independent of classifier preferences and dispatch."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from contextflux.routing.complexity import (
    Assessment,
    Category,
    Effort,
    Protection,
    Task,
    protected_intent,
)
from contextflux.routing.registry import Tier

Reason = Literal[
    "interactive_session",
    "continuation",
    "stateful",
    "instructions_pinned",
    "unsupported",
    "protected",
    "needs_clarification",
    "complex_task",
    "low_confidence",
    "long_context",
    "catalog_unavailable",
    "catalog_expired",
    "task_mismatch",
    "model_mismatch",
    "cache_binding_unverified",
    "conversation_reference",
    "prior_history",
    "unrecognized_prefix",
    "task_message_id",
    "reasoning_required",
    "reasoning_conflict",
    "native_protocol_mismatch",
    "requested_unavailable",
    "requested_inventory_only",
    "unknown_tier",
    "no_lower_tier",
    "capability_mismatch",
    "context_limit",
    "no_compatible_model",
    "simple_fit",
    "routine_fit",
    "evaluation_error",
    "insufficient_evidence",
    "evidence_expired",
    "evidence_effort_mismatch",
    "evidence_task_mismatch",
    "evidence_failure",
    "incomplete_coverage",
    "quality_risk",
    "no_demonstrated_benefit",
    "uncertain_benefit",
    "empirical_advantage",
]
Objective = Literal["token-efficiency", "latency", "quality-preservation"]


class EvidenceAudit(BaseModel):
    """Numerical comparison only. No model IDs, prompts or provenance paths."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    objective: Objective
    category: Literal["extraction", "formatting", "explanation", "debugging"] | None
    age_seconds: int = Field(ge=0)
    pairs: int = Field(default=0, ge=0, le=4)
    measured_pairs: int = Field(default=0, ge=0, le=4)
    wins: int = Field(default=0, ge=0, le=4)
    relative_reduction: float | None = None
    accuracy_gain: float | None = Field(default=None, ge=-1, le=1)


Stage = Literal["independent", "interactive", "continuation"]
EvaluationStage = Literal["pre_session", "gateway"]
CatalogStatus = Literal["unavailable", "available", "expired"]
TIERS: tuple[Tier, ...] = ("light", "standard", "advanced")


class Readiness(BaseModel):
    """Counts across same-provider alternatives. Individual matches may be different models."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    catalog_valid: bool
    requested_identified: bool
    candidates: int
    lower_tier_candidates: int
    required_context: int
    context_matches: int
    initialization_matches: int
    tool_matches: int
    reasoning_matches: int
    joint_matches: int
    reasoning_effort: Effort | None = None
    cli_effort: Effort | None = None
    blockers: tuple[Reason, ...]
    switching_enabled: Literal[False] = False


class Decision(BaseModel):
    """A counterfactual observation. Never used to construct a provider request."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    category: Category
    stage: EvaluationStage = "gateway"
    classification_stage: EvaluationStage = "gateway"
    catalog_status: CatalogStatus = "unavailable"
    protections: tuple[Protection, ...] = ()
    gateway_guard: Reason | None = None
    readiness: Readiness | None = None
    evidence: EvidenceAudit | None = None
    confidence: float = Field(ge=0, le=1)
    requested_tier: Tier | None = None
    recommended_tier: Tier | None = None
    recommended_model: str | None = Field(default=None, repr=False, exclude=True)
    reason: Reason
    capability_rejections: int = 0
    context_rejections: int = 0
    compatible: int = 0

    @property
    def abstained(self) -> bool:
        return self.recommended_tier is None


def guard(task: Task, assessment: Assessment, stage: Stage) -> Reason | None:
    """Enforce hard state, reasoning and context constraints even for injected classifiers."""
    if stage == "interactive":
        return "interactive_session"
    if stage == "continuation":
        return "continuation"
    if task.stateful:
        return "stateful"
    if task.pinned:
        return "instructions_pinned"
    if task.opaque or len(task.text) > 8192 or not task.text.strip():
        return "unsupported"
    if task.input_tokens <= 0 or task.input_tokens > 8192 or not 1 <= task.output_reserve <= 4096:
        return "long_context"
    if task.high_effort or assessment.category == "complex":
        return "complex_task"
    if assessment.category == "protected" or protected_intent(task.text):
        return "protected"
    if assessment.category == "clarify":
        return "needs_clarification"
    if assessment.confidence < 0.90:
        return "low_confidence"
    return None
