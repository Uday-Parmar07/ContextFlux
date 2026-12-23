"""Deterministic shadow recommendations from an authenticated catalog snapshot."""

from typing import TYPE_CHECKING

from contextflux.routing.complexity import (
    EFFORTS,
    Assessment,
    Classifier,
    Effort,
    RuleClassifier,
    Task,
)
from contextflux.routing.policies import TIERS, Decision, Readiness, Reason, Stage, guard
from contextflux.routing.registry import ModelRegistry, Tier

if TYPE_CHECKING:
    from contextflux.routing.empirical import EvidencePolicy


def recommend(
    requested: str,
    task: Task,
    catalog: ModelRegistry | None,
    *,
    classifier: Classifier | None = None,
    stage: Stage = "independent",
    expired: bool = False,
    evidence: "EvidencePolicy | None" = None,
) -> Decision:
    """Return advisory evidence only. The catalog must be scoped by the caller."""
    assessment = (classifier or RuleClassifier()).classify(task)
    return select_assessed(
        requested, task, catalog, assessment, stage=stage, expired=expired, evidence=evidence
    )


def select_assessed(
    requested: str,
    task: Task,
    catalog: ModelRegistry | None,
    assessment: Assessment,
    *,
    stage: Stage = "independent",
    expired: bool = False,
    startup_tokens: int | None = None,
    gateway_guard: Reason | None = None,
    veto: Reason | None = None,
    cli_effort: Effort | None = None,
    evidence: "EvidencePolicy | None" = None,
) -> Decision:
    """Keep the CLI intent estimate separate from the full candidate capacity check."""
    if expired or not catalog or len(catalog) > 256:
        catalog = None
    current = catalog.get(requested) if catalog else None
    base = dict(
        classification_stage="pre_session" if startup_tokens is not None else "gateway",
        protections=task.protections,
        gateway_guard=gateway_guard,
        catalog_status="expired" if expired else "available" if catalog else "unavailable",
        category=assessment.category,
        confidence=assessment.confidence,
        requested_tier=current.tier if current else None,
    )
    minimum: Tier = "light" if assessment.category == "simple" else "standard"
    permitted = (
        TIERS[TIERS.index(minimum) : TIERS.index(current.tier)] if current and current.tier else ()
    )
    required = task.required | assessment.required
    needed = 2 * max(task.input_tokens, startup_tokens or 0) + task.output_reserve
    reasoning = {
        c
        for c in required
        if c.startswith("effort:") or c in ("reasoning_summary", "effort_updates")
    }
    initialization = required & {"codex_initialization", "responses_lite"}
    tools = required & {
        "tools",
        "parallel_tools",
        "tool_choice",
        "custom_tools",
        "tool_namespaces",
        "unified_exec",
        "shell",
        "shell_command",
        "apply_patch",
        "code_mode",
        "web_search",
        "tool_search",
    }
    # Continue the audit after vetoes. Never combine partial matches across candidates.
    compatible = []
    caps = windows = alternatives = lower = 0
    context_ok = init_ok = tools_ok = reasoning_ok = joint = 0
    for model in catalog or ():
        if (
            not current
            or model.inventory_only
            or model.provider != current.provider
            or model.model_id == requested
        ):
            continue
        alternatives += 1
        fits = model.context_window is not None and model.context_window >= needed
        context_ok += int(fits)
        init_ok += int(initialization <= model.capabilities)
        tools_match = (
            tools <= model.capabilities
            and "unknown_tool" not in task.protections
            and "invalid_tool_prefix" not in task.protections
        )
        reasoning_match = (
            reasoning <= model.capabilities and "invalid_effort_update" not in task.protections
        )
        tools_ok += int(tools_match)
        reasoning_ok += int(reasoning_match)
        capable = tools_match and reasoning_match and required <= model.capabilities
        joint += int(capable and fits)
        if model.tier not in permitted:
            continue
        lower += 1
        if not capable:
            caps += 1
        if not fits:
            windows += 1
        if capable and fits:
            compatible.append(model)

    blockers = [r for r in (veto, guard(task, assessment, stage)) if r]
    if startup_tokens is not None and "high_effort" in task.protections:
        blockers.append("reasoning_required")
    if not catalog:
        blockers.append("catalog_expired" if expired else "catalog_unavailable")
    elif not current:
        blockers.append("requested_unavailable")
    elif current.inventory_only:
        blockers.append("requested_inventory_only")
    elif not current.tier:
        blockers.append("unknown_tier")
    elif not permitted:
        blockers.append("no_lower_tier")
    elif not compatible:
        if caps:
            blockers.append("capability_mismatch")
        if windows:
            blockers.append("context_limit")
        if not lower:
            blockers.append("no_compatible_model")
    if (
        startup_tokens is not None
        and current
        and not (required & {"responses_lite", "effort_updates"} <= current.capabilities)
    ):
        blockers.append("native_protocol_mismatch")
    readiness = Readiness(
        catalog_valid=bool(catalog),
        requested_identified=bool(current),
        candidates=alternatives,
        lower_tier_candidates=lower,
        required_context=needed,
        context_matches=context_ok,
        initialization_matches=init_ok,
        tool_matches=tools_ok,
        reasoning_matches=reasoning_ok,
        joint_matches=joint,
        blockers=tuple(dict.fromkeys(blockers)),
        cli_effort=cli_effort,
        reasoning_effort=next((e for e in EFFORTS if "effort:" + e in reasoning), None),
    )
    counts = dict(
        capability_rejections=caps,
        context_rejections=windows,
        compatible=len(compatible),
        readiness=readiness,
    )
    if blockers:
        return Decision(**base, **counts, reason=blockers[0])
    if evidence:
        selected, reason, audit = evidence.choose(
            catalog, requested, compatible, task, assessment, readiness.reasoning_effort
        )
        if not selected:
            readiness = readiness.model_copy(update={"blockers": (reason,)})
            counts["readiness"] = readiness
        return Decision(
            **base,
            **counts,
            reason=reason,
            evidence=audit,
            recommended_model=selected.model_id if selected else None,
            recommended_tier=selected.tier if selected else None,
        )
    # Prefer a single tier step over the largest possible reduction.
    selected = min(compatible, key=lambda m: (-TIERS.index(m.tier), m.model_id))
    return Decision(
        **base,
        **counts,
        recommended_model=selected.model_id,
        recommended_tier=selected.tier,
        reason="simple_fit" if minimum == "light" else "routine_fit",
    )
