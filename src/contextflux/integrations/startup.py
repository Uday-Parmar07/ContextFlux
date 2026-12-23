"""Bind an independent CLI assessment to one hypothetical fresh Codex initialization."""

import hashlib
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import UUID

from contextflux.integrations.codex import IndependentExec
from contextflux.routing.complexity import (
    EFFORTS,
    Assessment,
    Classifier,
    Effort,
    Protection,
    RuleClassifier,
    Task,
    extract_task,
)
from contextflux.routing.policies import Decision, Reason, guard
from contextflux.routing.registry import ModelRegistry
from contextflux.routing.selection import select_assessed

if TYPE_CHECKING:
    from contextflux.routing.empirical import EvidencePolicy


@dataclass(frozen=True, slots=True, repr=False)
class PreSession:
    """Wrapper-local only. The report is the sole serializable observation."""

    report: Decision
    assessment: Assessment
    model: str | None
    effort: Effort | None
    prompt_bytes: int
    key: bytes
    digest: bytes
    evidence: "EvidencePolicy | None" = None

    def matches(self, text: str) -> bool:
        return secrets.compare_digest(
            self.digest, hashlib.blake2b(text.encode(), key=self.key).digest()
        )


def classify_exec(invocation: IndependentExec, classifier: Classifier | None = None) -> PreSession:
    """No provider/account is yet bound. Do not consult disk or infer native defaults."""
    key = secrets.token_bytes(32)
    prompt = invocation.prompt.encode(errors="surrogatepass")
    # UTF-8 length is a conservative size guard only, never a provider token count.
    task = Task(invocation.prompt, len(prompt))
    try:
        assessment = (classifier or RuleClassifier()).classify(task)
        report = Decision(
            category=assessment.category,
            confidence=assessment.confidence,
            stage="pre_session",
            classification_stage="pre_session",
            reason=guard(task, assessment, "independent") or "catalog_unavailable",
        )
    except Exception:
        assessment = Assessment("protected", 0, frozenset())
        report = Decision(
            category="protected",
            confidence=0,
            stage="pre_session",
            classification_stage="pre_session",
            reason="evaluation_error",
        )
    return PreSession(
        report,
        assessment,
        invocation.model,
        invocation.effort,
        len(prompt),
        key,
        hashlib.blake2b(prompt, key=key).digest(),
    )


def _blocks(item: dict) -> list[str]:
    content = item.get("content")
    if isinstance(content, str):
        return [content]
    if (
        isinstance(content, list)
        and 0 < len(content) <= 32
        and all(
            isinstance(b, dict) and b.get("type") == "input_text" and isinstance(b.get("text"), str)
            for b in content
        )
    ):
        return [b["text"] for b in content]
    return []


def _prefix(items: list, flags: set[Protection]) -> bool:
    """Recognize only leading text instructions and native world-state fragments."""
    for item in items:
        if not isinstance(item, dict) or item.get("type", "message") != "message":
            return False
        blocks = _blocks(item)
        if not blocks or item.get("encrypted_content") is not None:
            return False
        if item.get("id") is not None:
            if not isinstance(item["id"], str) or not item["id"].startswith("msg_"):
                return False
            flags.add("startup_message_id")
        if item.get("role") == "developer":
            continue
        if item.get("role") != "user":
            return False
        for block in blocks:
            text = block.strip()
            if text.startswith("<environment_context>") and text.endswith("</environment_context>"):
                flags.add("environment_context")
            elif (
                text.startswith("# AGENTS.md instructions")
                and "\n<INSTRUCTIONS>\n" in text
                and text.endswith("</INSTRUCTIONS>")
            ):
                flags.add("agents_md")
            else:
                return False
    return True


def _native_id(value: object, prefix: str, *, version: int | None = None) -> bool:
    """Codex ResponseItemId::with_suffix serializes canonical UUIDs."""
    if not isinstance(value, str) or not value.startswith(prefix):
        return False
    suffix = value[len(prefix) :]
    try:
        parsed = UUID(suffix)
    except ValueError:
        return False
    return str(parsed) == suffix and parsed.version in ((version,) if version else (4, 7))


def _lite_tools(item: dict) -> set[str] | None:
    """Inspect the first developer AdditionalTools item, without modifying tool schemas."""
    if (
        set(item) != {"type", "id", "role", "tools"}
        or item["role"] != "developer"
        or not _native_id(item["id"], "at_", version=5)
    ):
        return None
    tools = item["tools"]
    if not isinstance(tools, list) or not 1 <= len(tools) <= 128:
        return None
    required = {"responses_lite"}
    flat = []
    seen = set()
    for group in tools:
        if not isinstance(group, dict):
            return None
        kind = group.get("type")
        if kind == "tool_search":
            if (
                set(group) != {"type", "execution", "description", "parameters"}
                or not isinstance(group["description"], str)
                or group["execution"] != "client"
                or not isinstance(group["parameters"], dict)
            ):
                return None
            required.add("tool_search")
            continue
        if kind == "web_search":
            if set(group) - {
                "type",
                "external_web_access",
                "indexed_web_access",
                "filters",
                "user_location",
                "search_context_size",
                "search_content_types",
            }:
                return None
            required.add("web_search")
            continue
        if (
            kind != "namespace"
            or set(group) != {"type", "name", "description", "tools"}
            or not isinstance(group.get("name"), str)
            or not group["name"]
            or group["name"] in seen
            or not isinstance(group.get("description"), str)
            or not isinstance(group.get("tools"), list)
            or not group["tools"]
            or len(flat) + len(group["tools"]) > 128
        ):
            return None
        seen.add(group["name"])
        required.add("tool_namespaces")
        names = set()
        for tool in group["tools"]:
            if not isinstance(tool, dict):
                return None
            name = tool.get("name")
            if (
                not isinstance(name, str)
                or not name
                or name in names
                or not isinstance(tool.get("description"), str)
            ):
                return None
            names.add(name)
            common = {"name", "type", "description", "defer_loading"}
            if "defer_loading" in tool and type(tool["defer_loading"]) is not bool:
                return None
            if tool.get("type") == "function":
                if (
                    set(tool) - common - {"parameters", "strict"}
                    or not isinstance(tool.get("parameters"), dict)
                    or type(tool.get("strict")) is not bool
                ):
                    return None
            elif tool.get("type") == "custom":
                fmt = tool.get("format")
                if (
                    set(tool) - common - {"format"}
                    or not isinstance(fmt, dict)
                    or set(fmt) != {"type", "syntax", "definition"}
                    or not all(
                        isinstance(fmt.get(k), str) for k in ("type", "syntax", "definition")
                    )
                ):
                    return None
            else:
                return None
            flat.append(tool)
    return required | set(extract_task({"input": "", "tools": flat}, 1).required)


def _startup_items(
    body: dict, wire: Task, flags: set[Protection], required: set[str]
) -> Reason | None:
    """Only a leading tool declaration and a single trailing effort update can qualify."""
    items = body.get("input")
    if isinstance(items, str):
        return None
    if not isinstance(items, list) or not 0 < len(items) <= 512:
        return "unsupported"
    if "additional_tools" in flags:
        if (
            items[0].get("type") != "additional_tools"
            or body.get("tools") is not None
            or sum(i.get("type") == "additional_tools" for i in items) != 1
        ):
            flags.add("invalid_tool_prefix")
            return "unrecognized_prefix"
        caps = _lite_tools(items[0])
        if not caps:
            flags.add("invalid_tool_prefix")
            return "unrecognized_prefix"
        required.update(caps)
        items = items[1:]
    if "configuration_update" in flags:
        update = items[-1]
        reasoning = update.get("reasoning")
        if (
            update.get("type") != "configuration_update"
            or set(update) != {"type", "reasoning"}
            or not isinstance(reasoning, dict)
            or set(reasoning) != {"effort"}
            or reasoning["effort"] not in EFFORTS
            or sum(i.get("type") == "configuration_update" for i in items) != 1
        ):
            flags.add("invalid_effort_update")
            return "unrecognized_prefix"
        effort = reasoning["effort"]
        if any(k.startswith("effort:") and k != "effort:" + effort for k in wire.required):
            flags.add("invalid_effort_update")
            return "reasoning_conflict"
        required.update({"effort_updates", "effort:" + effort})
        if effort in EFFORTS[4:]:
            flags.add("high_effort")
        items = items[:-1]
    if not items or not _prefix(items[:-1], flags) or items[-1].get("role") != "user":
        return "unrecognized_prefix"
    last = items[-1]
    if last.get("id") is not None:
        if not _native_id(last["id"], "msg_input_"):
            return "task_message_id"
        flags.add("admitted_user_input")
    if len(_blocks(last)) != 1:
        return "unsupported"
    return None


def _check_start(
    pre: PreSession,
    body: dict,
    headers: Mapping[str, str],
    wire: Task,
    flags: set[Protection],
    required: set[str],
) -> Reason | None:
    """Never infer a new session from a text marker alone or accept prior turns."""
    if pre.report.reason == "evaluation_error":
        return "evaluation_error"
    if pre.model is not None and body.get("model") != pre.model:
        return "model_mismatch"
    if flags & {"previous_response_id", "conversation", "prompt", "context_management"}:
        return "conversation_reference"
    if flags & {
        "reasoning_item",
        "tool_history",
        "assistant_history",
        "encrypted_content",
        "compaction_item",
        "item_reference",
        "agent_message",
    }:
        return "prior_history"
    if flags & {"other_item", "other_role"}:
        return "unrecognized_prefix"
    if flags & {"system_instructions", "instructions", "service_tier"}:
        return "instructions_pinned"
    if flags & {"prompt_cache_retention", "prompt_cache_options"}:
        return "cache_binding_unverified"
    if reason := _startup_items(body, wire, flags, required):
        return reason
    if pre.effort and "effort:" + pre.effort not in required:
        flags.add("invalid_effort_update")
        return "reasoning_conflict"
    if "prompt_cache_key" in flags:
        sessions = {headers[k] for k in ("session-id", "session_id") if headers.get(k)}
        if len(sessions) != 1 or body["prompt_cache_key"] != next(iter(sessions)):
            return "cache_binding_unverified"
        flags.add("session_cache_key")
    if wire.opaque or body.get("access_programs") is not None:
        return "unsupported"
    # Any future kind of state or pin is ineligible until explicitly reviewed.
    if (wire.stateful or wire.pinned) and set(wire.protections) - {
        "prompt_cache_key",
        "message_id",
        "multiple_users",
        "developer_instructions",
        "configuration_update",
        "additional_tools",
        "high_effort",
    }:
        return "stateful"
    if not pre.matches(wire.text):
        return "task_mismatch"
    if "high_effort" in flags:
        return "reasoning_required"
    if wire.input_tokens <= 0:
        return "long_context"
    return None


def evaluate_start(
    pre: PreSession,
    body: dict,
    headers: Mapping[str, str],
    wire: Task,
    catalog: ModelRegistry | None,
    *,
    expired: bool = False,
) -> Decision:
    """Simulate a new launch only. The active wire task keeps every original guard."""
    flags = set(wire.protections)
    required = set(wire.required)
    veto = _check_start(pre, body, headers, wire, flags, required)
    if flags & {"developer_instructions", "agents_md"}:
        # Requires explicit operator evidence of compatible fresh initialization.
        required = required | {"codex_initialization"}
    hypothetical = Task(
        wire.text,
        pre.prompt_bytes,
        output_reserve=wire.output_reserve,
        required=frozenset(required),
        protections=tuple(sorted(flags)),
    )
    return select_assessed(
        body["model"],
        hypothetical,
        catalog,
        pre.assessment,
        startup_tokens=wire.input_tokens,
        expired=expired,
        gateway_guard=guard(wire, pre.assessment, "independent"),
        veto=veto,
        cli_effort=pre.effort,
        evidence=pre.evidence,
    )
