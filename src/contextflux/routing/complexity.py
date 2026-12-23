"""Bounded user-intent extraction and explainable task-complexity estimates."""

import re
from dataclasses import dataclass, field
from typing import Literal, Protocol, get_args

Category = Literal["simple", "routine", "complex", "clarify", "protected"]
Protection = Literal[
    "previous_response_id",
    "conversation",
    "prompt_cache_key",
    "prompt_cache_retention",
    "prompt_cache_options",
    "context_management",
    "prompt",
    "encrypted_content",
    "message_id",
    "reasoning_item",
    "tool_history",
    "other_item",
    "additional_tools",
    "configuration_update",
    "compaction_item",
    "item_reference",
    "agent_message",
    "admitted_user_input",
    "invalid_tool_prefix",
    "invalid_effort_update",
    "assistant_history",
    "other_role",
    "multiple_users",
    "developer_instructions",
    "system_instructions",
    "instructions",
    "service_tier",
    "access_programs",
    "unknown_input",
    "unknown_tool",
    "high_effort",
    "turn_state",
    "subagent",
    "parent_thread",
    "routing_hint",
    "session_cache_key",
    "environment_context",
    "agents_md",
    "startup_message_id",
]
Effort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent"]
EFFORTS = get_args(Effort)


@dataclass(frozen=True, slots=True)
class Task:
    """Ephemeral classifier input. Never use prompt text as a cache key or metric."""

    text: str = field(repr=False)
    input_tokens: int
    output_reserve: int = 2048
    required: frozenset[str] = frozenset({"text"})
    stateful: bool = False
    opaque: bool = False
    pinned: bool = False
    high_effort: bool = False
    protections: tuple[Protection, ...] = ()


@dataclass(frozen=True, slots=True)
class Assessment:
    category: Category
    confidence: float
    required: frozenset[str]


class Classifier(Protocol):
    def classify(self, task: Task) -> Assessment: ...


def extract_task(body: dict, input_tokens: int, *, protocol: str = "responses") -> Task:
    """Read user text only. Do not treat tool results or instructions as user intent."""
    required = {"text", protocol}
    if body.get("stream"):
        required.add("streaming")
    flags: set[Protection] = {
        k
        for k in (
            "previous_response_id",
            "conversation",
            "prompt_cache_key",
            "prompt_cache_retention",
            "prompt_cache_options",
            "context_management",
            "prompt",
            "encrypted_content",
        )
        if body.get(k) is not None
    }
    stateful = bool(flags)
    opaque = False
    pinned = bool(body.get("instructions"))
    if pinned:
        flags.add("instructions")
    # A named service tier, previous response, or provider-specific prompt cannot
    # be presumed portable to a different model.
    if body.get("service_tier") not in (None, "auto", "default"):
        pinned = True
        flags.add("service_tier")
    items = body.get("messages" if protocol == "chat" else "input")
    users = []
    if isinstance(items, str):
        users.append(items)
    elif isinstance(items, list) and len(items) <= 512:
        for item in items:
            if not isinstance(item, dict) or item.get("type", "message") != "message":
                stateful = True
                kind = item.get("type") if isinstance(item, dict) else None
                if kind == "reasoning":
                    flags.add("reasoning_item")
                elif kind in (
                    "additional_tools",
                    "configuration_update",
                    "item_reference",
                    "agent_message",
                ):
                    flags.add(kind)
                elif kind in ("compaction", "context_compaction", "compaction_trigger"):
                    flags.add("compaction_item")
                elif kind in (
                    "function_call",
                    "function_call_output",
                    "custom_tool_call",
                    "custom_tool_call_output",
                    "local_shell_call",
                    "tool_search_call",
                    "tool_search_output",
                    "web_search_call",
                    "image_generation_call",
                ):
                    flags.add("tool_history")
                else:
                    flags.add("other_item")
                continue
            if item.get("id") is not None:
                flags.add("message_id")
                stateful = True
            if item.get("encrypted_content") is not None:
                flags.add("encrypted_content")
                stateful = True
            if item.get("role") in ("system", "developer"):
                flags.add(
                    "system_instructions" if item["role"] == "system" else "developer_instructions"
                )
                pinned = True
                continue
            if item.get("role") != "user":
                stateful = True
                flags.add("assistant_history" if item.get("role") == "assistant" else "other_role")
                continue
            content = item.get("content")
            if (
                isinstance(content, list)
                and len(content) <= 32
                and all(
                    isinstance(v, dict)
                    and v.get("type") == "input_text"
                    and isinstance(v.get("text"), str)
                    for v in content
                )
            ):
                content = "\n".join(v["text"] for v in content)
            if not isinstance(content, str):
                opaque = True
            else:
                users.append(content)
    else:
        opaque = True
    if len(users) > 1:
        flags.add("multiple_users")
        stateful = True
    text = users[-1] if users else ""
    opaque |= len(text) > 8192
    if opaque:
        flags.add("unknown_input")
    # Never assume a caller-selected access program is portable across models.
    if body.get("access_programs") is not None:
        flags.add("access_programs")
        opaque = True
    tools = body.get("tools") or []
    if not isinstance(tools, list) or len(tools) > 128:
        flags.add("unknown_tool")
        opaque = True
    else:
        for tool in tools:
            kind = tool.get("type") if isinstance(tool, dict) else None
            if protocol == "responses" and isinstance(tool, dict):
                # Native Codex tools have model-specific protocols beyond generic calls.
                name = tool.get("name")
                if name in ("exec_command", "write_stdin"):
                    required.add("unified_exec")
                elif name in ("shell", "shell_command"):
                    required.add(name)
                elif name == "apply_patch":
                    required.add("apply_patch")
                elif name in ("exec", "wait"):
                    required.add("code_mode")
            if kind == "function":
                required.add("tools")
                if tool.get("strict") or (
                    isinstance(tool.get("function"), dict) and tool["function"].get("strict")
                ):
                    required.add("structured_output")
            elif kind == "custom":
                required.add("custom_tools")
            else:
                flags.add("unknown_tool")
                opaque = True
    if body.get("parallel_tool_calls"):
        required.add("parallel_tools")
    if body.get("tool_choice") not in (None, "auto", "none"):
        required.add("tool_choice")
    options = body.get("text") or {}
    if not isinstance(options, dict):
        opaque = True
    elif options.get("format") not in (None, {"type": "text"}) or body.get("response_format"):
        required.add("structured_output")
    if isinstance(options, dict) and options.get("verbosity"):
        required.add("verbosity")
    reasoning = body.get("reasoning") or {}
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    if not isinstance(reasoning, dict) or effort is not None and effort not in EFFORTS:
        opaque = True
    elif effort:
        required.add("effort:" + effort)
    if isinstance(reasoning, dict) and reasoning.get("summary"):
        required.add("reasoning_summary")
    reserve = next(
        (
            body[k]
            for k in ("max_output_tokens", "max_completion_tokens", "max_tokens")
            if body.get(k) is not None
        ),
        2048,
    )
    if type(reserve) is not int or reserve < 1:
        opaque, reserve = True, 2048
    if effort in EFFORTS[4:]:
        flags.add("high_effort")
    return Task(
        text[:8192],
        input_tokens,
        reserve,
        frozenset(required),
        stateful,
        opaque,
        pinned,
        effort in EFFORTS[4:],
        tuple(sorted(flags)),
    )


_RISK = re.compile(
    r"\b(?:production|prod|deploy\w*|migrat\w*|delete|drop|payment\w*|billing|medical|"
    r"legal|security|auth\w*|permissions?|secrets?|credentials?|password\w*|encryption|"
    r"destructive|rollback|irreversible|compliance|financial|safety|privacy|vulnerabilit\w*)\b"
)
_PIN = re.compile(
    r"\b(?:keep|preserve|stick with|stay on|use only|(?:do not|don['’]t|never) "
    r"(?:change|switch|replace))"
    r".{0,60}\b(?:models?|gpt[-\w.]*)\b|\b(?:model pin|same model|"
    r"(?:no|never|do not|don['’]t) downgrade|use gpt[-\w.]*)\b"
)
_HARD = re.compile(
    r"\b(?:algorithm\w*|architect\w*|distributed|multi[- ]?file|cross[- ]\w+|race condition|"
    r"concurren\w*|deadlock\w*|root cause|investigate|repository|codebase|refactor\w*|"
    r"trade[- ]?offs?|prove|proof|design|debug\w*|diagnos\w*|optimi[sz]\w*|"
    r"across|multiple|step[- ]by[- ]step|reason carefully|edge cases|recurrence)\b"
)
_FORMAT = re.compile(
    r"^(?:please )?(?:extract|format|reformat|sort|uppercase|lowercase|alphabetize|"
    r"convert|capitalize|list|return|repeat|echo|pretty[- ]?print)\b"
)
_CODE = re.compile(
    r"\b(?:function|class|method|loop|variable|python|javascript|sql|regex|"
    r"snippet|code|bug|typo|off[- ]by[- ]one|syntax|exception|tests?)\b"
)
_EXPLAIN = re.compile(r"^(?:please )?(?:explain|describe|what does|walk me through)\b")
_FIX = re.compile(r"^(?:please )?(?:fix|correct|repair|rename)\b")


def protected_intent(text: str) -> bool:
    """A future classifier cannot waive explicit model pins or high-risk intent."""
    normalized = " ".join(text[:8192].casefold().split())
    return bool(_PIN.search(normalized) or _RISK.search(normalized))


class RuleClassifier:
    """English high-precision rules. Confidence is ordinal evidence, not probability."""

    def classify(self, task: Task) -> Assessment:
        text = " ".join(task.text[:8192].casefold().split())
        caps = set(task.required)
        if _CODE.search(text):
            caps.add("coding")
        if re.search(r"\b(?:json|csv|xml|schema|yaml)\b", text):
            caps.add("structured_output")
        if re.search(r"\b(?:use (?:the )?tool|run|shell|terminal|execute)\b", text):
            caps.add("tools")

        def result(category: Category, score: float) -> Assessment:
            return Assessment(category, score, frozenset(caps))

        if task.stateful or protected_intent(text):
            return result("protected", 1.0)
        if task.opaque or len(task.text) > 8192 or not text:
            return result("clarify", 0.0)
        if task.high_effort or task.input_tokens > 16384 or _HARD.search(text):
            return result("complex", 0.95)
        if len(text) > 1024 or re.search(r"\b(?:and then|also|instead|unless|but|then)\b", text):
            return result("complex", 0.8)
        if re.search(r"\b(?:unclear|clarify|unspecified|not sure|whatever|somehow)\b", text):
            return result("clarify", 0.6)
        if _CODE.search(text) and _EXPLAIN.search(text) and len(text.split()) >= 4:
            return result("routine", 0.92)
        if _FIX.search(text) and re.search(
            r"\b(?:typo|off[- ]by[- ]one|syntax error|"
            r"missing comma|misspell\w*|variable)\b",
            text,
        ):
            caps.add("coding")
            return result("routine", 0.90)
        if (
            _FORMAT.search(text)
            and "coding" not in caps
            and (
                (":" in text and text.rsplit(":", 1)[-1].strip())
                or re.search(r"\bfrom ['\"].+['\"]", text)
                or re.fullmatch(r"(?:echo|repeat|uppercase|lowercase|return only) [\w.-]+", text)
            )
        ):
            return result("simple", 0.96)
        return result("clarify", 0.4)
