"""Conservative, per-session lossless optimization for fresh Claude tool results."""

import hashlib
import json
import re
import secrets
import threading
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

from contextflux.compressors.json_codec import minify_json
from contextflux.providers.base import decode

_FORMAT_SENSITIVE = re.compile(
    r"\b(?:verbatim|exact(?:ly)?|literal|line numbers?|formatting|whitespace|"
    r"preserve (?:all )?spaces|trailing newlines?|indent(?:ation)?|raw (?:text|output)|"
    r"byte[ -]for[ -]byte|trailing spaces?|source locations?|"
    r"diff(?:erence)?)\b",
    re.IGNORECASE,
)
# Only disambiguate numerical objectives. Other uses of "exact" remain protected.
_NUMERIC_OBJECTIVE = re.compile(
    r"\bexact (?:sum|count|total|average)\b|\b(?:numerical|arithmetic) difference\b|"
    r"\bdifference between (?:the |two )?(?:totals|counts|sums|numbers)\b|"
    r"\b(?:answer|reply|respond|return) (?:with )?exactly (?:one|a single) (?:number|integer)\b",
    re.IGNORECASE,
)
_MAX_LINEAGES = 8
_MIN_BYTES = 16
_MAX_SESSIONS = 32
_MAX_DECISIONS = 4096


@dataclass
class _State:
    messages: tuple[bytes, ...] = ()
    lane: bytes = b""
    envelope: dict[str, bytes] = field(default_factory=dict)
    forwarded: tuple[bytes, ...] = ()
    decisions: set[bytes] = field(default_factory=set)


@dataclass
class _Session:
    histories: list[_State] = field(default_factory=list)
    seen_ids: set[bytes] = field(default_factory=set)
    saturated: bool = False


_ENVELOPE_FIELDS = frozenset(
    {
        "model",
        "system",
        "tools",
        "tool_choice",
        "thinking",
        "metadata",
        "cache_control",
        "context_management",
        "output_config",
        "container",
        "mcp_servers",
    }
)


def _envelope(salt: bytes, body: dict) -> dict[str, bytes]:
    """Hash recognized fields independently. Group opaque extensions under one fixed label."""
    parts = {k: _digest(salt, v) for k, v in body.items() if k in _ENVELOPE_FIELDS}
    other = {
        k: v
        for k, v in body.items()
        if k not in _ENVELOPE_FIELDS and k not in {"messages", "stream", "max_tokens"}
    }
    if other:
        parts["other"] = _digest(salt, other)
    return parts


def request_class(headers: Mapping[str, str]) -> str:
    value = headers.get("x-claude-code-request-class")
    if "x-claude-code-compaction" in headers:
        return "compaction"
    if value in {"main", "subagent", "workflow", "auxiliary", "compaction"}:
        return value
    return "unknown" if value is not None else "unhinted"


@dataclass(frozen=True)
class Optimization:
    """A verified wire candidate plus content-free decision counts."""

    wire: bytes
    eligible: int
    optimized: int
    replayed: int
    protected: int
    skip_reason: str
    latency_ms: float
    diagnostics: dict[str, str | int | bool] = field(default_factory=dict)


def _values(text: str, offset: int):
    """Yield immediate raw child spans from a JSON object or array."""
    decoder = json.JSONDecoder(parse_int=str, parse_float=str)
    container = text[offset]
    end_container = "}" if container == "{" else "]"
    offset += 1
    index = 0
    while True:
        while text[offset] in " \t\r\n,":
            offset += 1
        if text[offset] == end_container:
            return
        if container == "{":
            key_start = offset
            _, key_end = decoder.raw_decode(text, offset)
            key = json.loads(text[key_start:key_end])
            offset = key_end
            while text[offset] in " \t\r\n":
                offset += 1
            if text[offset] != ":":
                raise ValueError
            offset += 1
            while text[offset] in " \t\r\n":
                offset += 1
        else:
            key = index
            index += 1
        _, end = decoder.raw_decode(text, offset)
        yield key, offset, end
        offset = end
        while text[offset] in " \t\r\n":
            offset += 1
        if text[offset] == ",":
            offset += 1
            continue
        if text[offset] == end_container:
            return
        raise ValueError


def _content_span(text: str, message_index: int, block_index: int | None) -> tuple[int, int]:
    messages = next(
        start
        for key, start, _end in _values(text, len(text) - len(text.lstrip()))
        if key == "messages"
    )
    message_pos, _ = next(
        (start, end) for key, start, end in _values(text, messages) if key == message_index
    )
    content_pos, content_end = next(
        (start, end) for key, start, end in _values(text, message_pos) if key == "content"
    )
    if block_index is None:
        return content_pos, content_end
    block_pos, _ = next(
        (start, end) for key, start, end in _values(text, content_pos) if key == block_index
    )
    value_pos, value_end = next(
        (start, end) for key, start, end in _values(text, block_pos) if key == "content"
    )
    if text[value_pos] == '"':
        return value_pos, value_end
    block_text_pos, block_text_end = next(
        (start, end) for key, start, end in _values(text, value_pos) if key == 0
    )
    return next((start, end) for key, start, end in _values(text, block_text_pos) if key == "text")


def _message_text(message: dict) -> str | None:
    """Only inspect user text blocks. Tool results and model content are excluded."""
    content = message.get("content")
    if isinstance(content, str):
        return content if len(content) <= 65536 else None
    if isinstance(content, list):
        parts = []
        total = 0
        for block in content:
            if not isinstance(block, dict) or block.get("type") == "tool_result":
                continue
            value = block.get("text")
            if isinstance(value, str):
                total += len(value)
                if total > 65536:
                    return None
                parts.append(value)
        return "\n".join(parts)
    return ""


def _format_sensitive(messages: list[dict]) -> bool:
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        value = _message_text(message)
        if value is None or _FORMAT_SENSITIVE.search(_NUMERIC_OBJECTIVE.sub(" ", value)):
            return True
    return False


def _tool_pairs(messages: list[dict]) -> tuple[set[str], set[str]]:
    calls: set[str] = set()
    results: set[str] = set()
    duplicate = False
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), list):
            continue
        for block in message["content"]:
            if not isinstance(block, dict):
                continue
            identifier = block.get("id")
            if block.get("type") == "tool_use" and isinstance(identifier, str):
                if identifier in calls:
                    duplicate = True
                calls.add(identifier)
            elif block.get("type") == "tool_result":
                identifier = block.get("tool_use_id")
                if isinstance(identifier, str):
                    if identifier in results:
                        duplicate = True
                    results.add(identifier)
    return (set(), set()) if duplicate else (calls, results)


def _candidate(block: dict) -> tuple[str | None, int | None, str]:
    """Accept one complete JSON text with no per-block cache or error marker."""
    if block.get("type") != "tool_result":
        return None, None, "not_tool_result"
    if "cache_control" in block:
        return None, None, "explicit_cache_protection"
    if block.get("is_error", False) is not False:
        return None, None, "tool_error"
    if not set(block).issubset({"type", "tool_use_id", "content", "is_error", "cache_control"}):
        return None, None, "integrity_or_unknown_fields"
    if not isinstance(block.get("tool_use_id"), str) or not block["tool_use_id"]:
        return None, None, "integrity_or_unknown_fields"
    content = block.get("content")
    index = None
    if isinstance(content, str):
        text = content
    elif isinstance(content, list) and len(content) == 1:
        part = content[0]
        if (
            not isinstance(part, dict)
            or part.get("type") != "text"
            or set(part) != {"type", "text"}
            or not isinstance(part.get("text"), str)
        ):
            return None, None, "mixed_or_unsupported_output"
        text, index = part["text"], 0
    else:
        return None, None, "mixed_or_unsupported_output"
    try:
        compact = minify_json(text)
    except (ValueError, RecursionError, UnicodeError):
        return None, None, "invalid_or_ambiguous_json"
    saved = len(text.encode("utf-8")) - len(compact.encode("utf-8"))
    return (
        (compact, index, "eligible_json")
        if saved >= _MIN_BYTES
        else (None, None, "below_threshold")
    )


def _cache_controls(value: object) -> int:
    """Count serialized cache-control markers without retaining values or traversing unboundedly."""
    pending = [value]
    nodes = controls = 0
    while pending and nodes < 100_000:
        current = pending.pop()
        nodes += 1
        if isinstance(current, dict):
            controls += int("cache_control" in current)
            pending.extend(current.values())
        elif isinstance(current, list):
            pending.extend(current)
    return controls + int(bool(pending))  # Unscanned content is protected.


def _digest(salt: bytes, value: object) -> bytes:
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.blake2b(raw, key=salt, digest_size=24).digest()


class ClaudePrefixTracker:
    """Remember keyed content decisions and message-prefix digests in process memory."""

    def __init__(self) -> None:
        self._salt = secrets.token_bytes(32)
        self._state: dict[bytes, _Session] = {}
        self._lock = threading.RLock()

    def optimize(
        self,
        wire: bytes,
        body: dict,
        session_header: str | None,
        *,
        headers: Mapping[str, str] | None = None,
        query: bytes = b"",
    ) -> Optimization:
        """Transform only appended tool results and replay established decisions."""
        from time import perf_counter_ns

        started = perf_counter_ns()
        headers = headers or {}
        hint = request_class(headers)

        def abstain(reason: str) -> Optimization:
            return Optimization(
                wire,
                0,
                0,
                0,
                0,
                reason,
                (perf_counter_ns() - started) / 1e6,
                {"continuation": "unrecognized_continuation", "request_class": hint},
            )

        if not isinstance(session_header, str) or not session_header:
            return abstain("missing_session_identity")
        agent = headers.get("x-claude-code-agent-id")
        agent_type = headers.get("x-claude-code-agent-type")
        parent = headers.get("x-claude-code-parent-agent-id")
        lane = _digest(self._salt, (hint, agent, agent_type, parent))
        messages = body.get("messages")
        if (
            not isinstance(messages, list)
            or not messages
            or not all(isinstance(m, dict) for m in messages)
        ):
            return abstain("mixed_or_unsupported_output")
        scope = _digest(self._salt, ("session", session_header))
        try:
            encoded_messages = tuple(_digest(self._salt, item) for item in messages)
            envelope = _envelope(self._salt, body)
            for name in ("anthropic-beta", "anthropic-version"):
                if name in headers:
                    envelope[name] = _digest(self._salt, headers[name])
            if query:
                envelope["query"] = _digest(self._salt, query.hex())
            calls, results = _tool_pairs(messages)
            text = wire.decode("utf-8")
        except (ValueError, TypeError, UnicodeError, RecursionError):
            return abstain("safety_rejection")

        with self._lock:
            if scope not in self._state and len(self._state) >= _MAX_SESSIONS:
                return abstain("session_capacity")
            session = self._state.setdefault(scope, _Session())
            tool_results: list[tuple[int, int, dict]] = []
            mixed_result_positions: set[tuple[int, int]] = set()
            for message_index, message in enumerate(messages):
                blocks = message.get("content")
                if message.get("role") != "user" or not isinstance(blocks, list):
                    continue
                has_result = any(
                    isinstance(block, dict) and block.get("type") == "tool_result"
                    for block in blocks
                )
                mixed = has_result and any(
                    not isinstance(block, dict) or block.get("type") != "tool_result"
                    for block in blocks
                )
                for block_index, block in enumerate(blocks):
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        tool_results.append((message_index, block_index, block))
                        if mixed:
                            mixed_result_positions.add((message_index, block_index))

            observed_ids = {
                _digest(self._salt, ident)
                for _, _, b in tool_results
                if isinstance(ident := b.get("tool_use_id"), str)
            }
            already_seen = session.seen_ids
            if len(observed_ids | already_seen) > _MAX_DECISIONS:
                session.saturated = True
            elif not session.saturated:
                session.seen_ids = observed_ids | already_seen
            if (
                hint in {"auxiliary", "compaction", "unknown"}
                or "x-claude-code-context-compacted" in headers
            ):
                return abstain("request_class_protection")
            if (hint == "subagent" or parent) and not agent:
                return abstain("missing_agent_identity")
            peers = [h for h in session.histories if h.lane == lane]
            matches = [h for h in peers if encoded_messages[: len(h.messages)] == h.messages]
            compatible = [h for h in matches if h.envelope == envelope]
            if len(compatible) > 1 or (not compatible and len(matches) > 1):
                return abstain("ambiguous_lineage")
            matched = next(iter(compatible or matches), None)
            # A changed envelope can replay a proven history, but starts its own baseline.
            new_lineage = not compatible
            if new_lineage and len(session.histories) >= _MAX_LINEAGES:
                return abstain("lineage_capacity")
            if new_lineage and any(
                h.messages[: len(encoded_messages)] == encoded_messages and h.envelope == envelope
                for h in peers
            ):
                return abstain("unrecognized_continuation")
            reference = matched or next((h for h in peers if h.envelope == envelope), None)
            if reference is None and peers:
                reference = peers[-1]
            previous = reference.envelope if reference else {}
            changed = sorted(
                k
                for k in previous.keys() | envelope.keys()
                if reference and previous.get(k) != envelope.get(k)
            )
            state = matched or _State(lane=lane)
            old = state.messages
            message_exact = bool(matched and encoded_messages == old)
            message_extension = bool(matched and len(encoded_messages) > len(old))
            if matched is None:
                continuation = "unrecognized_continuation" if peers else "initial_baseline"
            elif new_lineage:
                continuation = "changed_request_envelope"
            elif message_exact:
                continuation = "exact_retry"
            else:
                continuation = "verified_continuation"
            appended_start = len(old) if message_extension else None
            fresh_start = len(old) if continuation == "verified_continuation" else None
            replay_allowed = matched is not None
            format_sensitive = _format_sensitive(messages)
            replacements = []
            categories: Counter[str] = Counter()
            protected_count = 0
            fresh_eligible_count = 0
            fresh_count = sum(
                1
                for message_index, _block_index, _block in tool_results
                if appended_start is not None and message_index >= appended_start
            )
            historical_count = len(tool_results) - fresh_count if replay_allowed else 0
            # A breakpoint on a later block also covers earlier blocks in the same result turn.
            final_blocks = messages[-1].get("content")
            last_breakpoint = -1
            if isinstance(final_blocks, list):
                last_breakpoint = max(
                    (i for i, b in enumerate(final_blocks) if _cache_controls(b)), default=-1
                )
            previous_turn = messages[-2] if len(messages) >= 2 else {}
            previous_content = previous_turn.get("content")
            preceding_calls = (
                {
                    call["id"]
                    for call in previous_content
                    if isinstance(call, dict)
                    and call.get("type") == "tool_use"
                    and isinstance(call.get("id"), str)
                }
                if previous_turn.get("role") == "assistant" and isinstance(previous_content, list)
                else set()
            )
            for message_index, block_index, block in tool_results:
                if (message_index, block_index) in mixed_result_positions:
                    categories["mixed_or_unsupported_output"] += 1
                    protected_count += 1
                    continue
                compact, _, category = _candidate(block)
                categories[category] += 1
                identifier = block.get("tool_use_id")
                if not isinstance(identifier, str):
                    categories["unmatched_tool_use_id"] += 1
                    protected_count += 1
                    continue
                result_id = _digest(self._salt, identifier)
                if identifier not in calls or identifier not in results:
                    categories["unmatched_tool_use_id"] += 1
                    protected_count += 1
                    continue
                if compact is None:
                    protected_count += 1
                    continue
                key = _digest(self._salt, (identifier, block))
                is_fresh = (
                    fresh_start is not None
                    and message_index == len(messages) - 1
                    and message_index >= fresh_start
                    and result_id not in already_seen
                    and not session.saturated
                    and "cache_control" not in body
                    and set(messages[message_index]) == {"role", "content"}
                    and block_index > last_breakpoint
                    and identifier in preceding_calls
                )
                # Reapply an accepted representation on a verified continuation so
                # upstream sees the same historical bytes it saw on the first turn.
                # This does not change the upstream prefix; it reproduces it.
                if key in state.decisions and replay_allowed and message_index < len(old):
                    replacements.append((message_index, block_index, key, compact, True))
                elif (
                    is_fresh
                    and not format_sensitive
                    and len(state.decisions) + len(replacements) < _MAX_DECISIONS
                ):
                    fresh_eligible_count += 1
                    replacements.append((message_index, block_index, key, compact, False))
                else:
                    categories["historical_or_unverified"] += 1
                    protected_count += 1

            candidate_body = (
                json.loads(json.dumps(body, ensure_ascii=False)) if replacements else body
            )
            for message_index, block_index, _key, compact, _replay in replacements:
                block = candidate_body["messages"][message_index]["content"][block_index]
                if isinstance(block["content"], str):
                    block["content"] = compact
                else:
                    block["content"][0]["text"] = compact

            candidate_wire = wire
            if replacements:
                pieces = []
                cursor = 0
                for message_index, block_index, _key, compact, _replay in replacements:
                    start, end = _content_span(text, message_index, block_index)
                    pieces.extend((text[cursor:start], json.dumps(compact, ensure_ascii=False)))
                    cursor = end
                pieces.append(text[cursor:])
                candidate_wire = "".join(pieces).encode("utf-8")
                try:
                    if decode(candidate_wire) != candidate_body or len(candidate_wire) >= len(wire):
                        raise ValueError
                except (ValueError, UnicodeError, RecursionError):
                    candidate_wire = wire
                    replacements = []

            forwarded = list(encoded_messages)
            for i in {row[0] for row in replacements}:
                forwarded[i] = _digest(self._salt, candidate_body["messages"][i])
            if matched and tuple(forwarded[: len(old)]) != matched.forwarded:
                return abstain("prefix_replay_unverified")
            if new_lineage:
                state = _State(lane=lane, decisions=state.decisions.copy())
                session.histories.append(state)
            for _message, _block, key, _compact, replay in replacements:
                if not replay:
                    state.decisions.add(key)
            state.messages = encoded_messages
            state.forwarded = tuple(forwarded)
            state.envelope = envelope
            optimized = int(candidate_wire != wire)
            explicit_cache = categories["explicit_cache_protection"]
            unsupported = sum(
                categories[label]
                for label in (
                    "tool_error",
                    "unmatched_tool_use_id",
                    "integrity_or_unknown_fields",
                    "mixed_or_unsupported_output",
                    "invalid_or_ambiguous_json",
                )
            )
            fresh_applied = sum(1 for row in replacements if not row[4])
            replay_applied = sum(1 for row in replacements if row[4])
            if fresh_applied:
                reason = "optimized"
            elif replay_applied:
                reason = "historical_prefix_replay"
            elif not tool_results:
                reason = "no_tool_results"
            elif continuation == "changed_request_envelope":
                reason = "changed_request_envelope"
            elif continuation == "unrecognized_continuation":
                reason = "unrecognized_continuation"
            elif continuation == "initial_baseline":
                reason = "unverified_tool_result"
            elif explicit_cache:
                reason = "explicit_cache_protection"
            elif unsupported:
                reason = "mixed_or_unsupported_output"
            elif format_sensitive:
                reason = "format_sensitive_instruction"
            elif not fresh_count:
                reason = "historical_tool_result"
            elif categories["historical_or_unverified"]:
                reason = "protected_tool_result"
            else:
                reason = "below_threshold"
            cache_control_markers = _cache_controls(body)
            diagnostics = {
                "continuation": continuation,
                "changed_request_envelope": bool(changed),
                "changed_components": ",".join(changed),
                "envelope_comparison": "matched_prefix"
                if matched
                else "other_history"
                if reference
                else "no_history",
                "previously_seen_result_ids": len(observed_ids & already_seen),
                "lineages": len(session.histories),
                "new_lineage": new_lineage,
                "unverified_tool_results": len(tool_results) - historical_count - fresh_count,
                "message_continuation": "exact_retry"
                if message_exact
                else "verified_extension"
                if message_extension
                else "unrecognized",
                "no_tool_results": int(not tool_results),
                "tool_results": len(tool_results),
                "fresh_tool_results": fresh_count,
                "historical_tool_results": historical_count,
                "standalone_json_candidates": categories["eligible_json"],
                "fresh_eligible_json": fresh_eligible_count,
                "fresh_optimized": fresh_applied,
                "replayed_accepted_representation": replay_applied,
                "explicit_cache_protection": explicit_cache,
                "automatic_cache_control": "top_level"
                if "cache_control" in body
                else "provider_managed_or_not_observable"
                if not cache_control_markers
                else "explicit_markers_present",
                "cache_control_markers": cache_control_markers,
                "mixed_or_unsupported_output": categories["mixed_or_unsupported_output"],
                "integrity_or_unknown_fields": categories["integrity_or_unknown_fields"],
                "unmatched_tool_use_id": categories["unmatched_tool_use_id"],
                "tool_errors": categories["tool_error"],
                "invalid_or_ambiguous_json": categories["invalid_or_ambiguous_json"],
                "below_threshold": categories["below_threshold"],
                "format_sensitive_instruction": format_sensitive,
                "request_class": hint,
            }
            eligible = fresh_eligible_count
            elapsed = (perf_counter_ns() - started) / 1_000_000
            return Optimization(
                candidate_wire,
                eligible,
                optimized,
                replay_applied,
                protected_count,
                reason,
                elapsed,
                diagnostics,
            )
