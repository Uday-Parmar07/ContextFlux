"""Bounded, whole-document parsing of Codex 0.168.0 Responses tool results."""

import json
import re
from dataclasses import dataclass

from contextflux.compressors.json_codec import JsonLimitError, validate_json
from contextflux.metrics.gateway import ToolDiagnostics

CALLS = ("function_call", "custom_tool_call")
OUTPUTS = ("function_call_output", "custom_tool_call_output")
_ITEM_TYPES = (
    *CALLS,
    *OUTPUTS,
    "message",
    "reasoning",
    "item_reference",
    "tool_search_call",
    "tool_search_output",
    "compaction",
    "context_compaction",
    "web_search_call",
)
_EXEC = re.compile(
    r"(?:Chunk ID: [0-9a-f]{6}\n)?Wall time: [0-9]{1,10}\.[0-9]{4} seconds\n"
    r"Process exited with code 0\n(?:Original token count: [0-9]{1,12}\n)?Output:\n"
)
_SHELL = re.compile(r"Exit code: 0\nWall time: [0-9]{1,10}(?:\.[0-9])? seconds\nOutput:\n")
_MCP = re.compile(r"Wall time: [0-9]{1,10}\.[0-9]{4} seconds\nOutput:")
_SCRIPT = re.compile(
    r"Script completed\nWall time [0-9]{1,10}\.(?:[0-9] seconds|[0-9]{3} seconds "
    r"\(code-mode [0-9]{1,10}\.[0-9]{3} seconds; overhead -?[0-9]{1,10}\.[0-9]{3}"
    r" seconds\))\nOutput:\n"
)
_TRUNCATED = re.compile(
    r"Warning: truncated output|Total output lines:|[0-9]{1,12} (?:tokens?|chars?|bytes?) truncated"
)
_PROTECTED = re.compile(r"file|path|shell|exec|code|patch|diff|terminal|command", re.I)
_READ_TOOL = re.compile(
    r"(?:^|[\s/;&|])(?:cat|bat|head|tail|less|more|rg|grep|sed|awk|Get-Content|git\s+"
    r"(?:show|diff|grep))(?=\s|$)",
    re.I,
)
_KEYS = {"path", "file", "source", "code", "patch", "diff", "content"}
_SPACE = " \r\n\t"


@dataclass(frozen=True, repr=False)
class Candidate:
    """The JSON payload is isolated from metadata and adjacent content items."""

    text: str
    compact: str
    prefix: str
    suffix: str
    part: int | None

    def replace(self, item: dict) -> dict:
        value = self.prefix + self.compact + self.suffix
        if self.part is None:
            return item | {"output": value}
        parts = item["output"].copy()
        parts[self.part] = parts[self.part] | {"text": value}
        return item | {"output": parts}


def describe(items: object, report: ToolDiagnostics) -> None:
    """Only allowlisted labels leave this function, even for unknown extensions."""
    if not isinstance(items, list) or len(items) > 512:
        report.items["oversized" if isinstance(items, list) else "non_list"] += 1
        return
    report.decisions["protected_items"] = len(items)
    for item in items:
        kind = item.get("type", "message" if "role" in item else "other")
        report.items[kind if kind in _ITEM_TYPES else "other"] += 1
        if kind not in OUTPUTS:
            continue
        value = item.get("output")
        if isinstance(value, str):
            representation = "string"
            size = len(value.encode())
        elif isinstance(value, list):
            text_only = _text_items(value)
            representation = "text_items" if text_only else "other_items"
            size = sum(len(v["text"].encode()) for v in value) if text_only else None
        else:
            representation = "other"
            size = None
        report.representations[representation] += 1
        if size is not None:
            report.sizes[
                "under_128" if size < 128 else "128_to_65536" if size <= 65536 else "over_65536"
            ] += 1


def _text_items(value: list) -> bool:
    return 1 <= len(value) <= 2 and all(
        isinstance(v, dict) and v.get("type") == "input_text" and isinstance(v.get("text"), str)
        for v in value
    )


def _check_keys(pairs: list) -> None:
    if any(key.casefold() in _KEYS for key, _ in pairs):
        raise ValueError("Protected field")


def _payload(
    text: str, header: str, part: int | None, *, bare: bool, proxy: bool
) -> tuple[Candidate | None, str | None]:
    if len(text) > 65536:
        return None, "output_limit"
    if _TRUNCATED.search(text):
        return None, "truncated_output"
    if not text.lstrip(_SPACE).startswith(("{", "[")):
        return None, "mixed_text" if "{" in text or "[" in text else "non_json_output"
    # Preserve boundary whitespace such as the newline from a completed command.
    left = 0 if bare else len(text) - len(text.lstrip(_SPACE))
    right = len(text) if bare else len(text.rstrip(_SPACE))
    payload = text[left:right]
    try:
        doc = validate_json(payload)
    except JsonLimitError:
        return None, "output_limit"
    except (ValueError, RecursionError):
        return None, "invalid_json"
    if doc.reserved or doc.duplicates and (proxy or not bare):
        return None, "reserved_marker" if doc.reserved else "duplicate_keys"
    try:
        json.loads(payload, object_pairs_hook=_check_keys, parse_float=str, parse_int=str)
    except (ValueError, RecursionError):
        return None, "protected_content"
    return Candidate(payload, doc.compact, header + text[:left], text[right:], part), None


def _protected_command(call: dict) -> bool:
    """Exclude explicit file readers. Never evaluate, log or rewrite the command."""
    try:
        args = json.loads(call.get("arguments", "{}"))
    except (TypeError, ValueError, RecursionError):
        return True
    if not isinstance(args, dict):
        return True
    command = args.get("cmd", args.get("command", ""))
    if isinstance(command, list) and all(isinstance(s, str) for s in command):
        command = " ".join(command)
    return not isinstance(command, str) or bool(_READ_TOOL.search(command))


def parse_output(
    call: dict, item: dict, *, proxy: bool
) -> tuple[str, Candidate | None, str | None]:
    """Recognize anchored headers only. Never search for a JSON substring."""
    name = call["name"]
    output = item.get("output")
    custom = call["type"] == "custom_tool_call"
    if (
        call.get("status") not in (None, "completed")
        or item.get("status") not in (None, "completed")
        or item.get("name") not in (None, name)
        or item.get("namespace") not in (None, call.get("namespace"))
    ):
        return "unrecognized", None, "ambiguous_call"
    part = None
    header = ""
    if name == "write_stdin":
        return "continuation", None, "protected_content"
    if isinstance(output, list):
        if not _text_items(output) or len(output) != 2:
            return "structured", None, "unsupported_format"
        label, text = (v["text"] for v in output)
        part = 1
        if (custom and name == "exec") or (not custom and name == "wait"):
            if not _SCRIPT.fullmatch(label):
                return "code_mode", None, "unsupported_envelope"
            fmt = "code_mode"
        elif not custom and not _PROTECTED.search(name) and _MCP.fullmatch(label):
            fmt = "mcp_items"
        else:
            return "structured", None, "unsupported_envelope"
    elif not isinstance(output, str):
        return "other", None, "unsupported_format"
    elif custom:
        return "custom", None, "unsupported_envelope"
    elif name in ("exec_command", "shell", "shell_command"):
        fmt = "unified_exec" if name == "exec_command" else "shell"
        match = (_EXEC if fmt == "unified_exec" else _SHELL).match(output)
        if not match:
            if output.startswith(("Chunk ID:", "Wall time:", "Exit code:")):
                reason = (
                    "truncated_output"
                    if _TRUNCATED.search(output[:512])
                    else "unfinished_or_failed"
                )
                return fmt, None, reason
            return "unrecognized", None, "protected_content"
        if _protected_command(call):
            return fmt, None, "protected_content"
        header, text = match.group(), output[match.end() :]
    elif _PROTECTED.search(name):
        return "protected_tool", None, "protected_content"
    elif (match := _MCP.match(output)) and output[match.end() :].startswith("\n"):
        fmt = "mcp_text"
        header, text = output[: match.end() + 1], output[match.end() + 1 :]
    else:
        fmt, text = "bare", output
    candidate, reason = _payload(text, header, part, bare=fmt == "bare", proxy=proxy)
    return fmt, candidate, reason


def analyze(
    items: list[dict], *, proxy: bool, report: ToolDiagnostics | None
) -> tuple[dict[int, Candidate], str]:
    """Pair calls in order, fail closed on ambiguous identity and bound parser work."""
    calls = {}
    seen = set()
    candidates = {}
    reasons = set()
    ambiguous = False
    for index, item in enumerate(items):
        kind = item.get("type")
        if kind not in (*CALLS, *OUTPUTS):
            continue
        identifier = item.get("call_id")
        if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
            ambiguous = True
            continue
        if kind in CALLS:
            if (
                identifier in calls
                or not isinstance(item.get("name"), str)
                or not item["name"].strip()
            ):
                ambiguous = True
            calls[identifier] = item
            continue
        seen.add(identifier)
        call = calls.get(identifier)
        if not call or call["type"] + "_output" != kind or ambiguous:
            fmt, candidate, reason = "unpaired", None, "unpaired_output"
        else:
            fmt, candidate, reason = parse_output(call, item, proxy=proxy)
        if report:
            report.formats[fmt] += 1
        if candidate:
            candidates[index] = candidate
            if len(candidates) > 64:
                if report:
                    report.rejected["output_limit"] += 1
                return {}, "output_limit"
        else:
            reasons.add(reason)
            if report:
                report.rejected[reason] += 1
                if reason == "protected_content":
                    report.decisions["protected_outputs"] += 1
    if ambiguous:
        if report:
            report.rejected["ambiguous_call"] += 1
        return {}, "ambiguous_call"
    if report:
        report.decisions["json_candidates"] = len(candidates)
    if not seen:
        return {}, "no_tool_outputs" if any("type" in v for v in items) else "no_eligible_content"
    for reason in (
        "truncated_output",
        "invalid_json",
        "mixed_text",
        "non_json_output",
        "output_limit",
        "protected_content",
        "unsupported_format",
        "unsupported_envelope",
        "unfinished_or_failed",
        "unpaired_output",
        "ambiguous_call",
    ):
        if reason in reasons:
            return candidates, reason
    return candidates, "safety_rejection"
