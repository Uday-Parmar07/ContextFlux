"""Bounded, whole-document parsing of Codex 0.168.0 Responses tool results."""

import json
import re
from dataclasses import dataclass
from time import perf_counter

from contextflux.compressors.json_codec import JsonLimitError, validate_json
from contextflux.metrics.gateway import ToolDiagnostics

CALLS = ("function_call", "custom_tool_call")
OUTPUTS = ("function_call_output", "custom_tool_call_output")
_ITEM_TYPES = (
    *CALLS,
    *OUTPUTS,
    "message",
    "additional_tools",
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
    r"(?P<warning>Warning: truncated output)|(?P<line_count>Total output lines:)|"
    r"(?P<omission>[0-9][0-9,]{0,20} (?:tokens?|chars?|bytes?) (?:truncated|omitted))"
)
_PROTECTED = re.compile(r"file|path|shell|exec|code|patch|diff|terminal|command", re.I)
_READ_TOOL = re.compile(
    r"(?:^|[\s/;&|])(?:cat|bat|head|tail|less|more|rg|grep|sed|awk|Get-Content|git\s+"
    r"(?:show|diff|grep))(?=\s|$)",
    re.I,
)
_KEYS = {"path", "file", "source", "code", "patch", "diff", "content"}
_INTEGRITY = {
    "signature",
    "signatures",
    "signed",
    "signed_content",
    "encrypted_content",
    "checksum",
    "integrity",
    "content_hash",
    "digest",
    "sha256",
}
INTEGRITY_HEADERS = {"content-digest", "digest", "content-md5", "signature", "signature-input"}
_RESULT_FIELDS = {"type", "id", "call_id", "output", "name", "namespace", "status", "success"}
_SPACE = " \r\n\t"
_FENCE_OPEN = re.compile(r"\x60{3}json(\r?\n)")
_LEXEME = re.compile(r'"(?:[^"\\]|\\.)*"|[ \t\r\n]+')
_FORMAT_SENSITIVE = re.compile(
    r"\b(?:verbatim|byte[- ]for[- ]byte|character[- ]for[- ]character|"
    r"(?:exact|original|literal)\s+(?:whitespace|formatting|indentation|line endings|text)|"
    r"(?:raw|unmodified|unedited|exact|literal|complete|full|entire)\s+"
    r"(?:(?:tool|shell)\s+)?(?:stdout|stderr|(?:command|tool|shell)\s+output)|"
    r"(?:raw|verbatim)\s+json|"
    r"(?:preserve|retain|keep|count|compare|check|verify)\s+(?:the\s+)?"
    r"(?:(?:original|exact)\s+)?(?:whitespace|indentation|line numbers|line endings|formatting)|"
    r"as (?:printed|emitted) by the tool|"
    r"(?:hash|checksum|sha256)\s+(?:of\s+)?(?:the\s+)?(?:stdout|output|tool\s+result))\b",
    re.I,
)


@dataclass(frozen=True, repr=False)
class Candidate:
    """The JSON payload is isolated from metadata and adjacent content items."""

    text: str
    compact: str
    prefix: str
    suffix: str
    part: int | None
    strategy: str = "json_minify"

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
    report.detection_performed = True
    report.decisions["protected_items"] = len(items)
    report.decisions["output_items"] = 0
    for item in items:
        kind = item.get("type", "message" if "role" in item else "other")
        report.items[kind if kind in _ITEM_TYPES else "other"] += 1
        if kind not in OUTPUTS:
            continue
        report.decisions["output_items"] += 1
        value = item.get("output")
        if isinstance(value, str):
            representation = "string"
            texts = [value]
            known_size = True
        elif isinstance(value, list):
            texts = []
            for block in value[:64]:
                kind = block.get("type") if isinstance(block, dict) else None
                if kind == "input_text" and isinstance(block.get("text"), str):
                    texts.append(block["text"])
                report.block_types[
                    kind
                    if kind in ("input_text", "input_image", "input_audio", "encrypted_content")
                    else "other"
                ] += 1
            known_size = len(texts) == len(value) <= 64
            representation = "text_items" if known_size else "other_items"
        else:
            representation = "other"
            texts = []
            known_size = False
        report.representations[representation] += 1
        try:
            size = sum(len(text.encode()) for text in texts) if known_size else None
        except UnicodeError:
            size = None
        report.sizes[_size_bucket(size) if size is not None else "unmeasured"] += 1
        if size is not None:
            report.received_tool_text_bytes += size
            report.measured_tool_results += 1
        report.envelope_headers[_observed_header(texts[0][:512]) if texts else "uninspected"] += 1
        _describe_truncation(texts, known_size, report)


def _observed_header(head: str) -> str:
    """A shape hint independent of call pairing, output integrity and eligibility."""
    for pattern, label in (
        (_EXEC, "unified_exec"),
        (_SHELL, "shell"),
        (_SCRIPT, "code_mode"),
        (_MCP, "mcp"),
    ):
        if pattern.match(head):
            return label
    if head.startswith(("Chunk ID:", "Wall time", "Exit code:", "Script ")):
        return "unrecognized_or_unfinished"
    return "no_header_seen"


def terminal_header(name: str, text: str) -> str:
    """Return an anchored successful shell header, when the call uses a known formatter."""
    pattern = {"exec_command": _EXEC, "shell": _SHELL, "shell_command": _SHELL}.get(name)
    match = pattern.match(text) if pattern else None
    return match[0] if match else ""


def text_truncation_marked(text: str) -> bool:
    return bool(_TRUNCATED.search(text))


def _describe_truncation(texts: list[str], all_text: bool, report: ToolDiagnostics) -> None:
    # Inspect at most the existing payload limit, including text in unsupported arrays.
    remaining = 65536
    signals = set()
    scanned_all = all_text
    for text in texts:
        if len(text) > remaining:
            scanned_all = False
        signals.update(match.lastgroup for match in _TRUNCATED.finditer(text[:remaining]))
        remaining -= min(remaining, len(text))
    if signals:
        report.truncation.update(sorted(signals))
    else:
        report.truncation["no_marker_seen" if scanned_all and texts else "unconfirmed"] += 1


def _size_bucket(size: int) -> str:
    return "under_128" if size < 128 else "128_to_65536" if size <= 65536 else "over_65536"


def _text_items(value: list) -> bool:
    return 1 <= len(value) <= 2 and all(
        isinstance(v, dict) and v.get("type") == "input_text" and isinstance(v.get("text"), str)
        for v in value
    )


def _check_keys(pairs: list) -> None:
    if any(key.casefold() in _KEYS for key, _ in pairs):
        raise ValueError("Protected field")
    if any(key.casefold() in _INTEGRITY for key, _ in pairs):
        raise IntegrityError


class IntegrityError(ValueError):
    """A recognized integrity field protects the original wire representation."""


def integrity_protected(value: dict) -> bool:
    return any(key.casefold() in _INTEGRITY for key in value)


def format_sensitive(body: dict, items: list[dict]) -> bool:
    """Inspect instructions only. Commands and results can contain these words as data."""
    texts = [body.get("instructions")]
    for item in items:
        if item.get("type", "message") != "message" or item.get("role") not in (
            "user",
            "developer",
            "system",
        ):
            continue
        content = item.get("content")
        if isinstance(content, list):
            parts = [
                part["text"]
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            texts.append(" ".join(parts))
        else:
            texts.append(content)
    return any(isinstance(text, str) and _FORMAT_SENSITIVE.search(text) for text in texts)


def _payload(
    text: str,
    header: str,
    part: int | None,
    *,
    bare: bool,
    proxy: bool,
    report: ToolDiagnostics | None,
) -> tuple[Candidate | None, str | None]:
    def shape(label: str) -> None:
        if report is not None:
            report.payload_shapes[label] += 1

    def completeness(label: str) -> None:
        if report is not None:
            report.payload_completeness[label] += 1

    if len(text) > 65536:
        shape("over_limit")
        completeness("unconfirmed")
        return None, "output_limit"
    if report is not None:
        report.payload_sizes[_size_bucket(len(text.encode()))] += 1
    if _TRUNCATED.search(text):
        shape("truncated")
        completeness("marked_truncated")
        return None, "truncated_output"
    # Preserve boundary whitespace such as the newline from a completed command.
    start, end = len(text) - len(text.lstrip(_SPACE)), len(text.rstrip(_SPACE))
    frame = _FENCE_OPEN.match(text, start) if not bare else None
    if frame:
        # One explicitly labelled document must occupy the whole native payload.
        # No search for a later opener, embedded fragments or a closing fence in prose.
        close = frame[1] + "\x60" * 3
        if not text[:end].endswith(close) or end - len(close) <= frame.end():
            shape("unclosed_or_mixed_json_frame")
            completeness("uncertain_json_frame")
            return None, "ambiguous_json_frame"
        start, end = frame.end(), end - len(close)
        left = start + len(text[start:end]) - len(text[start:end].lstrip(_SPACE))
        right = start + len(text[start:end].rstrip(_SPACE))
        shape("fenced_json")
    else:
        left, right = (0, len(text)) if bare else (start, end)
        if not text[start:end].startswith(("{", "[")):
            mixed = "{" in text or "[" in text
            shape("text_before_json_like" if mixed else "text_only")
            completeness("no_complete_json_detected")
            return None, "mixed_text" if mixed else "non_json_output"
        shape("json_start")
    payload = text[left:right]
    if not payload.lstrip(_SPACE).startswith(("{", "[")):
        completeness("no_complete_json_detected")
        return None, "invalid_json"
    try:
        doc = validate_json(payload)
    except JsonLimitError:
        completeness("unconfirmed")
        return None, "output_limit"
    except (ValueError, RecursionError):
        completeness("invalid_or_incomplete_json")
        # Diagnose a trailing suffix without trying to optimize the prefix.
        try:
            _, stop = json.JSONDecoder(parse_int=str, parse_float=str).raw_decode(
                payload.lstrip(_SPACE)
            )
            if payload.lstrip(_SPACE)[stop:].strip(_SPACE):
                shape("text_after_json_value")
        except (ValueError, RecursionError):
            pass
        return None, "invalid_json"
    completeness("complete_json")
    if doc.reserved or doc.duplicates and (proxy or not bare):
        return None, "reserved_marker" if doc.reserved else "duplicate_keys"
    try:
        json.loads(payload, object_pairs_hook=_check_keys, parse_float=str, parse_int=str)
    except IntegrityError:
        return None, "integrity_protected"
    except (ValueError, RecursionError):
        return None, "protected_content"
    if frame:
        # The codec validates values and ordered structure. Independently check
        # that the framed edit deletes only JSON whitespace outside strings.
        compact = _LEXEME.sub(lambda span: span[0] if span[0].startswith('"') else "", payload)
        if compact != doc.compact:
            return None, "safety_rejection"
        if report is not None:
            report.decisions["framed_json_candidates"] += 1
    if report is not None:
        report.candidate_sizes[_size_bucket(len(payload.encode()))] += 1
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
    call: dict,
    item: dict,
    *,
    proxy: bool,
    report: ToolDiagnostics | None = None,
    terminal_logs: bool = False,
) -> tuple[str, Candidate | None, str | None]:
    """Recognize anchored headers only. Never search for a JSON substring."""
    name = call["name"]
    output = item.get("output")
    custom = call["type"] == "custom_tool_call"
    if (
        integrity_protected(item)
        or integrity_protected(call)
        or isinstance(output, list)
        and any(
            isinstance(block, dict)
            and (block.get("type") == "encrypted_content" or integrity_protected(block))
            for block in output
        )
    ):
        return "unrecognized", None, "integrity_protected"
    if (
        set(item) - _RESULT_FIELDS
        or isinstance(output, list)
        and any(
            isinstance(block, dict)
            and block.get("type") == "input_text"
            and set(block) - {"type", "text"}
            for block in output
        )
    ):
        return "unrecognized", None, "unsupported_output_metadata"
    if "success" in item and item["success"] is not True:
        return "unrecognized", None, "unfinished_or_failed"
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
        header = terminal_header(name, output)
        if not header:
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
        text = output[len(header) :]
    elif _PROTECTED.search(name):
        return "protected_tool", None, "protected_content"
    elif (match := _MCP.match(output)) and output[match.end() :].startswith("\n"):
        fmt = "mcp_text"
        header, text = output[: match.end() + 1], output[match.end() + 1 :]
    else:
        fmt, text = "bare", output
    candidate, reason = _payload(text, header, part, bare=fmt == "bare", proxy=proxy, report=report)
    if (
        terminal_logs
        and fmt in ("unified_exec", "shell")
        and reason in ("non_json_output", "mixed_text")
    ):
        from contextflux.compressors.terminal_log_runs import fold_terminal_log_runs

        folded = fold_terminal_log_runs(text)
        if folded is not None:
            if report is not None:
                report.decisions["log_run_candidates"] += 1
                report.candidate_sizes[_size_bucket(len(text.encode()))] += 1
            return fmt, Candidate(text, folded, header, "", None, "terminal_log_runs"), None
    return fmt, candidate, reason


def analyze(
    items: list[dict],
    *,
    proxy: bool,
    report: ToolDiagnostics | None,
    probe: bool = False,
    terminal_logs: bool = False,
) -> tuple[dict[int, Candidate], str]:
    """Pair calls in order, fail closed on ambiguous identity and bound parser work."""
    calls = {}
    seen = set()
    candidates = {}
    reasons = set()
    ambiguous = False
    if report is not None:
        report.analysis_stage = "structural_probe" if probe else "optimizer"
        report.json_candidate_count = 0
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
            fmt, candidate, reason = parse_output(
                call, item, proxy=proxy, report=report, terminal_logs=terminal_logs
            )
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
                if reason in (
                    "protected_content",
                    "integrity_protected",
                    "unsupported_output_metadata",
                ):
                    report.decisions["protected_outputs"] += 1
    if ambiguous:
        if report:
            report.rejected["ambiguous_call"] += 1
        return {}, "ambiguous_call"
    if report:
        count = sum(candidate.strategy == "json_minify" for candidate in candidates.values())
        report.decisions["json_candidates"] = report.json_candidate_count = count
    if not seen:
        return {}, "no_tool_outputs" if any("type" in v for v in items) else "no_eligible_content"
    for reason in (
        "truncated_output",
        "ambiguous_json_frame",
        "invalid_json",
        "duplicate_keys",
        "reserved_marker",
        "mixed_text",
        "non_json_output",
        "output_limit",
        "protected_content",
        "integrity_protected",
        "unsupported_output_metadata",
        "unsupported_format",
        "unsupported_envelope",
        "unfinished_or_failed",
        "unpaired_output",
        "ambiguous_call",
    ):
        if reason in reasons:
            return candidates, reason
    return candidates, "safety_rejection"


def probe_tool_outputs(items: object, report: ToolDiagnostics | None) -> None:
    """Describe a bypassed optimization without updating cache state or the request."""
    if report is None or not report.detection_performed or report.analysis_stage != "not_run":
        return
    start = perf_counter()
    try:
        analyze(items, proxy=True, report=report, probe=True)
    except (ValueError, TypeError, RecursionError):
        # Optional observability must not interrupt passthrough.
        report.json_candidate_count = None
        report.rejected["diagnostic_parse_failed"] += 1
    finally:
        report.structural_probe_ms = round((perf_counter() - start) * 1000, 3)
