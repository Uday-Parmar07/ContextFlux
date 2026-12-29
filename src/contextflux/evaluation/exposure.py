"""Compare synthetic fixture exposure on decoded requests before optimization."""

import hashlib
import json
from collections import Counter

from contextflux.compressors.json_codec import validate_json
from contextflux.core.tool_outputs import CALLS, OUTPUTS, terminal_header, text_truncation_marked
from contextflux.evaluation.context_workload import (
    EXTRACTION_CLOSE,
    EXTRACTION_OPEN,
    EXTRACTION_PATH,
    ContextCase,
)


class FixtureExposure:
    """Retain synthetic expectations, fixed counts and ephemeral comparison digests."""

    def __init__(self, case: ContextCase, key: bytes):
        self._key = key
        expected = Counter(result.output for turn in case.turns for result in turn)
        self._expected = tuple(expected)
        self._multiplicity = tuple(expected.values())
        self._extraction = bool(case.expected_stdout_bytes)
        self._answer = case.expected
        self._document = validate_json(case.snapshot[0][1]).compact if self._extraction else None
        self._rows = (
            {_json_identity(row) for row in json.loads(self._document)}
            if self._document is not None
            else set()
        )
        self._matches: list[set[bytes]] = [set() for _ in self._expected]
        self._counts: Counter[str] = Counter()
        self._turns: list[tuple] = []

    def inspect(self, body: dict) -> None:
        items = body.get("input")
        if not isinstance(items, list) or len(items) > 512:
            self._counts["unknown"] += 1
            return
        calls = {}
        observed = []
        trailing = len(items)
        while trailing and items[trailing - 1].get("type") in (*CALLS, *OUTPUTS):
            trailing -= 1
        for index, item in enumerate(items):
            kind, identifier = item.get("type"), item.get("call_id")
            if kind in CALLS and isinstance(identifier, str):
                calls[identifier] = item if identifier not in calls else None
            if kind not in OUTPUTS:
                continue
            call = calls.get(identifier) if isinstance(identifier, str) else None
            state, slot, shape, payload = self._match(item, call)
            self._counts[state] += 1
            if slot is not None:
                self._matches[slot].add(
                    hashlib.blake2b(identifier.encode(), key=self._key, digest_size=16).digest()
                )
                digest = hashlib.blake2b(payload.encode(), key=self._key, digest_size=16).digest()
                observed.append((slot, shape, index >= trailing, digest))
        guarded = bool(body.get("previous_response_id") or body.get("conversation")) or any(
            item.get("type") in ("item_reference", "compaction", "context_compaction")
            for item in items
        )
        self._turns.append((guarded, tuple(observed)))

    def _match(self, item: dict, call: dict | None) -> tuple:
        raw = item.get("output")
        blocks = raw if isinstance(raw, list) else None
        if isinstance(raw, str):
            text, shape = raw, "string"
        elif (
            blocks
            and len(blocks) <= 2
            and all(
                isinstance(part, dict)
                and part.get("type") == "input_text"
                and isinstance(part.get("text"), str)
                for part in blocks
            )
        ):
            text, shape = blocks[-1]["text"], ("single_text" if len(blocks) == 1 else "two_text")
        else:
            return "unknown", None, "", ""
        if len(text) > 65536:
            return "unknown", None, "", ""
        if (
            text_truncation_marked(text)
            or blocks
            and any(text_truncation_marked(part["text"][:512]) for part in blocks)
        ):
            return "truncated", None, "", ""
        if not call or call.get("type") + "_output" != item["type"]:
            return "unknown", None, "", ""
        name = call.get("name")
        header = terminal_header(name, text) if isinstance(name, str) and blocks is None else ""
        payload = text[len(header) :]
        if not payload.strip():
            return "missing", None, "", ""
        family = (
            "unified_exec"
            if header and name == "exec_command"
            else "shell"
            if header
            else "custom_output"
            if item["type"] == "custom_tool_call_output"
            else "function_output"
        )
        shape = (family, shape)
        for slot, expected in enumerate(self._expected):
            if text == expected:
                return "complete", slot, shape, payload
        if not self._extraction:
            observed = payload.strip()
            if len(observed) >= 16 and any(observed in value for value in self._expected):
                return "partial_or_filtered", None, "", ""
            return "unknown", None, "", ""
        value = payload.replace("\r\n", "\n").strip()
        closing = "\n" + EXTRACTION_CLOSE.strip()
        if value.startswith(EXTRACTION_OPEN) and value.endswith(closing):
            value = value.removeprefix(EXTRACTION_OPEN).removesuffix(closing)
        try:
            document = validate_json(value)
            if document.compact == self._document:
                return "complete", 0, shape, payload
            decoded = json.loads(document.compact)
            rows = decoded if isinstance(decoded, list) else [decoded]
            subset = bool(rows) and all(
                _json_identity(row) in self._rows
                or isinstance(row, dict)
                and row.get("id") == self._answer
                for row in rows
            )
        except (ValueError, RecursionError):
            subset = False
        invocation = call.get("arguments", call.get("input"))
        targets_fixture = (
            isinstance(invocation, str)
            and len(invocation) <= 65536
            and EXTRACTION_PATH in invocation
            and name in ("exec", "exec_command", "shell", "shell_command")
        )
        if (
            subset
            or value in {self._answer, json.dumps(self._answer)}
            or targets_fixture
            and self._document is not None
            and len(value) < len(self._document)
        ):
            return "partial_or_filtered", None, "", ""
        return "unknown", None, "", ""

    def report(self) -> dict:
        expected = sum(self._multiplicity)
        matched = sum(
            min(count, len(ids))
            for count, ids in zip(self._multiplicity, self._matches, strict=True)
        )
        if expected and matched == expected:
            status = "complete"
        elif self._counts["truncated"]:
            status = "truncated"
        elif matched or self._counts["partial_or_filtered"]:
            status = "partial_or_filtered"
        elif self._counts["unknown"]:
            status = "unknown"
        else:
            status = "missing"
        return {
            "status": status,
            "expected_results": expected,
            "matched_results": matched,
            "observations": dict(self._counts),
        }

    def comparison_key(self) -> tuple | None:
        if self.report()["status"] != "complete" or set(self._counts) != {"complete"}:
            return None
        return tuple(self._turns)


def _json_identity(row: object) -> str:
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
