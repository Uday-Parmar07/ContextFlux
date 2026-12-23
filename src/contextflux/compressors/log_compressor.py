"""Conservative log selection with verbatim events and exact consecutive runs."""

import json
import re
from collections import Counter
from dataclasses import dataclass

from contextflux.compressors.base import CompressionResult, CompressionStrategy
from contextflux.compressors.policy import terms
from contextflux.compressors.recoverable import RecoverableCompressor, SelectionPlan, passthrough

_TIMESTAMP = re.compile(
    r"^\[?((?:\d{4}-\d\d-\d\d[T ])?\d\d:\d\d:\d\d(?:[.,]\d+)?(?:Z|[+-]\d\d:?\d\d)?)\]?\s+"
)
_LEVEL = re.compile(
    r"^\[?(TRACE|DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL|FATAL|PANIC)\]?(?=[\s:|-]|$)"
)
_ACCESS = re.compile(r'^\S+ \S+ \S+ \[([^\]]+)\] "[A-Z]+ [^"]+" (\d{3})\b')
_FAILURE = re.compile(
    r"\b(?:errors?|critical|fatal|panic|fail(?:ed|ures?)?|exception|segfault|timeout|aborted)\b"
    r"|\b\w*(?:Exception|Error):|\b(?:status(?:_code)?[=: ]+|HTTP(?:/\d(?:\.\d)?)?[\" ]+)"
    r"[45]\d\d\b|\berror_code\b",
    re.I,
)
_SUMMARY = re.compile(
    r"\b(?:summary|tests run|build (?:success|failed|failure|finished)|exit (?:code|status)|"
    r"process exited|total time|test result|collected \d+ items|\d+ (?:passed|failed|skipped)|"
    r"completed|finished|shutdown|done|stopped|terminated|final status)\b",
    re.I,
)
_TRACE = re.compile(
    r'^(?:Traceback \(most recent call last\):|Caused by:|File "[^"]+", line \d+'
    r"|at \S+\(|at \S+ \(|\S*(?:Exception|Error):|During handling of the above exception)"
)
_BUILD = re.compile(
    r"^(?:\[\s*(?:RUN|OK|FAILED|PASS|FAIL)\s*\]|(?:PASS|FAIL|FAILED|PASSED)\s|"
    r"(?:Compiling|Building|Linking|Running|Collecting)\s+\S*(?:[./:]|\s+v\d)|\[\s*\d+%\]|"
    r"\S+::\S+\s+(?:PASSED|FAILED|ERROR|SKIPPED)|test .+ \.\.\. (?:ok|FAILED))"
)


@dataclass(frozen=True, repr=False)
class LogLine:
    text: str
    severity: str
    timestamp: str | None
    pattern: str
    critical: bool
    recognized: bool
    trace: bool


def parse_line(text: str) -> LogLine:
    """Keep original text. Only the timestamp is removed from pattern scoring."""
    stripped = text.strip()
    stamp = _TIMESTAMP.match(stripped)
    body = stripped[stamp.end() :].lstrip(" -|") if stamp else stripped
    level = _LEVEL.match(body)
    access = _ACCESS.match(stripped)
    severity = level[1].upper() if level else "UNKNOWN"
    timestamp = stamp[1] if stamp else access[1] if access else None
    message = body[level.end() :].lstrip(" :|-") if level else body
    trace = bool(_TRACE.match(message))
    summary = bool(_SUMMARY.search(body))
    build = bool(_BUILD.match(body))
    failure = bool(
        _FAILURE.search(body)
        or (access and int(access[2]) >= 400)
        or severity in {"ERROR", "CRITICAL", "FATAL", "PANIC"}
    )
    if failure and severity == "UNKNOWN":
        severity = "ERROR"
    return LogLine(
        text,
        severity,
        timestamp,
        body,
        summary or failure or trace,
        bool(stamp or level or access or build or summary or trace),
        trace,
    )


class LogCompressor(RecoverableCompressor):
    """Default to verbatim passthrough. Opt in to a scoped log subset explicitly."""

    def _baseline(self, content: str, start: int) -> CompressionResult:
        if (
            "\x00" in content
            or content.count("\n") > self.policy.max_records
            or any(len(line) > 8192 for line in content.splitlines())
        ):
            return passthrough(content, "unsupported_logs", start)
        count = self.tokenizer.count_text(content)
        return passthrough(content, "logs_unchanged", start, count)

    def _plan(self, content: str) -> SelectionPlan | None:
        policy = self.policy
        raw = content.splitlines()
        n = len(raw)
        if n < policy.min_samples or n > policy.max_records or policy.preserve_fields:
            return None
        lines = [parse_line(text) for text in raw]
        # Free-form summaries and trace fragments alone do not establish a log stream.
        if (
            sum(
                bool(
                    line.timestamp
                    or _LEVEL.match(line.text.strip())
                    or _BUILD.match(line.text.strip())
                )
                for line in lines
            )
            < 2
        ):
            return None
        mandatory = policy.mandatory_indices(n)
        query = terms(policy.query)
        frequencies = Counter(line.pattern for line in lines)
        scores = {}
        in_trace = False
        events = set()
        timestamps = []
        for i, line in enumerate(lines):
            if line.timestamp:
                timestamps.append(line.timestamp)
            if line.trace:
                in_trace = True
            elif line.recognized and (line.timestamp or line.severity != "UNKNOWN"):
                in_trace = False
            if in_trace or line.critical:
                events.add(i)
            elif not line.recognized and line.text.strip():
                # Preserve continuation lines only when anchored to a known failure.
                if i and i - 1 in events and line.text[0].isspace():
                    events.add(i)
                else:
                    return None
            hits = terms(line.text) & query if query else set()
            if hits:
                events.add(i)
            frequency = frequencies[line.pattern]
            scores[i] = policy.weights.combine(
                numeric=0.0,
                rarity=1 / frequency,
                query=len(hits) / max(1, len(query)),
                uniqueness=float(frequency == 1),
                position=abs(2 * i / (n - 1) - 1),
                preference=float(i in policy.preferred_indices),
            )
        for i in events:
            mandatory.update(
                range(max(0, i - policy.context_lines), min(n, i + policy.context_lines + 1))
            )
        entries = {}
        i = 0
        while i < n:
            end = i + 1
            if i not in mandatory:
                while (
                    end < n
                    and end not in mandatory
                    and end not in policy.preferred_indices
                    and raw[end] == raw[i]
                ):
                    end += 1
            entries[i] = json.dumps([raw[i], end - i], ensure_ascii=False, separators=(",", ":"))
            i = end
        metadata = {"columns": ["text", "exact_run_length"]}
        if timestamps:
            metadata.update(first_timestamp=timestamps[0], last_timestamp=timestamps[-1])
        return SelectionPlan(
            CompressionStrategy.LOG_SUBSET, n, entries, mandatory, scores, metadata
        )
