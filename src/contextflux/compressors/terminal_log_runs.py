"""Opt-in exact folding of consecutive routine terminal progress lines."""

import re

from contextflux.compressors.log_compressor import parse_line

MARKER = "[ContextFlux log runs v1:"
_REPEAT = re.compile(
    r"\[ContextFlux log runs v1: previous line repeated ([1-9][0-9]{0,3}) more times\]\n"
)
_PROGRESS = re.compile(
    r"(?:Compiling|Building|Linking) [A-Za-z0-9_.+/-]+(?: v[0-9][A-Za-z0-9.+_-]*)?"
    r"|\[\s*RUN\s*\] [A-Za-z0-9_.+/-]+"
    r"|[A-Za-z0-9_.+:/\[\]-]+::[A-Za-z0-9_.+:/\[\]-]+ PASSED"
    r"|test [A-Za-z0-9_.:]+ \.\.\. ok"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u2028\u2029]|\r(?!\n)")
_MAX_LINES = 4096
_MAX_BYTES = 65536


def _lines(text: str) -> list[str]:
    if len(text.encode()) > _MAX_BYTES or _CONTROL.search(text):
        raise ValueError("Unsupported terminal output")
    lines = text.splitlines(keepends=True)
    if len(lines) > _MAX_LINES or any(len(line) > 8192 for line in lines):
        raise ValueError("Terminal output limit")
    return lines


def expand_terminal_log_runs(text: str) -> str:
    """Explicitly recover a trusted folded representation. Never interpret a model response."""
    expanded: list[str] = []
    previous = ""
    size = 0
    for line in _lines(text):
        if line.startswith(MARKER):
            match = _REPEAT.fullmatch(line)
            if (
                not match
                or not previous.endswith("\n")
                or not _PROGRESS.fullmatch(previous.rstrip("\r\n"))
                or int(match[1]) < 3
            ):
                raise ValueError("Invalid terminal run marker")
            count = int(match[1])
            value = previous
            previous = ""
        else:
            if MARKER in line:
                raise ValueError("Invalid terminal run marker")
            value = previous = line
            count = 1
        size += len(value.encode()) * count
        if len(expanded) + count > _MAX_LINES or size > _MAX_BYTES:
            raise ValueError("Recovered terminal output exceeds limits")
        expanded.extend([value] * count)
    return "".join(expanded)


def fold_terminal_log_runs(text: str) -> str | None:
    """Keep every line except exact repeats in allowlisted progress runs."""
    if MARKER in text:
        return None
    try:
        raw = _lines(text)
    except ValueError:
        return None
    protected = set()
    eligible = set()
    in_trace = False
    for i, raw_line in enumerate(raw):
        body = raw_line.rstrip("\r\n")
        line = parse_line(body)
        if line.trace or in_trace and (not body.strip() or body[0].isspace()):
            in_trace = True
            protected.add(i)
            continue
        in_trace = line.critical or line.severity in {"WARN", "WARNING"}
        if in_trace:
            protected.add(i)
        elif not line.recognized and body.strip():
            return None
        elif not line.timestamp and _PROGRESS.fullmatch(body) and raw_line.endswith("\n"):
            eligible.add(i)
    for i in protected:
        eligible.difference_update(range(max(0, i - 2), i + 3))
    packed = []
    index = 0
    while index < len(raw):
        end = index + 1
        if index in eligible:
            while end in eligible and raw[end] == raw[index]:
                end += 1
        count = end - index
        if count >= 4:
            packed.extend(
                (raw[index], f"{MARKER} previous line repeated {count - 1} more times]\n")
            )
        else:
            packed.extend(raw[index:end])
        index = end
    result = "".join(packed)
    try:
        if len(result.encode()) < len(text.encode()) and expand_terminal_log_runs(result) == text:
            return result
    except ValueError:
        pass
    return None
