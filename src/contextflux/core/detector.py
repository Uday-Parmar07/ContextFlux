"""Bounded structural detection for untrusted text. No tokenization or transformation."""

import ast
import csv
import json
import re
import warnings
from html.parser import HTMLParser

from contextflux.core.content_detection import ContentType, DetectionResult

MAX_SCAN_CHARS = 65_536
_MAX_LINES = 512
_MAX_LINE = 2048
_MAX_SECTIONS = 8
_SOURCES = {
    "grep": ContentType.SEARCH_RESULTS,
    "ripgrep": ContentType.SEARCH_RESULTS,
    "logger": ContentType.LOGS,
    "csv": ContentType.CSV,
    "tsv": ContentType.TSV,
}


def _match(
    kind: ContentType, score: float, method: str, *signals: str, language: str | None = None
) -> DetectionResult:
    return DetectionResult(
        content_type=kind, confidence=score, method=method, evidence=signals, language=language
    )


def _reject_constant(value: str) -> None:
    raise ValueError("Non-standard JSON number")


def _json_document(text: str) -> DetectionResult | None:
    """Require a complete container and reject NaN and Infinity extensions."""
    if not text.startswith(("{", "[")) or not text.endswith(("}", "]")):
        return None
    try:
        parsed = json.loads(text, parse_constant=_reject_constant, parse_int=str, parse_float=str)
    except (ValueError, RecursionError):
        return None
    kind = ContentType.JSON_OBJECT if isinstance(parsed, dict) else ContentType.JSON_ARRAY
    return _match(kind, 1.0, "json.loads", "complete_container", f"items={len(parsed)}")


class _HTMLStructure(HTMLParser):
    """Track paired, recognizable HTML tags without collecting text or attributes."""

    blocks = frozenset(
        "html head body title div p main section article header footer nav aside form "
        "table tr td th ul ol li h1 h2 h3 h4 h5 h6 pre blockquote figure span a button".split()
    )

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []
        self.pairs = 0
        self.outside_text = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.blocks:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if self.stack and tag == self.stack[-1]:
            self.stack.pop()
            self.pairs += 1

    def handle_data(self, data: str) -> None:
        if not self.stack and data.strip():
            self.outside_text = True


def _html(text: str) -> DetectionResult | None:
    if not text.startswith("<") or not text.endswith(">") or text.count("<") > 512:
        return None
    parser = _HTMLStructure()
    try:
        parser.feed(text)
        parser.close()
    except (ValueError, AssertionError):
        return None
    if parser.pairs and not parser.stack and not parser.outside_text:
        return _match(ContentType.HTML, 0.94, "html.parser", f"paired_tags={parser.pairs}")
    return None


_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")
_FENCE = re.compile(r"^(~{3,}|`{3,})")
_LIST = re.compile(r"^(?:[-*+]|\d{1,6}[.)])\s+\S")
_HEADING = re.compile(r"^#{1,6}\s+\S")
_UNDERLINE = re.compile(r"(?:={3,}|-{3,})")


def _wrapper(lines: list[str]) -> DetectionResult | None:
    """Prefer an enclosing Markdown fence or patch to its embedded language."""
    fence = None
    headers = hunks = changes = 0
    for i, line in enumerate(lines):
        if fence:
            if line.startswith(fence) and not line.strip(fence[0]):
                return _match(ContentType.MARKDOWN, 0.97, "markdown", "paired_fence")
        elif marker := _FENCE.match(line):
            fence = marker[1]
        if line.startswith("diff --git ") or (
            i and lines[i - 1].startswith("--- ") and line.startswith("+++ ")
        ):
            headers += 1
        if _HUNK.match(line):
            hunks += 1
        elif line.startswith(("+", "-")) and not line.startswith(("+++ ", "--- ")):
            changes += 1
    if hunks and changes and headers:
        return _match(ContentType.GIT_DIFF, 0.98, "patch", "file_header", "hunk", "change")
    return None


def _markdown(lines: list[str]) -> DetectionResult | None:
    for i, line in enumerate(lines):
        if i and _UNDERLINE.fullmatch(line) and lines[i - 1][0].isalnum():
            return _match(ContentType.MARKDOWN, 0.84, "markdown", "underlined_heading")
        if i and "|" in line and "|" in lines[i - 1]:
            cells = line.strip("|").split("|")
            if len(cells) >= 2 and all(re.fullmatch(r"\s*:?-{3,}:?\s*", c) for c in cells):
                return _match(ContentType.MARKDOWN, 0.91, "markdown", "table_separator")
    if any(_HEADING.match(line) for line in lines):
        return _match(ContentType.MARKDOWN, 0.84, "markdown", "heading")
    if sum(bool(_LIST.match(line)) for line in lines) >= 2:
        return _match(ContentType.MARKDOWN, 0.83, "markdown", "list_items")
    return None


_PATH_HIT = re.compile(r"^(?:[A-Za-z]:)?(?=[^:\s]*[./\\])[^:\s]+:[1-9]\d{0,8}:(?:\d+:)?\s*\S")
_TIME = re.compile(
    r"^\[?(?:(?:\d{4}[-/]\d\d[-/]\d\d[T ]|[A-Z][a-z]{2} +\d{1,2} ))?"
    r"\d\d:\d\d:\d\d(?:[.,]\d+)?(?:Z|[+-]\d\d:?\d\d)?\]?(?:\s+|$)"
)
_LEVEL = re.compile(r"^\[?(?:TRACE|DEBUG|INFO|WARN(?:ING)?|ERROR|FATAL|CRITICAL)\]?(?=[\s:|-])")
_FRAME = re.compile(r'^(?:File "[^"]+", line \d+|at [^(\s]+ *\([^()]+:\d+(?::\d+)?\))')


def _records(lines: list[str], hint: ContentType | None) -> DetectionResult | None:
    hits = sum(bool(_PATH_HIT.match(line)) for line in lines)
    if hits and hits * 4 >= len(lines) * 3:
        score = 0.94 if hits > 1 or hint == ContentType.SEARCH_RESULTS else 0.78
        return _match(ContentType.SEARCH_RESULTS, score, "path_line", f"matches={hits}")

    times = levels = both = frames = 0
    for line in lines:
        stamp = _TIME.match(line)
        level = _LEVEL.match(line[stamp.end() :].lstrip(" -|") if stamp else line)
        times += bool(stamp)
        # Bare severity words introducing complete sentences are weak evidence.
        levels += bool(level and (line.startswith("[") or not line.endswith((".", "?", "!"))))
        both += bool(stamp and level)
        frames += bool(_FRAME.match(line))
    trace = any(line.startswith("Traceback (most recent call last):") for line in lines)
    if frames and (trace or frames >= 2 or any("Error:" in s or "Exception:" in s for s in lines)):
        return _match(ContentType.LOGS, 0.96, "stack_trace", f"frames={frames}")
    if (both and both * 3 >= len(lines)) or (
        max(times, levels) >= 2 and max(times, levels) * 2 >= len(lines)
    ):
        return _match(
            ContentType.LOGS, 0.91, "log_records", f"timestamps={times}", f"levels={levels}"
        )
    if hint == ContentType.LOGS and len(lines) == 1 and (times or levels):
        return _match(ContentType.LOGS, 0.68, "hint", "single_log_prefix")
    return None


_PYTHON = re.compile(
    r"^(?:async\s+)?(?:(?:def|class|from|import|for|if|while|with|raise)\s|try:|"
    r"[\w.]+\s*=(?!=)|print\s*\()"
)
_LANGUAGES = {
    "typescript": r"(?:export )?(?:interface \w+ *\{|(?:const|let) \w+ *: *\w+ *=)",
    "javascript": r"(?:export )?(?:async )?(?:function \w+ *\([^)]*\) *\{|"
    r"(?:const|let|var) \w+ *=.*(?:=>|;)|console\.log\(.*\);)",
    "rust": r"(?:pub )?fn \w+\([^)]*\)[^{]*\{",
    "go": r"func \w+\([^)]*\)[^{]*\{",
    "java": r"(?:public (?:final )?class \w+ *\{|public static void main\()",
    "cpp": r"(?:#include\s*<(?:iostream|vector|string)>|std::\w+)",
    "c": r"(?:#include\s*<\w+\.h>|int main\s*\([^)]*\)\s*\{)",
}


def _code(text: str, lines: list[str]) -> DetectionResult | None:
    """Gate AST parsing by syntax, size and nesting cost. Never run input."""
    if (
        len(text) <= 12_288
        and any(_PYTHON.match(line) for line in lines)
        and sum(text.count(c) for c in "([{+-*/~") < 512
    ):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            pass
        else:
            statements = (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Import,
                ast.ImportFrom,
                ast.For,
                ast.While,
                ast.If,
                ast.With,
                ast.Try,
                ast.Raise,
            )
            if any(
                isinstance(node, statements)
                or isinstance(node, ast.Assign)
                and not isinstance(node.value, ast.Name)
                or isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "print"
                for node in tree.body
            ):
                return _match(
                    ContentType.SOURCE_CODE,
                    0.95,
                    "ast.parse",
                    "python_statement",
                    language="python",
                )
    for language, pattern in _LANGUAGES.items():
        if any(re.match(pattern, line) for line in lines):
            return _match(
                ContentType.SOURCE_CODE, 0.87, "syntax", "language_pattern", language=language
            )
    return None


def _table(lines: list[str], hint: ContentType | None) -> DetectionResult | None:
    """Require consistent, nontrivial rows and reject prose-like comma breaks."""
    if all(line.startswith(("{", "[")) for line in lines):
        return None  # Repeated JSON-like records are not a single tabular document.
    for sep, kind in (("\t", ContentType.TSV), (",", ContentType.CSV)):
        minimum = 2 if hint == kind else 3
        if len(lines) < minimum or not all(sep in line for line in lines):
            continue
        try:
            rows = list(csv.reader(lines, delimiter=sep, strict=True))
        except csv.Error:
            continue
        width = len(rows[0])
        if width < 2 or len(rows) < minimum or any(len(row) != width for row in rows):
            continue
        if not all(any(field.strip() for field in row) for row in rows):
            continue
        if (
            sep == ","
            and all(", " in line for line in lines)
            and hint != kind
            and not any('"' in line for line in lines)
            and not any(cell.strip().isnumeric() for row in rows for cell in row)
        ):
            continue
        return _match(
            kind,
            0.9 if len(rows) >= 3 else 0.72,
            "csv.reader",
            f"rows={len(rows)}",
            f"columns={width}",
        )
    return None


def _sections(lines: list[str]) -> list[str]:
    """Keep fenced examples together while separating paragraphs and record runs."""
    parts: list[str] = []
    current: list[str] = []
    fence = None
    previous_record = None
    for line in lines:
        stripped = line.strip()
        record = None
        if fence:
            current.append(line)
            if stripped.startswith(fence) and not stripped.strip(fence[0]):
                fence = None
        elif marker := _FENCE.match(stripped):
            fence = marker[1]
            current.append(line)
        elif not stripped:
            if current:
                parts.append("\n".join(current))
                current = []
        elif stripped.startswith(("{", "[")) and stripped.endswith(("}", "]")):
            if current:
                parts.append("\n".join(current))
                current = []
            parts.append(stripped)
        else:
            prefix = stripped[:_MAX_LINE]
            if _TIME.match(prefix) or _LEVEL.match(prefix):
                record = ContentType.LOGS
            elif _PATH_HIT.match(prefix):
                record = ContentType.SEARCH_RESULTS
            if current and previous_record != record:
                parts.append("\n".join(current))
                current = []
            current.append(line)
        previous_record = record
        if len(parts) >= _MAX_SECTIONS:
            break
    if current:
        parts.append("\n".join(current))
    return parts


def _structured(text: str, lines: list[str], hint: ContentType | None) -> DetectionResult | None:
    return _records(lines, hint) or _code(text, lines) or _markdown(lines) or _table(lines, hint)


def _mixed(parts: list[str]) -> DetectionResult | None:
    """Inspect disjoint sections once, without recursion or hint promotion."""
    if len(parts) < 2:
        return None
    types: list[ContentType] = []
    for part in parts[:_MAX_SECTIONS]:
        lines = [line.strip()[:_MAX_LINE] for line in part.splitlines() if line.strip()]
        result = (
            _json_document(part.strip(" \t\r\n"))
            or _html(part.strip())
            or _wrapper(lines)
            or _structured(part, lines, None)
        )
        if result and result.confidence >= 0.85 and result.content_type not in types:
            types.append(result.content_type)
    if len(types) < 2:
        return None
    return DetectionResult(
        content_type=ContentType.MIXED,
        confidence=0.9,
        method="sections",
        evidence=(f"distinct_types={len(types)}",),
        alternatives=tuple(types),
    )


def detect_content(
    text: str, *, hint: ContentType | None = None, source: str | None = None
) -> DetectionResult:
    """Classify bounded text using optional trusted hints and content-free evidence."""
    if not isinstance(text, str):
        raise TypeError("Expected text")
    if hint is None and source:
        hint = _SOURCES.get(source[:32].casefold())

    sample = text[:MAX_SCAN_CHARS]
    clipped = len(text) > MAX_SCAN_CHARS
    if not sample.strip():
        if clipped:
            return DetectionResult(
                content_type=ContentType.UNKNOWN,
                confidence=0.0,
                method="limit",
                evidence=("blank_prefix",),
                truncated=True,
            )
        return _match(ContentType.EMPTY, 1.0, "whitespace", "no_visible_text")
    if not clipped and (document := _json_document(sample.strip(" \t\r\n"))):
        return document

    raw_lines = sample.splitlines()[: _MAX_LINES + 1]
    clipped |= len(raw_lines) > _MAX_LINES
    raw_lines = raw_lines[:_MAX_LINES]
    long_line = any(len(line) > _MAX_LINE for line in raw_lines)
    lines = [line.strip()[:_MAX_LINE] for line in raw_lines if line.strip()]
    body = "\n".join(raw_lines).strip()
    if not body or "\x00" in body:
        result = _match(ContentType.UNKNOWN, 0.0, "fallback", "unusable_sample")
    else:
        result = (
            _html(body)
            or _mixed(_sections(raw_lines))
            or _wrapper(lines)
            or _structured(body, lines, hint)
        )
        if result is None:
            if body.startswith(("{", "[", "<")) or not any(c.isalnum() for c in body):
                result = _match(ContentType.UNKNOWN, 0.2, "fallback", "ambiguous_structure")
            else:
                result = _match(ContentType.PLAIN_TEXT, 0.55, "fallback", "unstructured_text")
    if clipped or long_line:
        return result.model_copy(
            update={"truncated": True, "confidence": min(result.confidence, 0.75)}
        )
    return result
