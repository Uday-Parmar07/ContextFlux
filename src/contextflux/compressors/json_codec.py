"""Strict JSON validation and the self-contained ContextFlux rows v1 wire format."""

import json
from collections.abc import Iterator
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

MARKER = "$contextflux"
FORMAT = "json-rows/v1"
INSTRUCTIONS = "Zip keys with each row in order to rebuild the array of objects."


class JsonLimits(BaseModel):
    """Per-document budgets, independent of the detector's prefix scan."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    max_chars: int = Field(default=1_000_000, gt=0)
    max_depth: int = Field(default=64, ge=1, le=256)
    max_punctuation: int = Field(default=200_000, gt=0)
    max_run_chars: int = Field(default=16_384, gt=0)


DEFAULT_LIMITS = JsonLimits()


class JsonLimitError(ValueError):
    """A document or expanded representation exceeds a configured budget."""


class VerificationError(ValueError):
    """The transformed representation could not be verified."""


@dataclass(frozen=True, slots=True)
class _Number:
    # JSON numbers never become floats or integers. In particular true != 1.
    spelling: str


def _reject_constant(_: str) -> None:
    raise ValueError("Nonstandard numeric constant")


def _parse(text: str) -> tuple[object, bool]:
    """Preserve ordered pairs (including duplicates), arrays and typed numbers."""
    duplicates = False

    def pairs(items: list[tuple[str, object]]) -> tuple[tuple[str, object], ...]:
        nonlocal duplicates
        if len(dict(items)) != len(items):
            duplicates = True
        return tuple(items)

    try:
        root = json.loads(
            text,
            object_pairs_hook=pairs,
            parse_int=_Number,
            parse_float=_Number,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError):
        raise ValueError("Invalid JSON document") from None
    return root, duplicates


def _scan(text: str, limits: JsonLimits) -> str:
    """Check budgets before parsing or tokenizing. Copy non-whitespace spans verbatim."""
    if len(text) > limits.max_chars:
        raise JsonLimitError("size_limit")
    depth = punctuation = run = start = 0
    quoted = escaped = False
    pieces: list[str] = []
    for index, char in enumerate(text):
        if quoted or char not in "{}[]:,":
            run += 1
            if run > limits.max_run_chars:
                raise JsonLimitError("run_limit")
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in " \t\r\n":
            if start < index:
                pieces.append(text[start:index])
            start = index + 1
        elif char in "{}[]:,":
            run = 0
            punctuation += 1
            if punctuation > limits.max_punctuation:
                raise JsonLimitError("structure_limit")
            if char in "[{":
                depth += 1
                if depth > limits.max_depth:
                    raise JsonLimitError("depth_limit")
            elif char in "]}":
                depth -= 1
                if depth < 0:
                    raise ValueError("Invalid JSON nesting")
    if not start:
        return text
    pieces.append(text[start:])
    return "".join(pieces)


@dataclass(frozen=True, slots=True, repr=False)
class JsonDocument:
    """Validated compact text with only the metadata needed for candidate generation."""

    compact: str
    duplicates: bool
    reserved: bool


def validate_json(text: str, limits: JsonLimits = DEFAULT_LIMITS) -> JsonDocument:
    """Validate the original before accepting any whitespace changes."""
    compact = _scan(text, limits)
    # Reject raw lone surrogates. Escaped Unicode spellings remain untouched.
    text.encode("utf-8")
    original, duplicates = _parse(text)
    if compact != text:
        try:
            restored, _ = _parse(compact)
        except ValueError:
            raise VerificationError("Invalid compact representation") from None
        if original != restored:
            raise VerificationError("Minification changed JSON structure")
    reserved = isinstance(original, tuple) and any(key == MARKER for key, _ in original)
    return JsonDocument(compact, duplicates, reserved)


def minify_json(text: str, limits: JsonLimits = DEFAULT_LIMITS) -> str:
    """Return validated JSON with insignificant whitespace removed or raise ValueError."""
    return validate_json(text, limits).compact


# Use the standard decoder only to locate boundaries in already validated text.
# Slicing the source retains every literal spelling, including escaped field names.
_BOUNDARY = json.JSONDecoder(parse_int=str, parse_float=str)


def _members(container: str) -> Iterator[tuple[str, str]]:
    """Yield raw (key, value) lexemes. Array elements have an empty key."""
    position = 1
    while position < len(container) - 1:
        key = ""
        if container[0] == "{":
            _, end = _BOUNDARY.raw_decode(container, position)
            key = container[position:end]
            position = end + 1  # colon
        _, end = _BOUNDARY.raw_decode(container, position)
        yield key, container[position:end]
        position = end + 1  # comma or closing delimiter


def array_elements(document: JsonDocument) -> Iterator[str]:
    """Yield the original compact lexemes of a validated top-level array."""
    if not document.compact.startswith("["):
        raise ValueError("Expected a JSON array")
    for _, element in _members(document.compact):
        yield element


def factor_rows(document: JsonDocument) -> str | None:
    """Build a candidate only for nonempty, uniform object arrays with unique keys."""
    if document.duplicates or not document.compact.startswith("[{"):
        return None
    columns: tuple[str, ...] = ()
    rows: list[str] = []
    for record in array_elements(document):
        if not record.startswith("{") or record == "{}":
            return None
        keys, values = zip(*_members(record), strict=True)
        if not columns:
            columns = keys
        elif columns != keys:
            return None
        rows.append("[" + ",".join(values) + "]")
    header = json.dumps({MARKER: FORMAT, "decode": INSTRUCTIONS}, separators=(",", ":"))
    return header[:-1] + ',"keys":[' + ",".join(columns) + '],"rows":[' + ",".join(rows) + "]}"


def decode_factored_json(text: str, limits: JsonLimits = DEFAULT_LIMITS) -> str:
    """Explicitly decode a v1 envelope into compact JSON, bounding key expansion."""
    document = validate_json(text, limits)
    if not document.reserved or document.duplicates:
        raise ValueError("Expected an unambiguous ContextFlux envelope")
    fields = {json.loads(k): v for k, v in _members(document.compact)}
    if (
        fields.keys() != {MARKER, "decode", "keys", "rows"}
        or json.loads(fields[MARKER]) != FORMAT
        or json.loads(fields["decode"]) != INSTRUCTIONS
        or not fields["keys"].startswith("[")
        or not fields["rows"].startswith("[")
    ):
        raise ValueError("Invalid envelope or unsupported version")

    keys = [key for _, key in _members(fields["keys"])]
    if not keys or any(not key.startswith('"') for key in keys):
        raise ValueError("Expected nonempty string column list")
    if len(set(map(json.loads, keys))) != len(keys):
        raise ValueError("Duplicate column names")
    records: list[str] = []
    size = 2  # array brackets
    key_size = sum(map(len, keys)) + len(keys)  # quoted keys and colons
    for _, row in _members(fields["rows"]):
        if not row.startswith("["):
            raise ValueError("Expected a row array")
        values = [value for _, value in _members(row)]
        if len(values) != len(keys):
            raise ValueError("Row width differs from key count")
        size += len(row) + key_size + bool(records)
        if size > limits.max_chars:
            raise JsonLimitError("expanded_size_limit")
        members = (key + ":" + value for key, value in zip(keys, values, strict=True))
        records.append("{" + ",".join(members) + "}")
    if not records:
        raise ValueError("Expected at least one row")
    decoded = "[" + ",".join(records) + "]"
    _scan(decoded, limits)
    return decoded
