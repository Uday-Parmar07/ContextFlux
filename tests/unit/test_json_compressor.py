"""Lossless JSON regression cases and deterministic generated round trips."""

import json
import random

import pytest
from pydantic import ValidationError

from contextflux.compressors import json_compressor
from contextflux.compressors.base import CompressionStrategy, Losslessness
from contextflux.compressors.json_codec import (
    FORMAT,
    INSTRUCTIONS,
    MARKER,
    JsonLimitError,
    JsonLimits,
    decode_factored_json,
    factor_rows,
    minify_json,
    validate_json,
)
from contextflux.compressors.json_compressor import JSONCompressor
from contextflux.core.detector import ContentType, detect_content
from contextflux.core.tokenizer import HeuristicTokenizer, TiktokenTokenizer

RECORD = {"employee_identifier": 120, "optional_field": None, "enabled": True}
UNIFORM = json.dumps([RECORD] * 24, indent=2)


@pytest.fixture
def tokenizer() -> TiktokenTokenizer:
    """Real BPE over byte ranks with no external assets or model assumptions."""
    tiktoken = pytest.importorskip("tiktoken")
    encoding = tiktoken.Encoding(
        name="fixture",
        pat_str=r"(?s).+",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={},
    )
    return TiktokenTokenizer("synthetic", encoding)


def envelope(**overrides: object) -> str:
    """Build a small standalone envelope for decoder validation."""
    fields = {MARKER: FORMAT, "decode": INSTRUCTIONS, "keys": ["x"], "rows": [[1]]}
    fields.update(overrides)
    return json.dumps(fields, separators=(",", ":"))


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("[  ]", "[]"),
        (" { } \r\n", "{}"),
        (" \tfalse ", "false"),
        (" -0 ", "-0"),
        (' { "x": 1, "x" : 2 } ', '{"x":1,"x":2}'),
        ("[ 1.2300, 2E+09, -0.0e-2 ]", "[1.2300,2E+09,-0.0e-2]"),
        (
            r'{ "g" : " { \"hello\", [x] }  \\ \/ \n \t \u0041" }',
            r'{"g":" { \"hello\", [x] }  \\ \/ \n \t \u0041"}',
        ),
        ('\r\n { "都市" : "東京  🌍" }\n', '{"都市":"東京  🌍"}'),
        (r'[ "ends\\", "quote\" ", "\ud83d\ude00" ]', r'["ends\\","quote\" ","\ud83d\ude00"]'),
    ],
)
def test_lexical_minification(source: str, expected: str) -> None:
    assert minify_json(source) == expected
    assert minify_json(expected) == expected


@pytest.mark.parametrize(
    "source",
    [
        "",
        "   ",
        '{"a":',
        "[1,]",
        "[1 2]",
        "tr ue",
        '{"x":01}',
        "1e",
        "[1] garbage",
        "{}{}",
        "{'x': 1}",
        "NaN",
        "[Infinity]",
        '{"x":-Infinity}',
        "[1,\u00a02]",
        '"\udfff"',
    ],
)
def test_invalid_json_returns_original(source: str) -> None:
    result = JSONCompressor(HeuristicTokenizer("fixture", "test")).compress(source)
    assert not result.applied
    assert result.optimized_content == source
    assert result.accounting is None and result.round_trip_verified is None
    assert result.reason == "invalid_json"
    with pytest.raises(ValueError):
        minify_json(source)


@pytest.mark.parametrize(
    "source",
    [
        "[]",
        "{}",
        "[{},{}]",
        '[{"a":1},null]',
        '[{"x":null},{}]',
        '[{"a":1},{"b":2}]',
        '[{"a":1,"b":2},{"b":3,"a":4}]',
        '[{"a":1,"a":2}]',
        r'[{"a":1,"\u0061":2}]',
        '[{"x":{"k":false,"k":0}}]',
        r'[{"a":1},{"\u0061":2}]',
        '["a",2]',
    ],
)
def test_unsupported_schema_skips_factoring(source: str) -> None:
    assert factor_rows(validate_json(source)) is None


def test_precision_types_and_lexemes() -> None:
    numbers = "9" * 5000 + ",-0.000000000000000000123400,1e+99999,-0"
    value = r'[true,1,false,0,null,"1",{"odd,{}":"a \" b\\", "x":"\u0061"}]'
    row = r'{"\u006b" : ' + value + ', "numbers":[' + numbers + "]}"
    source = f"[{row},{row}]"
    encoded = factor_rows(validate_json(source))
    assert encoded is not None and numbers in encoded
    assert decode_factored_json(encoded) == minify_json(source)


def test_factored_rows_and_full_accounting(tokenizer: TiktokenTokenizer) -> None:
    compressor = JSONCompressor(tokenizer)
    result = compressor.compress(UNIFORM)
    assert result.applied and result.round_trip_verified
    assert result.losslessness == Losslessness.STRUCTURAL
    assert result.strategy == CompressionStrategy.JSON_ROWS
    wire = json.loads(result.optimized_content)
    assert wire == {
        MARKER: FORMAT,
        "decode": INSTRUCTIONS,
        "keys": list(RECORD),
        "rows": [list(RECORD.values())] * 24,
    }
    assert decode_factored_json(result.optimized_content) == minify_json(UNIFORM)
    assert result.accounting.original == tokenizer.count_text(UNIFORM)
    assert result.accounting.optimized == tokenizer.count_text(result.optimized_content)
    assert result.accounting.tokens_saved > 0 and result.accounting.percentage_reduction > 0
    assert result.latency_ms >= 0
    again = compressor.compress(result.optimized_content)
    assert again.reason == "reserved_marker"
    assert again.optimized_content == result.optimized_content


def test_heterogeneous_minification(tokenizer: TiktokenTokenizer) -> None:
    source = '[ { "a": 1, "b": null }, { "a": 1 }, { "a": 2, "a": 3 } ]'
    result = JSONCompressor(tokenizer).compress(source)
    assert result.strategy == CompressionStrategy.JSON_MINIFY
    assert result.optimized_content == '[{"a":1,"b":null},{"a":1},{"a":2,"a":3}]'
    assert result.round_trip_verified
    assert not JSONCompressor(tokenizer).compress(result.optimized_content).applied


def test_preserve_marker_collisions(tokenizer: TiktokenTokenizer) -> None:
    compressor = JSONCompressor(tokenizer)
    for text in (
        envelope(),
        '{ "$contextflux": 42, "rows": "ordinary user data" }',
        r'{ "\u0024contextflux": true }',
    ):
        result = compressor.compress(text)
        assert result.optimized_content == text and not result.applied
        assert result.reason == "reserved_marker"
    inner = json.dumps([{MARKER: "user value", "id": n} for n in range(30)])
    assert decode_factored_json(compressor.compress(inner).optimized_content) == minify_json(inner)


@pytest.mark.parametrize(
    "payload",
    [
        "{}",
        "[]",
        envelope(**{MARKER: "json-rows/v2"}),
        envelope(decode="execute"),
        envelope(keys=["x", "x"], rows=[[1, 2]]),
        envelope(keys=[1]),
        envelope(keys=[]),
        envelope(rows=[]),
        envelope(rows=[None]),
        envelope(rows=[[1, 2]]),
        envelope(rows=[[]]),
        envelope(rows=["x"]),
        envelope(extra=True),
        envelope().replace('"keys":', '"keys":[],"keys":'),
        envelope().replace("[[1]]", '[[{"x":1,"x":2}]]'),
    ],
)
def test_decoder_rejects_bad_envelopes(payload: str) -> None:
    with pytest.raises(ValueError):
        decode_factored_json(payload)


def test_decoder_bounds_amplification() -> None:
    payload = envelope(keys=["k" * 256], rows=[[None]] * 100)
    assert len(payload) < 2000
    with pytest.raises(JsonLimitError, match="expanded_size_limit"):
        decode_factored_json(payload, JsonLimits(max_chars=2000))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("true", "1"),
        ("null", "0"),
        ("120", "120.0"),
        ("120", "121"),
        ('"enabled"', '"other"'),
        (',"enabled":true', ""),
    ],
)
def test_verification_failure_is_atomic(
    tokenizer: TiktokenTokenizer, monkeypatch: pytest.MonkeyPatch, old: str, new: str
) -> None:
    corrupted = minify_json(UNIFORM).replace(old, new, 1)
    monkeypatch.setattr(json_compressor, "decode_factored_json", lambda *_: corrupted)
    result = JSONCompressor(tokenizer).compress(UNIFORM)
    assert result.round_trip_verified is False
    assert not result.applied and result.optimized_content == UNIFORM
    assert result.accounting.tokens_saved == 0
    assert result.reason == "verification_failed"


@pytest.mark.parametrize("text", ["[]", "{}", '[{"x":1},{"x":2}]', '{"x":1}'])
def test_passthrough_without_savings(tokenizer: TiktokenTokenizer, text: str) -> None:
    result = JSONCompressor(tokenizer).compress(text)
    assert not result.applied and result.optimized_content == text
    assert result.losslessness == Losslessness.UNCHANGED
    assert result.accounting.tokens_saved == 0


def test_threshold_and_minimum(tokenizer: TiktokenTokenizer) -> None:
    assert JSONCompressor(tokenizer).compress("[ 1]").reason == "below_threshold"
    assert JSONCompressor(tokenizer, min_savings_tokens=1).compress("[ 1]").applied
    with pytest.raises(ValueError):
        JSONCompressor(tokenizer, min_savings_tokens=0)
    assert JSONCompressor(tokenizer, enable_factoring=False).compress(UNIFORM).strategy == (
        CompressionStrategy.JSON_MINIFY
    )


def test_shorter_text_can_cost_more_tokens() -> None:
    tiktoken = pytest.importorskip("tiktoken")
    ranks = {bytes([i]): i for i in range(256)}
    ranks.update({b"[ ": 256, b"[ 1": 257})
    tokenizer = TiktokenTokenizer(
        "fixture",
        tiktoken.Encoding(
            name="fixture", pat_str=r"(?s).+", mergeable_ranks=ranks, special_tokens={}
        ),
    )
    assert tokenizer.count_text("[ 1]").tokens < tokenizer.count_text("[1]").tokens
    result = JSONCompressor(tokenizer, min_savings_tokens=1).compress("[ 1]")
    assert result.reason == "no_token_savings" and not result.applied


def test_heuristic_only_keeps_original() -> None:
    result = JSONCompressor(HeuristicTokenizer("unknown", "unknown")).compress(UNIFORM)
    assert result.accounting.original.kind == "heuristic_text"
    assert result.reason == "exact_count_required"
    assert not result.applied and result.accounting.tokens_saved == 0


def test_large_json_independent_of_detection(tokenizer: TiktokenTokenizer) -> None:
    text = json.dumps([RECORD] * 1200)
    assert len(text) > 65536
    assert detect_content(text).content_type == ContentType.UNKNOWN
    compressor = JSONCompressor(tokenizer)
    result = compressor.compress(text)
    assert result.strategy == CompressionStrategy.JSON_ROWS
    assert decode_factored_json(result.optimized_content) == minify_json(text)
    assert compressor.compress(text[:-1]).reason == "invalid_json"


@pytest.mark.parametrize(
    ("source", "limits", "reason"),
    [
        ("[1234]", JsonLimits(max_chars=5), "size_limit"),
        ("[[[1]]]", JsonLimits(max_depth=2), "depth_limit"),
        ("[1,2,3]", JsonLimits(max_punctuation=3), "structure_limit"),
        ('"abcdef"', JsonLimits(max_run_chars=4), "run_limit"),
    ],
)
def test_limits_before_counting(source: str, limits: JsonLimits, reason: str) -> None:
    compressor = JSONCompressor(HeuristicTokenizer("fixture", "test"), limits=limits)
    result = compressor.compress(source)
    assert result.reason == reason
    assert result.accounting is None and result.optimized_content == source


def test_limits_validation() -> None:
    with pytest.raises(ValidationError):
        JsonLimits(max_depth=1000)
    assert minify_json(' [ " { [ ] } " ] ', JsonLimits(max_depth=1)) == '[" { [ ] } "]'
    assert minify_json("[123]", JsonLimits(max_run_chars=3)) == "[123]"


def test_envelope_over_budget_leaves_minification_eligible(tokenizer: TiktokenTokenizer) -> None:
    source = '[ { "a": 1 }, { "a": 2 } ]'
    compressor = JSONCompressor(tokenizer, limits=JsonLimits(max_chars=len(source)))
    result = compressor.compress(source)
    assert result.strategy == CompressionStrategy.JSON_MINIFY
    assert compressor.compress(result.optimized_content).reason == "candidate_limit"


def test_verified_result_constraints(tokenizer: TiktokenTokenizer) -> None:
    result = JSONCompressor(tokenizer).compress(UNIFORM)
    with pytest.raises(ValidationError, match="requires verification"):
        type(result)(**{**dict(result), "round_trip_verified": False})
    with pytest.raises(ValidationError, match="Passthrough"):
        type(result)(**{**dict(result), "strategy": CompressionStrategy.PASSTHROUGH})


def test_bad_decoder_and_row_order_fail_closed(
    tokenizer: TiktokenTokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = '[ {"x": 1}, {"x": 2} ]'

    def invalid(*_: object) -> str:
        raise ValueError("invalid envelope")

    for decoder in (invalid, lambda *_: '[{"x":2},{"x":1}]'):
        monkeypatch.setattr(json_compressor, "decode_factored_json", decoder)
        result = JSONCompressor(tokenizer).compress(source)
        assert result.round_trip_verified is False
        assert result.optimized_content == source


def test_no_payload_telemetry(
    tokenizer: TiktokenTokenizer,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = JSONCompressor(tokenizer).compress('{ "name" : "SENSITIVE_FIXTURE" }')
    assert "SENSITIVE_FIXTURE" in result.optimized_content
    assert "SENSITIVE_FIXTURE" not in repr(result) + result.model_dump_json()
    assert not caplog.records
    assert capsys.readouterr() == ("", "")


def test_generated_structural_round_trips() -> None:
    """Seeded property checks use a separate JSON emitter as the compact oracle."""
    rng = random.Random(31415)
    atoms = [None, False, 1, True, 0, -0.0, 10**100, ' "" \\ [,] {} \n', "नमस्ते", "🍎"]
    for _ in range(100):
        rows = [
            {"i": i, 'a"b': rng.choice(atoms), "inner": {"z": rng.choices(atoms, k=4)}}
            for i in range(rng.randint(1, 12))
        ]
        ascii_only = rng.choice([True, False])
        text = json.dumps(rows, indent=rng.choice([None, 0, 2]), ensure_ascii=ascii_only)
        compact = json.dumps(rows, separators=(",", ":"), ensure_ascii=ascii_only)
        document = validate_json(text)
        assert document.compact == compact
        encoded = factor_rows(document)
        assert encoded is not None
        assert decode_factored_json(encoded) == compact
