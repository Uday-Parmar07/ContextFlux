"""Verify selection, mandatory evidence and complete-task protection on flat arrays."""

import json

import pytest

from contextflux.compressors.json_compressor import JSONCompressor
from contextflux.compressors.policy import CompressionPolicy, ScoreWeights
from contextflux.compressors.statistical_json import StatisticalJSONCompressor
from contextflux.core.tokenizer import HeuristicTokenizer
from contextflux.retrieval.memory import InMemoryContextStore

pytestmark = pytest.mark.anyio


def data():
    return [
        {"id": f"item-{i}", "status": "ok", "reading": i % 5, "tag": "example"} for i in range(120)
    ]


def policy(**kwargs):
    return CompressionPolicy(mode="recoverable_lossy", **kwargs)


async def test_determinism_order_and_mandatory_evidence(byte_tokenizer, scope):
    rows = data()
    rows[22]["reading"] = 300
    rows[31]["status"] = "critical"
    rows[43]["tag"] = "unusual"
    rows[46]["reading"] = None
    del rows[55]["reading"]
    rows[64] = rows[63].copy()
    content = json.dumps(rows)
    store = InMemoryContextStore()
    config = policy(
        target_tokens=1300,
        query="find item-78",
        first_records=2,
        last_records=2,
        preserve_indices=frozenset({63, 64}),
    )
    compressor = StatisticalJSONCompressor(byte_tokenizer, store, config)
    previous = None
    for _ in range(2):
        result = await compressor.compress(content, scope=scope)
        assert result.losslessness == "recoverable_lossy"
        envelope = json.loads(result.optimized_content)
        indices = envelope["indices"]
        assert indices == sorted(set(indices))
        assert {0, 1, 22, 31, 43, 46, 55, 63, 64, 78, 118, 119} <= set(indices)
        assert result.selection.mandatory == 12
        assert envelope["records"] == [rows[i] for i in indices]
        assert envelope["incomplete"] and envelope["total"] == 120
        assert envelope["retained"] == len(indices)
        assert envelope["omitted"] == 120 - len(indices) == result.selection.omitted
        assert envelope["reference"] == result.selection.reference
        assert result.accounting.optimized == byte_tokenizer.count_text(result.optimized_content)
        assert result.accounting.optimized.tokens <= 1300
        assert (
            result.accounting.optimized.tokens
            < JSONCompressor(byte_tokenizer).compress(content).accounting.optimized.tokens
        )
        if previous is not None:
            assert previous["indices"] == indices and previous["reference"] != envelope["reference"]
        previous = envelope


async def test_preserve_numeric_and_escape_lexemes(byte_tokenizer, scope):
    row = r'{"reading":123456789012345678901234567890.1200E-4,"x":"\u6771\/\n"}'
    content = "[" + ",".join([row] * 80) + "]"
    result = await StatisticalJSONCompressor(
        byte_tokenizer, InMemoryContextStore(), policy(target_tokens=800)
    ).compress(content, scope=scope)
    assert result.optimized_content.count(row) == result.selection.retained


async def test_explicit_weights_and_exact_identifier(byte_tokenizer, scope):
    rows = data()
    rows[45]["tag"] = "needle in a field"
    config = policy(
        query="item-5 needle",
        target_tokens=600,
        preferred_indices=frozenset({38}),
        weights=ScoreWeights(preference=1, query=1, uniqueness=0, numeric=0, rarity=0, position=0),
    )
    result = await StatisticalJSONCompressor(
        byte_tokenizer, InMemoryContextStore(), config
    ).compress(json.dumps(rows), scope=scope)
    indices = json.loads(result.optimized_content)["indices"]
    assert {5, 38, 45} <= set(indices)
    assert not set(range(50, 60)).intersection(indices)
    assert result.selection.mandatory == 4  # two boundaries, rare tag and identifier


@pytest.mark.parametrize(
    "key,value",
    [
        ("success", False),
        ("error", "E42"),
        ("status_code", 503),
        ("message", "request FAILED"),
        ("status", "build_error"),
        ("message", "ConnectionError: service unavailable"),
        ("error_code", 42),
        ("fatal", True),
    ],
)
async def test_failures_are_hard_even_without_anomaly_protection(byte_tokenizer, scope, key, value):
    rows = data()
    for i, row in enumerate(rows):
        row[key] = value if i == 60 else {str: "ok", int: 200, bool: True}[type(value)]
        if key in {"error", "fatal", "error_code"} and i != 60:
            row[key] = type(value)()
    config = policy(target_tokens=600, preserve_anomalies=False)
    result = await StatisticalJSONCompressor(
        byte_tokenizer, InMemoryContextStore(), config
    ).compress(json.dumps(rows), scope=scope)
    assert 60 in json.loads(result.optimized_content)["indices"]
    assert result.selection.mandatory == 3


@pytest.mark.parametrize(
    "query",
    [
        "enumerate items",
        "show all records",
        "sum prices",
        "Count requests",
        "compare rows",
        "exact total",
        "how many entries",
        "how often did it occur",
        "maximum reading",
        "find duplicates",
        "calculate average",
        "list every item",
        "top 10",
        "full inventory",
        "number of records",
        "which value occurs most often",
    ],
)
async def test_exhaustive_queries_keep_complete_input(byte_tokenizer, scope, query):
    content = json.dumps(data())
    store = InMemoryContextStore()
    config = policy(query=query, target_tokens=500)
    result = await StatisticalJSONCompressor(byte_tokenizer, store, config).compress(
        content, scope=scope
    )
    assert (
        result.optimized_content
        == JSONCompressor(byte_tokenizer).compress(content).optimized_content
    )
    assert (await store.stats(scope=scope)).entries == 0


@pytest.mark.parametrize(
    "content",
    [
        "",
        "[]",
        "{}",
        '[{"x":1}]',
        '[{"a":1},',
        '[{"a":NaN}]',
        json.dumps(list(range(100))),
        json.dumps([{"a": [1]}] * 100),
        json.dumps([{"a": 1}, {"a": True}] * 60),
        json.dumps([{"x": 1}, {"y": 2}] * 60),
        "[" + ",".join(['{"x":1,"x":2}'] * 80) + "]",
        json.dumps([{"x": 1}, 42] * 80),
        json.dumps({"$contextflux": "json_subset_v1"}),
    ],
)
async def test_unsupported_inputs_never_sample(byte_tokenizer, scope, content):
    store = InMemoryContextStore()
    result = await StatisticalJSONCompressor(
        byte_tokenizer, store, policy(target_tokens=350)
    ).compress(content, scope=scope)
    assert result.selection is None and (await store.stats(scope=scope)).entries == 0


@pytest.mark.parametrize(
    "config",
    [
        CompressionPolicy(),
        policy(require_complete=True),
        policy(target_tokens=1),
        policy(max_payload_bytes=50),
        policy(max_records=30),
        policy(max_fields=2),
        policy(preserve_fields=frozenset({"id"}), target_tokens=1000),
        policy(preserve_indices=frozenset({121}), target_tokens=1000),
        policy(retention_ratio=1.0),
    ],
)
async def test_safety_gates(byte_tokenizer, scope, config):
    store = InMemoryContextStore()
    result = await StatisticalJSONCompressor(byte_tokenizer, store, config).compress(
        json.dumps(data()), scope=scope
    )
    assert result.selection is None and result.storage_status == "unused"
    assert (await store.stats(scope=scope)).entries == 0


async def test_no_heuristic_or_unscoped_selection(scope, byte_tokenizer):
    content = json.dumps(data())
    for tokenizer in (HeuristicTokenizer("other", "unsupported"), byte_tokenizer):
        compressor = StatisticalJSONCompressor(tokenizer, None, policy(target_tokens=600))
        assert (await compressor.compress(content, scope=scope)).optimized_content == content
        with pytest.raises(TypeError):
            await compressor.compress(content, scope=None)


@pytest.mark.parametrize(
    "settings,expected",
    [
        ({"z_threshold": 3.0, "mad_threshold": 100.0}, 4),
        ({"z_threshold": 100.0, "mad_threshold": 3.5}, 4),
        ({"z_threshold": 100.0, "mad_threshold": 100.0}, 3),
        ({"rarity_threshold": 0.001}, 3),
        ({"preserve_anomalies": False}, 2),
    ],
)
async def test_anomaly_thresholds_are_independent(byte_tokenizer, scope, settings, expected):
    rows = data()
    rows[50]["reading"] = 20
    rows[60]["tag"] = "standby"
    result = await StatisticalJSONCompressor(
        byte_tokenizer, InMemoryContextStore(), policy(target_tokens=800, **settings)
    ).compress(json.dumps(rows), scope=scope)
    assert result.selection.mandatory == expected


async def test_plain_keyword_is_soft_and_matches_whole_terms(byte_tokenizer, scope):
    rows = data()
    rows[51]["tag"] = "needlepoint"
    rows[52]["tag"] = "a needle here"
    config = policy(
        query="NEEDLE",
        target_tokens=550,
        preserve_anomalies=False,
        weights=ScoreWeights(query=1, numeric=0, rarity=0, uniqueness=0, position=0),
    )
    result = await StatisticalJSONCompressor(
        byte_tokenizer, InMemoryContextStore(), config
    ).compress(json.dumps(rows), scope=scope)
    indices = json.loads(result.optimized_content)["indices"]
    assert 52 in indices and 51 not in indices
    assert result.selection.mandatory == 2
