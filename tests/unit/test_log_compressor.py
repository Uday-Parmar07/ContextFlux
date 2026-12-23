"""Physical lines, stack blocks, exact runs and conservative log recognition."""

import json

import pytest

from contextflux.compressors.log_compressor import LogCompressor, parse_line
from contextflux.compressors.policy import CompressionPolicy
from contextflux.retrieval.memory import InMemoryContextStore

pytestmark = pytest.mark.anyio


def policy(**options):
    return CompressionPolicy(mode="recoverable_lossy", **options)


def stream():
    return [
        f"2026-01-01T00:{i // 60:02}:{i % 60:02}Z INFO request id={i} status=200"
        for i in range(180)
    ]


@pytest.mark.parametrize(
    "text,level,critical",
    [
        ("INFO: cache warm", "INFO", False),
        ("[WARN] low memory", "WARN", False),
        ("[CRITICAL] abort", "CRITICAL", True),
        ("FATAL: stopped", "FATAL", True),
        ('127.0.0.1 - - [01/Jan/2026:00:00:00 +0000] "GET / HTTP/1.1" 503 12', "ERROR", True),
        ("tests/test_a.py::test_a FAILED", "ERROR", True),
        ("FAIL suite", "ERROR", True),
        ("BUILD SUCCESS", "UNKNOWN", True),
        ("INFO status=404", "INFO", True),
    ],
)
def test_severity_and_criticality(text, level, critical):
    line = parse_line(text)
    assert line.recognized and line.severity == level and line.critical is critical


async def test_trace_blocks_distinct_errors_context_and_timestamps(byte_tokenizer, scope):
    raw = stream()
    raw[40:46] = [
        "ERROR disk E-1",
        "Traceback (most recent call last):",
        '  File "f.py", line 5',
        "    raise ValueError(code)",
        "",
        "ValueError: 509",
    ]
    raw[60:64] = [
        "CRITICAL disk E-2",
        "java.lang.RuntimeException: 23",
        "    at app.Foo.run(Foo.java:5)",
        "Caused by: io.Exception: 3",
    ]
    raw[80] = "INFO: exit code 0"
    raw[100] = "INFO: id=abc-81"
    raw[130] = "[ERROR] disk E-3"
    raw[131] = "[ERROR] disk E-4"
    text = "\r\n".join(raw)
    config = policy(target_tokens=2500, query="abc-81", context_lines=2)
    result = await LogCompressor(byte_tokenizer, InMemoryContextStore(), config).compress(
        text, scope=scope
    )
    env = json.loads(result.optimized_content)
    indices = env["indices"]
    expected = {
        0,
        179,
        *range(38, 48),
        *range(58, 66),
        *range(78, 83),
        *range(98, 103),
        *range(128, 134),
    }
    assert expected <= set(indices)
    assert indices == sorted(indices)
    assert env["records"] == [[raw[i], 1] for i in indices]
    assert env["first_timestamp"] == raw[0].split()[0]
    assert env["last_timestamp"] == raw[-1].split()[0]
    assert result.accounting.optimized.tokens <= 2500


async def test_exact_consecutive_repetitions_only(byte_tokenizer, scope):
    raw = ["INFO: start"] + ["INFO: tick 12"] * 50 + ["INFO: tick 13"] * 50 + ["INFO: tick 12"] * 50
    raw += ["ERROR: abc"] * 2 + ["INFO: done"]
    config = policy(context_lines=0)
    result = await LogCompressor(byte_tokenizer, InMemoryContextStore(), config).compress(
        "\n".join(raw), scope=scope
    )
    env = json.loads(result.optimized_content)
    assert env["indices"] == [0, 1, 51, 101, 151, 152, 153]
    assert env["records"] == [
        [raw[i], n] for i, n in zip(env["indices"], [1, 50, 50, 50, 1, 1, 1], strict=True)
    ]
    assert result.selection.omitted == 147


async def test_build_summary_and_explicit_line_selection(byte_tokenizer, scope):
    raw = [f"tests/test_build.py::test_{i} PASSED" for i in range(120)]
    raw[40] = "tests/test_build.py::test_40 FAILED"
    raw[94] = "=== 119 passed, 1 failed ==="
    raw[95] = "BUILD FAILED"
    config = policy(context_lines=0, preserve_indices=frozenset({50}), target_tokens=600)
    result = await LogCompressor(byte_tokenizer, InMemoryContextStore(), config).compress(
        "\n".join(raw), scope=scope
    )
    assert {0, 40, 50, 94, 95, 119} <= set(json.loads(result.optimized_content)["indices"])


@pytest.mark.parametrize(
    "text",
    [
        "A sentence containing ERROR and WARNING.\n" * 100,
        "Summary of today's work\n" * 100,
        "INFO: event\n" * 100 + "unrelated prose",
        "ERROR: every line matters\n" * 100,
        "INFO: a\n" * 2,
        "",
        "INFO: a\x00\n" * 100,
        "INFO: " + ("x" * 8200),
    ],
)
async def test_unsupported_or_no_safe_omissions(byte_tokenizer, scope, text):
    store = InMemoryContextStore()
    result = await LogCompressor(byte_tokenizer, store, policy()).compress(text, scope=scope)
    assert result.optimized_content == text and result.selection is None
    assert (await store.stats(scope=scope)).entries == 0


@pytest.mark.parametrize(
    "config",
    [
        CompressionPolicy(),
        policy(query="count events"),
        policy(preserve_fields=frozenset({"timestamp"})),
        policy(target_tokens=5),
    ],
)
async def test_log_passthrough_policy(byte_tokenizer, scope, config):
    source = "\n".join(stream())
    result = await LogCompressor(byte_tokenizer, InMemoryContextStore(), config).compress(
        source, scope=scope
    )
    assert not result.applied and result.optimized_content == source
