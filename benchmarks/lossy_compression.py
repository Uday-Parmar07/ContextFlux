"""Offline Phase 5 comparison with independently labeled synthetic evidence."""

import asyncio
import json
import os
import platform
from collections import Counter
from dataclasses import dataclass
from statistics import median, quantiles
from time import perf_counter_ns

import tiktoken

from contextflux.compressors.base import CompressionResult, CompressionStrategy
from contextflux.compressors.json_codec import decode_factored_json
from contextflux.compressors.log_compressor import LogCompressor
from contextflux.compressors.policy import CompressionPolicy
from contextflux.compressors.statistical_json import StatisticalJSONCompressor
from contextflux.core.tokenizer import TiktokenTokenizer, get_tokenizer
from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.schemas import ContextScope

SCOPE = ContextScope(tenant_id="fixture", conversation_id="benchmark")
RATIO = 0.25


@dataclass(frozen=True, repr=False)
class Case:
    name: str
    source: str
    mandatory: set[int]
    evidence: set[int]
    logs: bool = False
    query: str = ""


def datasets() -> list[Case]:
    """Label boundaries, events and evidence independently of the production parser."""
    cases = []
    for name in ("repeated", "unique", "failure", "outlier", "category", "series", "query"):
        rows = []
        for i in range(200):
            row = {"id": f"job-{i:03}", "state": "running", "reading": 10 + i % 5}
            if name == "repeated":
                row = {"service": "catalog", "region": "east", "state": "running"}
            elif name == "unique":
                row["state"] = f"stage-{i:03}"
            elif name == "failure" and i == 93:
                row["state"] = "failed"
            elif name == "outlier" and i == 93:
                row["reading"] = 9000
            elif name == "category" and i == 93:
                row["state"] = "standby"
            elif name == "series":
                row["minute"] = i
            rows.append(row)
        mandatory = {0, 199}
        if name in {"failure", "outlier", "category", "query"}:
            mandatory.add(93)
        cases.append(
            Case(
                name,
                json.dumps(rows, separators=(",", ":")),
                mandatory,
                {0} if name == "repeated" else {93},
                query="find job-093" if name == "query" else "",
            )
        )

    server = [
        f"2026-01-01T00:{i // 60:02}:{i % 60:02}Z INFO GET /api status=200" for i in range(200)
    ]
    server[93] = "2026-01-01T00:01:33Z ERROR GET /api status=503 request=r-93"
    cases.append(Case("server", "\n".join(server), {0, 199, *range(91, 96)}, {93}, True))
    build = [f"tests/test_app.py::test_{i} PASSED" for i in range(200)]
    build[93] = "tests/test_app.py::test_93 FAILED"
    build[199] = "=== 198 passed, 1 failed ==="
    cases.append(
        Case("build", "\n".join(build), {0, 197, 198, 199, *range(91, 96)}, {93, 199}, True)
    )
    traces = [f"INFO: worker {i} heartbeat sample={i} status=200" for i in range(300)]
    required = {0, 299}
    evidence = set()
    for i in range(25, 300, 60):
        traces[i : i + 5] = [
            f"ERROR request {i}",
            "Traceback (most recent call last):",
            '  File "app.py", line 22',
            "    raise ValueError(code)",
            f"ValueError: code={i}",
        ]
        required.update(range(i - 2, i + 7))
        evidence.add(i + 4)
    cases.append(Case("traces", "\n".join(traces), required, evidence, True))
    cases.append(Case("tiny", '[{"x":1},{"x":2}]', {0, 1}, {1}))
    cases.append(
        Case(
            "critical",
            "\n".join(f"CRITICAL: fault {i}" for i in range(40)),
            set(range(40)),
            {19},
            True,
        )
    )
    cases.append(Case("prose", "This example explains the word ERROR.\n" * 30, {0, 29}, {14}, True))
    return cases


def inspect_output(
    case: Case, result: CompressionResult, tokenizer: TiktokenTokenizer
) -> tuple[set[int], int, int]:
    """Check actual values at their stated positions and measure marginal framing costs."""
    output = result.optimized_content
    source = case.source.splitlines() if case.logs else json.loads(case.source)
    count = tokenizer.count_text(output)
    assert result.accounting.optimized == count
    if not result.selection:
        metadata = 0
        if result.strategy == CompressionStrategy.JSON_ROWS:
            rows = json.dumps(json.loads(output)["rows"], separators=(",", ":"))
            metadata = count.tokens - tokenizer.count_text(rows).tokens
            output = decode_factored_json(output)
        assert output == case.source if case.logs else json.loads(output) == source
        return set(range(len(source))), metadata, 0
    envelope = json.loads(output)
    assert envelope["reference"] == result.selection.reference
    visible = set()
    for i, record in zip(envelope["indices"], envelope["records"], strict=True):
        if case.logs:
            line, run = record
            assert source[i : i + run] == [line] * run
        else:
            assert source[i] == record
        visible.add(i)
    assert len(visible) == result.selection.retained
    assert result.selection.mandatory == len(case.mandatory)
    records = json.dumps(envelope["records"], separators=(",", ":"))
    blank = output.replace(result.selection.reference, "", 1)
    reference = count.tokens - tokenizer.count_text(blank).tokens
    metadata = tokenizer.count_text(blank).tokens - tokenizer.count_text(records).tokens
    return visible, metadata, reference


@dataclass(frozen=True)
class Observation:
    latency: float
    totals: Counter[str]


def summarize(samples: list[Observation], repeats: int) -> dict:
    totals = Counter()
    for sample in samples:
        totals.update(sample.totals)
    times = [s.latency for s in samples]

    def rate(key: str, denominator: str) -> float | None:
        return round(100 * totals[key] / totals[denominator], 2) if totals[denominator] else None

    return {
        **{
            key: round(totals[key] / repeats, 2)
            for key in ("original", "optimized", "metadata", "reference", "bytes")
        },
        "reduction_pct": round(100 * (1 - totals["optimized"] / totals["original"]), 2),
        "p50_ms": round(median(times), 3),
        "p95_ms": round(quantiles(times, n=20, method="inclusive")[18], 3),
        "mandatory_pct": rate("kept", "required"),
        "evidence_pct": rate("visible", "evidence"),
        "recovery_pct": rate("exact", "stored"),
        "passthrough_pct": round(100 * totals["passed"] / len(times), 2),
        **{
            key: totals[key]
            for key in ("kept", "required", "visible", "evidence", "exact", "stored", "passed")
        },
    }


async def benchmark(repeats: int = 15) -> dict:
    """One warm-up per configuration. External checks and deletion are outside the timer."""
    tokenizer = get_tokenizer("gpt-4o")
    if not isinstance(tokenizer, TiktokenTokenizer) or tokenizer.tokenizer_id != "o200k_base":
        raise RuntimeError("Real o200k_base vocabulary required")
    report = {
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "tiktoken": tiktoken.__version__,
        "encoding": tokenizer.tokenizer_id,
        "repeats": repeats,
        "ratio": RATIO,
    }
    store = InMemoryContextStore()
    engine = RecoveryEngine(store)
    try:
        for mode in ("lossless_only", "recoverable_lossy"):
            all_samples = []
            rows = {}
            for case in datasets():
                config = CompressionPolicy(mode=mode, retention_ratio=RATIO, query=case.query)
                factory = LogCompressor if case.logs else StatisticalJSONCompressor
                compressor = factory(tokenizer, store, config)
                original = tokenizer.count_text(case.source).tokens
                samples = []
                for run in range(repeats + 1):
                    start = perf_counter_ns()
                    result = await compressor.compress(case.source, scope=SCOPE)
                    elapsed = (perf_counter_ns() - start) / 1e6
                    visible, metadata, reference = inspect_output(case, result, tokenizer)
                    usage = await store.stats(scope=SCOPE)
                    assert usage.pending_entries == 0 and usage.entries == int(
                        bool(result.selection)
                    )
                    exact = False
                    if result.selection:
                        ref = result.selection.reference
                        recovered = await engine.recover(scope=SCOPE, reference=ref)
                        exact = recovered.success and recovered.content == case.source
                        deleted = await store.delete(scope=SCOPE, reference=ref)
                        assert deleted
                    if run:
                        samples.append(
                            Observation(
                                elapsed,
                                Counter(
                                    original=original,
                                    optimized=result.accounting.optimized.tokens,
                                    metadata=metadata,
                                    reference=reference,
                                    bytes=usage.payload_bytes,
                                    kept=len(visible & case.mandatory),
                                    required=len(case.mandatory),
                                    visible=len(visible & case.evidence),
                                    evidence=len(case.evidence),
                                    exact=int(exact),
                                    stored=usage.entries,
                                    passed=int(not result.applied),
                                ),
                            )
                        )
                rows[case.name] = summarize(samples, repeats)
                all_samples.extend(samples)
            report[mode] = rows | {"aggregate": summarize(all_samples, repeats)}
    finally:
        await store.close()
    return report


if __name__ == "__main__":
    print(json.dumps(asyncio.run(benchmark()), indent=2))
