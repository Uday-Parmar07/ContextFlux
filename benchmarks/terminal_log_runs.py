"""Measure the optional native terminal log experiment with synthetic mock SSE."""

import asyncio
import json
import re
import secrets
from time import perf_counter

import httpx

from benchmarks.native_tool_outputs import EVENT, EXEC, body, pair
from contextflux.compressors.terminal_log_runs import MARKER, expand_terminal_log_runs
from contextflux.core.compatibility import TokenizerRegistry
from contextflux.core.config import Settings
from contextflux.evaluation.context_workload import ContextCase, ToolOutput
from contextflux.gateway.app import create_app
from contextflux.integrations.codex import SESSION_HEADER
from contextflux.providers.base import encode

BUILD = (
    "Compiling engine.core v1.2.3\n" * 96
    + "2026-03-01T12:00:04Z INFO: job=build-42\n"
    + "ERROR: E042 linker artifact missing\n"
    + 'Traceback (most recent call last):\n  File "build/driver.py", line 17\n'
    + "RuntimeError: target runtime.core is missing\n"
    + "Compiling runtime.core v1.2.3\n" * 80
    + "Build failed\n"
)
TESTS = (
    "tests/test_cache.py::test_lookup PASSED\n" * 100
    + "FAILED tests/test_cache.py::test_model_partition\n"
    + "ERROR: E719 cache key omitted the model identifier\n"
    + "tests/test_queue.py::test_dispatch PASSED\n" * 64
    + "1 failed, 164 passed\n"
)
BUILD_EVIDENCE = (
    "2026-03-01T12:00:04Z INFO: job=build-42",
    "ERROR: E042 linker artifact missing",
    'File "build/driver.py", line 17',
    "RuntimeError: target runtime.core is missing",
    "Build failed",
)
TEST_EVIDENCE = (
    "FAILED tests/test_cache.py::test_model_partition",
    "ERROR: E719 cache key omitted the model identifier",
    "1 failed, 164 passed",
)
ANSWERS = {
    "linker_failure": ("E042", "build/driver.py", "17"),
    "test_failure": ("tests/test_cache.py::test_model_partition", "E719"),
}
LOG_PATH = "artifacts/diagnostics.log"
LOG_COMMAND = (
    "python3 -B -c 'import sys; from pathlib import Path; "
    f'sys.stdout.buffer.write(Path("{LOG_PATH}").read_bytes())\''
)


def fixtures():
    """Independent evidence labels model the diagnostics a developer needs."""
    return {
        "linker_failure": (BUILD, BUILD_EVIDENCE, True, "Explain the linker failure and location."),
        "test_failure": (TESTS, TEST_EVIDENCE, True, "Identify the failed test and its cause."),
        "timestamped": (
            "2026-03-01T12:00:04Z INFO: job=build-42\n" * 64,
            ("job=build-42",),
            False,
            "Inspect timestamps.",
        ),
        "alternating_identifiers": (
            "Compiling engine.core v1.2.3\nCompiling engine.core v1.2.4\n" * 64,
            ("engine.core v1.2.3", "engine.core v1.2.4"),
            False,
            "Identify the versions involved.",
        ),
        "warnings_and_frames": (
            (
                "WARNING: deprecated compiler target\n"
                'Traceback (most recent call last):\n  File "build/driver.py", line 17\n'
            )
            * 64,
            ("WARNING: deprecated compiler target", 'File "build/driver.py", line 17'),
            False,
            "Identify the warning and stack frame.",
        ),
        "marker_collision": (
            BUILD + MARKER + " previous line repeated 3 more times]\n",
            BUILD_EVIDENCE,
            False,
            "Explain the linker failure.",
        ),
        "truncated": (
            "Warning: truncated output\n... 100 bytes omitted ...\n" + BUILD,
            BUILD_EVIDENCE,
            False,
            "Explain the linker failure.",
        ),
        "verbatim": (BUILD, BUILD_EVIDENCE, False, "Return the tool output verbatim."),
        "mixed": ("private source snippet\n" + BUILD, BUILD_EVIDENCE, False, "Inspect the log."),
    }


def native_case(name):
    """Replay a synthetic failure log without invoking a build or running tests."""
    log, _, _, prompt = fixtures()[name]
    return ContextCase(
        name,
        "terminal_logs",
        prompt,
        "|".join(ANSWERS[name]),
        ((LOG_PATH, log),),
        ((), (ToolOutput("exec_command", EXEC + log, json.dumps({"cmd": LOG_COMMAND})),)),
        expected_stdout_bytes=len(log.encode()),
    )


def diagnostic_evidence_preserved(text, expected):
    """Check visible diagnostic fragments in their original order."""
    position = 0
    for fragment in expected:
        found = text.find(fragment, position)
        if found < 0:
            return False
        position = found + len(fragment)
    return True


def diagnostic_answer(name, text):
    """Derive the fixture's answer from visible text without expanding runs."""
    error = re.search(r"^ERROR: (E\d+)\b", text, re.M)
    if name == "linker_failure":
        frame = re.search(r'^\s+File "([^"]+)", line (\d+)', text, re.M)
        return (error[1], *frame.groups()) if error and frame else None
    if name == "test_failure":
        failed = re.search(r"^FAILED (\S+)", text, re.M)
        return (failed[1], error[1]) if failed and error else None
    return None


async def benchmark():
    """Compare actual captured request bodies, with no provider or storage access."""
    encodings = TokenizerRegistry.proxies()
    results = {}
    workload = fixtures()
    for enabled in (False, True):
        sent, seen = [], []
        token = secrets.token_hex(32)

        def mock(request, sent=sent):
            sent.append(request.content)
            return httpx.Response(200, content=EVENT, headers={"content-type": "text/event-stream"})

        app = create_app(
            Settings(
                gateway_keys={"session": token},
                models=[],
                openai_api_key=None,
                anthropic_api_key=None,
                gemini_api_key=None,
                responses_optimize=enabled,
                responses_log_runs=enabled,
                tokenizer_policy="conservative-estimate",
            ),
            subscription=True,
            responses_only=True,
            diagnostics=True,
            observe=seen.append,
            transport=httpx.MockTransport(mock),
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1",
                headers={
                    SESSION_HEADER: token,
                    "authorization": "Bearer synthetic-native",
                    "chatgpt-account-id": "synthetic-account",
                    "content-type": "application/json",
                },
            ) as client,
        ):
            for name, (text, evidence, eligible, prompt) in workload.items():
                items = pair("exec_command", EXEC + text)
                items[-2]["arguments"] = json.dumps({"cmd": LOG_COMMAND})
                request = body(items)
                request["input"][1]["content"][0]["text"] = prompt
                raw = encode(request)
                start = perf_counter()
                response = await client.post(
                    "/v1/responses",
                    content=raw,
                    headers={"thread-id": name},
                )
                elapsed = (perf_counter() - start) * 1000
                (wire,), (metrics,) = sent, seen
                sent.clear()
                seen.clear()
                assert response.content == EVENT and metrics.outcome == "completed"
                assert metrics.calls == 1 and metrics.retrieval_calls == metrics.retrieval_ms == 0
                assert (wire != raw) == (eligible and enabled)
                changed = json.loads(wire)
                output = changed["input"][-1]["output"]
                assert output.startswith(EXEC)
                payload = output[len(EXEC) :]
                restored = expand_terminal_log_runs(payload) if wire != raw else payload
                assert restored == text
                assert diagnostic_evidence_preserved(payload, evidence)
                oracle = (
                    diagnostic_answer(name, payload) == ANSWERS[name] if name in ANSWERS else None
                )
                assert oracle is not False
                changed["input"][-1]["output"] = EXEC + restored
                assert encode(changed) == raw
                cache_retry_identical = None
                if eligible:
                    retry = await client.post(
                        "/v1/responses",
                        content=raw,
                        headers={"thread-id": name},
                    )
                    (retry_wire,), (retry_metrics,) = sent, seen
                    sent.clear()
                    seen.clear()
                    cache_retry_identical = retry_wire == wire and retry.content == EVENT
                    assert cache_retry_identical and retry_metrics.cache_replayed == int(enabled)
                    assert retry_metrics.calls == 1
                    assert retry_metrics.retrieval_calls == retry_metrics.retrieval_ms == 0
                results.setdefault(name, {})["optimized" if enabled else "passthrough"] = {
                    "command_stdout_bytes": len(text.encode()),
                    "original_bytes": len(raw),
                    "forwarded_bytes": len(wire),
                    "http_body_bytes_saved": len(raw) - len(wire),
                    "provider_measurement": "mock_sse",
                    "dispatches_per_request": metrics.calls,
                    "retrieval_calls": metrics.retrieval_calls,
                    "retrieval_ms": metrics.retrieval_ms,
                    "estimated_tokens_saved": {
                        item.name: (
                            len(item.encode_ordinary(raw.decode()))
                            - len(item.encode_ordinary(wire.decode()))
                        )
                        for item in encodings
                    },
                    "techniques": metrics.strategies,
                    "skip_reason": metrics.skip_reason,
                    "elapsed_ms": round(elapsed, 3),
                    "optimization_ms": round(metrics.compression_ms, 3),
                    "exact_recovery": restored == text,
                    "visible_evidence_checks": len(evidence),
                    "diagnostic_oracle_match": oracle,
                    "retry_wire_identical": cache_retry_identical,
                }
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(benchmark()), indent=2))
