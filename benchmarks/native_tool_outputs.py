"""Codex 0.168.0 wire fixtures, real local BPEs and an in-process mock SSE upstream."""

import asyncio
import json
import platform
import secrets
from statistics import mean

import httpx
import tiktoken

from benchmarks.codex_sessions import EVENT, RUNS
from contextflux.core.compatibility import TokenizerRegistry
from contextflux.core.config import Settings
from contextflux.evaluation.context_workload import (
    EXTRACTION_CLOSE,
    EXTRACTION_OPEN,
    EXTRACTION_STRESS_RECORDS,
    extraction_case,
)
from contextflux.gateway.app import create_app
from contextflux.integrations.codex import SESSION_HEADER
from contextflux.metrics.session import SessionStats
from contextflux.providers.base import encode

EXEC = (
    "Chunk ID: abc123\nWall time: 0.0132 seconds\nProcess exited with code 0\n"
    "Original token count: 1540\nOutput:\n"
)
MCP = "Wall time: 0.1250 seconds\nOutput:"
SCRIPT = "Script completed\nWall time 0.1 seconds\nOutput:\n"
SHELL = "Exit code: 0\nWall time: 0.1 seconds\nOutput:\n"
ROWS = [{"index": i, "result": "ok", "warnings": 0} for i in range(96)]
PRETTY = json.dumps(ROWS, indent=2)
COMPACT = encode(ROWS).decode()


def blocks(header, value):
    return [{"type": "input_text", "text": data} for data in (header, value)]


def fenced(value):
    return "\x60\x60\x60json\n" + value + "\n\x60\x60\x60\n"


def pair(name, output, index=0):
    custom = name == "exec"
    kind = "custom_tool_call" if custom else "function_call"
    key = f"call_{index}"
    call = {"type": kind, "name": name, "call_id": key, "status": "completed"}
    if custom:
        call["input"] = (
            "text(JSON.stringify(Array.from({length:96},(_,index)=>"
            '({index,result:"ok",warnings:0})),null,2))'
        )
    else:
        args = {"cmd": "python3 -m checks --json"} if name == "exec_command" else {}
        if name == "shell_command":
            args = {"command": "check-tests --json"}
        call["arguments"] = json.dumps(args)
    return [
        {"type": "reasoning", "summary": [], "encrypted_content": "synthetic"},
        call,
        {"type": kind + "_output", "call_id": key, "output": output},
    ]


def body(items):
    return {
        "model": "fixture-unmapped-v1",
        "instructions": "Read the tool results and report failures.",
        "tools": [
            {"type": "function", "name": "exec_command", "parameters": {"type": "object"}},
            {"type": "custom", "name": "exec", "format": {"type": "text"}},
        ],
        "prompt_cache_key": "synthetic",
        "input": [
            {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "Preserve all evidence."}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Inspect the checks."}],
            },
            *items,
        ],
        "stream": True,
        "store": False,
    }


def fixtures():
    """Build independent expected requests without using the parser or compressor."""
    cases = {}
    changing = [
        ("exec", "exec_command", EXEC + PRETTY + "\n", EXEC + COMPACT + "\n"),
        ("code_mode", "exec", blocks(SCRIPT, PRETTY), blocks(SCRIPT, COMPACT)),
        ("mcp_items", "list_checks", blocks(MCP, PRETTY), blocks(MCP, COMPACT)),
        ("shell", "shell_command", SHELL + PRETTY, SHELL + COMPACT),
        ("framed_exec", "exec_command", EXEC + fenced(PRETTY), EXEC + fenced(COMPACT)),
        (
            "framed_code_mode",
            "exec",
            blocks(SCRIPT, fenced(PRETTY)),
            blocks(SCRIPT, fenced(COMPACT)),
        ),
    ]
    before, after, turns = [], [], []
    for i, (case, tool, original, expected) in enumerate(changing):
        before.extend(pair(tool, original, i))
        after.extend(pair(tool, expected, i))
        cases[case] = [(body(pair(tool, original)), body(pair(tool, expected)))]
        turns.append((body(before), body(after)))
        message = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Checks inspected."}],
        }
        before.append(message)
        after.append(message)
    cases["multi_turn"] = turns
    large = ROWS * 5
    cases["large"] = [
        (
            body(pair("list_checks", blocks(MCP, json.dumps(large, indent=2)))),
            body(pair("list_checks", blocks(MCP, encode(large).decode()))),
        )
    ]
    complete_case = extraction_case()
    ((_, fixture_json),) = complete_case.snapshot
    pretty = EXTRACTION_OPEN + fixture_json + EXTRACTION_CLOSE
    compact = EXTRACTION_OPEN + encode(json.loads(fixture_json)).decode() + "\n" + EXTRACTION_CLOSE
    cases["extraction_complete"] = [
        (body(pair("exec_command", EXEC + pretty)), body(pair("exec_command", EXEC + compact)))
    ]
    stress_case = extraction_case(EXTRACTION_STRESS_RECORDS)
    ((_, stress_json),) = stress_case.snapshot
    stress_stdout = EXTRACTION_OPEN + stress_json + EXTRACTION_CLOSE
    # Source-shaped omission marker. Keep both sides identical to exercise the rejection path.
    omitted = len(stress_stdout) - 3072
    stress = body(
        pair(
            "exec_command",
            EXEC
            + "Warning: truncated output\n"
            + stress_stdout[:2048]
            + f"\n... {omitted} bytes omitted ...\n"
            + stress_stdout[-1024:],
        )
    )
    cases["extraction_truncation_stress"] = [(stress, stress)]
    for case, tool, output in (
        ("mcp_compact", "list_checks", MCP + "\n" + COMPACT),
        ("mixed", "exec_command", EXEC + "Starting tests\n" + PRETTY),
        ("mixed_framed", "exec_command", EXEC + "Starting tests\n" + fenced(PRETTY)),
        ("framed_truncated", "exec_command", EXEC + fenced(PRETTY + "\n... 64 bytes omitted ...")),
        ("malformed", "exec_command", EXEC + PRETTY[:-1]),
        ("truncated", "exec_command", EXEC + "Warning: truncated output\n" + PRETTY),
        ("source", "exec_command", EXEC + "const records = " + PRETTY + ";"),
        ("search", "exec_command", EXEC + "src/unit.py:14: return data\n" * 96),
        ("failed_test", "exec_command", EXEC.replace("code 0", "code 1") + PRETTY),
        ("protected", "read_file", PRETTY),
        ("tiny", "exec_command", EXEC + '{"ok": true}'),
    ):
        original = body(pair(tool, output))
        cases[case] = [(original, original)]
    stateful = body(pair("exec_command", EXEC + PRETTY)) | {"previous_response_id": "resp_1"}
    cases["stateful"] = [(stateful, stateful)]
    return cases


async def benchmark(runs=RUNS):
    encodings = TokenizerRegistry.proxies()
    token = secrets.token_hex(32)
    sent, observed = [], []

    def upstream(request):
        sent.append(request.content)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=EVENT)

    config = Settings(
        models=[],
        gateway_keys={"session": token},
        openai_api_key=None,
        anthropic_api_key=None,
        gemini_api_key=None,
        responses_optimize=True,
        tokenizer_policy="conservative-estimate",
        proxy_min_savings_tokens=32,
        proxy_min_savings_bytes=128,
        proxy_max_disagreement=0.2,
    )
    app = create_app(
        config,
        subscription=True,
        responses_only=True,
        diagnostics=True,
        observe=observed.append,
        transport=httpx.MockTransport(upstream),
    )
    headers = {
        SESSION_HEADER: token,
        "content-type": "application/json",
        "authorization": "Bearer " + secrets.token_hex(32),
        "chatgpt-account-id": "synthetic",
    }
    session = SessionStats(auth_mode="subscription")
    cases = {}
    stable = preserved = 0
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local", headers=headers
        ) as client,
    ):
        for name, turns in fixtures().items():
            timings = []
            eligible = changed = saved = 0
            for repeat in range(-1, runs):
                prefix = b""
                for original, expected in turns:
                    raw = encode(original)
                    reply = await client.post(
                        "/v1/responses", content=raw, headers={"thread-id": f"{name}-{repeat}"}
                    )
                    wire, metric = sent.pop(), observed.pop()
                    if (
                        reply.content != EVENT
                        or wire != encode(expected)
                        or metric.outcome != "completed"
                        or not wire.startswith(prefix)
                    ):
                        raise AssertionError(f"Preservation failure in {name}")
                    if repeat < 0:
                        continue
                    # Independently count the actual HTTP bodies sent by this fixture.
                    for enc in encodings:
                        counts = tuple(len(enc.encode_ordinary(v.decode())) for v in (raw, wire))
                        if metric.proxy_counts.get(enc.name) != counts:
                            raise AssertionError("Accounting mismatch")
                    stable += int(bool(prefix))
                    prefix = wire.split(b'],"stream":', 1)[0]
                    preserved += 1
                    session.record(metric)
                    timings.append(metric.compression_ms)
                    eligible += int(bool(metric.optimization_eligible))
                    changed += int(raw != wire)
                    saved += len(raw) - len(wire)
            cases[name] = dict(
                requests=len(timings),
                eligible=eligible,
                changed=changed,
                bytes_saved=saved,
                mean_ms=round(mean(timings), 3),
            )
    report = session.report()
    return dict(
        backend="mock SSE",
        python=platform.python_version(),
        tiktoken=tiktoken.__version__,
        platform=platform.platform(),
        runs=runs,
        cases=cases,
        preserved=preserved,
        stable_prefixes=stable,
        methods=report["by_method"],
        eligible=session.eligible_requests,
        optimized=session.optimized_requests,
        original_bytes=session.original_bytes,
        optimized_bytes=session.optimized_bytes,
        skips=session.skip_counts,
        mean_ms=round(report["average_optimization_ms"], 3),
    )


if __name__ == "__main__":
    print(json.dumps(asyncio.run(benchmark()), indent=2))
