"""Paired offline Codex Responses workloads with real token estimates and synthetic SSE."""

import asyncio
import json
import platform
import secrets
from contextlib import AsyncExitStack
from statistics import mean
from time import perf_counter

import httpx
import tiktoken

from contextflux.core.config import Settings
from contextflux.core.engine import estimate
from contextflux.core.tokenizer import TiktokenTokenizer, get_tokenizer
from contextflux.gateway.app import create_app
from contextflux.integrations.codex import SESSION_HEADER
from contextflux.metrics.session import SessionStats
from contextflux.providers.base import encode

MODEL = "gpt-4o"
RUNS = 5
EVENT = (
    b"event: response.completed\ndata: "
    b'{"type":"response.completed","response":{"status":"completed"}}\n\n'
)


def workloads() -> dict[str, list[bytes]]:
    """Six fixed scenarios. Each multi-turn request includes its complete preceding history."""
    compiler = "\n".join(
        f"src/main.ts:{i}: error TS2304 Cannot find name 'value'" for i in range(180)
    )
    logs = "\n".join(f"2026-01-01T12:00:{i % 60:02}Z INFO processed job {i}" for i in range(250))
    search = "\n".join(f"src/module{i}.py:17:    return calculate_total(rows)" for i in range(200))
    records = json.dumps([{"module": "parser", "result": "ok", "warnings": 0}] * 240, indent=2)
    tests = json.dumps(
        [
            {"test": f"case_{i}", "result": "failed" if i == 222 else "ok", "elapsed": i % 7}
            for i in range(500)
        ],
        indent=2,
    )

    def turns(*tools):
        items = []
        result = []
        for i, (name, output) in enumerate(tools):
            items.extend(
                [
                    {"role": "user", "content": "Check the evidence and report failures."},
                    {
                        "type": "function_call",
                        "name": name,
                        "call_id": f"call_{i}",
                        "arguments": "{}",
                    },
                    {"type": "function_call_output", "call_id": f"call_{i}", "output": output},
                ]
            )
            result.append(encode({"model": MODEL, "input": items, "stream": True, "store": False}))
            items.append({"role": "assistant", "content": "Checked."})
        return result

    return {
        "compiler": turns(("shell", compiler)),
        "logs": turns(("read_logs", logs)),
        "json": turns(("list_results", records)),
        "search": turns(("search_files", search)),
        "tests": turns(("test_results", tests)),
        "multi_turn": turns(
            ("shell", compiler), ("list_results", records), ("test_results", tests)
        ),
    }


def equivalent(original: bytes, sent: bytes) -> bool:
    """Require exact envelope and non-JSON values. Check ordered, typed JSON lexemes."""
    before, after = json.loads(original), json.loads(sent)
    for a, b in zip(before["input"], after["input"], strict=True):
        if a.get("output") != b.get("output"):
            if a["type"] != "function_call_output":
                return False
            # Compare canonical wire strings to distinguish booleans, numbers and ordering.
            if encode(json.loads(a["output"])) != encode(json.loads(b["output"])):
                return False
            b["output"] = a["output"]
    return encode(before) == encode(after)


async def benchmark(runs: int = RUNS) -> dict:
    tok = get_tokenizer(MODEL)
    if not isinstance(tok, TiktokenTokenizer) or tok.tokenizer_id != "o200k_base":
        raise RuntimeError("Cached o200k_base required")
    token = secrets.token_hex(32)
    headers = {
        SESSION_HEADER: token,
        "authorization": "Bearer " + secrets.token_hex(32),
        "chatgpt-account-id": "synthetic",
        "content-type": "application/json",
    }
    captured = []
    observations = []

    def upstream(req):
        captured.append(req.content)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=EVENT)

    cases = workloads()
    rows = []
    async with AsyncExitStack() as stack:
        clients = {}
        for enabled in (False, True):
            settings = Settings(
                gateway_keys={"session": token},
                models=[],
                openai_api_key=None,
                anthropic_api_key=None,
                gemini_api_key=None,
                responses_optimize=enabled,
            )
            app = create_app(
                settings,
                responses_only=True,
                subscription=True,
                transport=httpx.MockTransport(upstream),
                observe=observations.append,
            )
            await stack.enter_async_context(app.router.lifespan_context(app))
            clients[enabled] = await stack.enter_async_context(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://local", headers=headers
                )
            )

        async def send(raw, enabled):
            start = perf_counter()
            reply = await clients[enabled].post("/v1/responses", content=raw)
            ms = (perf_counter() - start) * 1000
            if (
                reply.status_code != 200
                or reply.content != EVENT
                or len(captured) != 1
                or len(observations) != 1
            ):
                raise AssertionError("Mock protocol failure")
            wire = captured.pop()
            if (not enabled and raw != wire) or not equivalent(raw, wire):
                raise AssertionError("Fixture data changed")
            metric = observations.pop()
            if metric.outcome != "completed":
                raise AssertionError("Incomplete request")
            # Independent measurements are outside the timed request, including passthrough.
            return estimate(tok, json.loads(wire)), ms, metric

        for mode in clients:
            await send(cases["json"][0], mode)
        for name, requests in cases.items():
            session = SessionStats(auth_mode="subscription")
            timings = {False: [], True: []}
            for run in range(runs):
                for raw in requests:
                    pair = {}
                    for enabled in (bool(run % 2), not bool(run % 2)):
                        count, latency, metric = await send(raw, enabled)
                        timings[enabled].append(latency)
                        pair[enabled] = count
                        if enabled:
                            session.record(metric)
                            measured = metric
                    if (pair[False], pair[True]) != (
                        measured.original_estimated_input,
                        measured.optimized_estimated_input,
                    ):
                        raise AssertionError("Estimate mismatch")
            data = session.report()
            rows.append(
                {
                    "case": name,
                    "pairs_checked": session.inference_requests,
                    "optimized_pairs": session.optimized_requests,
                    "original": session.original_estimated_input // runs,
                    "optimized": session.optimized_estimated_input // runs,
                    "saved_pct": round(data["compression_percentage"], 2),
                    "baseline_ms": round(mean(timings[False]), 3),
                    "enabled_ms": round(mean(timings[True]), 3),
                    "optimization_ms": round(data["average_optimization_ms"], 3),
                    "recovery_tokens": session.continuation_estimated_input,
                    "recovery_ms": session.retrieval_ms,
                }
            )
    original = sum(r["original"] for r in rows)
    optimized = sum(r["optimized"] for r in rows)
    return {
        "provider": "HTTPX mock, no provider usage",
        "tokenizer": tok.tokenizer_id,
        "tiktoken": tiktoken.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "runs": runs,
        "rows": rows,
        "original": original,
        "optimized": optimized,
        "saved_pct": round(100 * (original - optimized) / original, 2),
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(benchmark()), indent=2))
