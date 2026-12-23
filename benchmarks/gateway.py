"""Offline ASGI to HTTPX benchmark. Usage fields come from a synthetic provider."""

import asyncio
import json
import platform
import secrets
from statistics import mean, median, quantiles
from time import perf_counter

import httpx
import tiktoken

from contextflux.core.config import Settings
from contextflux.core.engine import estimate
from contextflux.core.tokenizer import TiktokenTokenizer, get_tokenizer
from contextflux.gateway.app import create_app
from contextflux.gateway.inference import NAME
from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.schemas import ContextScope

MODEL = "gpt-4o"
TEXT = json.dumps(
    [{"id": i, "region": "coast", "reading": i % 5, "note": f"station {i}"} for i in range(120)]
)
MESSAGES = [
    {"role": "system", "content": "Inspect telemetry."},
    {"role": "user", "content": "Explain a sensor reading."},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "initial",
                "type": "function",
                "function": {"name": "measure", "arguments": "{}"},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "initial", "content": TEXT},
]
RUNS = 24


def distribution(values):
    return [round(median(values), 3), round(quantiles(values, n=20, method="inclusive")[18], 3)]


async def run(mode: str, workers: int, tokenizer: TiktokenTokenizer) -> dict:
    """One warm-up followed by a fixed number of requests across workers."""
    key = secrets.token_hex(24)
    upstream = secrets.token_hex(24)
    config = Settings(
        gateway_keys={"fixture": key},
        openai_api_key=upstream,
        openai_url="https://mock.invalid/v1/chat/completions",
        models=[dict(model_id=MODEL, provider="openai", capabilities=["tools"])],
    )
    store = InMemoryContextStore()
    scope = ContextScope(tenant_id="fixture", conversation_id="bench")
    metrics = []
    verified = 0

    async def mock(request):
        nonlocal verified
        incoming = json.loads(request.content)
        assert request.headers["authorization"] == "Bearer " + upstream
        assert incoming["model"] == MODEL and incoming["messages"][:3] == MESSAGES[:3]
        assert incoming["messages"][3]["tool_call_id"] == "initial"
        message = {"role": "assistant", "content": "ok"}
        reason = "stop"
        initial = incoming["messages"][3]["content"]
        if mode == "off":
            assert initial == TEXT and "tools" not in incoming
        elif mode == "lossless_only":
            assert initial != TEXT and "tools" not in incoming
        else:
            assert incoming["tools"][-1]["function"]["name"] == NAME
            selection = json.loads(initial)
            assert selection["incomplete"]
            if mode == "retrieve":
                if len(incoming["messages"]) == 4:
                    message = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "type": "function",
                                "id": "lookup",
                                "function": {
                                    "name": NAME,
                                    "arguments": json.dumps({"reference": selection["reference"]}),
                                },
                            }
                        ],
                    }
                    reason = "tool_calls"
                else:
                    assert len(incoming["messages"]) == 6
                    assert incoming["messages"][-1] == {
                        "role": "tool",
                        "tool_call_id": "lookup",
                        "content": TEXT,
                    }
                    verified += 1
        # Deterministic usage convention for this mock only, without real chat templates.
        input_count = estimate(tokenizer, incoming)
        output_count = estimate(tokenizer, message)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-mock",
                "created": 1,
                "object": "chat.completion",
                "model": MODEL,
                "choices": [{"index": 0, "message": message, "finish_reason": reason}],
                "usage": {
                    "prompt_tokens": input_count,
                    "completion_tokens": output_count,
                    "total_tokens": input_count + output_count,
                },
            },
        )

    app = create_app(
        config, transport=httpx.MockTransport(mock), observe=metrics.append, store=store
    )
    headers = {"authorization": "Bearer " + key, "x-conversation-id": "bench"}
    body = {
        "model": MODEL,
        "messages": MESSAGES,
        "contextflux": {
            "mode": "recoverable_lossy" if mode == "retrieve" else mode,
            "retention_ratio": 0.25,
        },
    }
    latencies = []
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local", headers=headers
        ) as client:

            async def worker(count):
                for _ in range(count):
                    start = perf_counter()
                    r = await client.post("/v1/chat/completions", json=body)
                    latencies.append((perf_counter() - start) * 1000)
                    assert (
                        r.status_code == 200 and r.json()["choices"][0]["finish_reason"] == "stop"
                    )
                    assert int(r.headers["x-contextflux-calls"]) == 1 + int(mode == "retrieve")

            await worker(1)
            metrics.clear()
            latencies.clear()
            verified = 0
            start = perf_counter()
            await asyncio.gather(*(worker(RUNS // workers) for _ in range(workers)))
            elapsed = perf_counter() - start
        stats = await store.stats(scope=scope)
        assert not stats.pending_entries
        assert len(metrics) == RUNS and verified == (RUNS if mode == "retrieve" else 0)
    await store.close()

    def avg(name):
        return round(mean(getattr(m, name) for m in metrics), 2)

    return {
        "mode": mode,
        "workers": workers,
        "protocol_pass": len(metrics),
        "verified_retrievals": verified,
        "requests_per_second": round(RUNS / elapsed, 2),
        "end_ms": distribution(latencies),
        "optimization_ms": distribution([m.compression_ms for m in metrics]),
        "retrieval_ms": distribution([m.retrieval_ms for m in metrics]),
        "provider_ms": distribution([m.provider_ms for m in metrics]),
        "initial_input": avg("original_estimated_input"),
        "optimized_input": avg("optimized_estimated_input"),
        "tool_overhead": avg("tool_overhead_estimate"),
        "continuation": avg("continuation_estimated_input"),
        "mock_input": avg("input_tokens"),
        "mock_output": avg("output_tokens"),
    }


async def benchmark():
    tokenizer = get_tokenizer(MODEL)
    if not isinstance(tokenizer, TiktokenTokenizer) or tokenizer.tokenizer_id != "o200k_base":
        raise RuntimeError("Cached o200k_base required")
    return {
        "provider": "mock only",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "tiktoken": tiktoken.__version__,
        "requests_per_case": RUNS,
        "results": [
            await run(mode, workers, tokenizer)
            for workers in (1, 4)
            for mode in ("off", "lossless_only", "recoverable_lossy", "retrieve")
        ],
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(benchmark()), indent=2))
