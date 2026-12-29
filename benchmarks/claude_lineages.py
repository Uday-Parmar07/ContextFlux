"""Offline six-request Claude Messages workloads with known tool-result provenance."""

import asyncio
import json
from copy import deepcopy
from secrets import token_hex

import httpx

from contextflux.core.config import Settings
from contextflux.gateway.app import create_app
from contextflux.metrics.session import SessionStats


def wire(body):
    return json.dumps(body, separators=(",", ":")).encode()


def size_system(body, size):
    body["system"] += "s" * (size - len(wire(body)))
    assert len(wire(body)) == size
    return body


def fixtures(moving):
    """Match observed sizes while independently controlling ancestry, contents and headers."""
    sizes = [349, 4373, 274046, 144812, 281551, 283079]

    def start(model, prompt, index):
        return size_system(
            {
                "model": model,
                "max_tokens": 256,
                "stream": index != 0,
                "system": "synthetic ",
                "messages": [{"role": "user", "content": prompt}],
            },
            sizes[index],
        )

    def result(base, size, marker):
        body = deepcopy(base)
        call = {"type": "tool_use", "id": "call", "name": "query", "input": {}}
        block = {
            "type": "tool_result",
            "tool_use_id": "call",
            "content": json.dumps({"records": [1000, 750]}, indent=4),
        }
        if marker:
            block["cache_control"] = {"type": "ephemeral"}
        body["messages"].extend(
            [{"role": "assistant", "content": [call]}, {"role": "user", "content": [block]}]
        )
        block["tool_use_id"] = call["id"] = "main-call" if base is main else "agent-call"
        # Padding inside the standalone JSON is insignificant to the independent answer oracle.
        block["content"] += " " * (size - len(wire(body)))
        return body

    aux = start("small", "Generate a title.", 0)
    other = start("small", "Classify a synthetic task.", 1)
    main = start("sonnet-fixture", "Return the exact sum of the record values.", 2)
    agent = start("sonnet-fixture", "Find the exact count of records.", 3)
    protected = result(main if moving else agent, sizes[4], True)
    if moving:
        last = deepcopy(protected)
        block = last["messages"][-1]["content"][0]
        marker = block.pop("cache_control")
        followup = {"type": "text", "text": "Confirm the sum.", "cache_control": marker}
        last["messages"].extend(
            [{"role": "assistant", "content": "1750"}, {"role": "user", "content": [followup]}]
        )
        followup["text"] += " " * (sizes[5] - len(wire(last)))
    else:
        last = result(main, sizes[5], False)
    bodies = [aux, other, main, agent, protected, last]
    assert [len(wire(body)) for body in bodies] == sizes
    return list(
        zip(
            bodies,
            [
                "auxiliary",
                "auxiliary",
                "main",
                "subagent",
                "main" if moving else "subagent",
                "main",
            ],
            strict=True,
        )
    )


async def run_case(moving, hinted):
    """Capture actual submitted bodies and measure local latency using synthetic SSE."""
    forwarded, observations = [], []
    local = token_hex(32)
    settings = Settings(
        gateway_keys={"session": local},
        models=[],
        openai_api_key=None,
        gemini_api_key=None,
        anthropic_api_key=None,
        routing_mode="strict",
        responses_optimize=True,
    )

    def upstream(request):
        forwarded.append(request.content)
        if not json.loads(request.content)["stream"]:
            return httpx.Response(200, json={"type": "message", "content": []})
        frames = [
            {"type": "message_start", "message": {"content": []}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}},
            {"type": "message_stop"},
        ]
        data = "".join("event: " + f["type"] + "\ndata: " + json.dumps(f) + "\n\n" for f in frames)
        return httpx.Response(200, content=data, headers={"content-type": "text/event-stream"})

    app = create_app(
        settings,
        claude_only=True,
        subscription=True,
        transport=httpx.MockTransport(upstream),
        observe=observations.append,
    )
    cases = fixtures(moving)
    headers = {
        "x-contextflux-session": local,
        "anthropic-version": "2023-06-01",
        "anthropic-beta": "fixture",
        "authorization": "Bearer synthetic",
        "content-type": "application/json",
        "x-claude-code-session-id": "fixture",
    }
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as c,
    ):
        for body, hint in cases:
            extra = {"x-claude-code-request-class": hint} if hinted else {}
            if hinted and hint == "subagent":
                extra["x-claude-code-agent-id"] = "synthetic-agent"
            response = await c.post("/v1/messages", content=wire(body), headers=headers | extra)
            assert response.status_code == 200
    stats = SessionStats(integration="claude", auth_mode="subscription")
    for metric in observations:
        stats.record(metric)
    assert stats.completed_requests == len(forwarded) == 6
    originals = [wire(b) for b, _ in cases]
    assert originals[:5] == forwarded[:5]
    last = json.loads(forwarded[-1])
    if moving:
        assert forwarded[-1] == originals[-1]
        block = last["messages"][2]["content"][0]
    else:
        prefix = json.loads(forwarded[2])["messages"]
        assert last["messages"][: len(prefix)] == prefix
        block = last["messages"][-1]["content"][0]
        expected = deepcopy(cases[-1][0])
        expected["messages"][-1]["content"][0]["content"] = '{"records":[1000,750]}'
        assert forwarded[-1] == wire(expected)
    assert sum(json.loads(block["content"])["records"]) == 1750
    return {
        "requests": 6,
        "optimized": stats.optimized_requests,
        "skip_counts": stats.skip_counts,
        "last_reason": observations[-1].skip_reason,
        "last_diagnostics": observations[-1].optimization_diagnostics,
        "bytes_saved": stats.original_bytes - stats.optimized_bytes,
        "mean_ms": round(sum(m.compression_ms for m in observations) / 6, 3),
    }


async def benchmark():
    return {
        f"{variant}_{mode}": await run_case(moving, hinted)
        for moving, variant in [(True, "moving_marker"), (False, "fresh_result")]
        for hinted, mode in [(True, "hinted"), (False, "unhinted")]
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(benchmark()), indent=2))
