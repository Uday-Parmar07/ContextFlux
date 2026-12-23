"""Offline paired Responses benchmark across model compatibility and cache policies."""

import asyncio
import json
import platform
import secrets
from statistics import mean

import httpx
import tiktoken

from benchmarks.codex_sessions import EVENT, MODEL, RUNS, equivalent, workloads
from contextflux.core.compatibility import TokenizerRegistry
from contextflux.core.config import Settings
from contextflux.gateway.app import create_app
from contextflux.integrations.codex import SESSION_HEADER
from contextflux.metrics.session import SessionStats
from contextflux.providers.base import encode

UNKNOWN = "fixture-unmapped-v1"


def scenarios():
    cases = workloads()
    body = json.loads(cases["json"][0])
    cases["stateful"] = [encode(body | {"previous_response_id": "resp_prior"})]
    body["input"][-1]["output"] = '{"n": 1}'
    cases["tiny"] = [encode(body)]
    return cases


async def run(model, policy, runs):
    token = secrets.token_hex(32)
    headers = {
        SESSION_HEADER: token,
        "authorization": "Bearer " + secrets.token_hex(32),
        "chatgpt-account-id": "synthetic",
        "content-type": "application/json",
    }
    config = Settings(
        gateway_keys={"session": token},
        models=[],
        openai_api_key=None,
        anthropic_api_key=None,
        gemini_api_key=None,
        responses_optimize=True,
        tokenizer_policy=policy,
        proxy_min_savings_tokens=32,
        proxy_min_savings_bytes=128,
        proxy_max_disagreement=0.2,
    )
    observed = []
    captured = []

    def upstream(req):
        captured.append(req.content)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=EVENT)

    app = create_app(
        config,
        subscription=True,
        responses_only=True,
        transport=httpx.MockTransport(upstream),
        observe=observed.append,
    )
    rows = []
    session = SessionStats(auth_mode="subscription")
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local", headers=headers
        ) as client,
    ):
        for name, turns in scenarios().items():
            times = []
            stable = optimized = removed = 0
            for repeat in range(-1, runs):
                prior = None
                for data in turns:
                    raw = encode(json.loads(data) | {"model": model, "prompt_cache_key": "stable"})
                    r = await client.post(
                        "/v1/responses", content=raw, headers={"thread-id": f"{name}-{repeat}"}
                    )
                    sent = captured.pop()
                    m = observed.pop()
                    if r.content != EVENT or not equivalent(raw, sent) or m.outcome != "completed":
                        raise AssertionError("Protocol or structural mismatch")
                    if repeat < 0:
                        continue
                    if prior is not None:
                        # The first request's input list must remain a byte-identical prefix.
                        if not sent.startswith(prior):
                            raise AssertionError("Prior prefix changed")
                        stable += 1
                    prior = sent.split(b'],"stream":', 1)[0]
                    session.record(m)
                    times.append(m.compression_ms)
                    optimized += int(bool(m.strategies))
                    removed += len(raw) - len(sent)
            rows.append(
                dict(
                    case=name,
                    optimized=optimized,
                    pairs=len(times),
                    saved_bytes=removed // runs,
                    prefix_checks=stable,
                    optimization_ms=round(mean(times), 3),
                )
            )
    report = session.report()
    return dict(
        model=model,
        policy=policy,
        methods=report["by_method"],
        cases=rows,
        bytes_before=session.original_bytes,
        bytes_after=session.optimized_bytes,
        mean_ms=round(report["average_optimization_ms"], 3),
        skips=session.skip_counts,
    )


async def benchmark():
    TokenizerRegistry.proxies()  # Require local hash-checked vocabularies.
    return {
        "provider": "mock only",
        "tiktoken": tiktoken.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "runs": RUNS,
        "results": [
            await run(model, policy, RUNS)
            for model, policy in [
                (MODEL, "strict"),
                (UNKNOWN, "strict"),
                (UNKNOWN, "conservative-estimate"),
            ]
        ],
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(benchmark()), indent=2))
