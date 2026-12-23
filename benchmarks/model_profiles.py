"""Offline plumbing check with scripted replies. No native login, model or network access."""

import asyncio
import json
import secrets
from time import perf_counter

import httpx

from contextflux.core.config import Settings
from contextflux.evaluation.comparison import Plan, report
from contextflux.evaluation.native import read_turn
from contextflux.evaluation.trial import Batch, Trial
from contextflux.gateway.app import create_app
from contextflux.integrations.codex import SESSION_HEADER
from contextflux.providers.base import encode


async def simulate(trial):
    key = secrets.token_hex(24)
    candidate = trial.model != trial.batch.plan.baseline
    case = trial.case
    rows = [
        {
            "slug": name,
            "visibility": "list",
            "context_window": 200000,
            "minimal_client_version": "0.168.0",
            "supported_reasoning_levels": [{"effort": "medium"}, {"effort": "high"}],
            "available_access_programs": {
                "cyber": ["standard"],
                "daybreak_availability": "default",
            },
        }
        for name in trial.batch.plan.models
    ]
    body = {
        "model": trial.model,
        "input": [{"role": "user", "content": case.prompt}],
        "reasoning": {"effort": "medium"},
        "store": False,
        "stream": True,
    }

    def upstream(req):
        if req.method == "GET":
            return httpx.Response(200, json={"models": rows})
        assert req.content == encode(body)
        if candidate and case.key == "reasoning-4":
            return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded"}})
        event = {
            "type": "response.completed",
            "response": {
                "model": trial.model,
                "status": "completed",
                "usage": {
                    "input_tokens": 200,
                    "output_tokens": 8,
                    "input_tokens_details": {"cached_tokens": 80},
                },
            },
        }
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"data: " + encode(event) + b"\n\n",
        )

    headers = {
        SESSION_HEADER: key,
        "authorization": "Bearer " + secrets.token_hex(24),
        "chatgpt-account-id": "mock-account",
    }
    config = Settings(
        gateway_keys={"session": key},
        routing_mode="strict",
        models=[],
        responses_optimize=False,
        max_request_bytes=trial.batch.plan.max_request_bytes,
        openai_api_key=None,
        anthropic_api_key=None,
        gemini_api_key=None,
    )
    app = create_app(
        config,
        subscription=True,
        responses_only=True,
        trial=trial,
        observe=trial.observe,
        transport=httpx.MockTransport(upstream),
    )
    start = perf_counter()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers
        ) as local,
    ):
        assert (await local.get("/v1/models?client_version=0.168.0")).status_code == 200
        response = await local.post("/v1/responses", json=body)
    stream = asyncio.StreamReader()
    if response.status_code == 200:
        wrong = case.key == ("debugging-2" if candidate else "explanation-3")
        answer = "incorrect" if wrong else case.expected
        if candidate and case.key == "algorithms-1":
            for kind in ("item.started", "item.completed"):
                stream.feed_data(
                    encode({"type": kind, "item": {"type": "command_execution", "id": "one"}})
                    + b"\n"
                )
        stream.feed_data(
            encode({"type": "item.completed", "item": {"type": "agent_message", "text": answer}})
            + b"\n"
        )
        stream.feed_data(b'{"type":"turn.completed"}\n')
    else:
        stream.feed_data(b'{"type":"turn.failed"}\n')
    stream.feed_eof()
    answer, tools, failure = await read_turn(stream)
    return trial.finish((perf_counter() - start) * 1000, answer, tools, failure)


async def run():
    plan = Plan("mock-reference", ("mock-comparison",), 24, "medium")
    batch = Batch(plan)
    results = [await simulate(Trial(batch, model, case)) for model, case in plan.schedule()]
    return report(plan, results, batch.profiles, "mock")


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2))
