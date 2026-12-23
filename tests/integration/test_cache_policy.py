"""Offline compatibility paths with injected deterministic proxy encodings and wire checks."""

import asyncio
import json
import secrets
from dataclasses import replace

import httpx
import pytest

from contextflux.cache.prefix_tracking import PrefixTracker
from contextflux.core.compatibility import ProxyPolicy, TokenizerRegistry
from contextflux.core.config import Settings
from contextflux.core.engine import Engine
from contextflux.gateway.app import create_app
from contextflux.integrations.codex import SESSION_HEADER
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.providers.base import encode
from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.schemas import ContextScope
from contextflux.routing.registry import ModelRegistry

pytestmark = pytest.mark.anyio
MODEL = "test-unmapped"
LARGE = json.dumps([{"name": "station", "value": 3.5}] * 80, indent=2)


class Proxy:
    def __init__(self, name, stride=1):
        self.name = name
        self.stride = stride

    def encode_ordinary(self, text):
        return text.encode()[:: self.stride]


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(
        TokenizerRegistry,
        "proxies",
        staticmethod(lambda: (Proxy("o200k_base"), Proxy("cl100k_base"))),
    )
    return Engine(ModelRegistry(), InMemoryContextStore(), proxy_policy=ProxyPolicy())


def pair(call="one", text=LARGE):
    return [
        {"type": "function_call", "name": "lookup", "call_id": call, "arguments": "{}"},
        {"type": "function_call_output", "call_id": call, "output": text},
    ]


def payload():
    return {
        "model": MODEL,
        "prompt_cache_key": "stable",
        "prompt_cache_retention": "24h",
        "tools": [{"name": "lookup", "type": "function"}],
        "instructions": "π",
        "input": [
            {"role": "developer", "content": "keep"},
            {"role": "user", "content": LARGE},
            {"type": "reasoning", "encrypted_content": "opaque"},
            *pair(),
        ],
        "stream": True,
    }


async def prepare(engine, scope, body, thread="thread"):
    raw = json.dumps(body, indent=3).encode()
    metric = GatewayMetrics()
    result = await engine.responses_wire(body, raw, scope, metric, enabled=True, thread=thread)
    return result, metric


async def test_unknown_strict_default(scope):
    engine = Engine(ModelRegistry(), InMemoryContextStore())
    sent, metric = await prepare(engine, scope, payload())
    assert json.loads(sent) == payload() and metric.skip_reason == "missing_tokenizer"
    assert metric.confidence == "heuristic" and not metric.strategies


async def test_operator_mapping_is_measurement_only_in_strict(scope, byte_tokenizer):
    mapped = replace(byte_tokenizer, confidence="configured")
    engine = Engine(ModelRegistry(), InMemoryContextStore(), resolve=lambda *a, **kw: mapped)
    wire, m = await prepare(engine, scope, payload())
    assert m.confidence == "configured" and m.original_estimated_input == len(encode(payload()))
    assert not m.strategies and json.loads(wire) == payload()


async def test_known_verified_without_proxy(scope, byte_tokenizer):
    mapped = replace(byte_tokenizer, confidence="verified")
    engine = Engine(
        ModelRegistry(),
        InMemoryContextStore(),
        resolve=lambda *a, **kw: mapped,
        proxy_policy=ProxyPolicy(),
    )
    sent, m = await prepare(engine, scope, payload())
    assert m.confidence == "verified" and not m.unknown_tokenizer and not m.proxy_counts
    assert m.estimated_input_saved > 0 and json.loads(sent)["input"][-1]["output"] != LARGE


async def test_byte_identical_prefix_replay_fresh_output_and_isolation(engine, scope):
    body = payload()
    original = json.dumps(body, indent=3).encode()
    sent, metric = await prepare(engine, scope, body)
    assert metric.confidence == "proxy" and metric.unknown_tokenizer and metric.strategies
    assert len(metric.proxy_counts) == 2 and metric.optimized_bytes < len(original)
    prefix = original.rsplit(json.dumps(LARGE).encode(), 1)[0]
    assert sent.startswith(prefix) and json.loads(
        json.loads(sent)["input"][-1]["output"]
    ) == json.loads(LARGE)
    assert (await prepare(engine, scope, body))[0] == sent
    body["input"].append({"role": "user", "content": "next"})
    body["input"].extend(pair("two"))
    second, m = await prepare(engine, scope, body)
    assert m.cache_replayed == 1 and second.startswith(sent.rsplit(b"\n   ]", 1)[0])
    assert json.loads(second)["input"][-1]["output"] != LARGE
    for identity, thread in [
        (scope, "other"),
        (ContextScope(tenant_id="other", conversation_id="z"), "thread"),
    ]:
        isolated, m = await prepare(engine, identity, body, thread)
        assert m.cache_replayed == 0 and m.cache_protected == 1
        assert json.loads(isolated)["input"][4]["output"] == LARGE
    assert "station" not in repr(engine.prefixes._decisions) + m.model_dump_json()


async def test_unseen_history_and_bounded_tracker(engine, scope):
    body = payload()
    body["input"].append({"role": "user", "content": "follow-up"})
    result, m = await prepare(engine, scope, body)
    assert m.skip_reason == "cache_prefix" and json.loads(result) == body
    assert (await prepare(engine, scope, payload()))[1].skip_reason == "cache_prefix"
    engine.prefixes = PrefixTracker(capacity=1)
    first, _ = await prepare(engine, scope, payload())
    assert (await prepare(engine, scope, payload(), "new"))[1].skip_reason == "cache_prefix"
    assert (await prepare(engine, scope, payload()))[0] == first


async def test_concurrent_retries_same_wire(engine, scope):
    results = await asyncio.gather(*(prepare(engine, scope, payload()) for _ in range(8)))
    assert len({wire for wire, _ in results}) == 1
    assert sum(m.cache_replayed for _, m in results) == 7


async def test_explicit_history_after_stateful_request(engine, scope):
    body = payload()
    _, prior = await prepare(engine, scope, body | {"previous_response_id": "prior"})
    assert prior.skip_reason == "protected_content"
    body["input"].extend(pair("fresh"))
    wire, metric = await prepare(engine, scope, body)
    sent = json.loads(wire)["input"]
    assert sent[:-2] == body["input"][:-2] and metric.cache_protected == 1
    assert sent[-1]["output"] != LARGE


@pytest.mark.parametrize(
    "case",
    [
        "previous_response_id",
        "conversation",
        "item_reference",
        "shell",
        "path",
        "escaped",
        "malformed",
        "duplicate",
        "scalar",
        "tiny",
        "reserved",
        "code",
    ],
)
async def test_protected_or_invalid_outputs_do_not_change(case, engine, scope):
    body = payload()
    if case in ("previous_response_id", "conversation"):
        body[case] = "reference"
    elif case == "item_reference":
        body["input"].append({"type": "item_reference", "id": "ref"})
    elif case == "shell":
        body["input"][-2]["name"] = "shell"
    else:
        body["input"][-1]["output"] = {
            "path": '{"path":' + LARGE + "}",
            "escaped": r'{"\u0070ath":' + LARGE + "}",
            "malformed": LARGE[:-1],
            "duplicate": '{"a":null,"a":' + LARGE + "}",
            "reserved": '{"$contextflux":' + LARGE + "}",
            "scalar": '"abc"',
            "tiny": '{"n": 1}',
            "code": "print('hello')",
        }[case]
    wire, m = await prepare(engine, scope, body)
    assert wire == json.dumps(body, indent=3).encode()
    assert m.skip_reason and not m.strategies and not m.retrieval_calls


@pytest.mark.parametrize("failure", ["disagree", "unavailable"])
async def test_fallback(engine, scope, monkeypatch, failure):
    def resolve():
        if failure == "unavailable":
            raise RuntimeError("private")
        return Proxy("o200k_base"), Proxy("cl100k_base", 3)

    monkeypatch.setattr(TokenizerRegistry, "proxies", staticmethod(resolve))
    wire, m = await prepare(engine, scope, payload())
    assert json.loads(wire) == payload()
    assert m.skip_reason == (
        "estimator_disagreement" if failure == "disagree" else "estimators_unavailable"
    )
    assert "private" not in m.model_dump_json()


@pytest.mark.parametrize("subscription", [True, False])
async def test_real_gateway_unchanged_model_and_sse(engine, subscription):
    key = secrets.token_hex(32)
    bearer = secrets.token_hex(32)
    config = Settings(
        models=[],
        gateway_keys={"session": key},
        tokenizer_policy="conservative-estimate",
        openai_api_key=None if subscription else bearer,
        anthropic_api_key=None,
        gemini_api_key=None,
    )
    event = (
        b'data: {"type":"response.completed","response":{"usage":{"input_tokens":20,'
        b'"input_tokens_details":{"cached_tokens":10}}}}\n\n'
    )
    observed = []

    def upstream(req):
        data = json.loads(req.content)
        assert data["model"] == MODEL and data["input"][-1]["output"] != LARGE
        assert data["prompt_cache_key"] == "stable" and data["prompt_cache_retention"] == "24h"
        assert (
            req.headers["authorization"] == "Bearer " + bearer and SESSION_HEADER not in req.headers
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=event)

    app = create_app(
        config,
        responses_only=True,
        subscription=subscription,
        transport=httpx.MockTransport(upstream),
        observe=observed.append,
    )
    headers = {"authorization": "Bearer " + key}
    if subscription:
        headers = {
            SESSION_HEADER: key,
            "authorization": "Bearer " + bearer,
            "chatgpt-account-id": "fixture",
        }
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client,
    ):
        r = await client.post(
            "/v1/responses",
            headers=headers | {"content-type": "application/json"},
            content=encode(payload()),
        )
        assert r.content == event
    assert observed[0].confidence == "proxy" and observed[0].total("cached_input_tokens") == 10
    assert observed[0].estimated_input_savings_usd is None
