"""Shadow evaluation observes authenticated requests without changing native dispatch."""

import json
import secrets
from contextlib import asynccontextmanager
from dataclasses import replace

import httpx
import pytest

from contextflux.core.config import Settings
from contextflux.evaluation.evidence import import_report
from contextflux.gateway.app import create_app
from contextflux.integrations.codex import SESSION_HEADER, IndependentExec
from contextflux.integrations.startup import classify_exec
from contextflux.metrics.session import SessionStats
from contextflux.providers.base import encode
from contextflux.proxy import transport_event
from contextflux.routing.empirical import EvidencePolicy

pytestmark = pytest.mark.anyio
MODELS = "/v1/models?client_version=0.168.0"
URL = "/v1/responses"
TOKEN = secrets.token_hex(32)
AUTH = secrets.token_hex(24)
HEADERS = {
    SESSION_HEADER: TOKEN,
    "authorization": "Bearer " + AUTH,
    "chatgpt-account-id": "private-account",
}
BODY = {"model": "large", "input": "Extract count: 17", "stream": True, "store": False}
EVENT = (
    b'event: response.completed\ndata: {"type":"response.completed","response":'
    b'{"model":"large","status":"completed","usage":{"input_tokens":160,'
    b'"input_tokens_details":{"cached_tokens":32},"output_tokens":2}}}\n\n'
)


def entry(slug, level):
    return {
        "slug": slug,
        "supported_in_api": False,
        "visibility": "list",
        "supported_reasoning_levels": [{"effort": level}],
        "context_window": 32768,
        "description": "private-description",
    }


CATALOG = {
    "models": [
        entry("large", "high"),
        entry("private-target", "medium"),
        entry("not-allowed", "low") | {"visibility": "hide"},
    ]
}


@asynccontextmanager
async def client(
    byte_tokenizer,
    *,
    independent=True,
    mode="shadow",
    classifier=None,
    settings=None,
    catalog=CATALOG,
    pre_session=None,
    models=(
        {"model_id": "large", "provider": "openai", "tier": "advanced"},
        {"model_id": "private-target", "provider": "openai", "tier": "standard"},
    ),
):
    metrics, sent = [], []

    def upstream(req):
        assert req.headers["authorization"] == HEADERS["authorization"]
        assert SESSION_HEADER not in req.headers
        if req.method == "GET":
            assert req.url.path.endswith("/models")
            return httpx.Response(200, json=catalog)
        sent.append(req.content)
        assert json.loads(req.content)["model"] == "large"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=EVENT)

    config = Settings(
        gateway_keys={"session": TOKEN},
        models=list(models),
        openai_api_key=None,
        anthropic_api_key=None,
        gemini_api_key=None,
        routing_mode=mode,
        **(settings or {}),
    )
    app = create_app(
        config,
        subscription=True,
        responses_only=True,
        diagnostics=True,
        independent_task=independent,
        pre_session=pre_session,
        classifier=classifier,
        observe=metrics.append,
        resolve=lambda *a, **kw: byte_tokenizer,
        transport=httpx.MockTransport(upstream),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", headers=HEADERS
        ) as local,
    ):
        yield local, metrics, sent


@pytest.mark.parametrize(
    "guard,expected",
    [
        ("none", "empirical_advantage"),
        ("program", "requested_inventory_only"),
        ("account", "catalog_unavailable"),
        ("initialization", "capability_mismatch"),
        ("history", "prior_history"),
        ("effort", "reasoning_conflict"),
    ],
)
async def test_empirical_native_shadow_keeps_original_dispatch(
    byte_tokenizer, paired_report, tmp_path, guard, expected
):
    report = tmp_path / "input"
    report.write_text(json.dumps(paired_report()))
    pre = replace(
        classify_exec(IndependentExec(BODY["input"], "large", "medium")),
        evidence=EvidencePolicy(import_report(report), "latency"),
    )
    catalog = {"models": [entry(m, "medium") for m in ("large", "private-target")]}
    if guard == "program":
        catalog["models"][0]["available_access_programs"] = {
            "cyber": ["standard"],
            "daybreak_availability": "default",
        }
    body = BODY | {"reasoning": {"effort": "low" if guard == "effort" else "medium"}}
    if guard in ("history", "initialization"):
        body["input"] = [
            {"role": "assistant" if guard == "history" else "developer", "content": "private"},
            {"role": "user", "content": BODY["input"]},
        ]
    headers = {"chatgpt-account-id": "private-other"} if guard == "account" else {}
    async with client(byte_tokenizer, pre_session=pre, catalog=catalog) as (local, metrics, sent):
        await local.get(MODELS)
        for _ in range(2):
            assert (await local.post(URL, json=body, headers=headers)).content == EVENT
        assert sent == [encode(body)] * 2
        first, second = metrics[1:]
        assert first.shadow.reason == expected and second.shadow.reason == "continuation"
        assert first.shadow.abstained == (guard != "none")
        if guard == "none":
            assert first.shadow.recommended_model == "private-target"
            assert first.shadow.evidence.relative_reduction == 0.2
            assert first.requested_model == first.effective_model == "large"
            stats = SessionStats(auth_mode="subscription")
            stats.record(first)
            assert "4/4 measured" in stats.summary()
            assert "private" not in stats.model_dump_json() + stats.summary()
            assert first.estimated_input_saved == 0
            assert "estimated_input_savings_usd" not in stats.report()


async def test_first_attempt_catalog_usage_and_no_switch(byte_tokenizer):
    async with client(byte_tokenizer) as (local, metrics, sent):
        assert (await local.get(MODELS)).json() == CATALOG
        assert metrics[0].shadow is None
        for _ in range(2):
            reply = await local.post(URL, json=BODY)
            assert reply.content == EVENT
            m = metrics[-1]
            assert m.requested_model == m.effective_model == "large"
            assert m.total("input_tokens") == 160
            assert m.estimated_input_saved == 0 and m.routing_ms > 0
        assert sent == [encode(BODY)] * 2
        first, second = metrics[1:]
        assert first.shadow.recommended_model == "private-target"
        assert first.shadow.reason == "simple_fit" and first.shadow.compatible == 1
        assert second.shadow.reason == "continuation" and second.shadow.abstained
        event = transport_event(first, passthrough=False)
        assert event["shadow"]["recommended_tier"] == "standard"
        stats = SessionStats(auth_mode="subscription")
        for metric in metrics:
            stats.record(metric)
        assert stats.shadow.evaluated == 2 and stats.shadow.abstentions == 1
        assert stats.report()["non_cached_input_tokens"] == 256
        assert stats.usage.input_tokens == 320 and stats.report()["estimated_input_saved"] == 0
        output = json.dumps(event) + stats.model_dump_json() + stats.summary()
        assert all(s not in output for s in ("private", AUTH, TOKEN, "Extract count"))


async def test_unauthorized_probe_cannot_consume_independent_attempt(byte_tokenizer):
    async with client(byte_tokenizer) as (local, metrics, sent):
        await local.get(MODELS)
        unauthorized = await local.post(URL, json=BODY, headers={SESSION_HEADER: "wrong"})
        assert unauthorized.status_code == 401 and not sent
        assert (await local.post(URL, json=BODY)).content == EVENT
        assert metrics[-1].attempt == 1 and metrics[-1].shadow.reason == "simple_fit"


@pytest.mark.parametrize(
    "case,reason",
    [
        ("missing", "catalog_unavailable"),
        ("account", "catalog_unavailable"),
        ("interactive", "interactive_session"),
        ("turn", "continuation"),
        ("cache", "stateful"),
        ("tool", "capability_mismatch"),
        ("instructions", "instructions_pinned"),
        ("effort", "complex_task"),
        ("malformed", "catalog_unavailable"),
        ("classifier", "evaluation_error"),
        ("hidden", "requested_unavailable"),
        ("forged", "catalog_unavailable"),
    ],
)
async def test_conservative_veto_does_not_modify_transport(byte_tokenizer, case, reason):
    class Broken:
        def classify(self, task):
            raise ValueError("private-exception")

    catalog = CATALOG
    if case == "malformed":
        catalog = {"models": [{}]}
    if case == "hidden":
        catalog = {"models": [entry("private-target", "medium")]}
    body = BODY.copy()
    headers = {}
    if case == "cache":
        body["prompt_cache_key"] = "private-cache"
    if case == "account":
        headers["chatgpt-account-id"] = "private-other"
    if case == "turn":
        headers["x-codex-turn-state"] = "private-state"
    if case == "tool":
        body["tools"] = [{"type": "custom", "name": "private"}]
    if case == "instructions":
        body["instructions"] = "private-instructions"
    if case == "effort":
        body["reasoning"] = {"effort": "high"}
    if case == "forged":
        body["models"] = CATALOG["models"]
    async with client(
        byte_tokenizer,
        independent=case != "interactive",
        classifier=Broken() if case == "classifier" else None,
        catalog=catalog,
    ) as (local, metrics, sent):
        if case not in ("missing", "forged"):
            assert (await local.get(MODELS)).json() == catalog
        assert (await local.post(URL, json=body, headers=headers)).content == EVENT
        m = metrics[-1]
        assert m.shadow.reason == reason and m.shadow.abstained
        assert "private" not in json.dumps(transport_event(m, passthrough=False))
        assert sent == [encode(body)]


async def test_changes_neither_optimization_nor_prefix_replay(byte_tokenizer):
    raw = json.dumps([{"n": 1}] * 250, indent=2)
    items = [
        {"type": "function_call", "name": "results", "call_id": "c", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c", "output": raw},
    ]
    outputs = []
    for mode in ("strict", "shadow"):
        async with client(byte_tokenizer, mode=mode) as (local, metrics, sent):
            for _ in range(2):
                assert (await local.post(URL, json=BODY | {"input": items})).content == EVENT
            assert metrics[-1].cache_replayed == 1 and metrics[-1].strategies == ["json_minify"]
            assert (metrics[0].shadow is None) == (mode == "strict")
            assert sent[0] == sent[1] and json.loads(sent[0])["input"][-1]["output"] != raw
            outputs.append(sent)
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("chat", [False, True])
async def test_api_tenant_catalog_and_identity(byte_tokenizer, chat):
    key2 = secrets.token_hex(32)
    models = [
        {
            "provider": "openai",
            "model_id": name,
            "tier": tier,
            "context_window": 20000,
            "capabilities": ["text", "chat", "responses"],
        }
        for name, tier in [("large", "advanced"), ("small", "light")]
    ]
    cfg = Settings(
        gateway_keys={"one": TOKEN, "two": key2},
        models=models,
        routing_mode="shadow",
        openai_api_key=AUTH,
        anthropic_api_key=None,
        gemini_api_key=None,
    )
    metrics = []
    body = {"model": "large", "input": "Extract: 34"}
    result = {
        "model": "large",
        "id": "resp_1",
        "object": "response",
        "status": "completed",
        "output": [],
    }
    if chat:
        body = {"model": "large", "messages": [{"role": "user", "content": "Extract: 34"}]}
        result = {
            "object": "chat.completion",
            "model": "large",
            "id": "cmp",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "34"},
                    "finish_reason": "stop",
                }
            ],
        }

    def upstream(req):
        assert req.headers["authorization"] == "Bearer " + AUTH
        assert json.loads(req.content) == body
        return httpx.Response(200, json=result)

    app = create_app(
        cfg,
        transport=httpx.MockTransport(upstream),
        observe=metrics.append,
        resolve=lambda *a, **kw: byte_tokenizer,
        authenticated_model_ids={"one": frozenset({"large", "small"})},
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as local,
    ):
        for token in (TOKEN, key2):
            r = await local.post(
                "/v1/chat/completions" if chat else URL,
                json=body,
                headers={"authorization": "Bearer " + token},
            )
            assert r.status_code == 200 and r.json() == result
            assert r.headers["x-contextflux-shadow-recommended-tier"] == (
                "light" if token == TOKEN else "abstain"
            )
    assert metrics[0].shadow.recommended_model == "small"
    assert metrics[1].shadow.reason == "catalog_unavailable"


@pytest.mark.parametrize(
    "case,reason",
    [
        ("fresh", "simple_fit"),
        ("missing", "catalog_unavailable"),
        ("expired", "catalog_expired"),
        ("different_account", "catalog_unavailable"),
        ("different_session", "catalog_unavailable"),
        ("parent", "continuation"),
        ("no_initialization_evidence", "capability_mismatch"),
        ("short_window", "context_limit"),
        ("mismatch", "task_mismatch"),
        ("interactive", "interactive_session"),
        ("high", "reasoning_required"),
    ],
)
async def test_pre_session_catalog_binding_and_dispatch(byte_tokenizer, case, reason, monkeypatch):
    from contextflux.integrations import catalog as native

    clock = [0.0]
    monkeypatch.setattr(native, "monotonic", lambda: clock[0])
    pre = classify_exec(IndependentExec(BODY["input"], "large"))
    assert pre.report.category == "simple" and pre.report.reason == "catalog_unavailable"
    body = BODY | {
        "prompt_cache_key": "private-session",
        "input": [
            {"role": "developer", "id": "msg_private", "content": "private-instructions " * 500},
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "<environment_context>private</environment_context>",
                    }
                ],
            },
            {"role": "user", "content": BODY["input"]},
        ],
    }
    if case == "mismatch":
        body["input"][-1]["content"] += "\n<stdin>private</stdin>"
    if case == "high":
        body["reasoning"] = {"effort": "high"}
    headers = {"session-id": "private-session"}
    if case == "different_account":
        headers["chatgpt-account-id"] = "private-other"
    if case == "parent":
        headers["x-codex-parent-thread-id"] = "private-parent"
    models = [
        {"model_id": "large", "provider": "openai", "tier": "advanced"},
        {
            "model_id": "private-target",
            "provider": "openai",
            "tier": "standard",
            "capabilities": []
            if case == "no_initialization_evidence"
            else ["codex_initialization"],
            "context_window": 2048 if case == "short_window" else 32000,
        },
    ]
    if case == "different_session":
        async with client(byte_tokenizer) as (other, _, _):
            assert (await other.get(MODELS)).status_code == 200
    async with client(
        byte_tokenizer, pre_session=pre, models=models, independent=case != "interactive"
    ) as (local, metrics, sent):
        if case not in ("missing", "different_session"):
            assert (await local.get(MODELS)).status_code == 200
        if case == "expired":
            clock[0] = 301
        for _ in range(2):
            assert (await local.post(URL, json=body, headers=headers)).content == EVENT
        m = metrics[-2]
        assert m.shadow.reason == reason
        if case not in ("parent", "interactive"):
            assert m.shadow.classification_stage == "pre_session"
            assert m.shadow.category == "simple" and m.shadow.gateway_guard == "stateful"
        if case == "fresh":
            assert m.shadow.recommended_model == "private-target"
            assert m.original_estimated_input > 8192
            assert "session_cache_key" in m.shadow.protections
        else:
            assert m.shadow.abstained
        assert metrics[-1].shadow.abstained
        assert metrics[-1].shadow.classification_stage == "gateway"
        assert m.requested_model == m.effective_model == "large"
        assert sent == [encode(body)] * 2
        assert "private" not in json.dumps(transport_event(m, passthrough=False))
