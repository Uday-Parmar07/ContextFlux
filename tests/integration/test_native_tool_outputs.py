"""Mock subscription requests with Codex-style items, accounting and prefix replay."""

import json
import secrets
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

from contextflux.core.compatibility import TokenizerRegistry
from contextflux.core.config import Settings
from contextflux.gateway.app import create_app
from contextflux.integrations.codex import SESSION_HEADER
from contextflux.metrics.session import SessionStats
from contextflux.proxy import transport_event

pytestmark = pytest.mark.anyio
ROWS = [{"name": "private-🎯", "n": i} for i in range(60)]
DATA = json.dumps(ROWS, ensure_ascii=False, indent=2)
COMPACT = json.dumps(ROWS, ensure_ascii=False, separators=(",", ":"))
EVENT = b'data: {"type":"response.completed","response":{"status":"completed"}}\n\n'


def pair(custom, text, identifier):
    if custom:
        kind = "custom_tool_call"
        fields = {"name": "exec", "input": "text(private)"}
        output = [
            {"type": "input_text", "text": "Script completed\nWall time 0.1 seconds\nOutput:\n"},
            {"type": "input_text", "text": text},
        ]
    else:
        kind = "function_call"
        fields = {"name": "exec_command", "arguments": '{"cmd":"check --json"}'}
        output = (
            "Chunk ID: 123abc\nWall time: 0.0123 seconds\nProcess exited with code 0\n"
            "Original token count: 1234\nOutput:\n" + text + "\n"
        )
    return [
        {"type": kind, "call_id": identifier, **fields},
        {"type": kind + "_output", "call_id": identifier, "output": output},
    ]


def wire(items, **extra):
    body = {
        "model": "fixture-unmapped-v1",
        "stream": True,
        "prompt_cache_key": "private",
        "instructions": "private",
        "tools": [{"type": "function", "name": "private"}],
        "input": [
            {"type": "private", "extra": "private"},
            {"type": "reasoning", "encrypted_content": "private"},
            *items,
        ],
        **extra,
    }
    return json.dumps(body, indent=3).replace("Wall", r"\u0057all").encode()


@asynccontextmanager
async def gateway(monkeypatch, diagnostics=True, disagree=False, tokenizer=None):
    def proxies():
        return (
            SimpleNamespace(name="o200k_base", encode_ordinary=str.encode),
            SimpleNamespace(
                name="cl100k_base",
                encode_ordinary=lambda s: s.encode()[::3] if disagree else s.encode(),
            ),
        )

    monkeypatch.setattr(TokenizerRegistry, "proxies", staticmethod(proxies))
    sent, seen = [], []
    session = secrets.token_hex(24)
    token = secrets.token_hex(24)
    settings = Settings(
        models=[],
        gateway_keys={"session": session},
        openai_api_key=None,
        anthropic_api_key=None,
        gemini_api_key=None,
        responses_optimize=True,
        tokenizer_policy="conservative-estimate",
    )

    def upstream(request):
        assert SESSION_HEADER not in request.headers
        assert request.headers["authorization"] == "Bearer " + token
        sent.append(request.content)
        return httpx.Response(200, content=EVENT, headers={"content-type": "text/event-stream"})

    app = create_app(
        settings,
        subscription=True,
        responses_only=True,
        diagnostics=diagnostics,
        observe=seen.append,
        transport=httpx.MockTransport(upstream),
        **({"resolve": lambda *a, **kw: tokenizer} if tokenizer else {}),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://local",
            headers={
                "content-type": "application/json",
                SESSION_HEADER: session,
                "authorization": "Bearer " + token,
                "chatgpt-account-id": "private",
            },
        ) as client,
    ):

        async def submit(data, thread="one"):
            response = await client.post(
                "/v1/responses", content=data, headers={"thread-id": thread}
            )
            assert response.content == EVENT
            metric = seen.pop()
            event = transport_event(metric, passthrough=False)
            assert all(s not in json.dumps(event) for s in ("private", token, session, "Chunk ID"))
            assert "tool_diagnostics" not in metric.model_dump()
            return sent.pop(), metric, event.get("tool_outputs")

        yield submit


@pytest.mark.parametrize("custom", [True, False])
@pytest.mark.parametrize("verified", [True, False])
async def test_native_retry_turns_and_isolation(monkeypatch, byte_tokenizer, custom, verified):
    first = pair(custom, DATA, "private")
    expected = pair(custom, COMPACT, "private")
    async with gateway(monkeypatch, tokenizer=byte_tokenizer if verified else None) as send:
        raw = wire(first)
        sent, metric, report = await send(raw)
        assert sent == wire(expected) and metric.strategies == ["json_minify"]
        assert metric.original_bytes == len(raw) and metric.optimized_bytes == len(sent)
        if not verified:
            assert len(metric.proxy_counts) == 2
            assert all(a > b for a, b in metric.proxy_counts.values())
        assert report["items"]["other"] == report["items"][first[-1]["type"]] == 1
        assert report["formats"] == {"code_mode" if custom else "unified_exec": 1}
        assert report["decisions"]["fresh_outputs"] == report["decisions"]["json_candidates"] == 1
        assert report["thresholds"] == {"passed": 1}
        retry, metric, report = await send(raw)
        assert retry == sent and metric.cache_replayed == 1
        assert report["decisions"]["historical_outputs"] == 1
        msg = [{"type": "message", "role": "user", "content": "private"}]
        later = wire(first + msg + pair(not custom, DATA, "b"))
        sent_again, metric, report = await send(later)
        assert sent_again == wire(expected + msg + pair(not custom, COMPACT, "b"))
        assert metric.cache_replayed == 1 and report["decisions"]["fresh_outputs"] == 1
        isolated, metric, report = await send(later, "two")
        assert isolated == wire(first + msg + pair(not custom, COMPACT, "b"))
        assert metric.cache_protected == 1 and report["rejected"]["cache_prefix"] == 1


@pytest.mark.parametrize(
    "reason,text",
    [
        ("invalid_json", DATA[:-1]),
        ("truncated_output", "Warning: truncated output\n" + DATA),
        ("mixed_text", "private " + DATA),
        ("non_json_output", "private"),
        ("below_threshold", "{}"),
        ("estimator_disagreement", DATA),
    ],
)
async def test_rejection_and_safe_reporting(monkeypatch, reason, text):
    async with gateway(monkeypatch, disagree=reason == "estimator_disagreement") as send:
        raw = wire(pair(False, text, "a"))
        sent, metric, report = await send(raw)
        assert sent == raw and metric.skip_reason == reason
        assert metric.estimated_input_saved == 0 and report["sizes"]
        assert report["thresholds"] or report["rejected"]
        stats = SessionStats(auth_mode="subscription")
        stats.record(metric)
        assert stats.skip_counts == {reason: 1}
        assert "private" not in stats.model_dump_json() and "formats" not in stats.model_dump()


async def test_diagnostics_are_optional_and_state_is_protected(monkeypatch):
    raw = wire(pair(True, DATA, "a"), previous_response_id="private")
    async with gateway(monkeypatch, diagnostics=False) as send:
        sent, metric, report = await send(raw)
        assert sent == raw and report is None and metric.skip_reason == "protected_content"
    async with gateway(monkeypatch) as send:
        sent, metric, report = await send(raw)
        assert sent == raw and report["rejected"] == {"stateful": 1}
        assert (await send(wire(pair(True, DATA, "a"))))[1].skip_reason == "cache_prefix"
