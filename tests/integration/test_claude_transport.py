"""Synthetic native Messages traffic. No Anthropic requests leave the mock transport."""

import asyncio
import gzip
import json
import secrets
import zlib
from contextlib import asynccontextmanager

import httpx
import pytest

from contextflux.core.config import Settings
from contextflux.gateway.app import create_app
from contextflux.gateway.claude import _validate
from contextflux.integrations.claude import API_MARKER
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.metrics.session import SessionStats
from contextflux.metrics.storage import read_sessions, save_session
from contextflux.proxy import transport_event

pytestmark = pytest.mark.anyio
SESSION, KEY, LOGIN = (secrets.token_hex(32) for _ in range(3))
HEADERS = {
    "x-contextflux-session": SESSION,
    "authorization": "Bearer " + LOGIN,
    "anthropic-version": "2023-06-01",
    "anthropic-beta": "oauth-fixture, new-beta-2099",
    "content-type": "application/json",
}
BODY = {
    "model": "selected",
    "system": [{"type": "text", "text": "attribution-private"}],
    "max_tokens": 8192,
    "thinking": {"type": "adaptive"},
    "tools": [{"name": "test", "input_schema": {"type": "object"}}],
    "messages": [
        {"role": "user", "content": "private-prompt"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "private-thought", "signature": "opaque"},
                {"type": "tool_use", "name": "test", "id": "call_1", "input": {"x": 1}},
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "cache_control": {"type": "ephemeral"},
                    "content": json.dumps(list(range(500)), indent=2),
                }
            ],
        },
    ],
    "extra_beta_field": {"test": True},
}
USAGE = {
    "input_tokens": 17,
    "cache_read_input_tokens": 52,
    "cache_creation_input_tokens": 31,
    "output_tokens": 4,
}
ANSWER = {
    "type": "message",
    "role": "assistant",
    "id": "id",
    "content": [{"type": "text", "text": "private-reply"}],
    "model": "selected",
    "usage": USAGE,
    "stop_reason": "end_turn",
}


@asynccontextmanager
async def listener(handler, subscription=True, optimize=False, **kwargs):
    seen = []
    config = Settings(
        gateway_keys={"session": SESSION},
        anthropic_api_key=None if subscription else KEY,
        openai_api_key=None,
        gemini_api_key=None,
        models=[],
        routing_mode="strict",
        responses_optimize=optimize,
        **kwargs,
    )
    app = create_app(
        config,
        transport=httpx.MockTransport(handler),
        claude_only=True,
        subscription=subscription,
        observe=seen.append,
        resolve=lambda *_: pytest.fail("tokenizer invoked"),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client,
    ):
        yield client, seen


@pytest.mark.parametrize("subscription", [True, False])
async def test_envelope_and_auxiliary_routes(subscription):
    requests = []
    wire = json.dumps(BODY, indent=3).encode()

    def upstream(req):
        requests.append(req)
        if req.url.path.endswith("models"):
            return httpx.Response(200, json={"data": [{"id": "selected"}]})
        if req.url.path.endswith("count_tokens"):
            return httpx.Response(200, json={"input_tokens": 5000})
        return httpx.Response(
            200,
            json=ANSWER,
            headers={"set-cookie": "secret=abc", "anthropic-ratelimit-unified-status": "allowed"},
        )

    headers = HEADERS | {
        "cookie": "private",
        "x-forwarded-host": "evil.invalid",
        "x-claude-code-agent-type": "synthetic-agent-type",
    }
    if not subscription:
        headers["authorization"] = "Bearer " + API_MARKER
    async with listener(upstream, subscription) as (client, seen):
        assert (await client.head("/api/hello")).status_code == 204 and not requests
        reply = await client.post(
            "/v1/messages?beta=true&x=a%2Fb&x=2", content=wire, headers=headers
        )
        assert reply.json() == ANSWER and "set-cookie" not in reply.headers
        assert reply.headers["anthropic-ratelimit-unified-status"] == "allowed"
        assert requests[0].content == wire
        assert str(requests[0].url) == "https://api.anthropic.com/v1/messages?beta=true&x=a%2Fb&x=2"
        counted = await client.post("/v1/messages/count_tokens", json=BODY, headers=headers)
        assert counted.json() == {"input_tokens": 5000}
        models = await client.get("/v1/models?limit=1000", headers=headers)
        assert models.status_code == 200
    assert len(requests) == 3
    for req in requests:
        h = req.headers
        assert h["anthropic-beta"] == HEADERS["anthropic-beta"]
        assert h["anthropic-version"] == HEADERS["anthropic-version"]
        assert h["x-claude-code-agent-type"] == "synthetic-agent-type"
        assert not {"cookie", "x-forwarded-host", "x-contextflux-session"}.intersection(h)
        assert SESSION not in str(h.raw)
        if subscription:
            assert h["authorization"] == HEADERS["authorization"] and "x-api-key" not in h
        else:
            assert h["x-api-key"] == KEY and "authorization" not in h
    stats = SessionStats(
        integration="claude", auth_mode="subscription" if subscription else "api-key"
    )
    event_classes = [transport_event(metric, passthrough=True)["request_class"] for metric in seen]
    assert event_classes == [
        "messages_inference_or_auxiliary",
        "auxiliary_token_count",
        "auxiliary_model_discovery",
    ]
    for m in seen:
        stats.record(m)
    assert stats.inference_requests == stats.discovery_requests == stats.token_count_requests == 1
    assert stats.usage.input_tokens == 100 and stats.usage.output_tokens == 4
    assert stats.usage.base_input_tokens == 17
    assert stats.skip_counts == {"optimization_disabled": 1}
    assert stats.report()["estimated_input_saved"] is None


@pytest.mark.parametrize(
    ("subscription", "change"),
    [
        (True, {"authorization": ""}),
        (True, {"anthropic-beta": ""}),
        (True, {"authorization": "Bearer " + API_MARKER}),
        (True, {"x-api-key": KEY}),
        (True, {"x-contextflux-session": KEY}),
        (False, {}),
        (False, {"x-api-key": KEY}),
        (True, {"anthropic-beta": SESSION}),
    ],
)
async def test_isolated_auth(subscription, change):
    async with listener(lambda _: pytest.fail("forwarded"), subscription) as (client, _):
        r = await client.post("/v1/messages", json=BODY, headers=HEADERS | change)
        assert r.status_code in (400, 401)


async def test_reject_bad_boundaries():
    async with listener(lambda _: pytest.fail("forwarded"), max_request_bytes=256) as (c, _):
        for path in ("/v1/responses", "/v1/%6dessages", "/v1/messages/", "/v1/other"):
            assert (await c.post(path, json={}, headers=HEADERS)).status_code == 404
        assert (await c.post("/v1/messages", json=BODY, headers=HEADERS)).status_code == 413
        assert (await c.post("/v1/messages", json={}, headers=HEADERS)).status_code == 422
        dup = list(HEADERS.items()) + [("x-contextflux-session", SESSION)]
        assert (await c.post("/v1/messages", json={}, headers=dup)).status_code == 401
        response = await c.post("/v1/messages", content=b'{"a":1,"a":2}', headers=HEADERS)
        assert response.status_code == 400


@pytest.mark.parametrize("status", [401, 403, 429, 500, 503, 529])
async def test_error_unmodified_and_no_retry(status):
    calls = []
    wire = b'{"type": "error", "error":{"message":"private-error"}}'

    def upstream(req):
        calls.append(req)
        return httpx.Response(
            status,
            content=wire,
            headers={
                "content-type": "application/json",
                "retry-after": "15",
                "x-should-retry": "false",
                "anthropic-ratelimit-requests-reset": "now",
            },
        )

    async with listener(upstream) as (client, seen):
        r = await client.post("/v1/messages", json=BODY | {"stream": True}, headers=HEADERS)
        assert r.status_code == status and r.content == wire and len(calls) == 1
        assert r.headers["retry-after"] == "15" and r.headers["x-should-retry"] == "false"
        assert r.headers["anthropic-ratelimit-requests-reset"] == "now"
        assert seen[0].outcome == "failed" and "private-error" not in seen[0].model_dump_json()


@pytest.mark.parametrize(
    "status,body", [(307, {}), (401, {"message": LOGIN}), (200, {"type": "invalid"})]
)
async def test_no_redirect_or_reflection(status, body):
    async with listener(
        lambda req: httpx.Response(status, json=body, headers={"location": "https://other.invalid"})
    ) as (c, seen):
        r = await c.post("/v1/messages", json=BODY, headers=HEADERS)
        assert r.status_code == 502 and "location" not in r.headers and LOGIN not in r.text
        assert seen[0].calls == 1


class Stream(httpx.AsyncByteStream):
    def __init__(self, body, stall=False):
        self.body = body
        self.closed = False
        self.stall = stall
        self.waiting = asyncio.Event()

    async def __aiter__(self):
        for n in range(0, len(self.body), 13):
            yield self.body[n : n + 13]
        if self.stall:
            self.waiting.set()
            await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


def frame(kind, **fields):
    data = json.dumps({"type": kind, **fields})
    return f"event: {kind}\r\ndata: {data}\r\n\r\n".encode()


START = frame(
    "message_start", message=ANSWER | {"usage": USAGE | {"output_tokens": 1}, "content": []}
)
SSE = (
    frame("ping")
    + START
    + frame("content_block_start", index=0, content_block={"type": "thinking", "thinking": ""})
    + frame("content_block_delta", index=0, delta={"type": "thinking_delta", "thinking": "private"})
    + frame(
        "content_block_delta", index=0, delta={"type": "signature_delta", "signature": "opaque"}
    )
    + frame("content_block_stop", index=0)
    + frame("content_block_start", index=1, content_block={"type": "tool_use", "id": "call_2"})
    + frame("content_block_delta", index=1, delta={"type": "input_json_delta", "partial_json": "{"})
    + frame("new_beta_event", unknown=True)
    + frame("content_block_stop", index=1)
    + frame("message_delta", usage={"output_tokens": 3})
    + frame("message_delta", usage=USAGE, delta={"stop_reason": "tool_use"})
    + frame("message_stop")
)


def response(stream, coding="identity"):
    return httpx.Response(
        200,
        stream=stream,
        headers={"content-type": "text/event-stream; charset=utf-8", "content-encoding": coding},
    )


@pytest.mark.parametrize("coding", ["gzip", "deflate", "identity"])
@pytest.mark.parametrize("subscription", [True, False])
async def test_stream_usage_and_persistence(coding, subscription, tmp_path, monkeypatch):
    stream = Stream(
        {"gzip": gzip.compress(SSE), "deflate": zlib.compress(SSE), "identity": SSE}[coding]
    )
    headers = dict(HEADERS)
    if not subscription:
        headers["authorization"] = "Bearer " + API_MARKER
    async with listener(lambda req: response(stream, coding), subscription) as (c, seen):
        r = await c.post("/v1/messages?beta=true", json=BODY | {"stream": True}, headers=headers)
        assert r.content == SSE and stream.closed and "content-encoding" not in r.headers
    (m,) = seen
    assert m.first_sse_event and m.stream_status == "completed" and m.provider_ms > 0
    assert m.total("input_tokens") == 100 and m.total("output_tokens") == 4
    assert m.total("cached_input_tokens") == 52 and m.total("cache_write_input_tokens") == 31
    stats = SessionStats(integration="claude", auth_mode=m.auth_mode)
    stats.record(m)
    db = tmp_path / "history.db"
    monkeypatch.setenv("CONTEXTFLUX_STATS_DB", str(db))
    save_session(stats)
    (saved,) = read_sessions()
    assert saved.report()["provider"] == "anthropic" and saved.integration == "claude"
    assert saved.stream_counts == {"completed": 1} and saved.usage.input_tokens == 100
    event = json.dumps(transport_event(m, passthrough=True))
    assert "contextflux.claude.http" in event
    for secret in (LOGIN, SESSION, KEY, "private", "opaque", "selected", "call_2"):
        assert secret.encode() not in db.read_bytes() and secret not in event


@pytest.mark.parametrize(
    "ending",
    [
        b"",
        b"data: {",
        b"data: nope\n\n",
        frame("message_stop"),
        frame("error", error={"message": "private-error"}),
    ],
)
async def test_failed_stream(ending):
    stream = Stream(START + ending)
    async with listener(lambda _: response(stream)) as (client, seen):
        r = await client.post("/v1/messages", json=BODY | {"stream": True}, headers=HEADERS)
        assert stream.closed and seen[0].outcome == "failed" and not seen[0].usages
        if b"private-error" in ending:
            assert r.content == START + ending
        else:
            assert b"stream_interrupted" in r.content


async def test_decode_limit_and_timeout():
    stream = Stream(gzip.compress(b" " * 200000))
    async with listener(lambda _: response(stream, "gzip"), max_response_bytes=256) as (
        client,
        seen,
    ):
        await client.post("/v1/messages", json=BODY | {"stream": True}, headers=HEADERS)
        assert stream.closed and seen[0].error == "upstream_size_limit"

    async def wait(req):
        raise httpx.ReadTimeout("sensitive")

    async with listener(wait) as (client, seen):
        r = await client.post("/v1/messages", json=BODY, headers=HEADERS)
        assert r.status_code == 504 and "sensitive" not in r.text and seen[0].error == "timeout"


async def test_stream_cancellation_closes_upstream():
    stream = Stream(START, stall=True)
    async with listener(lambda _: response(stream)) as (c, seen):
        task = asyncio.create_task(
            c.post("/v1/messages", json=BODY | {"stream": True}, headers=HEADERS)
        )
        await asyncio.wait_for(stream.waiting.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stream.closed and seen[0].outcome == "cancelled" and not seen[0].usages


@pytest.mark.parametrize(
    "bad",
    [
        frame("content_block_delta", index=0, delta={}),
        frame("content_block_start", index=2, content_block={})
        + frame("message_delta")
        + frame("message_stop"),
        frame("message_start", message={}),
        b'event: ping\ndata: {"type":"message_stop"}\n\n',
    ],
)
async def test_malformed_blocks_not_successful(bad):
    stream = Stream(START + bad)
    async with listener(lambda _: response(stream)) as (client, seen):
        r = await client.post("/v1/messages", json=BODY | {"stream": True}, headers=HEADERS)
        assert stream.closed and seen[0].error == "upstream_stream_protocol"
        assert not seen[0].usages and b"stream_interrupted" in r.content


async def test_no_final_output_usage_does_not_bill_provisional_output():
    stream = Stream(START + frame("message_delta", delta={}) + frame("message_stop"))
    async with listener(lambda _: response(stream)) as (client, seen):
        await client.post("/v1/messages", json=BODY | {"stream": True}, headers=HEADERS)
        assert seen[0].output_tokens is None and seen[0].input_tokens == 100


async def test_compressed_json_and_rejected_credential_in_query():
    stream = Stream(gzip.compress(json.dumps(ANSWER).encode()))

    def upstream(req):
        return httpx.Response(
            200,
            stream=stream,
            headers={"content-encoding": "gzip", "content-type": "application/json"},
        )

    async with listener(upstream) as (client, seen):
        r = await client.post("/v1/messages?param=" + SESSION, json=BODY, headers=HEADERS)
        assert r.status_code == 400 and seen[0].calls == 0
        r = await client.post("/v1/messages", json=BODY, headers=HEADERS)
        assert r.json() == ANSWER and stream.closed and seen[1].input_tokens == 100


@pytest.mark.parametrize(
    "overrides",
    [
        {"openai_api_key": KEY},
        {"anthropic_api_key": KEY},
        {"routing_mode": "shadow"},
        {"anthropic_url": "https://elsewhere.invalid/messages"},
    ],
)
async def test_private_listener_config_rejected(overrides):
    values = {
        "gateway_keys": {"session": SESSION},
        "openai_api_key": None,
        "anthropic_api_key": None,
        "gemini_api_key": None,
    }
    with pytest.raises(ValueError, match="dedicated"):
        create_app(Settings(**(values | overrides)), claude_only=True, subscription=True)


@pytest.mark.parametrize("disconnect", [True, False])
async def test_ping_reaches_client_before_stream_ends(disconnect):
    """Use ASGI directly because HTTPX's in-process client collects the entire body."""
    ping = frame("ping")
    stream = Stream(ping, stall=True)
    reported = []
    config = Settings(
        gateway_keys={"session": SESSION},
        openai_api_key=None,
        anthropic_api_key=None,
        gemini_api_key=None,
        models=[],
        routing_mode="strict",
        timeout_seconds=2 if disconnect else 0.3,
    )
    app = create_app(
        config,
        claude_only=True,
        subscription=True,
        observe=reported.append,
        transport=httpx.MockTransport(lambda _: response(stream)),
    )
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/messages",
        "raw_path": b"/v1/messages",
        "query_string": b"beta=true",
        "headers": httpx.Headers(HEADERS).raw,
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "scheme": "http",
    }
    queue = asyncio.Queue()
    await queue.put({"type": "http.request", "body": json.dumps(BODY | {"stream": True}).encode()})
    sent = []

    async def send(event):
        if body := event.get("body"):
            sent.append(body)

    async with app.router.lifespan_context(app), asyncio.timeout(4):
        task = asyncio.create_task(app(scope, queue.get, send))
        await stream.waiting.wait()
        assert sent == [ping] and not task.done()
        if disconnect:
            await queue.put({"type": "http.disconnect"})
        await task
    assert stream.closed and len(reported) == 1
    assert reported[0].error == ("disconnected" if disconnect else "timeout")
    assert reported[0].stream_status == ("cancelled" if disconnect else "interrupted")
    if not disconnect:
        assert b"stream_interrupted" in sent[-1]


@pytest.mark.parametrize(
    "native",
    [
        {"caller": {"type": "direct"}, "content": [{"type": "text", "text": "x"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_x",
                    "name": "tool",
                    "input": {},
                    "future": {"opaque": [1, 2]},
                }
            ],
            "future_message": {"tag": "x"},
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_x",
                    "content": [{"type": "text", "text": "result"}],
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "opaque",
                    "signature": "signed",
                    "future_signature": "unknown",
                }
            ],
        },
    ],
)
async def test_native_extensions_pass_unchanged(native):
    body = BODY | {
        "messages": [native],
        "system": [
            {
                "type": "text",
                "text": "attribution",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
                "unknown": {"v": 1},
            }
        ],
        "context_management": {"edits": [{"type": "compact_20260112"}]},
        "output_config": {"effort": "high", "unknown": True},
        "future_top_level": {"nested": [{"opaque": "value"}]},
    }
    expected = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    seen = []
    async with listener(lambda req: seen.append(req) or httpx.Response(200, json=ANSWER)) as (
        client,
        metrics,
    ):
        response = await client.post("/v1/messages", content=expected, headers=HEADERS)
    assert response.status_code == 200 and seen[0].content == expected
    assert metrics[0].validation_category is None


@pytest.mark.parametrize(
    "body,category",
    [
        ([], "request_object"),
        (BODY | {"model": ""}, "model"),
        (BODY | {"messages": []}, "messages"),
        (BODY | {"max_tokens": 0}, "max_tokens"),
        (BODY | {"stream": None}, "stream"),
    ],
)
async def test_invalid_request_has_sanitized_stage(body, category):
    async with listener(lambda _: pytest.fail("invalid request reached upstream")) as (
        client,
        seen,
    ):
        response = await client.post("/v1/messages", json=body, headers=HEADERS)
    expected = 400 if category == "request_object" else 422
    assert response.status_code == expected
    assert seen[0].validation_stage == (
        "json_root" if category == "request_object" else "messages_envelope"
    )
    assert seen[0].validation_category == (
        "root_not_object" if category == "request_object" else category
    )
    event = json.dumps(transport_event(seen[0], passthrough=True))
    for secret in (SESSION, LOGIN, "private-prompt", "private-thought"):
        assert secret not in event


def test_validation_no_longer_guesses_inner_item_schema():
    metrics = GatewayMetrics()
    _validate(
        {
            "model": "selected",
            "max_tokens": 64,
            "messages": [{"role": "system_extension", "content": {"future": "opaque"}}],
            "stream": False,
            "tool_choice": {"type": "any"},
            "output_config": {"effort": "high"},
        },
        count=False,
        metrics=metrics,
    )
    assert metrics.validation_category is None


async def test_native_size_matching_observation_reaches_upstream():
    # Mirror the observed body size without storing its content in diagnostics.
    body = BODY | {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "x" * 108_000, "cache_control": {"type": "ephemeral"}},
                    {"type": "future_native", "opaque": {"x": 1}},
                ],
            }
        ],
        "system": [
            {
                "type": "text",
                "text": "Claude Code attribution",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "context_management": {"edits": [{"type": "compact_20260112"}]},
    }
    payload = json.dumps(body, ensure_ascii=False).encode()
    target = 109_773
    payload = json.dumps(body | {"fill": "x" * (target - len(payload) - 10)}).encode()
    assert abs(len(payload) - target) < 4
    sent = []
    async with listener(lambda req: sent.append(req) or httpx.Response(200, json=ANSWER)) as (
        client,
        seen,
    ):
        response = await client.post("/v1/messages", content=payload, headers=HEADERS)
    assert response.status_code == 200 and len(sent) == 1
    assert sent[0].content == payload and seen[0].request_size.received_bytes == len(payload)
    assert seen[0].validation_category is None


def tool_turn(base, *, value=None, block_extra=None):
    pretty = (
        json.dumps(
            [{"row": i, "value": f" repeated item {i} ", "active": True} for i in range(30)],
            indent=2,
        )
        if value is None
        else value
    )
    call = {"type": "tool_use", "id": "toolu_fresh", "name": "Search", "input": {"q": "x"}}
    result = {"type": "tool_result", "tool_use_id": "toolu_fresh", "content": pretty}
    if block_extra:
        result.update(block_extra)
    return base + [
        {"role": "assistant", "content": [call]},
        {"role": "user", "content": [result]},
    ]


@pytest.mark.parametrize("subscription", [True, False])
async def test_opt_in_fresh_json_result_minified_and_accounted(subscription):
    sent = []

    def upstream(request):
        sent.append(request.content)
        return (
            response(Stream(SSE), "identity")
            if json.loads(request.content).get("stream")
            else httpx.Response(200, json=ANSWER)
        )

    headers = HEADERS | {"x-claude-code-session-id": "native-session-synthetic"}
    if not subscription:
        headers["authorization"] = "Bearer " + API_MARKER
    base = [{"role": "user", "content": "Please inspect the search result."}]
    first = BODY | {"messages": base, "stream": False}
    second_messages = tool_turn(base)
    second = BODY | {"messages": second_messages, "stream": False}
    original_inner = second_messages[-1]["content"][0]["content"]
    async with listener(upstream, subscription, optimize=True) as (client, seen):
        r1 = await client.post("/v1/messages", json=first, headers=headers)
        r2 = await client.post("/v1/messages", json=second, headers=headers)
    assert r1.status_code == r2.status_code == 200 and len(sent) == 2
    forwarded = json.loads(sent[1])
    compact = forwarded["messages"][-1]["content"][0]["content"]
    assert compact == json.dumps(json.loads(original_inner), separators=(",", ":"))
    assert len(sent[1]) < len(json.dumps(second).encode())
    assert json.loads(compact) == json.loads(original_inner)
    metric = seen[1]
    assert metric.optimization_eligible and metric.strategies == ["anthropic_json_minify"]
    assert metric.original_bytes > metric.optimized_bytes
    assert metric.original_estimated_input is None and metric.estimated_input_saved is None
    assert metric.total("input_tokens") == 100
    assert metric.optimization_diagnostics["continuation"] == "verified_continuation"
    assert metric.optimization_diagnostics["fresh_tool_results"] == 1
    assert metric.optimization_diagnostics["historical_tool_results"] == 0


async def test_default_is_passthrough_even_for_fresh_json():
    sent = []
    base = [{"role": "user", "content": "search"}]
    body1 = BODY | {"messages": base, "stream": False}
    body2 = BODY | {"messages": tool_turn(base), "stream": False}
    async with listener(
        lambda req: sent.append(req.content) or httpx.Response(200, json=ANSWER)
    ) as (
        client,
        seen,
    ):
        await client.post(
            "/v1/messages", json=body1, headers=HEADERS | {"x-claude-code-session-id": "s"}
        )
        await client.post(
            "/v1/messages", json=body2, headers=HEADERS | {"x-claude-code-session-id": "s"}
        )
    assert sent[1] == json.dumps(body2, separators=(",", ":")).encode()
    assert seen[1].skip_reason == "optimization_disabled" and not seen[1].strategies


async def test_prefix_replay_and_session_isolation():
    from contextflux.gateway.claude_optimization import ClaudePrefixTracker

    tracker = ClaudePrefixTracker()
    base = [{"role": "user", "content": "search"}]
    body = BODY | {"messages": tool_turn(base), "stream": False}
    wire = json.dumps(body, indent=1).encode()
    prefix = BODY | {"messages": base, "stream": False}
    tracker.optimize(json.dumps(prefix).encode(), prefix, "session-a")
    first = tracker.optimize(wire, body, "session-a")
    retry = tracker.optimize(wire, body, "session-a")
    other = tracker.optimize(wire, body, "session-b")
    assert first.wire != wire and retry.wire == first.wire and retry.replayed == 1
    assert other.wire == wire and other.skip_reason == "unverified_tool_result"
    next_body = body | {"messages": body["messages"] + [{"role": "assistant", "content": "done"}]}
    later = tracker.optimize(json.dumps(next_body).encode(), next_body, "session-a")
    assert later.wire != json.dumps(next_body).encode() and later.replayed == 1


def test_historical_result_reuses_previously_forwarded_representation():
    from contextflux.gateway.claude_optimization import ClaudePrefixTracker
    from contextflux.providers.base import decode

    tracker = ClaudePrefixTracker()
    base = [{"role": "user", "content": "Search twice and report the count."}]
    prefix = BODY | {"messages": base, "stream": False}
    tracker.optimize(json.dumps(prefix).encode(), prefix, "stable-session")
    first_messages = tool_turn(
        base, value=json.dumps([{"first": i, "ok": True} for i in range(30)], indent=2)
    )
    first = BODY | {"messages": first_messages, "stream": False}
    first_wire = json.dumps(first).encode()
    optimized = tracker.optimize(first_wire, first, "stable-session")
    assert optimized.wire != first_wire

    second_messages = first_messages + [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_second",
                    "name": "Search",
                    "input": {"q": "second"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_second",
                    "content": json.dumps([{"second": i, "ok": True} for i in range(30)], indent=2),
                }
            ],
        },
    ]
    second = BODY | {"messages": second_messages, "stream": False}
    second_wire = json.dumps(second).encode()
    result = tracker.optimize(second_wire, second, "stable-session")
    assert result.wire != second_wire
    forwarded = decode(result.wire)
    first_forwarded = decode(optimized.wire)
    assert forwarded["messages"][: len(first_messages)] == first_forwarded["messages"]
    assert forwarded["messages"][-1]["content"][0]["content"] == json.dumps(
        json.loads(second_messages[-1]["content"][0]["content"]), separators=(",", ":")
    )


async def test_three_turn_upstream_prefix_stays_stable_after_optimization():
    from contextflux.providers.base import decode

    upstream_bodies = []

    def upstream(request):
        upstream_bodies.append(decode(request.content))
        return httpx.Response(200, json=ANSWER)

    base = [{"role": "user", "content": "Inspect this structured result and report its count."}]
    turn_two_messages = tool_turn(
        base, value=json.dumps([{"row": i, "ok": True} for i in range(40)], indent=2)
    )
    turn_three_messages = turn_two_messages + [
        {"role": "assistant", "content": [{"type": "text", "text": "There are 40 rows."}]},
        {"role": "user", "content": "Now confirm the earlier count."},
    ]
    native_session = "native-three-turn-synthetic"
    headers = HEADERS | {"x-claude-code-session-id": native_session}

    async with listener(upstream, optimize=True) as (client, seen):
        turn_one = BODY | {"messages": base, "stream": False}
        turn_two = BODY | {"messages": turn_two_messages, "stream": False}
        turn_three = BODY | {
            "messages": turn_three_messages,
            "stream": False,
            "max_tokens": 4096,
        }
        await client.post("/v1/messages", json=turn_one, headers=headers)
        await client.post("/v1/messages", json=turn_two, headers=headers)
        await client.post("/v1/messages", json=turn_three, headers=headers)

    assert len(upstream_bodies) == 3 and len(seen) == 3
    assert upstream_bodies[0]["messages"] == base
    assert seen[0].skip_reason == "no_tool_results"
    assert seen[1].strategies == ["anthropic_json_minify"]
    assert upstream_bodies[1]["messages"][-1]["content"][0]["content"] == json.dumps(
        json.loads(turn_two_messages[-1]["content"][0]["content"]), separators=(",", ":")
    )
    # Compare parsed message objects actually forwarded upstream, not client payloads.
    assert (
        upstream_bodies[2]["messages"][: len(upstream_bodies[1]["messages"])]
        == (upstream_bodies[1]["messages"])
    )
    assert seen[2].cache_replayed == 1 and seen[2].skip_reason == "historical_prefix_replay"
    assert seen[2].strategies == ["anthropic_json_prefix_replay"]
    assert not seen[2].optimization_eligible
    assert seen[2].optimization_diagnostics["historical_tool_results"] == 1


def test_modified_or_unknown_continuation_abstains_and_isolates_baseline():
    from contextflux.gateway.claude_optimization import ClaudePrefixTracker

    tracker = ClaudePrefixTracker()
    base = [{"role": "user", "content": "Inspect structured data."}]
    initial = BODY | {"messages": base, "stream": False}
    tracker.optimize(json.dumps(initial).encode(), initial, "stateful-session")
    original_messages = tool_turn(
        base, value=json.dumps([{"row": i, "ok": True} for i in range(30)], indent=2)
    )
    original = BODY | {"messages": original_messages, "stream": False}
    first = tracker.optimize(json.dumps(original).encode(), original, "stateful-session")
    assert first.optimized == 1

    envelope_messages = original_messages + [{"role": "assistant", "content": "Done."}]
    changed_envelope = BODY | {
        "messages": envelope_messages,
        "system": [{"type": "text", "text": "new system content"}],
        "stream": False,
    }
    changed_envelope_wire = json.dumps(changed_envelope).encode()
    replay = tracker.optimize(changed_envelope_wire, changed_envelope, "stateful-session")
    assert replay.replayed == 1 and replay.skip_reason == "historical_prefix_replay"
    assert replay.diagnostics["continuation"] == "changed_request_envelope"

    modified_messages = json.loads(json.dumps(original_messages))
    modified_messages[-1]["content"][0]["content"] = json.dumps(
        [{"row": i, "ok": i != 0} for i in range(30)], indent=2
    )
    modified_messages.append({"role": "user", "content": "Continue from this edited result."})
    modified = BODY | {"messages": modified_messages, "stream": False}
    modified_wire = json.dumps(modified).encode()
    rejected = tracker.optimize(modified_wire, modified, "stateful-session")
    assert rejected.wire == modified_wire and rejected.skip_reason == "unrecognized_continuation"

    unknown_messages = base + [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "unknown-call",
                    "name": "Search",
                    "input": {},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "unknown-call",
                    "content": json.dumps([{"x": i} for i in range(30)], indent=2),
                }
            ],
        },
    ]
    unknown = BODY | {"messages": unknown_messages, "stream": False}
    unknown_wire = json.dumps(unknown).encode()
    unknown_state = tracker.optimize(unknown_wire, unknown, "stateful-session")
    assert (
        unknown_state.wire == unknown_wire
        and unknown_state.skip_reason == "unrecognized_continuation"
    )

    changed_envelope_messages = unknown_messages + [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "envelope-call",
                    "name": "Search",
                    "input": {},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "envelope-call",
                    "content": json.dumps([{"result": i} for i in range(30)], indent=2),
                }
            ],
        },
    ]
    changed_envelope = BODY | {
        "messages": changed_envelope_messages,
        "system": [{"type": "text", "text": "changed protected system content"}],
        "stream": False,
    }
    changed_envelope_wire = json.dumps(changed_envelope).encode()
    envelope_rejection = tracker.optimize(
        changed_envelope_wire, changed_envelope, "stateful-session"
    )
    assert envelope_rejection.wire == changed_envelope_wire
    assert envelope_rejection.skip_reason == "changed_request_envelope"
    assert envelope_rejection.diagnostics["changed_request_envelope"] is True


def test_auxiliary_request_does_not_replace_known_conversation_prefix():
    from contextflux.gateway.claude_optimization import ClaudePrefixTracker

    tracker = ClaudePrefixTracker()
    base = [{"role": "user", "content": "Count the records returned by Search."}]
    initial = BODY | {"messages": base, "stream": False}
    first = tracker.optimize(json.dumps(initial).encode(), initial, "same-native-session")
    assert first.skip_reason == "no_tool_results"

    auxiliary_messages = [{"role": "user", "content": "Auxiliary session lookup"}]
    auxiliary = BODY | {"messages": auxiliary_messages, "stream": False}
    auxiliary_result = tracker.optimize(
        json.dumps(auxiliary).encode(), auxiliary, "same-native-session"
    )
    assert auxiliary_result.skip_reason == "no_tool_results"
    assert auxiliary_result.diagnostics["continuation"] == "unrecognized_continuation"

    main_messages = tool_turn(base)
    main = BODY | {"messages": main_messages, "stream": False}
    main_wire = json.dumps(main).encode()
    main_result = tracker.optimize(main_wire, main, "same-native-session")
    assert main_result.wire != main_wire and main_result.skip_reason == "optimized"


def test_moving_explicit_cache_breakpoint_abstains():
    from contextflux.gateway.claude_optimization import ClaudePrefixTracker

    tracker = ClaudePrefixTracker()
    base = [{"role": "user", "content": "Inspect this structured result."}]
    original_system = [
        {
            "type": "text",
            "text": "attribution-private",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    initial = BODY | {"messages": base, "system": original_system, "stream": False}
    tracker.optimize(json.dumps(initial).encode(), initial, "breakpoint-session")

    moved_messages = base + [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Synthetic breakpoint boundary.",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        *tool_turn(base)[1:],
    ]
    moved = BODY | {
        "messages": moved_messages,
        "system": [{"type": "text", "text": "attribution-private"}],
        "stream": False,
    }
    wire = json.dumps(moved).encode()
    result = tracker.optimize(wire, moved, "breakpoint-session")
    assert result.wire == wire
    assert result.skip_reason == "changed_request_envelope"
    assert result.diagnostics["changed_request_envelope"] is True
    assert result.diagnostics["cache_control_markers"] == 1
    assert result.diagnostics["fresh_tool_results"] == 1
    assert result.diagnostics["fresh_eligible_json"] == 0


def test_optimization_diagnostics_distinguish_cache_and_mixed_content():
    from contextflux.gateway.claude_optimization import ClaudePrefixTracker

    tracker = ClaudePrefixTracker()
    base = [{"role": "user", "content": "Search for structured results."}]
    initial = BODY | {"messages": base, "stream": False}
    tracker.optimize(json.dumps(initial).encode(), initial, "diagnostic-session")

    protected = tool_turn(base, block_extra={"cache_control": {"type": "ephemeral"}})
    protected_body = BODY | {"messages": protected, "stream": False}
    protected_wire = json.dumps(protected_body).encode()
    protected_result = tracker.optimize(protected_wire, protected_body, "diagnostic-session")
    assert protected_result.skip_reason == "explicit_cache_protection"
    assert protected_result.diagnostics["explicit_cache_protection"] == 1
    assert protected_result.diagnostics["automatic_cache_control"] == "explicit_markers_present"

    mixed_tracker = ClaudePrefixTracker()
    mixed_tracker.optimize(json.dumps(initial).encode(), initial, "diagnostic-session")
    mixed = tool_turn(base)
    mixed[-1]["content"].append({"type": "text", "text": "opaque mixed output"})
    mixed_body = BODY | {"messages": mixed, "stream": False}
    mixed_wire = json.dumps(mixed_body).encode()
    mixed_result = mixed_tracker.optimize(mixed_wire, mixed_body, "diagnostic-session")
    assert mixed_result.skip_reason == "mixed_or_unsupported_output"
    assert mixed_result.diagnostics["mixed_or_unsupported_output"] == 1
    assert (
        mixed_result.diagnostics["automatic_cache_control"] == "provider_managed_or_not_observable"
    )


@pytest.mark.parametrize(
    "messages,extra,reason",
    [
        (None, {}, "optimized"),
        ('line-numbered:  1→ {"x": 1}', {}, "protected_content"),
        (None, {"is_error": True}, "protected_content"),
        (None, {"cache_control": {"type": "ephemeral"}}, "protected_content"),
        (None, {"unknown_integrity": "signed"}, "protected_content"),
    ],
)
async def test_conservative_result_rejection(messages, extra, reason):
    from contextflux.gateway.claude_optimization import ClaudePrefixTracker

    tracker = ClaudePrefixTracker()
    base = [{"role": "user", "content": "Search and return structured results."}]
    tracker.optimize(json.dumps(BODY | {"messages": base}).encode(), BODY | {"messages": base}, "s")
    result = (
        tool_turn(base, value=messages)
        if messages is not None
        else tool_turn(base, block_extra=extra)
    )
    body = BODY | {"messages": result}
    wire = json.dumps(body).encode()
    actual = tracker.optimize(wire, body, "s")
    if reason == "optimized":
        assert actual.wire != wire
    else:
        assert actual.wire == wire


async def test_exact_format_instruction_and_mixed_blocks_protected():
    from contextflux.gateway.claude_optimization import ClaudePrefixTracker

    tracker = ClaudePrefixTracker()
    base = [{"role": "user", "content": "Return the output verbatim."}]
    tracker.optimize(json.dumps(BODY | {"messages": base}).encode(), BODY | {"messages": base}, "s")
    body = BODY | {"messages": tool_turn(base)}
    wire = json.dumps(body).encode()
    result = tracker.optimize(wire, body, "s")
    assert result.wire == wire and result.skip_reason == "format_sensitive_instruction"

    tracker = ClaudePrefixTracker()
    base = [{"role": "user", "content": "Search the repository."}]
    tracker.optimize(json.dumps(BODY | {"messages": base}).encode(), BODY | {"messages": base}, "s")
    mixed = tool_turn(base)
    mixed[-1]["content"].append({"type": "text", "text": "also literal output"})
    body = BODY | {"messages": mixed}
    wire = json.dumps(body).encode()
    assert tracker.optimize(wire, body, "s").wire == wire


@pytest.mark.parametrize("moving", [True, False])
@pytest.mark.parametrize("hinted", [True, False])
async def test_six_request_lineages(moving, hinted):
    from benchmarks.claude_lineages import run_case

    result = await run_case(moving, hinted)
    assert result["optimized"] == int(not moving)
    assert result["last_diagnostics"]["fresh_eligible_json"] == int(not moving)
    assert result["last_diagnostics"]["unverified_tool_results"] == int(moving)
    assert sum(result["skip_counts"].values()) == 6 - result["optimized"]
    assert "not_evaluated" not in result["skip_counts"]


@pytest.mark.parametrize(
    ("task", "allowed"),
    [
        ("Return the exact sum of the values.", True),
        ("Return exactly one integer.", True),
        ("Return the numerical difference between the totals.", True),
        ("Return the exact sum and quote the original JSON verbatim.", False),
        ("Preserve exact formatting, including indentation.", False),
        ("Reproduce the output byte-for-byte.", False),
        ("Show the literal text on line number 20.", False),
        ("x" * 65537 + " verbatim", False),
    ],
)
def test_format_requirements(task, allowed):
    from contextflux.gateway.claude_optimization import ClaudePrefixTracker

    tracker = ClaudePrefixTracker()
    base = [{"role": "user", "content": task}]
    initial = BODY | {"messages": base}
    next_turn = BODY | {"messages": tool_turn(base)}
    tracker.optimize(json.dumps(initial).encode(), initial, "session")
    decision = tracker.optimize(json.dumps(next_turn).encode(), next_turn, "session")
    assert bool(decision.optimized) is allowed
    assert decision.diagnostics["format_sensitive_instruction"] is not allowed


@pytest.mark.parametrize("hint", ["compaction", "auxiliary", "unknown-private"])
async def test_headers_do_not_authorize_or_prime_main_history(hint):
    sent = []
    base = [{"role": "user", "content": "inspect"}]
    identity = {"x-claude-code-session-id": "s"}
    main = HEADERS | identity | {"x-claude-code-request-class": "main"}
    async with listener(
        lambda r: sent.append(r) or httpx.Response(200, json=ANSWER), optimize=True
    ) as (client, metrics):
        req = BODY | {"messages": base}
        await client.post("/v1/messages", json=req, headers=main | {"authorization": "bad"})
        await client.post(
            "/v1/messages", json=req, headers=main | {"x-claude-code-request-class": hint}
        )
        original = json.dumps(BODY | {"messages": tool_turn(base)}).encode()
        await client.post("/v1/messages", content=original, headers=main)
    assert metrics[0].http_status == 401 and metrics[0].calls == 0
    assert metrics[1].skip_reason == "request_class_protection"
    assert metrics[2].optimization_diagnostics["new_lineage"]
    assert len(sent) == 2 and sent[-1].content == original
    assert "unknown-private" not in json.dumps(metrics[1].optimization_diagnostics)


def test_lineage_budget_and_changed_components():
    from contextflux.gateway.claude_optimization import _MAX_LINEAGES, ClaudePrefixTracker

    tracker = ClaudePrefixTracker()
    base = [{"role": "user", "content": "inspect"}]

    def run(body, **headers):
        return tracker.optimize(json.dumps(body).encode(), body, "one", headers=headers)

    first = BODY | {"messages": base}
    run(first)
    changed = first | {
        "system": "secret",
        "metadata": {"private": True},
        "untrusted-private-extension": {},
        "messages": tool_turn(base),
    }
    d = run(changed)
    assert d.skip_reason == "changed_request_envelope" and not d.optimized
    assert set(d.diagnostics["changed_components"].split(",")) == {"system", "metadata", "other"}
    assert "secret" not in repr(d.diagnostics) and "private" not in repr(d.diagnostics)
    for i in range(_MAX_LINEAGES - 2):
        assert run(first, **{"x-claude-code-agent-id": str(i)}).diagnostics["new_lineage"]
    assert run(first, **{"x-claude-code-agent-id": "new"}).skip_reason == "lineage_capacity"
    assert run(first).diagnostics["continuation"] == "exact_retry"


def test_overlapping_ancestors_fail_closed():
    from contextflux.gateway.claude_optimization import ClaudePrefixTracker

    tracker = ClaudePrefixTracker()
    a = [{"role": "user", "content": "one"}]
    b = a + [{"role": "assistant", "content": "answer"}, {"role": "user", "content": "two"}]

    def run(msgs, model):
        body = BODY | {"messages": msgs, "model": model}
        return tracker.optimize(json.dumps(body).encode(), body, "same")

    run(a, "one")
    run(b, "two")
    assert run(tool_turn(b), "three").skip_reason == "ambiguous_lineage"
