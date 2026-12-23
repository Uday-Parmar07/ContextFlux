"""Synthetic Codex ChatGPT requests through the private ASGI gateway, without network I/O."""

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
from contextflux.integrations.codex import SESSION_HEADER
from contextflux.metrics.session import SessionStats
from contextflux.providers.base import encode
from contextflux.proxy import transport_event

pytestmark = pytest.mark.anyio
SESSION = secrets.token_urlsafe(32)
BEARER = secrets.token_urlsafe(32)
ACCOUNT = "account-synthetic"
HEADERS = {
    SESSION_HEADER: SESSION,
    "authorization": "Bearer " + BEARER,
    "chatgpt-account-id": ACCOUNT,
    "session-id": "native-session",
    "thread-id": "thread",
}
URL = "/v1/responses"
REMOTE = "https://chatgpt.com/backend-api/codex"
BODY = {
    "model": "my-model",
    "input": [{"type": "message", "role": "user", "content": "hello"}],
    "stream": True,
    "store": False,
}
EVENTS = [
    {"type": "response.created", "response": {"id": "resp_1"}},
    {
        "type": "response.output_item.done",
        "item": {"type": "function_call", "call_id": "c1", "name": "tool", "arguments": "{}"},
    },
    {
        "type": "response.completed",
        "response": {
            "model": "my-model",
            "status": "completed",
            "usage": {"input_tokens": 15, "output_tokens": 7, "total_tokens": 22},
        },
    },
]
WIRE = b"".join(
    b"event: " + e["type"].encode() + b"\r\ndata: " + encode(e) + b"\r\n\r\n" for e in EVENTS
)
SSE = {"content-type": "text/event-stream; charset=utf-8"}


def config(session=SESSION, **kw):
    return Settings(
        gateway_keys={"session": session},
        models=[],
        openai_api_key=None,
        anthropic_api_key=None,
        gemini_api_key=None,
        openai_responses_url="https://unintended.invalid",
        **kw,
    )


@asynccontextmanager
async def client(tokenizer, handler, metrics=None, session=SESSION, **kw):
    app = create_app(
        config(session, **kw),
        responses_only=True,
        subscription=True,
        resolve=lambda *a, **kw: tokenizer,
        transport=httpx.MockTransport(handler),
        observe=None if metrics is None else metrics.append,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as local,
    ):
        yield local


def forbidden(req):
    pytest.fail("unexpected upstream request")


async def test_private_only():
    for cfg, private in [
        (config(), False),
        (config().model_copy(update={"openai_api_key": "synthetic"}), True),
        (config().model_copy(update={"gateway_keys": {}}), True),
    ]:
        with pytest.raises(ValueError):
            create_app(cfg, responses_only=private, subscription=True)


@pytest.mark.parametrize(
    "change",
    [
        {SESSION_HEADER: None},
        {SESSION_HEADER: "other"},
        {SESSION_HEADER: BEARER},
        {"authorization": "Bearer " + SESSION},
        {"authorization": None},
        {"authorization": "Bearer sk-fake"},
        {"authorization": "Bearer a, Bearer b"},
        {"chatgpt-account-id": None},
        {"chatgpt-account-id": "one,two"},
        {"x-openai-fedramp": "true"},
        {"x-openai-actor-authorization": "synthetic"},
        {"x-codex-turn-metadata": SESSION},
    ],
)
async def test_invalid_identity(byte_tokenizer, change):
    async with client(byte_tokenizer, forbidden) as c:
        headers = {k: v for k, v in (HEADERS | change).items() if v is not None}
        r = await c.post(URL, json=BODY, headers=headers)
        assert r.status_code in {400, 401, 403}
        assert not any(value in r.text for value in [SESSION, BEARER, ACCOUNT])


@pytest.mark.parametrize(
    "name", [SESSION_HEADER, "authorization", "chatgpt-account-id", "x-oai-attestation"]
)
async def test_duplicate_credentials(byte_tokenizer, name):
    async with client(byte_tokenizer, forbidden) as c:
        native = HEADERS | {"x-oai-attestation": "synthetic-attestation"}
        r = await c.post(URL, json=BODY, headers=[*native.items(), (name, native[name])])
        assert r.status_code in (400, 401)


async def test_denied_routes_and_session_isolation(byte_tokenizer):
    async with client(byte_tokenizer, forbidden, session=secrets.token_hex(24)) as c:
        assert (await c.post(URL, json=BODY, headers=HEADERS)).status_code == 401
    async with client(byte_tokenizer, forbidden) as c:
        for url in ["/v1/chat/completions", "/v1/retrieve", URL + "/arbitrary", URL + "?url=bad"]:
            assert (await c.post(url, json=BODY, headers=HEADERS)).status_code in (400, 404)
        for change in [{"stream": False}, {"input": SESSION}]:
            assert (await c.post(URL, json=BODY | change, headers=HEADERS)).status_code == 400
        for qs in ["", "?client_version=0.169.0", "?client_version=0.168.0&url=x"]:
            assert (await c.get("/v1/models" + qs, headers=HEADERS)).status_code == 400


async def test_catalog(byte_tokenizer):
    model = {"slug": "my-model", "supported_in_api": False}

    def upstream(req):
        assert str(req.url) == REMOTE + "/models?client_version=0.168.0"
        assert req.method == "GET" and req.headers["authorization"] == HEADERS["authorization"]
        assert SESSION_HEADER not in req.headers
        return httpx.Response(200, json={"models": [model]}, headers={"etag": "example"})

    async with client(byte_tokenizer, upstream) as c:
        r = await c.get("/v1/models?client_version=0.168.0", headers=HEADERS)
        assert r.json() == {"models": [model]} and r.headers["etag"] == "example"


@pytest.mark.parametrize("compact", [None, "compact", "item"])
async def test_stream_and_optimization(byte_tokenizer, compact, caplog):
    metrics = []
    call = {"type": "function_call", "name": "lookup", "call_id": "c1", "arguments": "{ }"}
    raw = json.dumps({"results": [{"n": i} for i in range(40)]}, indent=2)
    output = {"type": "function_call_output", "call_id": "c1", "output": raw}
    reasoning = {"type": "reasoning", "encrypted_content": "opaque"}
    items = [reasoning, call, output]
    if compact == "item":
        items.insert(0, {"type": "compaction", "encrypted_content": "opaque"})
    body = BODY | {
        "input": items,
        "instructions": "keep",
        "tools": [{"type": "function", "name": "lookup"}],
    }
    headers = HEADERS | {
        "cookie": "ignore",
        "x-extra-key": "ignore",
        "x-openai-internal-codex-residency": "us",
        "x-codex-turn-state": "sticky",
        "originator": "codex_cli_rs",
    }
    if compact == "compact":
        headers["x-openai-subagent"] = "compact"

    def upstream(req):
        assert req.method == "POST" and str(req.url) == REMOTE + "/responses"
        for name in headers.keys() - {"cookie", "x-extra-key", SESSION_HEADER}:
            assert req.headers[name] == headers[name]
        assert request_is_clean(req)
        sent = json.loads(req.content)
        expected = (
            body
            if compact
            else body
            | {"input": [reasoning, call, output | {"output": encode(json.loads(raw)).decode()}]}
        )
        assert sent == expected
        return httpx.Response(
            200,
            headers=SSE
            | {
                "x-codex-turn-state": "next",
                "x-codex-primary-used-percent": "38",
                "x-codex-secondary-reset-at": "1234",
                "set-cookie": "secret=bad",
                "authorization": HEADERS["authorization"],
                "x-request-id": BEARER,
            },
            content=WIRE,
        )

    async with client(byte_tokenizer, upstream, metrics) as c:
        r = await c.post(URL, json=body, headers=headers)
    assert r.content == WIRE and r.headers["x-codex-turn-state"] == "next"
    assert r.headers["x-codex-primary-used-percent"] == "38"
    assert r.headers["x-codex-secondary-reset-at"] == "1234"
    assert not {"authorization", "set-cookie", "x-request-id"} & r.headers.keys()
    assert metrics[0].total_tokens == 22
    assert bool(metrics[0].strategies) is (compact is None)
    assert transport_event(metrics[0], passthrough=False)["optimized"] is (compact is None)
    for value in [BEARER, SESSION, ACCOUNT]:
        assert (
            value not in caplog.text + metrics[0].model_dump_json() + str(dict(r.headers)) + r.text
        )


def request_is_clean(req):
    assert SESSION not in str(dict(req.headers))
    return not {"cookie", "x-extra-key", SESSION_HEADER} & req.headers.keys()


@pytest.mark.parametrize("status", [301, 307, 401, 403, 429, 503])
async def test_no_retry_redirect_or_billing_fallback(byte_tokenizer, status, caplog):
    calls = []

    def upstream(req):
        calls.append(str(req.url))
        return httpx.Response(
            status,
            headers={
                "location": "https://unintended.invalid",
                "set-cookie": "native=" + BEARER,
                "retry-after": "15",
                "x-codex-primary-reset-at": "88",
            },
            json={"error": BEARER},
        )

    async with client(byte_tokenizer, upstream) as c:
        r = await c.post(URL, json=BODY, headers=HEADERS)
    assert r.status_code == (502 if status < 400 else status)
    assert calls == [REMOTE + "/responses"]
    assert BEARER not in r.text + caplog.text + str(dict(r.headers))
    assert "location" not in r.headers and "set-cookie" not in r.headers
    if status == 429:
        assert r.headers["retry-after"] == "15" and r.headers["x-codex-primary-reset-at"] == "88"


async def test_native_refresh_and_concurrency(byte_tokenizer):
    seen = []

    async def upstream(req):
        assert request_is_clean(req)
        auth = req.headers["authorization"]
        seen.append(auth)
        if auth == HEADERS["authorization"]:
            return httpx.Response(401, headers={"set-cookie": "old=untrusted"})
        await asyncio.sleep(0)
        assert auth == "Bearer " + json.loads(req.content)["previous_response_id"]
        return httpx.Response(200, headers=SSE, content=WIRE)

    async with client(byte_tokenizer, upstream) as c:
        assert (await c.post(URL, json=BODY, headers=HEADERS)).status_code == 401
        replies = await asyncio.gather(
            *(
                c.post(
                    URL,
                    json=BODY | {"previous_response_id": k},
                    headers=HEADERS | {"authorization": "Bearer " + k},
                )
                for k in ("new-one", "new-two")
            )
        )
        assert all(r.content == WIRE for r in replies)
    assert len(set(seen)) == 3


async def test_subscription_disconnect(byte_tokenizer):
    entered, closed = asyncio.Event(), asyncio.Event()

    class Stalled(httpx.AsyncByteStream):
        async def __aiter__(self):
            entered.set()
            await asyncio.Event().wait()
            yield WIRE

        async def aclose(self):
            closed.set()

    async with client(
        byte_tokenizer, lambda req: httpx.Response(200, headers=SSE, stream=Stalled())
    ) as c:
        task = asyncio.create_task(c.post(URL, headers=HEADERS, json=BODY))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()


@pytest.mark.parametrize("reflected", [True, False])
async def test_stream_failure_privacy(byte_tokenizer, reflected):
    error = {"code": "rate_limit_exceeded", "message": BEARER}
    event = (
        {"type": "response.output_text.delta", "delta": BEARER}
        if reflected
        else {"type": "response.failed", "response": {"error": error}}
    )

    def upstream(req):
        return httpx.Response(200, headers=SSE, content=b"data: " + encode(event) + b"\n\n")

    async with client(byte_tokenizer, upstream) as c:
        r = await c.post(URL, json=BODY, headers=HEADERS)
    assert BEARER not in r.text
    assert ("stream_interrupted" if reflected else "rate_limit_exceeded") in r.text


@pytest.mark.parametrize(
    "category,field",
    [
        ("usage_limit_reached", "type"),
        ("usage_not_included", "type"),
        ("insufficient_quota", "code"),
        ("credit_balance_exhausted", "code"),
        ("project_spend_limit_exceeded", "code"),
        ("flex_unavailable", "code"),
    ],
)
async def test_native_429_semantics_and_privacy(byte_tokenizer, category, field):
    metrics = []
    calls = []

    def upstream(req):
        calls.append(req)
        return httpx.Response(
            429,
            headers={
                "x-codex-active-limit": "codex",
                "x-codex-primary-used-percent": "100",
                "retry-after": "120",
                "set-cookie": "private=" + BEARER,
            },
            json={
                "error": {
                    field: category,
                    "message": BEARER,
                    "account": ACCOUNT,
                    "resets_at": 1900000000,
                    "limit_window_minutes": 300,
                    "plan_type": "sensitive",
                    "details": SESSION,
                }
            },
        )

    async with client(byte_tokenizer, upstream, metrics) as c:
        r = await c.post(URL, json=BODY, headers=HEADERS)
    assert r.status_code == 429 and len(calls) == 1
    assert r.headers["retry-after"] == "120" and r.headers["x-codex-active-limit"] == "codex"
    error = r.json()["error"]
    assert error[field] == category
    if category == "usage_limit_reached":
        assert error["resets_at"] == 1900000000 and error["limit_window_minutes"] == 300
    event = transport_event(metrics[0], passthrough=False)
    assert event["source"] == "upstream" and event["status"] == event["upstream_status"] == 429
    assert event["error"] == category and event["limit_signal"] == "provider_error"
    assert event["destination"] == REMOTE + "/responses"
    for value in (SESSION, BEARER, ACCOUNT, "sensitive"):
        assert value not in str(dict(r.headers)) + r.text + json.dumps(event)


@pytest.mark.parametrize(
    "headers,body,signal",
    [
        ({"content-type": "text/html", "cf-mitigated": "challenge"}, b"private", "edge_challenge"),
        ({"content-type": "text/html"}, b"<html>private</html>", "html_response"),
        ({"content-type": "application/json"}, b"not-json", "unclassified"),
        (
            {"content-type": "application/json", "cf-ray": "opaque"},
            encode({"error": {"type": BEARER, "code": ACCOUNT}}),
            "unclassified",
        ),
        (
            {"content-type": "application/json"},
            encode({"error": {"type": "usage_limit_reached", "message": "x" * 17000}}),
            "unclassified",
        ),
    ],
)
async def test_unknown_429_is_never_mistaken_for_quota(byte_tokenizer, headers, body, signal):
    metrics = []

    def handler(req):
        return httpx.Response(429, headers=headers, content=body)

    async with client(byte_tokenizer, handler, metrics) as c:
        r = await c.post(URL, headers=HEADERS, json=BODY)
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limit_exceeded"
    assert metrics[0].limit_signal == signal and body not in r.content


async def test_six_native_attempts_are_six_upstream_calls(byte_tokenizer):
    metrics = []
    calls = []

    def upstream(req):
        calls.append(req)
        assert str(req.url) == REMOTE + "/responses"
        assert req.headers["chatgpt-account-id"] == ACCOUNT
        assert "x-headroom-project" not in req.headers and request_is_clean(req)
        return httpx.Response(429, json={"error": {"message": BEARER}})

    async with client(byte_tokenizer, upstream, metrics) as c:
        for i in range(6):
            r = await c.post(URL, headers=HEADERS | {"x-headroom-project": "private"}, json=BODY)
            assert r.status_code == 429 and len(calls) == i + 1
    events = [transport_event(m, passthrough=False) for m in metrics]
    assert [e["attempt"] for e in events] == list(range(1, 7))
    assert all(e["source"] == "upstream" and not e["optimized"] for e in events)


async def test_local_concurrency_429_has_no_upstream_attempt(byte_tokenizer):
    metrics = []
    entered, release = asyncio.Event(), asyncio.Event()

    async def busy(req):
        entered.set()
        await release.wait()
        return httpx.Response(200, headers=SSE, content=WIRE)

    async with client(byte_tokenizer, busy, metrics, max_concurrency=1) as c:
        first = asyncio.create_task(c.post(URL, json=BODY, headers=HEADERS))
        await asyncio.wait_for(entered.wait(), 2)
        try:
            r = await c.post(URL, json=BODY, headers=HEADERS)
            assert r.status_code == 429
            event = transport_event(metrics[0], passthrough=False)
            assert event["source"] == "local" and event["error"] == "concurrency_limit"
            assert event["status"] == 429 and event["attempt"] == 2
            assert event["destination"] is None and event["upstream_status"] is None
        finally:
            release.set()
            assert (await first).content == WIRE


async def test_passthrough_avoids_engine_and_preserves_wire_bytes(monkeypatch, byte_tokenizer):
    from contextflux.core.engine import Engine

    monkeypatch.setattr(
        Engine, "prepare_responses", lambda *a, **kw: pytest.fail("optimizer invoked")
    )
    metrics = []
    call = {"type": "function_call", "call_id": "ca", "name": "lookup", "arguments": "{}"}
    result = {
        "type": "function_call_output",
        "call_id": "ca",
        "output": json.dumps([1] * 400, indent=2),
    }
    request = BODY | {
        "input": [call, result],
        "model": "gpt-6.3-astra",
        "reasoning": {"effort": "high"},
    }
    raw = json.dumps(request, indent=3).encode()

    def upstream(req):
        assert req.content == raw and req.method == "POST" and str(req.url) == REMOTE + "/responses"
        return httpx.Response(200, headers=SSE, content=WIRE)

    async with client(byte_tokenizer, upstream, metrics, responses_optimize=False) as c:
        headers = HEADERS | {"content-type": "application/json"}
        assert (await c.post(URL, headers=headers, content=raw)).content == WIRE
        denied = await c.post(URL + "?private=" + BEARER, headers=headers, content=raw)
        assert denied.status_code == 400
    event = transport_event(metrics[0], passthrough=True)
    assert event["status"] == 200 and event["passthrough"] and not event["optimized"]
    assert BEARER not in json.dumps(transport_event(metrics[1], passthrough=True))


async def test_catalog_attempts_and_transport_errors(byte_tokenizer):
    metrics = []

    def upstream(req):
        if req.method == "GET":
            return httpx.Response(200, json={"models": []})
        raise httpx.ConnectError(BEARER)

    async with client(byte_tokenizer, upstream, metrics) as c:
        await c.get("/v1/models?client_version=0.168.0", headers=HEADERS)
        r = await c.post(URL, headers=HEADERS, json=BODY)
    assert r.status_code == 502
    catalog, failed = [transport_event(m, passthrough=False) for m in metrics]
    assert catalog["attempt"] == failed["attempt"] == 1
    assert catalog["destination"] == REMOTE + "/models"
    assert failed["source"] == "transport" and failed["upstream_status"] is None
    assert failed["error"] == "upstream_connection" and BEARER not in json.dumps(failed)


async def test_native_attestation_only_on_originating_request(byte_tokenizer, caplog):
    proof = secrets.token_urlsafe(32)
    metrics = []
    seen = []

    def upstream(req):
        assert str(req.url) == REMOTE + "/responses"
        seen.append(req.headers.get("x-oai-attestation"))
        if len(seen) == 1:
            return httpx.Response(
                429,
                headers={"x-request-id": proof, "x-oai-attestation": proof},
                json={"error": {"type": "rate_limit_exceeded", "message": proof}},
            )
        return httpx.Response(200, headers=SSE, content=WIRE)

    async with client(byte_tokenizer, upstream, metrics) as c:
        r = await c.post(URL, json=BODY, headers=HEADERS | {"x-oai-attestation": proof})
        assert r.status_code == 429
        assert "x-request-id" not in r.headers and "x-oai-attestation" not in r.headers
        assert (await c.post(URL, json=BODY, headers=HEADERS)).content == WIRE
    assert seen == [proof, None]
    assert proof not in r.text + caplog.text + json.dumps(
        transport_event(metrics[0], passthrough=False)
    )
    assert metrics[0].limit_signal == "provider_error"


async def test_attestation_echo_blocked_in_stream(byte_tokenizer):
    proof = secrets.token_urlsafe(32)

    def upstream(req):
        frame = encode({"type": "response.output_text.delta", "delta": proof})
        return httpx.Response(200, headers=SSE, content=b"data: " + frame + b"\n\n" + WIRE)

    async with client(byte_tokenizer, upstream) as c:
        r = await c.post(URL, json=BODY, headers=HEADERS | {"x-oai-attestation": proof})
        assert "stream_interrupted" in r.text and proof not in r.text


class Packets(httpx.AsyncByteStream):
    """Single-consumer synthetic wire that splits JSON, CRLFs and compression headers."""

    def __init__(self, wire: bytes, failure: Exception | None = None):
        self.wire = wire
        self.failure = failure
        self.reads = self.closes = 0

    async def __aiter__(self):
        self.reads += 1
        for offset in range(0, len(self.wire), 3):
            assert not self.closes
            yield self.wire[offset : offset + 3]
        if self.failure:
            raise self.failure

    async def aclose(self):
        self.closes += 1


async def exchange(stream, headers, **settings):
    """Run the diagnostic passthrough path with no credentials or external calls."""
    metrics = []

    def upstream(req):
        assert req.headers["accept"] == "text/event-stream"
        return httpx.Response(
            200, headers=headers, stream=stream, extensions={"http_version": b"HTTP/2"}
        )

    async with client(None, upstream, metrics, responses_optimize=False, **settings) as c:
        result = await c.post(URL, json=BODY, headers=HEADERS)
    event = transport_event(metrics[0], passthrough=True)
    assert event["upstream_status"] == 200 and event["status"] == result.status_code
    assert event["stream_requested"] and event["http_version"] == "HTTP/2"
    assert event["passthrough"] and not event["optimized"]
    assert stream.closes == 1
    for secret in (SESSION, BEARER, ACCOUNT, "private-body", "hello", "my-model"):
        assert secret not in json.dumps(event) + result.headers.get("content-type", "")
    return result, event, metrics[0]


@pytest.mark.parametrize(
    "media",
    [
        "text/event-stream",
        "Text/Event-Stream ; charset=UTF-8",
        None,
        "text/plain",
        "application/octet-stream",
    ],
)
@pytest.mark.parametrize("encoding", [None, " Identity ", "GZip", "deflate"])
async def test_decoded_subscription_sse_once(media, encoding):
    wire = (
        b": keep-alive\n\n"
        + b'data: {"type":"response.output_text.delta",\ndata: "delta":"ok"}\n\n'
        + WIRE
    )
    raw = wire
    if encoding == "GZip":
        raw = gzip.compress(wire)
    elif encoding == "deflate":
        raw = zlib.compress(wire)
    headers = {"content-length": str(len(raw))}
    if media:
        headers["content-type"] = media + "; private=" + BEARER
    if encoding:
        headers["content-encoding"] = encoding
    stream = Packets(raw)
    result, event, metrics = await exchange(stream, headers)
    assert result.status_code == 200 and result.content == wire
    assert result.headers["content-type"].startswith("text/event-stream")
    assert not {"content-encoding", "content-length"} & result.headers.keys()
    assert metrics.total_tokens == 22 and stream.reads == 1
    assert event["content_type"] == (media or "missing").partition(";")[0].strip().lower()
    assert event["content_encoding"] == (encoding or "missing").strip().lower()
    assert event["first_sse_event"] and not event["premature_close"]
    assert event["failure_stage"] is event["error"] is event["exception_class"] is None


async def test_buffered_gzip_not_decoded_twice(byte_tokenizer):
    metrics = []

    def upstream(req):
        # HTTPX eagerly decodes a bytes-backed response but retains its wire headers.
        reply = httpx.Response(
            200, headers=SSE | {"content-encoding": "gzip"}, content=gzip.compress(WIRE)
        )
        assert reply.content == WIRE
        return reply

    async with client(byte_tokenizer, upstream, metrics) as c:
        result = await c.post(URL, json=BODY, headers=HEADERS)
    assert result.content == WIRE and metrics[0].total_tokens == 22
    assert metrics[0].first_sse_event and metrics[0].failure_stage is None


async def test_ambiguous_compressed_failed_event_sanitized():
    failed = {"error": {"code": "rate_limit_exceeded", "message": BEARER}}
    data = encode({"type": "response.failed", "response": failed})
    stream = Packets(gzip.compress(b": ping\n\ndata: " + data + b"\n\n"))
    result, event, _ = await exchange(stream, {"content-encoding": "gzip"})
    assert result.status_code == 200 and result.content.count(b": ping") == 1
    assert "response.failed" in result.text and BEARER not in result.text
    assert event["first_sse_event"] and event["failure_stage"] == "provider_event"
    assert event["error"] == "rate_limit_exceeded" and not event["premature_close"]


async def test_http_200_header_diagnostics_exclude_unknown_values():
    metrics = []

    def upstream(req):
        return httpx.Response(
            200,
            headers={"content-type": "text/html; note=" + ACCOUNT},
            content=b"<html>private-body</html>",
            extensions={"http_version": BEARER.encode()},
        )

    async with client(None, upstream, metrics, responses_optimize=False) as c:
        result = await c.post(URL, json=BODY, headers=HEADERS)
    event = transport_event(metrics[0], passthrough=True)
    assert event["http_version"] == "other" and event["content_type"] == "text/html"
    assert event["failure_stage"] == "content_type" and result.status_code == 502
    for secret in [BEARER, ACCOUNT, "private-body"]:
        assert secret not in json.dumps(event) + result.text


@pytest.mark.parametrize(
    "headers,stage,category",
    [
        ({"content-type": "application/json"}, "content_type", "application/json"),
        ({"content-type": "text/html; id=" + ACCOUNT}, "content_type", "text/html"),
        ({"content-type": "application/" + BEARER}, "content_type", "other"),
        ([*SSE.items(), ("content-type", "text/html")], "content_type", "other"),
        (SSE | {"content-encoding": BEARER}, "content_encoding", "other"),
        (SSE | {"content-encoding": "br"}, "content_encoding", "br"),
        (SSE | {"content-encoding": "gzip, deflate"}, "content_encoding", "stacked"),
    ],
)
async def test_200_rejected_at_headers_without_reading(headers, stage, category):
    stream = Packets(b"private-body")
    result, event, _ = await exchange(stream, headers)
    assert result.status_code == 502 and event["error"] == "upstream_protocol"
    assert event["failure_stage"] == stage and event[stage] == category
    assert event["exception_class"] == "GatewayError"
    assert not stream.reads and not event["premature_close"] and not event["first_sse_event"]
    assert "private-body" not in result.text


@pytest.mark.parametrize(
    "wire,stage",
    [
        (b'{"private-body":true}\n\n', "sse_event"),
        (b"<html>private-body</html>\n\n" + WIRE, "sse_event"),
        (b'data: {"type":"other","response":{}}\n\n', "sse_event"),
        (b"data: private-body\n\n", "sse_event"),
        (b": keepalive\n\n" * 1500 + WIRE, "sse_preamble"),
        (b": keepalive\n\n", "sse_eof"),
    ],
)
async def test_ambiguous_mime_requires_bounded_typed_event(wire, stage):
    result, event, _ = await exchange(Packets(wire), {})
    assert result.status_code == 502 and event["failure_stage"] == stage
    assert not event["first_sse_event"] and event["premature_close"] == (stage == "sse_eof")
    assert "private-body" not in result.text and "keepalive" not in result.text


@pytest.mark.parametrize(
    "wire,failure,stage,exception,early",
    [
        (b"", None, "sse_eof", "MissingTerminalEvent", True),
        (b"data: partial", None, "sse_eof", "TruncatedFrame", True),
        (b"", httpx.RemoteProtocolError(BEARER), "stream_read", "RemoteProtocolError", True),
        (b"", httpx.ReadTimeout(BEARER), "stream_read", "ReadTimeout", False),
        (b"", httpx.StreamConsumed(), "stream_lifecycle", "StreamConsumed", False),
        (b"", httpx.StreamClosed(), "stream_lifecycle", "StreamClosed", True),
        (b"data: private-body\n\n", None, "sse_event", "JSONDecodeError", False),
        (b'data: {"type":"response.completed"}\n\n', None, "sse_event", "ValueError", False),
        (b"<html>private-body</html>\n\n", None, "sse_event", "ValueError", False),
    ],
)
async def test_failure_after_valid_event(wire, failure, stage, exception, early):
    prefix = b'data: {"type":"response.created","response":{}}\n\n'
    result, event, _ = await exchange(Packets(prefix + wire, failure), SSE)
    assert result.status_code == 200 and result.content.startswith(prefix)
    assert "stream_interrupted" in result.text and "private-body" not in result.text
    assert event["failure_stage"] == stage and event["exception_class"] == exception
    assert event["first_sse_event"] and event["premature_close"] is early


@pytest.mark.parametrize("bad", [True, False])
async def test_corrupt_or_oversized_compressed_stream(bad):
    stream = Packets(b"private-body" if bad else gzip.compress(b":" + b"a" * 1024 + b"\n\n" + WIRE))
    headers = SSE | {"content-encoding": "gzip"}
    result, event, _ = await exchange(stream, headers, max_response_bytes=256)
    assert "stream_interrupted" in result.text and "private-body" not in result.text
    assert event["failure_stage"] == ("content_decoding" if bad else "decoded_size")
    assert event["exception_class"] == ("DecodingError" if bad else "GatewayError")
    assert not event["first_sse_event"] and not event["premature_close"]


@pytest.mark.parametrize("probe", [True, False])
async def test_cancel_during_probe_or_after_first_event(probe):
    waiting = asyncio.Event()
    metrics = []

    class Stalled(Packets):
        async def __aiter__(self):
            yield self.wire
            waiting.set()
            await asyncio.Event().wait()

    stream = Stalled(b": ping\n\n" if probe else b'data: {"type":"response.created"}\n\n')

    def upstream(req):
        return httpx.Response(200, headers={} if probe else SSE, stream=stream)

    async with client(None, upstream, metrics, responses_optimize=False) as c:
        task = asyncio.create_task(c.post(URL, headers=HEADERS, json=BODY))
        await asyncio.wait_for(waiting.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    event = transport_event(metrics[0], passthrough=True)
    assert stream.closes == 1 and not event["premature_close"]
    assert event["first_sse_event"] is not probe
    assert event["failure_stage"] == "cancelled" and event["exception_class"] == "CancelledError"
    assert metrics[0].outcome == "cancelled" and metrics[0].total_tokens is None


@pytest.mark.parametrize("terminal", ["completed", "incomplete", "cancelled", "failed"])
async def test_session_terminal_usage_once_with_retries(byte_tokenizer, terminal):
    stats = SessionStats(auth_mode="subscription")
    seen = []
    usage = {
        "input_tokens": 100,
        "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 15},
        "output_tokens": 30,
        "output_tokens_details": {"reasoning_tokens": 10},
        "total_tokens": 130,
        "codex_rollout_budget_units": 2.5,
    }
    initial = {
        "type": "response.created",
        "response": {"model": "actual", "usage": {"total_tokens": 99}},
    }
    final = {"type": "response." + terminal, "response": {"usage": usage, "status": terminal}}
    stream = b"".join(b"data: " + encode(e) + b"\n\n" for e in (initial, final))

    def upstream(req):
        if req.method == "GET":
            return httpx.Response(200, json={"models": []})
        if len(seen) == 1:
            return httpx.Response(429, json={})
        return httpx.Response(200, headers=SSE, content=stream + stream)

    async with client(byte_tokenizer, upstream, seen) as c:
        await c.get("/v1/models?client_version=0.168.0", headers=HEADERS)
        assert (await c.post(URL, json=BODY, headers=HEADERS)).status_code == 429
        reply = await c.post(URL, json=BODY, headers=HEADERS)
    if terminal != "failed":
        assert reply.content == stream
    assert len({m.session_id for m in seen}) == 1 and len({m.request_id for m in seen}) == 3
    for m in seen:
        stats.record(m)
    metric = seen[-1]
    assert metric.provider == "openai" and metric.auth_mode == "subscription"
    assert metric.effective_model == "actual" and metric.requested_model == "my-model"
    assert metric.stream_status == terminal and metric.attempt == 2
    assert stats.inference_requests == 2 and stats.discovery_requests == 1
    assert stats.completed_requests == int(terminal == "completed")
    assert stats.usage.input_tokens == 100 and stats.usage.output_tokens == 30
    assert stats.usage.cached_input_tokens == 40 and stats.usage.cache_write_input_tokens == 15
    assert stats.usage.reasoning_tokens == 10 and stats.usage.codex_rollout_budget_units == 2.5
    assert stats.usage.total_tokens == 130 and stats.usage_samples["total_tokens"] == 1


@pytest.mark.parametrize("end", [True, False])
async def test_provisional_usage_does_not_become_actual(end):
    raw = b'data: {"type":"response.created","response":{"usage":{"total_tokens":123}}}\n\n'
    if end:
        raw += b'data: {"type":"response.completed","response":{}}\n\n'
    _, event, metric = await exchange(Packets(raw), SSE)
    assert metric.total_tokens is None and metric.estimated_input_saved is None
    assert event["skip_reason"] == "optimization_disabled"
    assert metric.stream_status == ("completed" if end else "interrupted")
    assert (metric.outcome == "completed") is end
