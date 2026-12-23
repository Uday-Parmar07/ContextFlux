"""Offline HTTP and CCR tests using synthetic credentials and MockTransport."""

import asyncio
import json
import secrets
from contextlib import asynccontextmanager

import httpx
import pytest

from contextflux.core.config import Settings
from contextflux.core.tokenizer import HeuristicTokenizer
from contextflux.gateway.app import create_app
from contextflux.gateway.inference import NAME
from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.references import new_reference
from contextflux.retrieval.schemas import ContextScope, StoreLimits

pytestmark = pytest.mark.anyio
KEY = secrets.token_hex(24)
OTHER = secrets.token_hex(24)
UPSTREAM = secrets.token_hex(24)
MODEL = "test-model"
CHAT = "/v1/chat/completions"
HEADERS = {"authorization": f"Bearer {KEY}", "x-conversation-id": "chat"}
SCOPE = ContextScope(tenant_id="demo", conversation_id="chat")
SOURCE = json.dumps([{"id": i, "detail": f"private-event-{i}", "value": i % 5} for i in range(180)])
LOSSY = {"mode": "recoverable_lossy", "retention_ratio": 0.2}


def settings(**changes):
    return Settings(
        **(
            {
                "gateway_keys": {"demo": KEY, "other": OTHER},
                "openai_api_key": UPSTREAM,
                "openai_url": "https://mock.test/v1/chat/completions",
                "models": [dict(model_id=MODEL, provider="openai", capabilities=["tools"])],
            }
            | changes
        )
    )


def call(name="lookup", identifier="a", args="{}"):
    return {"type": "function", "id": identifier, "function": {"name": name, "arguments": args}}


def payload(content=SOURCE):
    return {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "Keep instructions"},
            {"role": "developer", "content": "Protocol"},
            {"role": "user", "content": "investigate incident"},
            {"role": "assistant", "content": None, "tool_calls": [call(args='{"key":"x"}')]},
            {"role": "tool", "content": content, "tool_call_id": "a"},
        ],
        "tools": [
            {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
        ],
    }


def completion(*calls, model=MODEL):
    msg = {"role": "assistant", "content": None if calls else "response"}
    if calls:
        msg["tool_calls"] = list(calls)
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 123,
        "model": model,
        "choices": [
            {"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else "stop"}
        ],
        "usage": {"prompt_tokens": 101, "completion_tokens": 7, "total_tokens": 108},
    }


def ok(request):
    return httpx.Response(200, json=completion())


@asynccontextmanager
async def client(tokenizer, handler=ok, *, config=None, store=None, observed=None, resolve=None):
    app = create_app(
        config or settings(),
        transport=httpx.MockTransport(handler),
        store=store,
        resolve=resolve or (lambda *args, **kw: tokenizer),
        observe=observed.append if observed is not None else None,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway", headers=HEADERS
        ) as c:
            yield c


async def test_protocol_and_lossless_only(byte_tokenizer):
    sent = []
    response = completion(call("client_action", "c"), model="test-snapshot")

    def handler(request):
        assert request.headers["authorization"] == f"Bearer {UPSTREAM}"
        assert "x-conversation-id" not in request.headers and "cookie" not in request.headers
        assert str(request.url) == "https://mock.test/v1/chat/completions"
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=response)

    observed = []
    async with client(byte_tokenizer, handler, observed=observed) as c:
        assert (await c.get("/ready")).status_code == 200
        assert (await c.get("/v1/models")).json()["data"][0]["id"] == MODEL
        body = payload() | {
            "max_completion_tokens": 30,
            "temperature": 0.5,
            "top_p": 0.9,
            "stop": ["end"],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
        }
        result = await c.post(CHAT, json=body, headers={"cookie": "private"})
        assert result.json() == response
        assert result.headers["x-contextflux-input-tokens"] == "101"
        assert sent[0]["messages"][-1]["content"] != SOURCE
        sent[0]["messages"][-1]["content"] = SOURCE
        assert sent[0] == body
        assert observed[-1].actual_model == "test-snapshot"
        assert observed[-1].requested_model == MODEL
        assert observed[-1].elapsed_ms >= observed[-1].compression_ms
        assert "private-event" not in observed[-1].model_dump_json()


@pytest.mark.parametrize(
    "change",
    [
        {"unknown": "private"},
        {"base_url": "https://untrusted.test"},
        {"messages": []},
        {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
        {"messages": [{"role": "tool", "tool_call_id": "orphan", "content": "x"}]},
        {"messages": [{"role": "assistant", "tool_calls": [call()]}]},
        {"n": 2},
        {"n": True},
        {"max_tokens": 0},
        {"temperature": "1"},
        {"temperature": 3},
        {"stream_options": {"include_usage": True}},
        {"tools": [{"type": "custom"}]},
        {"contextflux": {"mode": "lossy"}},
        {"tenant_id": "forged"},
        {"contextflux": {"rag_tool_call_ids": ["missing"]}},
    ],
)
async def test_strict_and_sanitized(byte_tokenizer, change):
    async with client(byte_tokenizer) as c:
        r = await c.post(CHAT, json=payload() | change)
        assert r.status_code == 422 and "private" not in r.text
        assert r.json()["error"]["code"] == "invalid_request"


async def test_auth_limits_ready_and_disabled_upstream(byte_tokenizer):
    async with client(
        byte_tokenizer, config=settings(openai_api_key=None, max_request_bytes=512)
    ) as c:
        assert (await c.post(CHAT, json=payload())).status_code == 413
        assert (
            await c.get("/v1/models", headers={"authorization": "Bearer invalid"})
        ).status_code == 401
        assert (await c.get("/v1/models", headers={"x-conversation-id": "../"})).status_code == 400
        assert (await c.post(CHAT, json=payload("x"))).status_code == 503
        assert (await c.post(CHAT, json=payload("x") | {"model": "missing"})).status_code == 404
        assert (
            await c.post(
                CHAT, content=b'{"a":1,"a":2}', headers={"content-type": "application/json"}
            )
        ).status_code == 400
        assert (await c.post(CHAT, content=b"x")).status_code == 415

        async def big():
            yield b" " * 400
            yield b" " * 400

        assert (
            await c.post(CHAT, content=big(), headers={"content-type": "application/json"})
        ).status_code == 413
    async with client(byte_tokenizer, config=settings(gateway_keys={})) as c:
        assert (await c.get("/ready")).status_code == 503
        assert (await c.get("/health")).status_code == 200
        assert (await c.get("/v1/models")).status_code == 401


async def test_compress_retrieve_isolation_no_provider(byte_tokenizer):
    async with client(byte_tokenizer, config=settings(openai_api_key=None)) as c:
        data = {"model": MODEL, "content": SOURCE, "contextflux": LOSSY}
        r = await c.post("/v1/compress", json=data)
        assert r.json()["storage_status"] == "committed"
        ref = r.json()["selection"]["reference"]
        fetch = {"reference": ref}
        assert (await c.post("/v1/retrieve", json=fetch)).json()["content"] == SOURCE
        for headers in ({"authorization": f"Bearer {OTHER}"}, {"x-conversation-id": "wrong"}):
            result = await c.post("/v1/retrieve", json=fetch, headers=headers)
            assert result.status_code == 404 and ref not in result.text
        assert (await c.post("/v1/retrieve", json={"reference": "file:///x"})).status_code == 422
        del c.headers["x-conversation-id"]
        assert (await c.post("/v1/compress", json=data)).status_code == 400
        assert (await c.post("/v1/retrieve", json=fetch)).status_code == 400


async def test_internal_roundtrip_usage_and_provenance(byte_tokenizer):
    seen = []
    observed = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        if len(seen) == 1:
            assert body["tools"][-1]["function"]["name"] == NAME
            envelope = json.loads(body["messages"][-1]["content"])
            assert envelope["incomplete"]
            arguments = json.dumps({"reference": envelope["reference"]})
            return httpx.Response(200, json=completion(call(NAME, "internal", arguments)))
        return ok(req)

    async with client(byte_tokenizer, handler, observed=observed) as c:
        r = await c.post(CHAT, json=payload() | {"contextflux": LOSSY})
        assert r.json() == completion()
        assert r.headers["x-contextflux-input-tokens"] == "202"
        assert r.headers["x-contextflux-output-tokens"] == "14"
        assert r.headers["x-contextflux-total-tokens"] == "216"
        assert r.headers["x-contextflux-retrievals"] == "1"
        assert int(r.headers["x-contextflux-tool-overhead"]) > 0
        assert observed[0].continuation_estimated_input > 0
        assert all(b["model"] == MODEL for b in seen)
        assert seen[1]["messages"][:-2] == seen[0]["messages"]
        assert seen[1]["messages"][-2]["tool_calls"][0]["id"] == "internal"
        assert seen[1]["messages"][-1] == {
            "role": "tool",
            "content": SOURCE,
            "tool_call_id": "internal",
        }


@pytest.mark.parametrize(
    "failure",
    [
        "mixed",
        "repeated",
        "budget",
        "rounds",
        "fake",
        "malformed",
        "extra",
        "duplicate",
        "collision_id",
        "old_ref",
        "timeout",
    ],
)
async def test_unsafe_continuations_fail_closed(byte_tokenizer, failure):
    store = InMemoryContextStore()
    other = await store.put(scope=SCOPE, content="unrelated")
    bodies = []

    async def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        ref = json.loads(bodies[0]["messages"][-1]["content"])["reference"]
        if len(bodies) > 1 and failure == "timeout":
            await asyncio.sleep(1)
        args = {
            "fake": json.dumps({"reference": new_reference()}),
            "old_ref": json.dumps({"reference": other.reference}),
            "extra": json.dumps({"reference": ref, "path": "secret"}),
            "duplicate": '{"reference":"x","reference":"' + ref + '"}',
            "malformed": "[",
        }.get(failure, json.dumps({"reference": ref}))
        action = call(NAME, "a" if failure == "collision_id" else "r" + str(len(bodies)), args)
        calls = [action, call("client", "b")] if failure == "mixed" else [action]
        return httpx.Response(200, json=completion(*calls))

    config = settings(
        max_retrieval_tokens=1 if failure == "budget" else 50000,
        max_retrieval_rounds=1 if failure == "rounds" else 2,
        retrieval_seconds=0.05 if failure == "timeout" else 5,
    )
    async with client(byte_tokenizer, handler, store=store, config=config) as c:
        r = await c.post(CHAT, json=payload() | {"contextflux": LOSSY})
        assert r.status_code == (504 if failure == "timeout" else 502)
        assert len(bodies) == (2 if failure in {"rounds", "repeated", "timeout"} else 1)
        assert "ccr:v1:" not in r.text and (await store.stats(scope=SCOPE)).entries == 1


@pytest.mark.parametrize("case", ["off", "unknown", "unavailable", "code", "capacity", "truncated"])
async def test_unchanged_fallback(byte_tokenizer, case):
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return ok(req)

    def resolve(*args, **kw):
        if case == "unknown":
            return HeuristicTokenizer(MODEL, "unknown")
        if case == "unavailable":
            raise RuntimeError
        return byte_tokenizer

    store = InMemoryContextStore(limits=StoreLimits(max_entries=1, max_total_bytes=1))
    body = payload(
        {"code": "def run(x):\n    return x + 2\n", "truncated": "[" + "1," * 35000 + "1]"}.get(
            case, SOURCE
        )
    )
    async with client(byte_tokenizer, handler, resolve=resolve, store=store) as c:
        options = {"mode": "off"} if case == "off" else LOSSY
        r = await c.post(CHAT, json=body | {"contextflux": options})
        assert r.status_code == 200 and seen == [body]


async def test_collision_preserves_client_tools(byte_tokenizer):
    def handler(req):
        assert len(json.loads(req.content)["tools"]) == 1
        return httpx.Response(200, json=completion(call(NAME, "client")))

    body = payload()
    body["tools"][0]["function"]["name"] = NAME
    async with client(byte_tokenizer, handler) as c:
        r = await c.post(CHAT, json=body | {"contextflux": LOSSY})
        assert r.json() == completion(call(NAME, "client"))


@pytest.mark.parametrize("status", [301, 307, 400, 401, 403, 429, 500, 503])
async def test_no_redirect_or_sensitive_errors(byte_tokenizer, status, caplog):
    requests = []

    def handler(req):
        requests.append(req)
        return httpx.Response(
            status,
            headers={"location": "https://untrusted.test/"},
            json={"error": UPSTREAM + KEY + "private"},
        )

    async with client(byte_tokenizer, handler) as c:
        r = await c.post(CHAT, json=payload("x"))
        assert r.status_code == (502 if status < 400 else status) and len(requests) == 1
        for secret in (UPSTREAM, KEY, "private"):
            assert secret not in r.text + caplog.text


@pytest.mark.parametrize("kind", ["timeout", "disconnected", "oversize", "malformed", "usage"])
async def test_provider_failures(byte_tokenizer, kind):
    def handler(req):
        if kind == "timeout":
            raise httpx.ReadTimeout("private")
        if kind == "disconnected":
            raise httpx.ConnectError("private")
        if kind == "oversize":
            return httpx.Response(200, json={"text": "x" * 600})
        if kind == "usage":
            return httpx.Response(200, json=completion() | {"usage": {"prompt_tokens": -1}})
        return httpx.Response(200, json={"invalid": "private"})

    async with client(byte_tokenizer, handler, config=settings(max_response_bytes=512)) as c:
        r = await c.post(CHAT, json=payload("x"))
        assert r.status_code == (504 if kind == "timeout" else 502)
        assert "private" not in r.text


async def test_concurrency_and_cancellation(byte_tokenizer):
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def handler(req):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async with client(byte_tokenizer, handler, config=settings(max_concurrency=1)) as c:
        pending = asyncio.create_task(c.post(CHAT, json=payload("x")))
        await asyncio.wait_for(entered.wait(), 2)
        assert (await c.post(CHAT, json=payload("x"))).status_code == 429
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert cancelled.is_set()
        assert (await c.get("/v1/models")).status_code == 200


async def test_stream_frames_preserve_usage_no_lossy(byte_tokenizer):
    data = (
        b': ping\r\n\r\ndata: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3}}\n\n'
        b"data: [DONE]\n\n"
    )

    class Split(httpx.AsyncByteStream):
        async def __aiter__(self):
            for i in range(0, len(data), 3):
                yield data[i : i + 3]

    def handler(req):
        body = json.loads(req.content)
        assert len(body["tools"]) == 1 and body["stream_options"]["include_usage"]
        assert "ccr:v1:" not in body["messages"][-1]["content"]
        return httpx.Response(200, stream=Split(), headers={"content-type": "text/event-stream"})

    observed = []
    async with client(byte_tokenizer, handler, observed=observed) as c:
        r = await c.post(
            CHAT,
            json=payload()
            | {"stream": True, "contextflux": LOSSY, "stream_options": {"include_usage": True}},
        )
        assert r.content == data and observed[0].total("input_tokens") == 12


async def test_asgi_stream_disconnect_closes_upstream(byte_tokenizer):
    closed = asyncio.Event()
    sent = asyncio.Event()

    class Slow(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[]}\n\n'
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    def handler(req):
        return httpx.Response(200, stream=Slow(), headers={"content-type": "text/event-stream"})

    app = create_app(
        settings(), transport=httpx.MockTransport(handler), resolve=lambda *a, **k: byte_tokenizer
    )
    body = json.dumps(payload("x") | {"stream": True}).encode()
    queue = asyncio.Queue()
    queue.put_nowait({"type": "http.request", "body": body})
    headers = httpx.Headers(HEADERS | {"content-type": "application/json"})

    async def send(event):
        if event.get("body"):
            sent.set()
            queue.put_nowait({"type": "http.disconnect"})

    async with app.router.lifespan_context(app):
        await asyncio.wait_for(
            app(
                {
                    "type": "http",
                    "asgi": {"spec_version": "2.3"},
                    "method": "POST",
                    "path": CHAT,
                    "headers": headers.raw,
                    "query_string": b"",
                    "scheme": "http",
                },
                queue.get,
                send,
            ),
            2,
        )
        assert sent.is_set() and closed.is_set()


@pytest.mark.parametrize(
    "data",
    [
        b'data: {"choices":[]}\n\n',  # no terminal sentinel
        b'data: {"error":{"message":"private"}}\n\n',
        b"data: " + b"x" * 65537,
        b'data: {"choices":[],"usage":{"prompt_tokens":false}}\n\n',
        b'data: {"choices":[],"model":3}\n\n',
    ],
)
async def test_stream_failure_after_headers(byte_tokenizer, data):
    def handler(req):
        return httpx.Response(200, content=data, headers={"content-type": "text/event-stream"})

    observed = []
    async with client(byte_tokenizer, handler, observed=observed) as c:
        r = await c.post(CHAT, json=payload("x") | {"stream": True})
        assert r.status_code == 200
        assert r.text.endswith('event: error\ndata: {"error":{"code":"stream_interrupted"}}\n\n')
        assert "private" not in r.text and "[DONE]" not in r.text
        assert observed[0].error == "upstream_stream_protocol"


async def test_stream_failure_before_headers(byte_tokenizer):
    def handler(req):
        return httpx.Response(429, json={"error": "private"})

    async with client(byte_tokenizer, handler) as c:
        r = await c.post(CHAT, json=payload("x") | {"stream": True})
        assert r.status_code == 429 and r.json()["error"]["code"] == "upstream_error"


async def test_consecutive_internal_rounds_then_client_call(byte_tokenizer):
    body = payload()
    second = SOURCE.replace("private", "another")
    body["messages"][3]["tool_calls"].append(call(identifier="b"))
    body["messages"].append({"role": "tool", "tool_call_id": "b", "content": second})
    seen = []
    final = completion(call("lookup", "client"))

    def handler(req):
        incoming = json.loads(req.content)
        turns = incoming["messages"]
        i = len(seen)
        seen.append(incoming)
        if i == 2:
            return httpx.Response(200, json=final)
        reference = json.loads(turns[4 + i]["content"])["reference"]
        args = json.dumps({"reference": reference})
        return httpx.Response(200, json=completion(call(NAME, "internal" + str(i), args)))

    config = settings(max_retrieval_tokens=100000)
    async with client(byte_tokenizer, handler, config=config) as c:
        r = await c.post(CHAT, json=body | {"contextflux": LOSSY})
        assert r.json() == final
        assert r.headers["x-contextflux-retrievals"] == "2"
        assert r.headers["x-contextflux-total-tokens"] == "324"
        for i, original in enumerate([SOURCE, second]):
            assert seen[i + 1]["messages"][:-2] == seen[i]["messages"]
            assert seen[i + 1]["messages"][-1] == {
                "role": "tool",
                "tool_call_id": "internal" + str(i),
                "content": original,
            }


@pytest.mark.parametrize("kind", ["logs", "rag"])
async def test_scoped_context_types(byte_tokenizer, kind):
    text = "INFO processing the next batch of telemetry\n" * 160
    if kind == "rag":
        text = json.dumps(
            [
                {
                    "document_id": str(i),
                    "source": {"collection": "manual"},
                    "citation_id": "ref" + str(i),
                    "content": "incident " + chr(97 + i) + " practical recovery guide " * 8,
                }
                for i in range(24)
            ]
        )
    options = {"mode": "recoverable_lossy", "retention_ratio": 0.5}
    data = {
        "model": MODEL,
        "query": "investigate incident",
        "content_type": kind,
        "content": text,
        "contextflux": options,
    }
    async with client(byte_tokenizer, config=settings(openai_api_key=None)) as c:
        result = (await c.post("/v1/compress", json=data)).json()
        assert result["strategy"] == ("log_subset_v1" if kind == "logs" else "rag_subset_v1")
        ref = result["selection"]["reference"]
        assert (await c.post("/v1/retrieve", json={"reference": ref})).json()["content"] == text


async def test_explicit_rag_chat_and_complete_task(byte_tokenizer):
    passages = [
        {
            "document_id": str(i),
            "source": {"file": "manual"},
            "citation_id": "ref" + str(i),
            "content": "incident " + chr(97 + i) + " guide to recovery " * 15,
        }
        for i in range(24)
    ]
    source = json.dumps(passages)
    sent = []

    def handler(req):
        sent.append(json.loads(req.content))
        return ok(req)

    async with client(byte_tokenizer, handler) as c:
        options = {"mode": "recoverable_lossy", "rag_tool_call_ids": ["a"]}
        for complete in (False, True):
            r = await c.post(
                CHAT,
                json=payload(source) | {"contextflux": options | {"require_complete": complete}},
            )
            assert r.status_code == 200
        subset = json.loads(sent[0]["messages"][-1]["content"])
        assert subset["$contextflux"] == "rag_subset_v1"
        assert subset["records"][0]["citation_id"] == "ref0"
        assert sent[1] == payload(source)


async def test_expensive_bpe_falls_back_before_counting(byte_tokenizer):
    body = payload("a" * 100000)
    sent = []

    def handler(req):
        sent.append(json.loads(req.content))
        return ok(req)

    async with client(byte_tokenizer, handler) as c:
        r = await c.post(CHAT, json=body)
        assert r.headers["x-contextflux-estimate-basis"].startswith("heuristic")
        assert sent == [body]
        data = {"model": MODEL, "content": "x" * 100000}
        r = await c.post("/v1/compress", json=data)
        assert r.json()["reason"] == "tokenization_work_limit"


async def test_retrieval_schema_can_negate_subset_savings(byte_tokenizer):
    store = InMemoryContextStore()
    source = json.dumps([{"k": i, "v": "some event description"} for i in range(16)])
    sent = []

    def handler(req):
        sent.append(json.loads(req.content))
        return ok(req)

    async with client(byte_tokenizer, handler, store=store) as c:
        body = payload(source)
        options = {"mode": "recoverable_lossy", "retention_ratio": 0.65}
        r = await c.post(CHAT, json=body | {"contextflux": options})
        assert r.headers["x-contextflux-reasons"] == "tool_overhead"
        assert sent == [body]
        assert (await store.stats(scope=SCOPE)).entries == 0


@pytest.mark.parametrize("case", ["match", "snapshot", "missing", "additional"])
async def test_operator_prices_only_for_known_usage_and_models(byte_tokenizer, case):
    config = settings(
        models=[
            dict(
                model_id=MODEL,
                provider="openai",
                input_usd_per_million_tokens="1",
                output_usd_per_million_tokens="2",
            )
        ]
    )
    response = completion(model="other-snapshot" if case == "snapshot" else MODEL)
    if case == "missing":
        response.pop("usage")
    elif case == "additional":
        response["usage"]["total_tokens"] += 7
    async with client(
        byte_tokenizer, lambda req: httpx.Response(200, json=response), config=config
    ) as c:
        r = await c.post(CHAT, json=payload("x"))
        assert r.status_code == 200
        if case == "match":
            assert r.headers["x-contextflux-estimated-usd"] == "0.000115"
        else:
            assert "x-contextflux-estimated-usd" not in r.headers


async def test_disconnect_while_waiting_for_headers_cleans_up_ccr(byte_tokenizer):
    queue = asyncio.Queue()
    queue.put_nowait(
        {"type": "http.request", "body": json.dumps(payload() | {"contextflux": LOSSY}).encode()}
    )
    store = InMemoryContextStore()
    closed = asyncio.Event()

    async def handler(req):
        assert json.loads(req.content)["tools"][-1]["function"]["name"] == NAME
        queue.put_nowait({"type": "http.disconnect"})
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    async def send(event):
        pytest.fail("Response after disconnect")

    app = create_app(
        settings(),
        transport=httpx.MockTransport(handler),
        store=store,
        resolve=lambda *a, **k: byte_tokenizer,
    )
    headers = httpx.Headers(HEADERS | {"content-type": "application/json"})
    scope = {
        "type": "http",
        "asgi": {"spec_version": "2.3"},
        "method": "POST",
        "path": CHAT,
        "headers": headers.raw,
        "query_string": b"",
        "scheme": "http",
    }
    async with app.router.lifespan_context(app):
        await asyncio.wait_for(app(scope, queue.get, send), 2)
    assert closed.is_set()
    assert (await store.stats(scope=SCOPE)).entries == 0
