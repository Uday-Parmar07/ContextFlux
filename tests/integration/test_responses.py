"""Native Responses forwarding, optional JSON minification and safe stream termination."""

import asyncio
import json
import secrets
from contextlib import asynccontextmanager

import httpx
import pytest

from contextflux.core.config import Settings
from contextflux.core.tokenizer import HeuristicTokenizer
from contextflux.gateway.app import create_app

pytestmark = pytest.mark.anyio
KEY = secrets.token_hex(24)
UPSTREAM = secrets.token_hex(24)
PATH = "/v1/responses"
HEADERS = {"authorization": "Bearer " + KEY}
CALL = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_a",
    "name": "lookup",
    "arguments": '{"v": 1}',
}
REASONING = {
    "type": "reasoning",
    "id": "rs_1",
    "encrypted_content": "private-reasoning",
    "summary": [],
}
TEXT = json.dumps([{"index": i, "metric": i % 4} for i in range(18)], indent=2)
RESULT = {
    "id": "resp_id",
    "model": "deployment-snapshot",
    "object": "response",
    "status": "completed",
    "error": None,
    "output": [REASONING, CALL, {"type": "future_response", "value": True}],
    "usage": {
        "input_tokens": 27,
        "output_tokens": 15,
        "total_tokens": 42,
        "output_tokens_details": {"reasoning_tokens": 4},
    },
}


def payload():
    return {
        "model": "deployment",
        "input": [
            {"role": "system", "content": TEXT},
            {"role": "developer", "content": "preserve instructions"},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": TEXT},
                    {"type": "input_image", "image_url": "data:image/png;base64,xyz"},
                ],
            },
            REASONING,
            CALL,
            {"type": "function_call_output", "id": "out_1", "call_id": "call_a", "output": TEXT},
        ],
        "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
        "parallel_tool_calls": True,
        "reasoning": {"effort": "medium"},
        "instructions": TEXT,
        "metadata": {"label": "test"},
        "future": {"data": [1, 2]},
    }


@asynccontextmanager
async def client(tokenizer, handler, *, private=False, metrics=None, **settings):
    config = Settings(
        gateway_keys={"demo": KEY},
        openai_api_key=UPSTREAM,
        models=[] if private else [{"model_id": "deployment", "provider": "openai"}],
        openai_responses_url="https://mock.invalid/v1/responses",
        **settings,
    )
    app = create_app(
        config,
        transport=httpx.MockTransport(handler),
        responses_only=private,
        resolve=lambda *a, **kw: tokenizer,
        observe=metrics.append if metrics is not None else None,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local", headers=HEADERS
        ) as c:
            yield c


@pytest.mark.parametrize("private", [True, False])
async def test_native_request_preservation_and_usage(byte_tokenizer, private):
    sent = []
    metrics = []

    def handler(req):
        assert req.headers["authorization"] == "Bearer " + UPSTREAM
        assert str(req.url) == "https://mock.invalid/v1/responses"
        assert "cookie" not in req.headers and "x-api-key" not in req.headers
        sent.append(json.loads(req.content))
        return httpx.Response(200, json=RESULT)

    async with client(byte_tokenizer, handler, metrics=metrics, private=private) as c:
        r = await c.post(PATH, json=payload(), headers={"cookie": "secret", "x-api-key": KEY})
        assert r.status_code == 200 and r.json() == RESULT
        assert r.headers["x-contextflux-input-tokens"] == "27"
        assert r.headers["x-contextflux-output-tokens"] == "15"
        assert r.headers["x-contextflux-total-tokens"] == "42"
        assert r.headers["x-contextflux-strategies"] == "json_minify"
        assert metrics[-1].requested_model == "deployment"
        assert metrics[-1].actual_model == "deployment-snapshot"
        assert metrics[-1].auth_mode == "api-key" and metrics[-1].optimization_eligible
        assert metrics[-1].skip_reason is None and metrics[-1].estimated_input_saved > 0
        assert metrics[-1].tokenization_ms > 0 and metrics[-1].compression_ratio > 0
        assert metrics[-1].total("reasoning_tokens") == 4
        assert "private-reasoning" not in metrics[-1].model_dump_json()
        item = sent[0]["input"][-1]
        assert item["output"] != TEXT and json.loads(item["output"]) == json.loads(TEXT)
        item["output"] = TEXT
        assert sent == [payload()]
        if private:
            assert (await c.post("/v1/chat/completions", json={})).status_code == 404
            assert (await c.post("/v1/compress", json={})).status_code == 404


@pytest.mark.parametrize(
    "case",
    [
        "state",
        "conversation",
        "reference",
        "structured",
        "reasoning",
        "code",
        "file",
        "unknown",
        "off",
        "unavailable",
        "numbers",
        "duplicate",
        "plain",
        "ambiguous",
        "instructions",
        "no_pair",
        "large",
        "malformed",
    ],
)
async def test_unmodified_request_keeps_wire_bytes(byte_tokenizer, case):
    body = payload()
    items = body["input"]
    if case == "state":
        body["previous_response_id"] = "resp_previous"
    if case == "conversation":
        body["conversation"] = {"id": "conv_test"}
    if case == "reference":
        items.append({"type": "item_reference", "id": "item_1"})
    if case == "structured":
        items[-1]["output"] = [{"type": "input_text", "text": TEXT}]
    if case == "reasoning":
        body["input"] = [REASONING]
    if case == "code":
        items[-1]["output"] = "def add(x):\n    return x + 1"
    if case == "file":
        items[-2] = CALL | {"name": "read_file"}
    if case == "unknown":
        items[-1]["type"] = "custom_tool_call_output"
    if case == "duplicate":
        items.append(items[-1])
    if case == "plain":
        body["input"] = "user text"
    if case == "ambiguous":
        items[-1]["output"] = '{"path":   "/tmp/example"}'
    if case == "instructions":
        body["input"] = items[:3]
    if case == "no_pair":
        items.pop(-2)
    if case == "large":
        items[-1]["output"] = "[" + "1, " * 23000 + "2]"
    if case == "malformed":
        items[-1]["output"] = TEXT[:-1]
    if case == "unavailable":
        byte_tokenizer = HeuristicTokenizer("deployment", "unavailable")
    raw = json.dumps(body, indent=3).encode()
    if case == "numbers":
        raw = raw.replace(b'"label": "test"', b'"label": 0.123456789123456789123456789')
    seen = []

    def handler(req):
        seen.append(req.content)
        return httpx.Response(200, json=RESULT)

    async with client(byte_tokenizer, handler, responses_optimize=case != "off") as c:
        r = await c.post(PATH, content=raw, headers={"content-type": "application/json"})
        assert r.status_code == 200 and seen == [raw]


@pytest.mark.parametrize(
    "terminal", ["response.completed", "response.incomplete", "response.cancelled"]
)
async def test_typed_sse_order_usage_and_final_payload(byte_tokenizer, terminal):
    metrics = []
    events = [
        {"type": "response.created", "response": {"id": "resp_id", "model": "deployment"}},
        {"type": "response.output_item.added", "item": REASONING},
        {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": "{}"},
        {"type": "response.output_item.done", "item": CALL},
        {"type": "response.output_text.delta", "delta": "東京"},
        {"type": "response.future", "value": True},
        {"type": terminal, "response": RESULT | {"status": terminal.split(".")[1]}},
    ]
    wire = b": ping\n\n" + b"".join(
        f"event: {event['type']}\r\ndata: {json.dumps(event, ensure_ascii=False)}\r\n\r\n".encode()
        for event in events
    )
    closed = asyncio.Event()

    class Split(httpx.AsyncByteStream):
        async def __aiter__(self):
            for start in range(0, len(wire), 5):
                yield wire[start : start + 5]

        async def aclose(self):
            closed.set()

    def handler(req):
        body = json.loads(req.content)
        assert body["stream"] and body["tools"] == payload()["tools"]
        assert json.loads(body["input"][-1]["output"]) == json.loads(TEXT)
        assert b"ccr:v1:" not in req.content
        assert req.headers["accept"] == "text/event-stream"
        return httpx.Response(200, stream=Split(), headers={"content-type": "text/event-stream"})

    async with client(byte_tokenizer, handler, metrics=metrics) as c:
        r = await c.post(PATH, json=payload() | {"stream": True})
        assert r.status_code == 200 and r.content == wire
        assert closed.is_set() and metrics[-1].total_tokens == 42
        assert metrics[-1].stream_status == terminal.removeprefix("response.")
        assert metrics[-1].total("reasoning_tokens") == 4
        assert metrics[-1].actual_model == "deployment-snapshot"


@pytest.mark.parametrize(
    "event",
    [
        {"type": "error", "message": UPSTREAM},
        {"type": "response.failed", "response": {"error": {"message": UPSTREAM}}},
        {"type": "response.created", "response": {"id": "unfinished"}},
        {"type": "response.completed", "response": {"usage": {"input_tokens": -1}}},
        {"bad": "format"},
    ],
)
async def test_stream_errors_sanitized(byte_tokenizer, event):
    def handler(req):
        return httpx.Response(
            200,
            content=f"data: {json.dumps(event)}\n\n".encode(),
            headers={"content-type": "text/event-stream"},
        )

    async with client(byte_tokenizer, handler) as c:
        r = await c.post(PATH, json=payload() | {"stream": True})
        expected = "response.failed" if event.get("type") == "response.failed" else "error"
        assert f"event: {expected}" in r.text and UPSTREAM not in r.text


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("status", [307, 401, 429, 500])
async def test_provider_errors(byte_tokenizer, stream, status):
    def handler(req):
        return httpx.Response(
            status,
            json={"error": {"message": UPSTREAM}},
            headers={"location": "https://elsewhere.invalid"},
        )

    async with client(byte_tokenizer, handler) as c:
        r = await c.post(PATH, json=payload() | {"stream": stream})
        assert r.status_code == (502 if status == 307 else status)
        assert UPSTREAM not in r.text


@pytest.mark.parametrize(
    "fields,status",
    [
        ({"model": "other"}, 404),
        ({"stream": "yes"}, 422),
        ({"model": "../x"}, 422),
        ({"input": 42}, 422),
        ({"previous_response_id": False}, 422),
    ],
)
async def test_invalid_dispatch_fields(byte_tokenizer, fields, status):
    async with client(byte_tokenizer, lambda req: pytest.fail("unexpected upstream")) as c:
        assert (await c.post(PATH, json=payload() | fields)).status_code == status
        assert (
            await c.post(PATH, json=payload(), headers={"authorization": "Bearer bad"})
        ).status_code == 401


async def test_cancel_stream_closes_response(byte_tokenizer):
    entered = asyncio.Event()
    closed = asyncio.Event()

    class Slow(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"type":"response.created","response":{}}\n\n'
            entered.set()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    def handler(req):
        return httpx.Response(200, stream=Slow(), headers={"content-type": "text/event-stream"})

    async with client(byte_tokenizer, handler) as c:
        pending = asyncio.create_task(c.post(PATH, json=payload() | {"stream": True}))
        await asyncio.wait_for(entered.wait(), 2)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert closed.is_set()


@pytest.mark.parametrize(
    "case,reason",
    [
        ("off", "optimization_disabled"),
        ("heuristic", "missing_tokenizer"),
        ("state", "protected_content"),
        ("shell", "protected_content"),
        ("structured", "unsupported_format"),
        ("instructions", "no_eligible_content"),
        ("compact", "below_threshold"),
        ("unsafe", "safety_rejection"),
        ("work_limit", "safety_rejection"),
    ],
)
async def test_actual_optimizer_decision(byte_tokenizer, case, reason):
    metrics = []
    body = payload()
    items = body["input"]
    if case == "state":
        body["previous_response_id"] = "earlier"
    if case == "shell":
        items[-2] = CALL | {"name": "exec_command"}
    if case == "structured":
        items[-1]["output"] = []
    if case == "instructions":
        body["input"] = items[:2]
    if case == "compact":
        items[-1]["output"] = '{"n":1}'
    if case == "heuristic":
        byte_tokenizer = HeuristicTokenizer("deployment", "unknown")
    if case == "work_limit":
        body["instructions"] = "a" * 9000
    raw = json.dumps(body).encode()
    if case == "unsafe":
        raw = raw.replace(b'"label": "test"', b'"label": 0.99999999999999999999')

    def upstream(req):
        assert req.content == raw
        return httpx.Response(200, json=RESULT)

    async with client(
        byte_tokenizer, upstream, metrics=metrics, responses_optimize=case != "off"
    ) as c:
        assert (
            await c.post(PATH, content=raw, headers={"content-type": "application/json"})
        ).status_code == 200
    assert metrics[0].skip_reason == reason
    assert metrics[0].estimated_input_saved == 0 and not metrics[0].strategies
