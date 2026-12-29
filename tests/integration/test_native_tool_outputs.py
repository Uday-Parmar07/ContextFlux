"""Mock subscription requests with Codex-style items, accounting and prefix replay."""

import json
import secrets
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

from contextflux.compressors.terminal_log_runs import MARKER, expand_terminal_log_runs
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


def fenced(text):
    return "\x60\x60\x60json\n" + text + "\n\x60\x60\x60"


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
async def gateway(
    monkeypatch, diagnostics=True, disagree=False, tokenizer=None, terminal_logs=False
):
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
        responses_log_runs=terminal_logs,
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

        async def submit(data, thread="one", **headers):
            response = await client.post(
                "/v1/responses", content=data, headers={"thread-id": thread, **headers}
            )
            assert response.content == EVENT
            (metric,), (forwarded,) = seen, sent
            seen.clear()
            sent.clear()
            event = transport_event(metric, passthrough=False)
            assert all(s not in json.dumps(event) for s in ("private", token, session, "Chunk ID"))
            assert "tool_diagnostics" not in metric.model_dump()
            return forwarded, metric, event.get("tool_outputs")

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


async def test_code_mode_truncation_can_arrive_as_a_merged_text_block(monkeypatch):
    # Codex 0.168.0 formats a truncated text-only script as one text item,
    # then prepends the script status item.
    text = (
        "Warning: truncated output (original token count: 82)\n"
        "Total output lines: 9\n\n"
        "private\n[ …12 tokens truncated… ]"
    )
    raw = wire(pair(True, text, "a"))
    async with gateway(monkeypatch) as send:
        forwarded, metrics, report = await send(raw)
        assert forwarded == raw and metrics.skip_reason == "truncated_output"
        assert report["formats"] == {"code_mode": 1}
        assert report["representations"] == {"text_items": 1}
        assert report["block_types"] == {"input_text": 2}
        assert report["json_candidate_count"] == 0
        assert report["payload_completeness"] == {"marked_truncated": 1}
        assert report["truncation"] == {"warning": 1, "line_count": 1, "omission": 1}


async def test_native_metadata_veto_still_reports_the_visible_envelope(monkeypatch):
    items = pair(True, DATA, "a")
    items[-1]["internal_chat_message_metadata_passthrough"] = {"turn_id": "private-fixture"}
    raw = wire(items)
    async with gateway(monkeypatch) as send:
        forwarded, metrics, report = await send(raw)
        assert forwarded == raw and metrics.skip_reason == "unsupported_output_metadata"
        assert report["envelope_headers"] == {"code_mode": 1}
        assert report["formats"] == {"unrecognized": 1}
        assert report["json_candidate_count"] == 0
        assert report["payload_completeness"] == {}


def _canonical_log_wire(items, **extra):
    from contextflux.providers.base import encode

    return encode(json.loads(wire(items, **extra)))


async def test_terminal_runs_replay_their_verified_upstream_prefix(monkeypatch):
    from benchmarks.terminal_log_runs import BUILD, TESTS

    first = pair(False, BUILD, "a")
    raw = _canonical_log_wire(first)
    async with gateway(monkeypatch, terminal_logs=True) as send:
        sent, metrics, report = await send(raw)
        assert metrics.strategies == ["terminal_log_runs"] and len(sent) < len(raw)
        assert metrics.calls == 1 and metrics.retrieval_calls == metrics.retrieval_ms == 0
        assert report["decisions"]["log_run_candidates"] == 1
        old = json.loads(raw)["input"][-1]["output"]
        new = json.loads(sent)["input"][-1]["output"]
        header, _, folded = new.partition("\nOutput:\n")
        assert old.startswith(header + "\nOutput:\n")
        assert expand_terminal_log_runs(folded) == BUILD + "\n"
        assert (await send(raw))[0] == sent
        later = _canonical_log_wire(
            first
            + [{"role": "user", "content": "Inspect the test cause."}]
            + pair(False, TESTS, "b")
        )
        forwarded, metrics, _ = await send(later)
        assert metrics.cache_replayed == 1 and metrics.strategies == ["terminal_log_runs"]
        assert metrics.calls == 1 and metrics.retrieval_calls == metrics.retrieval_ms == 0
        previous = json.loads(sent)["input"]
        assert json.loads(forwarded)["input"][: len(previous)] == previous
        assert (await send(later))[0] == forwarded
        isolated, metrics, _ = await send(later, thread="isolated")
        assert metrics.cache_replayed == 0 and json.loads(isolated)["input"][3]["output"] == old
        altered = later.replace(b"linker artifact missing", b"linker library missing")
        assert altered != later
        changed, metrics, _ = await send(altered)
        assert changed == altered and metrics.cache_replayed == 0
        assert metrics.skip_reason == "cache_prefix"
        changed_request = _canonical_log_wire(first, prompt_cache_key="private-changed")
        changed, metrics, _ = await send(changed_request)
        assert changed == changed_request and metrics.skip_reason == "cache_prefix"
    async with gateway(monkeypatch, terminal_logs=True) as another_session:
        isolated, metrics, _ = await another_session(later)
        assert metrics.cache_replayed == 0 and json.loads(isolated)["input"][3]["output"] == old


@pytest.mark.parametrize(
    "control",
    [
        "default",
        "mixed",
        "noncanonical",
        "truncated",
        "formatting",
        "signed",
        "stateful",
        "code_mode",
        "repeat_marker",
        "nonzero_exit",
    ],
)
async def test_experimental_terminal_guards(monkeypatch, control):
    from benchmarks.terminal_log_runs import BUILD

    text = BUILD
    if control == "truncated":
        text = "Warning: truncated output\n" + BUILD
    if control == "mixed":
        text = "private unknown text\n" + BUILD
    if control == "repeat_marker":
        text = (
            "Compiling engine.core v1.2.3\n"
            + MARKER
            + " previous line repeated 3 more times]\n"
            + BUILD
        )
    items = pair(control == "code_mode", text, "a")
    if control == "nonzero_exit":
        items[-1]["output"] = items[-1]["output"].replace(
            "Process exited with code 0", "Process exited with code 1"
        )
    extra = {}
    if control == "formatting":
        items.insert(0, {"role": "user", "content": "Preserve the original whitespace."})
    if control == "signed":
        items[-1]["signature"] = "private"
    if control == "stateful":
        extra["previous_response_id"] = "private"
    raw = wire(items, **extra) if control == "noncanonical" else _canonical_log_wire(items, **extra)
    async with gateway(monkeypatch, terminal_logs=control != "default") as send:
        sent, metrics, _ = await send(raw)
        assert sent == raw and not metrics.strategies
        assert metrics.calls == 1 and metrics.retrieval_calls == metrics.retrieval_ms == 0


@pytest.mark.parametrize("custom", [False, True])
async def test_framed_json_preserves_metadata_and_verifies_forwarded_prefix(monkeypatch, custom):
    # These spellings are independent expected wire values, including duplicate
    # escape forms: the key is escaped in JSON and further escaped on the wire.
    row = r'{ "\u006e" : 1.2500e+04, "private" : "雪  \" \u0041 []", "flag": true }'
    compact_row = r'{"\u006e":1.2500e+04,"private":"雪  \" \u0041 []","flag":true}'
    data = "[\n" + ",\n".join([row] * 40) + "\n]"
    expected = "[" + ",".join([compact_row] * 40) + "]"
    first = pair(custom, fenced(data), "a")
    transformed = pair(custom, fenced(expected), "a")
    raw = wire(first)
    async with gateway(monkeypatch) as send:
        forwarded, metric, report = await send(raw)
        assert forwarded == wire(transformed)
        assert metric.optimization_eligible and metric.strategies == ["json_minify"]
        assert (
            report["decisions"]["json_candidates"]
            == report["decisions"]["framed_json_candidates"]
            == 1
        )
        assert report["payload_sizes"] == report["candidate_sizes"] == {"128_to_65536": 1}
        assert report["payload_shapes"] == {"fenced_json": 1}
        assert (await send(raw))[0] == forwarded
        later = [
            {"role": "user", "content": "Return the count only."},
            *pair(custom, fenced(data), "b"),
        ]
        after, metric, _ = await send(wire(first + later))
        assert metric.cache_replayed == 1
        assert after == wire(transformed + [later[0], *pair(custom, fenced(expected), "b")])
        assert json.loads(after)["input"][:4] == json.loads(forwarded)["input"]
        isolated, metric, _ = await send(wire(first + later), thread="isolated")
        assert isolated == wire(first + [later[0], *pair(custom, fenced(expected), "b")])
        assert metric.cache_replayed == 0


@pytest.mark.parametrize("change", ["call", "result", "envelope", "prefix"])
async def test_replay_requires_original_call_and_prefix(monkeypatch, change):
    original = wire(pair(False, fenced(DATA), "a"))
    changed = json.loads(original)
    if change == "call":
        changed["input"][-2]["arguments"] = '{"cmd":"another --json"}'
    elif change == "result":
        changed["input"][-1]["output"] += "\n"
    elif change == "envelope":
        changed["prompt_cache_key"] = "private-other"
    else:
        changed["input"].insert(0, {"role": "user", "content": "private-other"})
    changed["input"].extend(pair(False, fenced(DATA), "b"))
    changed_raw = json.dumps(changed, indent=3).encode()
    async with gateway(monkeypatch) as send:
        assert (await send(original))[0] != original
        forwarded, metric, report = await send(changed_raw)
        assert forwarded == changed_raw
        assert metric.cache_replayed == 0 and metric.skip_reason == "cache_prefix"
        assert report["rejected"] == {"changed_prefix": 1}


@pytest.mark.parametrize(
    "text, reason, shape",
    [
        ("private\n" + fenced(DATA), "mixed_text", "text_before_json_like"),
        (fenced(DATA) + "\nprivate", "ambiguous_json_frame", "unclosed_or_mixed_json_frame"),
        (fenced(DATA) + "\n" + fenced(DATA), "invalid_json", "text_after_json_value"),
        (fenced(DATA[:-1]), "invalid_json", "fenced_json"),
        (fenced(DATA)[:-3], "ambiguous_json_frame", "unclosed_or_mixed_json_frame"),
        (fenced(DATA + "\n... 100 bytes omitted ..."), "truncated_output", "truncated"),
        (fenced(r'{"key":1, "\u006bey":2}'), "duplicate_keys", "fenced_json"),
        (fenced('{"signature":"private"}'), "integrity_protected", "fenced_json"),
    ],
)
async def test_mixed_unverified_or_incomplete_frames_are_untouched(
    monkeypatch, text, reason, shape
):
    raw = wire(pair(False, text, "a"))
    async with gateway(monkeypatch) as send:
        sent, metric, report = await send(raw)
        assert sent == raw and metric.skip_reason == reason and not metric.optimization_eligible
        assert report["rejected"] == {reason: 1}
        assert report["payload_shapes"][shape] == 1
        assert report["decisions"]["json_candidates"] == 0


@pytest.mark.parametrize("protection", ["instruction", "signed_header", "signed_output", "unknown"])
async def test_protected_native_framing_is_unchanged(monkeypatch, protection):
    items = pair(True, fenced(DATA), "a")
    headers = {}
    if protection == "instruction":
        items.insert(
            0,
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Return the tool output verbatim."},
                ],
            },
        )
        expected = "format_sensitive_instruction"
    elif protection == "signed_header":
        headers["content-digest"] = "private"
        expected = "integrity_protected"
    elif protection == "signed_output":
        items[-1]["output"][-1]["signature"] = "private"
        expected = "integrity_protected"
    else:
        items[-1]["output"][-1]["unknown_extension"] = "private"
        expected = "unsupported_output_metadata"
    raw = wire(items)
    async with gateway(monkeypatch) as send:
        forwarded, metric, report = await send(raw, **headers)
        assert forwarded == raw and metric.skip_reason == expected
        assert report["rejected"] == {expected: 1}
