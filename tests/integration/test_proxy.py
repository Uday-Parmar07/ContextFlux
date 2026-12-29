"""Exercise real child processes with a simulated listener and optional TCP smoke tests."""

import asyncio
import json
import os
import secrets
import shlex
import signal
import socket
import subprocess
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from benchmarks.terminal_log_runs import (
    ANSWERS,
    LOG_COMMAND,
    diagnostic_answer,
    diagnostic_evidence_preserved,
    native_case,
)
from benchmarks.terminal_log_runs import (
    fixtures as log_fixtures,
)

from contextflux import proxy
from contextflux.compressors.terminal_log_runs import expand_terminal_log_runs
from contextflux.core.compatibility import VOCABULARIES, TokenizerRegistry, locally_available
from contextflux.core.config import Settings
from contextflux.core.tool_outputs import describe, probe_tool_outputs
from contextflux.evaluation.context_workload import (
    EXEC_RESULT_HEADER,
    EXTRACTION_CLOSE,
    EXTRACTION_COMMAND,
    EXTRACTION_OPEN,
    EXTRACTION_RECORDS,
    EXTRACTION_STRESS_RECORDS,
    EXTRACTION_SWEEP_RECORDS,
    extraction_case,
)
from contextflux.evaluation.native import _execute
from contextflux.gateway.app import create_app
from contextflux.integrations.codex import Codex
from contextflux.metrics.gateway import ToolDiagnostics
from contextflux.providers.base import encode

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(os.name != "posix", reason="POSIX executable fixture"),
]
TOKEN = secrets.token_hex(32)
KEY = secrets.token_hex(32)


@pytest.fixture
def config():
    return Settings(gateway_keys={"session": TOKEN}, openai_api_key=KEY, models=[])


@pytest.fixture
def executable(tmp_path, monkeypatch):
    path = tmp_path / "codex"
    path.write_text(
        f"#!{sys.executable}\n"
        + r"""
import os, sys, signal, tomllib, json, urllib.request
from pathlib import Path
assert "OPENAI_API_KEY" not in os.environ
if sys.argv[1]=="--help":
    print("--config --no-daemon")
    sys.exit()
if sys.argv[1]=="--version":
    print("codex-cli 0.168.0")
    sys.exit()
if sys.argv[1:]==["login","status"]:
    print("Logged in using ChatGPT",file=sys.stderr)
    sys.exit()
assert Path(os.environ["CODEX_HOME"]).joinpath("config.toml").exists()
opts=tomllib.loads("\n".join(sys.argv[3:8:2]))
p=opts["model_providers"][opts["model_provider"]]
assert p["wire_api"]=="responses" and not p["supports_websockets"]
if p["requires_openai_auth"]:
    assert "env_key" not in p
    token=os.environ[p["env_http_headers"]["x-contextflux-session"]]
    headers={"x-contextflux-session":token, "authorization":"Bearer mock-native",
             "chatgpt-account-id":"mock-account"}
else:
    token=os.environ[p["env_key"]]
    headers={"authorization":"Bearer "+token}
assert token and token not in repr(sys.argv)
start=8
if p["requires_openai_auth"]:
    assert sys.argv[8]=="-c" and tomllib.loads(sys.argv[9])["openai_base_url"]==p["base_url"]
    start=10
mode=sys.argv[start]
if mode=="normal":
    assert sys.argv[start+1:]==["--model","chosen","$(echo untouched)"]
    print("native stdout",flush=True)
    print("native stderr",file=sys.stderr,flush=True)
    sys.exit(37)
if mode=="crash":
    os.kill(os.getpid(),signal.SIGTERM)
if mode=="tcp":
    request=urllib.request.Request(p["base_url"]+"/responses",
        data=json.dumps({"model":"chosen","input":"synthetic",
                         "stream":p["requires_openai_auth"]}).encode(),
        headers=headers|{"content-type":"application/json"})
    with urllib.request.urlopen(request,timeout=3) as r:
        if p["requires_openai_auth"]:
            assert b"response.completed" in r.read()
        else:
            assert json.load(r)["id"]=="resp_mock"
    sys.exit(0)
for sig in (signal.SIGTERM,signal.SIGINT):
    signal.signal(sig, lambda s,f: sys.exit(40+s))
Path(os.environ["READY_MARKER"]).touch()
signal.pause()
"""
    )
    path.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setenv("READY_MARKER", str(tmp_path / "ready"))
    existing = tmp_path / "native-codex-home"
    existing.mkdir()
    (existing / "config.toml").write_text(
        'approval_policy = "on-request"\nsandbox_mode = "read-only"\n'
    )
    (existing / "auth.json").write_text("opaque synthetic credential")
    monkeypatch.setenv("CODEX_HOME", str(existing))
    return Codex.discover()


@pytest.fixture
def simulated(monkeypatch):
    state = {}

    @asynccontextmanager
    async def serve(settings, port, *, private, subscription=False, diagnostics=False):
        state["subscription"] = subscription

        async def server():
            state["alive"] = True
            await asyncio.Event().wait()

        task = asyncio.create_task(server())
        state["task"] = task
        try:
            yield proxy.Listener("http://127.0.0.1:1234/v1", task)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            state["alive"] = False

    monkeypatch.setattr(proxy, "serve", serve)
    return state


@pytest.mark.parametrize("subscription", [False, True])
async def test_real_child_exit_and_streams(config, executable, simulated, capfd, subscription):
    if subscription:
        assert executable.login_status() == "subscription"
        executable = replace(executable, subscription=True)
        config = config.model_copy(update={"openai_api_key": None})
    code = await proxy.supervise(
        config,
        integration=executable,
        token=TOKEN,
        arguments=["normal", "--model", "chosen", "$(echo untouched)"],
    )
    out = capfd.readouterr()
    assert "native stdout" in out.out and "native stderr" in out.err
    assert KEY not in out.out + out.err and TOKEN not in out.out + out.err
    assert code == 37 and not simulated["alive"]
    assert simulated["subscription"] is subscription
    assert (Path(os.environ["CODEX_HOME"]) / "config.toml").read_text() == (
        'approval_policy = "on-request"\nsandbox_mode = "read-only"\n'
    )
    assert (Path(os.environ["CODEX_HOME"]) / "auth.json").read_text() == (
        "opaque synthetic credential"
    )


async def test_unexpected_child_exit(config, executable, simulated):
    code = await proxy.supervise(config, integration=executable, token=TOKEN, arguments=["crash"])
    assert code == 143 and not simulated["alive"]


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, None])
async def test_signal_or_server_failure(config, executable, simulated, sig):
    old = signal.getsignal(signal.SIGINT)
    running = asyncio.create_task(
        proxy.supervise(config, integration=executable, token=TOKEN, arguments=["wait"])
    )
    async with asyncio.timeout(5):
        while not Path(os.environ["READY_MARKER"]).exists():
            await asyncio.sleep(0.01)
        if sig is not None:
            signal.raise_signal(sig)
            assert await running == 40 + sig
        else:
            simulated["task"].cancel()
            with pytest.raises(proxy.ProxyError):
                await running
    assert signal.getsignal(signal.SIGINT) == old and not simulated["alive"]


async def test_port_failure(config, monkeypatch):
    def occupied(*args):
        raise OSError("occupied")

    monkeypatch.setattr(socket.socket, "bind", occupied)
    with pytest.raises(proxy.ProxyError, match="Cannot bind"):
        async with proxy.serve(config, 8000, private=False):
            pytest.fail("unavailable listener entered")


async def test_startup_failure_before_spawn(config, executable, monkeypatch):
    @asynccontextmanager
    async def failed(*args, **kwargs):
        raise proxy.ProxyError("startup")
        yield

    monkeypatch.setattr(proxy, "serve", failed)
    with pytest.raises(proxy.ProxyError, match="startup"):
        await proxy.supervise(config, integration=executable, token=TOKEN, arguments=["wait"])
    assert not Path(os.environ["READY_MARKER"]).exists()


@pytest.mark.parametrize("subscription", [False, True])
async def test_loopback_fake_codex(config, executable, monkeypatch, byte_tokenizer, subscription):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("Sandbox disallows TCP listeners")
    create = proxy.create_app
    if subscription:
        executable = replace(executable, subscription=True)
        config = config.model_copy(update={"openai_api_key": None})

    def upstream(req):
        if subscription:
            assert str(req.url) == "https://chatgpt.com/backend-api/codex/responses"
            assert req.headers["authorization"] == "Bearer mock-native"
            assert "x-contextflux-session" not in req.headers
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b'data: {"type":"response.completed","response":{}}\n\n',
            )
        assert req.headers["authorization"] == "Bearer " + KEY
        return httpx.Response(
            200, json={"object": "response", "id": "resp_mock", "model": "chosen", "output": []}
        )

    monkeypatch.setattr(
        proxy,
        "create_app",
        lambda *a, **kw: create(
            *a,
            **kw,
            transport=httpx.MockTransport(upstream),
            resolve=lambda *a, **k: byte_tokenizer,
        ),
    )
    assert (
        await proxy.supervise(config, integration=executable, token=TOKEN, arguments=["tcp"]) == 0
    )


@pytest.mark.parametrize("healthy", [True, False])
@pytest.mark.parametrize("diagnostics", [False, True])
@pytest.mark.parametrize(
    "report,persist", [(False, False), (True, True), (True, False), (False, True)]
)
async def test_uvicorn_lifespan_without_tcp(
    config, monkeypatch, healthy, diagnostics, capsys, report, persist, tmp_path
):
    """Use the real Uvicorn startup and shutdown with a simulated OS listener."""
    loop = asyncio.get_running_loop()
    events = []
    config = config.model_copy(update={"openai_api_key": None, "responses_optimize": False})
    create = proxy.create_app
    handler = None

    def limited(req):
        return httpx.Response(429, json={"error": {"type": "usage_limit_reached", "message": KEY}})

    def create_private(*args, **kw):
        nonlocal handler
        handler = create(*args, **kw, transport=httpx.MockTransport(limited))
        return handler

    class Listener:
        def close(self):
            events.append("close")

        async def wait_closed(self):
            pass

    async def listen(factory, *, sock, **kwargs):
        assert sock.fileno() >= 0
        events.append("listen")
        return Listener()

    def bind(sock, addr):
        assert addr == ("127.0.0.1", 0)
        events.append("bind")

    async def ready(self, url):
        assert events == ["bind", "listen"]
        assert url.endswith("/ready")
        response = await self.get_original(url)
        assert response.status_code == 200
        return response if healthy else httpx.Response(503)

    original = httpx.AsyncClient

    class Probe(original):
        get_original = original.get
        get = ready

        def __init__(self, *args, **kw):
            if "transport" not in kw:
                kw["transport"] = httpx.ASGITransport(app=handler)
            super().__init__(*args, **kw)

    monkeypatch.setattr(socket.socket, "bind", bind)
    monkeypatch.setattr(loop, "create_server", listen)
    monkeypatch.setattr(proxy, "create_app", create_private)
    db = tmp_path / "session.db"
    monkeypatch.setenv("CONTEXTFLUX_STATS_DB", str(db))
    monkeypatch.setenv("CONTEXTFLUX_STATS", str(int(persist)))
    monkeypatch.setenv("CONTEXTFLUX_SESSION_SUMMARY", str(int(report)))
    monkeypatch.setattr(httpx, "AsyncClient", Probe)
    if healthy:
        async with proxy.serve(
            config, 0, private=True, subscription=True, diagnostics=diagnostics
        ) as listener:
            assert not listener.task.done()
            async with original(transport=httpx.ASGITransport(app=handler)) as local:
                r = await local.post(
                    listener.base_url + "/responses",
                    headers={
                        "authorization": "Bearer " + KEY,
                        "x-contextflux-session": TOKEN,
                        "chatgpt-account-id": "test-account",
                    },
                    json={"input": "sensitive-input", "model": "private-model", "stream": True},
                )
                assert r.status_code == 429
            output = capsys.readouterr().err
            if diagnostics:
                event = json.loads(output)
                assert event["event"] == "contextflux.codex.http" and event["attempt"] == 1
                assert event["error"] == "usage_limit_reached" and event["passthrough"]
                assert event["status"] == event["upstream_status"] == 429
                for secret in (KEY, TOKEN, "test-account", "sensitive-input", "private-model"):
                    assert secret not in output
            else:
                assert not output
            assert not db.exists()
        summary = capsys.readouterr().err
        if report:
            assert "0 completed" in summary and "1 failed" in summary
        else:
            assert not summary
        if persist:
            from contextflux.metrics.storage import read_sessions

            (recorded,) = read_sessions()
            assert recorded.inference_requests == 1
            if report:
                assert recorded.session_id in summary
            if diagnostics:
                assert recorded.session_id == event["session_id"]
            assert recorded.duration_ms > 0 and recorded.report()["failed_requests"] == 1
            for secret in (KEY, TOKEN, "test-account", "sensitive-input", "private-model"):
                assert secret not in summary and secret.encode() not in db.read_bytes()
        else:
            assert not db.exists()
        assert listener.task.done()
    else:
        with pytest.raises(proxy.ProxyError, match="not ready"):
            async with proxy.serve(config, 0, private=True):
                pytest.fail("proxy not healthy")
        assert not db.exists()
    assert "close" in events


def _fixture_shell_call(body, command=EXTRACTION_COMMAND, *, direct=False, output_limit=16000):
    """Select an advertised shell route in the synthetic startup request."""
    additional = [
        tool
        for item in body["input"]
        if item.get("type") == "additional_tools"
        for tool in item["tools"]
    ]
    tool_definitions = body.get("tools", []) + additional
    call = {"id": "tool_mock", "call_id": "call_fixture", "status": "completed"}
    for tool in tool_definitions:
        if tool.get("type") == "function" and tool.get("name") in {"exec_command", "shell_command"}:
            name = tool["name"]
            arg = "cmd" if name == "exec_command" else "command"
            arguments = {arg: command}
            if output_limit is not None:
                arguments["max_output_tokens"] = output_limit
            return call | {
                "type": "function_call",
                "name": name,
                "arguments": json.dumps(arguments),
            }
    if direct:
        pytest.fail("The pinned native log fixture requires an advertised direct shell tool")
    for namespace in tool_definitions:
        if namespace.get("type") == "namespace" and namespace.get("name") == "functions":
            for tool in namespace.get("tools", []):
                if tool.get("type") == "custom" and tool.get("name") == "exec":
                    arguments = json.dumps({"cmd": command, "max_output_tokens": output_limit})
                    script = (
                        "// @exec: " + json.dumps({"max_output_tokens": output_limit}) + "\n"
                        f"const result = await tools.exec_command({arguments});\n"
                        "text(result.output);"
                    )
                    return call | {
                        "type": "custom_tool_call",
                        "name": "exec",
                        "namespace": "functions",
                        "input": script,
                    }
    pytest.fail("No supported native shell tool was advertised")


def test_smoke_selects_the_confirmed_code_mode_startup_tool():
    startup = {
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "functions",
                        "tools": [
                            {"type": "custom", "name": "exec"},
                        ],
                    }
                ],
            }
        ]
    }
    call = _fixture_shell_call(startup)
    assert call["type"] == "custom_tool_call" and call["namespace"] == "functions"
    assert json.dumps(EXTRACTION_COMMAND) in call["input"]
    assert "text(result.output)" in call["input"]


def _native_mock_response(message, turn):
    response = {
        "id": f"resp_mock_{turn}",
        "object": "response",
        "model": "mock-model",
        "status": "completed",
        "output": [message],
        "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
    }
    payload_field, event_type = {
        "function_call": ("arguments", "response.function_call_arguments.delta"),
        "custom_tool_call": ("input", "response.custom_tool_call_input.delta"),
        "message": ("content", "response.output_text.delta"),
    }[message["type"]]
    pending = message | {payload_field: [] if payload_field == "content" else ""}
    delta = {
        "type": event_type,
        "output_index": 0,
        "item_id": message["id"],
        "delta": message[payload_field]
        if payload_field != "content"
        else message["content"][0]["text"],
    }
    if payload_field == "content":
        delta["content_index"] = 0
    events = [
        {
            "type": "response.created",
            "response": response | {"status": "in_progress", "output": []},
        },
        {"type": "response.output_item.added", "output_index": 0, "item": pending},
        delta,
        {"type": "response.output_item.done", "output_index": 0, "item": message},
        {"type": "response.completed", "response": response},
    ]
    sse = "".join(
        f"event: {event['type']}\ndata: {json.dumps(event | {'sequence_number': i})}\n\n"
        for i, event in enumerate(events)
    )
    return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})


def _fixture_answer(answer, turn):
    return {
        "id": f"msg_mock_{turn}",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": answer, "annotations": []}],
    }


@pytest.mark.skipif(
    os.getenv("CONTEXTFLUX_TEST_NATIVE") != "1", reason="Opt-in isolated native CLI smoke"
)
@pytest.mark.parametrize(
    "subscription, tool_roundtrip",
    [(False, False), (True, False), (False, True)],
    ids=["api-style", "synthetic-subscription", "native-tool-result"],
)
async def test_native_codex_mock_provider(
    config, monkeypatch, tmp_path, byte_tokenizer, subscription, tool_roundtrip
):
    """Exercise an installed Codex with a temporary home and synthetic local SSE only."""
    for key in list(os.environ):
        if key not in {"PATH", "LANG", "TMPDIR", "SYSTEMROOT"}:
            monkeypatch.delenv(key)
    for name in ("HOME", "CODEX_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    adapter = Codex.discover()
    case = extraction_case(EXTRACTION_STRESS_RECORDS)
    if tool_roundtrip:
        if not adapter.compatible:
            pytest.skip("Native tool serialization fixture targets Codex 0.168.0")
        adapter = replace(adapter, diagnostics=True)
        config = config.model_copy(update={"responses_optimize": False})
        for path, text in case.snapshot:
            target = tmp_path / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
    if subscription:
        # Exercise the native HTTP transport without a login, keychain or auth file.
        # Supply inert stand-ins for the two headers normally supplied by ChatGPT.
        config = config.model_copy(update={"openai_api_key": None})
        adapter = replace(adapter, subscription=True)
        launch = Codex.launch

        def synthetic(self, base_url, token, arguments):
            cmd, env = launch(self, base_url, token, arguments)
            cmd[3] = cmd[3].replace(
                "env_http_headers={",
                'env_http_headers={authorization="MOCK_BEARER",chatgpt-account-id="MOCK_ACCOUNT",',
            )
            return cmd, env | {"MOCK_BEARER": "Bearer mock-native", "MOCK_ACCOUNT": "mock-account"}

        monkeypatch.setattr(Codex, "launch", synthetic)
    seen = []
    capture = []

    def upstream(req):
        if subscription:
            assert req.headers["authorization"] == "Bearer mock-native"
            assert req.headers["chatgpt-account-id"] == "mock-account"
            assert "x-contextflux-session" not in req.headers
            if req.method == "GET":
                return httpx.Response(200, json={"models": []})
            assert str(req.url) == "https://chatgpt.com/backend-api/codex/responses"
        else:
            assert req.headers["authorization"] == "Bearer " + KEY
        body = json.loads(req.content)
        assert body["stream"] and body["model"] == "mock-model"
        assert not tool_roundtrip or len(seen) < 2
        seen.append(True)
        answer = case.expected if tool_roundtrip else "OK"
        message = _fixture_answer(answer, len(seen))
        if tool_roundtrip and len(seen) == 1:
            message = _fixture_shell_call(body)
        elif tool_roundtrip:
            items = body["input"]
            (output,) = [
                item
                for item in items
                if item.get("type") in {"function_call_output", "custom_tool_call_output"}
                and item.get("call_id") == "call_fixture"
            ]
            diagnostic = ToolDiagnostics()
            describe(items, diagnostic)
            probe_tool_outputs(items, diagnostic)
            if output["type"] == "custom_tool_call_output":
                assert diagnostic.representations == {"text_items": 1}
                status, stdout = output["output"]
                assert status["text"].startswith("Script completed\n")
                captured_stdout = stdout["text"]
            else:
                assert isinstance(output["output"], str)
                captured_stdout = output["output"].split("\nOutput:\n", 1)[1]
            expected_stdout = case.turns[1][0].output.split("\nOutput:\n", 1)[1]
            same_content = captured_stdout.replace("\r\n", "\n") == expected_stdout
            if not same_content:
                # Codex may apply a model-specific history budget after the command succeeds.
                assert any(
                    x in diagnostic.truncation for x in ("warning", "omission", "line_count")
                )
            capture.append(
                {
                    "stdout_matches_after_newline_normalization": same_content,
                    "stdout_matches_bytes": captured_stdout == expected_stdout,
                    **diagnostic.model_dump(),
                }
            )

        return _native_mock_response(message, len(seen))

    create = proxy.create_app
    monkeypatch.setattr(
        proxy,
        "create_app",
        lambda *a, **kw: create(
            *a,
            **kw,
            transport=httpx.MockTransport(upstream),
            resolve=lambda *a, **k: byte_tokenizer,
        ),
    )
    try:
        async with asyncio.timeout(30):
            code = await proxy.supervise(
                config,
                integration=adapter,
                token=TOKEN,
                arguments=[
                    "--strict-config",
                    "exec",
                    "--ephemeral",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                    "--model",
                    "mock-model",
                    "-c",
                    "check_for_update_on_startup=false",
                    "-c",
                    "analytics.enabled=false",
                    "-c",
                    "feedback.enabled=false",
                    case.prompt if tool_roundtrip else "Reply OK.",
                ],
            )
    except proxy.ProxyError as exc:
        if isinstance(exc.__cause__, PermissionError):
            pytest.skip("Sandbox disallows native Codex TCP smoke")
        raise
    assert code == 0 and seen
    if tool_roundtrip:
        assert len(seen) == 2 and len(capture) == 1
        print(json.dumps({"native_tool_result": capture[0]}))


class _CaptureFixtureRequests:
    """Hold two synthetic ingress bodies in memory for independent wire assertions."""

    def __init__(self, app, bodies):
        self.app = app
        self.bodies = bodies

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/v1/responses":
            return await self.app(scope, receive, send)
        assert len(self.bodies) < 2
        body = bytearray()

        async def capture():
            event = await receive()
            if event["type"] == "http.request":
                body.extend(event.get("body", b""))
                if not event.get("more_body", False):
                    self.bodies.append(bytes(body))
            return event

        return await self.app(scope, capture, send)


def _fixture_result(body, call_id):
    (item,) = [
        item
        for item in json.loads(body)["input"]
        if item.get("call_id") == call_id
        and item.get("type") in {"function_call_output", "custom_tool_call_output"}
    ]
    value = item["output"]
    if isinstance(value, str):
        header, boundary, stdout = value.partition("\nOutput:\n")
        assert boundary, "Expected native execution metadata"
        return value, header + boundary, stdout, len(value.encode())
    status, payload = value
    assert status["text"].startswith("Script completed\n")
    return payload["text"], "", payload["text"], sum(len(block["text"].encode()) for block in value)


def _verify_fixture_wire(original, forwarded, stdout, case, metrics, encodings, call_id):
    """Compare captured ingress and dispatch without using the production minifier."""
    input_text, same_header, received, result_bytes = _fixture_result(original, call_id)
    output_text, _, forwarded_stdout, forwarded_result_bytes = _fixture_result(forwarded, call_id)
    diag = metrics.tool_diagnostics
    assert diag is not None and diag.detection_performed
    complete = received.encode() == stdout
    truncated = any(signal in diag.truncation for signal in ("warning", "omission", "line_count"))
    changed = original != forwarded
    if changed:
        assert complete and not truncated and metrics.strategies == ["json_minify"]
        ((_, source),) = case.snapshot
        compact = json.dumps(json.loads(source), separators=(",", ":"), ensure_ascii=False)
        expected_text = same_header + EXTRACTION_OPEN + compact + "\n" + EXTRACTION_CLOSE
        assert output_text == expected_text
        before_string = json.dumps(input_text, ensure_ascii=False).encode()
        after_string = json.dumps(expected_text, ensure_ascii=False).encode()
        assert original.count(before_string) == 1
        assert original.replace(before_string, after_string, 1) == forwarded
        assert metrics.optimization_eligible and len(forwarded) < len(original)
        assert diag.json_candidate_count == 1
    else:
        assert not metrics.strategies
    assert diag.received_tool_text_bytes == result_bytes
    assert metrics.original_bytes == len(original) and metrics.optimized_bytes == len(forwarded)
    estimates = {}
    for encoding in encodings:
        counts = [
            len(encoding.encode_ordinary(text))
            for text in (
                stdout.decode(),
                received,
                forwarded_stdout,
                original.decode(),
                forwarded.decode(),
            )
        ]
        if changed:
            assert counts[-1] < counts[-2]
        estimates[encoding.name] = dict(
            zip(
                (
                    "command_stdout",
                    "received_stdout",
                    "forwarded_stdout",
                    "original_request",
                    "forwarded_request",
                ),
                counts,
                strict=True,
            )
        )
    return {
        "command_stdout_bytes": len(stdout),
        "received_stdout_bytes": len(received.encode()),
        "received_tool_result_bytes": result_bytes,
        "forwarded_tool_result_bytes": forwarded_result_bytes,
        "original_request_bytes": len(original),
        "forwarded_request_bytes": len(forwarded),
        "bytes_saved": len(original) - len(forwarded),
        "stdout_matches_bytes": complete,
        "stdout_matches_after_newline_normalization": received.replace("\r\n", "\n").encode()
        == stdout,
        "native_truncation_marked": truncated,
        "recognized_envelopes": dict(diag.formats),
        "payload_completeness": dict(diag.payload_completeness),
        "truncation": dict(diag.truncation),
        "json_candidate_count": diag.json_candidate_count,
        "eligible": metrics.optimization_eligible,
        "skip_reason": metrics.skip_reason,
        "estimated_tokens": estimates,
        "wire_preserved": True,
    }


@pytest.fixture
def local_encodings():
    if not all(locally_available(name) for name in VOCABULARIES):
        pytest.skip("Both offline Tiktoken vocabularies are required")
    return TokenizerRegistry.proxies()


def _command_stdout(case, directory):
    stdout = _run_fixture_command(case, directory, EXTRACTION_COMMAND)
    ((_, source),) = case.snapshot
    assert stdout == (EXTRACTION_OPEN + source + EXTRACTION_CLOSE).encode()
    return stdout


def _run_fixture_command(case, directory, command):
    for path, text in case.snapshot:
        target = directory / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    argv = shlex.split(command)
    result = subprocess.run(
        [sys.executable, *argv[1:]],
        cwd=directory,
        capture_output=True,
        check=True,
        timeout=5,
    )
    assert result.stderr == b""
    assert len(result.stdout) == case.expected_stdout_bytes
    return result.stdout


@pytest.mark.parametrize("truncated", [False, True], ids=["complete", "marked-truncated"])
async def test_fixture_wire_controls_with_mock_ingress(
    config, tmp_path, local_encodings, truncated
):
    """Exercise the same verifier and real gateway when native TCP is unavailable."""
    case = extraction_case(EXTRACTION_STRESS_RECORDS if truncated else EXTRACTION_RECORDS)
    stdout = _command_stdout(case, tmp_path)
    _, body = case.bodies("mock-model", "medium")
    if truncated:
        body["input"][-1]["output"] = (
            EXEC_RESULT_HEADER
            + "Warning: truncated output (original token count: 7000)\n"
            + stdout[:2048].decode()
            + "\n... 24000 bytes omitted ...\n"
            + stdout[-64:].decode()
        )
    captured, observations = [], []

    def upstream(request):
        captured.append(request.content)
        return _native_mock_response(_fixture_answer(case.expected, 2), 2)

    app = create_app(
        config.model_copy(
            update={
                "responses_optimize": True,
                "tokenizer_policy": "conservative-estimate",
            }
        ),
        responses_only=True,
        diagnostics=True,
        observe=observations.append,
        transport=httpx.MockTransport(upstream),
    )
    raw = encode(body)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client,
    ):
        response = await client.post(
            "/v1/responses",
            content=raw,
            headers={"authorization": "Bearer " + TOKEN, "content-type": "application/json"},
        )
        assert response.status_code == 200
    (wire,), (metrics,) = captured, observations
    result = _verify_fixture_wire(
        raw,
        wire,
        stdout,
        case,
        metrics,
        local_encodings,
        body["input"][-1]["call_id"],
    )
    if truncated:
        assert not result["stdout_matches_bytes"] and result["native_truncation_marked"]
        assert result["skip_reason"] == "truncated_output" and result["bytes_saved"] == 0
    else:
        assert result["stdout_matches_bytes"] and not result["native_truncation_marked"]
        assert result["eligible"] is True and result["bytes_saved"] > 0


async def _native_fixture_roundtrip(
    adapter, config, case, directory, monkeypatch, *, call=_fixture_shell_call, expected_tools=None
):
    ingress, forwarded, observations = [], [], []

    def upstream(request):
        assert request.headers["authorization"] == "Bearer " + KEY
        body = json.loads(request.content)
        assert body["stream"] and body["model"] == "mock-model" and len(forwarded) < 2
        forwarded.append(request.content)
        message = call(body) if len(forwarded) == 1 else _fixture_answer(case.expected, 2)
        return _native_mock_response(message, len(forwarded))

    create = proxy.create_app

    def fixture_app(*args, **kwargs):
        kwargs.update(observe=observations.append, transport=httpx.MockTransport(upstream))
        app = create(*args, **kwargs)
        app.add_middleware(_CaptureFixtureRequests, bodies=ingress)
        return app

    trial = SimpleNamespace(
        model="mock-model", batch=SimpleNamespace(plan=SimpleNamespace(effort="medium")), case=case
    )
    with monkeypatch.context() as patch:
        patch.setattr(proxy, "create_app", fixture_app)
        try:
            async with proxy.serve(config, 0, private=True, diagnostics=True) as listener:
                async with asyncio.timeout(45):
                    answer, tools, failure = await _execute(
                        adapter, trial, listener, TOKEN, directory
                    )
        except proxy.ProxyError as exc:
            if isinstance(exc.__cause__, PermissionError):
                pytest.skip("Sandbox disallows native Codex TCP smoke")
            raise
    assert failure is None and case.correct(answer)
    if expected_tools is not None:
        assert tools == expected_tools
    assert len(ingress) == len(forwarded) == 2
    assert ingress[0] == forwarded[0]
    first, second = [m for m in observations if m.operation == "responses"]
    assert first.outcome == second.outcome == "completed"
    assert all(m.calls == 1 and m.retrieval_calls == m.retrieval_ms == 0 for m in (first, second))
    return ingress[1], forwarded[1], second


@pytest.fixture
def isolated_native_codex(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key not in {"PATH", "LANG", "TMPDIR", "SYSTEMROOT"}:
            monkeypatch.delenv(key)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    adapter = replace(Codex.discover(), diagnostics=True)
    if not adapter.compatible:
        pytest.skip("Native fixture roundtrips target Codex 0.168.0")
    return adapter


def _native_fixture_directory(tmp_path, monkeypatch, mode):
    root = tmp_path / mode
    home, directory = root / "home", root / "repository"
    home.mkdir(parents=True)
    directory.mkdir()
    (home / "config.toml").write_text(
        "check_for_update_on_startup = false\n"
        "[analytics]\nenabled = false\n"
        "[feedback]\nenabled = false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(home))
    return directory


@pytest.mark.skipif(
    os.getenv("CONTEXTFLUX_TEST_NATIVE") != "1", reason="Opt-in isolated native CLI smoke"
)
@pytest.mark.parametrize(
    "records",
    EXTRACTION_SWEEP_RECORDS,
    ids=["32", "64-positive", "96", "128", "256-negative"],
)
async def test_native_codex_fixture_size_sweep(
    config, tmp_path, monkeypatch, local_encodings, isolated_native_codex, records
):
    """Run both modes against real native serialization and a synthetic provider."""
    case = extraction_case(records)
    modes = {}
    order = (
        ("optimized", "passthrough")
        if EXTRACTION_SWEEP_RECORDS.index(records) % 2
        else ("passthrough", "optimized")
    )
    for mode in order:
        directory = _native_fixture_directory(tmp_path, monkeypatch, mode)
        stdout = _command_stdout(case, directory)
        settings = config.model_copy(
            update={
                "responses_optimize": mode == "optimized",
                "tokenizer_policy": "conservative-estimate",
            }
        )
        original, wire, metrics = await _native_fixture_roundtrip(
            isolated_native_codex, settings, case, directory, monkeypatch
        )
        modes[mode] = _verify_fixture_wire(
            original, wire, stdout, case, metrics, local_encodings, "call_fixture"
        )
    print(json.dumps({"native_fixture_size": records, "modes": modes}, sort_keys=True))
    baseline, changed = modes["passthrough"], modes["optimized"]
    assert baseline["bytes_saved"] == 0
    for field in ("command_stdout_bytes", "stdout_matches_bytes", "native_truncation_marked"):
        assert baseline[field] == changed[field]
    if records == EXTRACTION_RECORDS:
        assert baseline["stdout_matches_bytes"] and changed["stdout_matches_bytes"]
        assert changed["eligible"] is True and changed["bytes_saved"] > 0
    if records == EXTRACTION_STRESS_RECORDS:
        assert baseline["native_truncation_marked"] and changed["native_truncation_marked"]
        assert not changed["stdout_matches_bytes"]
        assert changed["skip_reason"] == "truncated_output" and changed["bytes_saved"] == 0


def _log_stdout(case, directory):
    stdout = _run_fixture_command(case, directory, LOG_COMMAND)
    ((_, fixture),) = case.snapshot
    assert stdout == fixture.encode()
    # Keep at least 2,000 bytes below the pinned unknown-model fallback policy.
    assert 4096 < len(stdout) < 8000
    return stdout


def _verify_log_wire(original, wire, stdout, name, metrics, encodings, *, enabled, truncated):
    """Recover the original wire bytes and grade diagnostic evidence independently."""
    before, header, received, received_bytes = _fixture_result(original, "call_fixture")
    after, sent_header, sent, sent_bytes = _fixture_result(wire, "call_fixture")
    diag = metrics.tool_diagnostics
    assert header and header == sent_header
    assert diag is not None and diag.detection_performed
    assert diag.representations == {"string": 1}
    assert diag.envelope_headers in ({"unified_exec": 1}, {"shell": 1})
    assert diag.received_tool_text_bytes == received_bytes
    assert metrics.original_bytes == len(original) and metrics.optimized_bytes == len(wire)
    assert metrics.calls == 1 and metrics.retrieval_calls == metrics.retrieval_ms == 0
    assert metrics.outcome == "completed"
    complete = received.encode() == stdout
    marked = any(flag in diag.truncation for flag in ("warning", "omission", "line_count"))
    assert complete == (not truncated) and marked == truncated
    optimized = enabled and not truncated
    assert metrics.strategies == (["terminal_log_runs"] if optimized else [])
    if truncated:
        assert diag.rejected["truncated_output"] == 1
        if enabled:
            assert metrics.skip_reason == "truncated_output"

    if not truncated:
        _, evidence, _, _ = log_fixtures()[name]
        assert diagnostic_evidence_preserved(sent, evidence)
        assert diagnostic_answer(name, sent) == ANSWERS[name]
    if optimized:
        assert len(wire) < len(original)
        assert metrics.optimization_eligible
        assert diag.decisions["log_run_candidates"] == 1
        assert expand_terminal_log_runs(sent).encode() == stdout
        before_wire = json.dumps(before, ensure_ascii=False).encode()
        after_wire = json.dumps(after, ensure_ascii=False).encode()
        assert wire.count(after_wire) == original.count(before_wire) == 1
        assert wire.replace(after_wire, before_wire, 1) == original
    else:
        assert wire == original
    estimates = {
        enc.name: len(enc.encode_ordinary(original.decode()))
        - len(enc.encode_ordinary(wire.decode()))
        for enc in encodings
    }
    assert all((value > 0 if optimized else value == 0) for value in estimates.values())
    return {
        "measurement": "isolated_mock_provider",
        "command_stdout_bytes": len(stdout),
        "received_stdout_bytes": len(received.encode()),
        "received_tool_result_bytes": received_bytes,
        "forwarded_tool_result_bytes": sent_bytes,
        "original_http_body_bytes": len(original),
        "forwarded_http_body_bytes": len(wire),
        "http_body_bytes_saved": len(original) - len(wire),
        "complete_stdout_seen": complete,
        "native_truncation_marked": marked,
        "recognized_envelope": dict(diag.envelope_headers),
        "optimization_eligible": metrics.optimization_eligible,
        "exact_expansion_verified": optimized,
        "diagnostic_oracle_match": True if complete else None,
        "original_wire_restored": True,
        "estimated_input_tokens_saved": estimates,
        "techniques": metrics.strategies,
        "skip_reason": metrics.skip_reason,
        "optimization_ms": round(metrics.compression_ms, 3),
        "retrieval_calls": metrics.retrieval_calls,
        "retrieval_ms": metrics.retrieval_ms,
    }


@pytest.mark.parametrize(
    "name, enabled, truncated",
    [
        ("linker_failure", False, False),
        ("linker_failure", True, False),
        ("test_failure", False, False),
        ("test_failure", True, False),
        ("linker_failure", True, True),
        ("linker_failure", False, True),
    ],
)
async def test_log_wire_controls_with_mock_ingress(
    config, tmp_path, local_encodings, name, enabled, truncated
):
    """Keep the native assertions exercised even without a TCP listener."""
    case = native_case(name)
    stdout = _log_stdout(case, tmp_path)
    _, body = case.bodies("mock-model", "medium")
    body["input"][-2]["call_id"] = body["input"][-1]["call_id"] = "call_fixture"
    if truncated:
        body["input"][-1]["output"] = (
            EXEC_RESULT_HEADER + stdout[:512].decode() + "\n[ …700 tokens truncated… ]\n"
        )
    ingress, observations = encode(body), []
    forwarded = []

    def upstream(request):
        forwarded.append(request.content)
        return _native_mock_response(_fixture_answer(case.expected, 2), 2)

    app = create_app(
        config.model_copy(
            update={
                "responses_optimize": enabled,
                "responses_log_runs": enabled,
                "tokenizer_policy": "conservative-estimate",
            }
        ),
        responses_only=True,
        diagnostics=True,
        observe=observations.append,
        transport=httpx.MockTransport(upstream),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client,
    ):
        response = await client.post(
            "/v1/responses",
            content=ingress,
            headers={"authorization": "Bearer " + TOKEN, "content-type": "application/json"},
        )
        assert response.status_code == 200
    (wire,), (metrics,) = forwarded, observations
    _verify_log_wire(
        ingress,
        wire,
        stdout,
        name,
        metrics,
        local_encodings,
        enabled=enabled,
        truncated=truncated,
    )


@pytest.mark.skipif(
    os.getenv("CONTEXTFLUX_TEST_NATIVE") != "1", reason="Opt-in isolated native CLI smoke"
)
@pytest.mark.parametrize(
    "name, truncated",
    [("linker_failure", False), ("test_failure", False), ("linker_failure", True)],
    ids=["build-positive", "test-positive", "native-truncation-negative"],
)
async def test_native_codex_terminal_log_runs(
    config, tmp_path, monkeypatch, local_encodings, isolated_native_codex, name, truncated
):
    """Exercise the unchanged read-only native tool path with a local mock provider."""
    case = native_case(name)
    modes = {}
    order = (True, False) if name == "test_failure" else (False, True)
    for enabled in order:
        mode = "optimized" if enabled else "passthrough"
        directory = _native_fixture_directory(tmp_path, monkeypatch, mode)
        stdout = _log_stdout(case, directory)
        settings = config.model_copy(
            update={
                "responses_optimize": enabled,
                "responses_log_runs": enabled,
                "tokenizer_policy": "conservative-estimate",
            }
        )
        original, wire, metrics = await _native_fixture_roundtrip(
            isolated_native_codex,
            settings,
            case,
            directory,
            monkeypatch,
            call=lambda body: _fixture_shell_call(
                body, LOG_COMMAND, direct=True, output_limit=64 if truncated else None
            ),
            expected_tools=1,
        )
        modes[mode] = _verify_log_wire(
            original,
            wire,
            stdout,
            name,
            metrics,
            local_encodings,
            enabled=enabled,
            truncated=truncated,
        ) | {"inferences": 2, "native_tool_calls": 1}
    print(
        json.dumps(
            {"case": name, "per_call_truncation_control": truncated, "modes": modes}, sort_keys=True
        )
    )
