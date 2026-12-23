"""Exercise real child processes with a simulated listener and optional TCP smoke tests."""

import asyncio
import json
import os
import secrets
import signal
import socket
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from contextflux import proxy
from contextflux.core.config import Settings
from contextflux.integrations.codex import Codex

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


@pytest.mark.skipif(
    os.getenv("CONTEXTFLUX_TEST_NATIVE") != "1", reason="Opt-in isolated native CLI smoke"
)
@pytest.mark.parametrize("subscription", [False, True])
async def test_native_codex_mock_provider(
    config, monkeypatch, tmp_path, byte_tokenizer, subscription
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
    adapter = Codex.discover()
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
        seen.append(True)
        message = {
            "id": "msg_mock",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "OK", "annotations": []}],
        }
        response = {
            "id": "resp_mock",
            "object": "response",
            "model": "mock-model",
            "status": "completed",
            "output": [message],
            "usage": {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
        }
        events = [
            {
                "type": "response.created",
                "response": response | {"status": "in_progress", "output": []},
            },
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": message | {"content": []},
            },
            {
                "type": "response.output_text.delta",
                "delta": "OK",
                "output_index": 0,
                "content_index": 0,
                "item_id": "msg_mock",
            },
            {"type": "response.output_item.done", "output_index": 0, "item": message},
            {"type": "response.completed", "response": response},
        ]
        wire = "".join(
            f"event: {e['type']}\ndata: {json.dumps(e | {'sequence_number': i})}\n\n"
            for i, e in enumerate(events)
        )
        return httpx.Response(200, content=wire, headers={"content-type": "text/event-stream"})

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
                    "Reply OK.",
                ],
            )
    except proxy.ProxyError as exc:
        if isinstance(exc.__cause__, PermissionError):
            pytest.skip("Sandbox disallows native Codex TCP smoke")
        raise
    assert code == 0 and seen
