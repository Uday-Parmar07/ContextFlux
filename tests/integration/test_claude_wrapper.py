"""Offline foreground Claude CLI, startup conflict and process lifecycle checks."""

import asyncio
import json
import os
import secrets
import signal
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from contextflux import cli, proxy
from contextflux.core.config import Settings
from contextflux.integrations import claude
from contextflux.metrics.session import SessionStats

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX foreground signals")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith(("CLAUDE", "ANTHROPIC_", "CONTEXTFLUX_", "OPENAI_", "GEMINI_")):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_MODEL", "unchanged")
    monkeypatch.setattr(claude, "_MANAGED", tmp_path / "managed")
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".git").mkdir()
    script = tmp_path / "claude"
    script.write_text(
        f"#!{sys.executable}\n"
        + r"""
import os,sys,json,signal,urllib.request
from pathlib import Path
e=os.environ
assert not {"ANTHROPIC_API_KEY","OPENAI_API_KEY","CONTEXTFLUX_ANTHROPIC_API_KEY"}.intersection(e)
assert e["ANTHROPIC_MODEL"]=="unchanged"
if sys.argv[1:]==["--version"]:
    print(e.get("FAKE_VERSION","2.1.356 (Claude Code)"))
    sys.exit()
if sys.argv[1:]==["auth","status","--json"]:
    print(e.get("FAKE_STATUS",json.dumps({"loggedIn":True,"authMethod":"claude.ai",
          "apiProvider":"firstParty","email":"private-account"})))
    sys.exit()
url=e["ANTHROPIC_BASE_URL"]
assert url.startswith("http://127.0.0.1:") and url.rsplit(":",1)[1].isdigit()
header,token=e["ANTHROPIC_CUSTOM_HEADERS"].split(": ")
assert header=="x-contextflux-session" and len(token)>30 and token not in str(sys.argv)
if e.get("FAKE_PAUSE"):
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig, lambda s,f:sys.exit(40+s))
    Path("ready").touch()
    signal.pause()
if e.get("FAKE_TCP"):
    body={"model":"unchanged","messages":[{"role":"user","content":"synthetic"}],"max_tokens":4}
    request=urllib.request.Request(url+"/v1/messages?beta=true",data=json.dumps(body).encode(),
        headers={header:token,
        "Authorization":"Bearer "+e.get("ANTHROPIC_AUTH_TOKEN","native-token"),
        "anthropic-beta":"oauth-fixture","anthropic-version":"2023-06-01",
        "content-type":"application/json"})
    with urllib.request.urlopen(request,timeout=3) as r:
        assert json.load(r)["type"]=="message"
if sys.argv[1:]:
    assert sys.argv[1:]==["-p","--model","unchanged","$(echo untouched)"]
print("foreground", "api" if e.get("ANTHROPIC_AUTH_TOKEN") else "subscription")
sys.exit(37)
"""
    )
    script.chmod(0o700)


@pytest.fixture
def simulated(monkeypatch):
    state = {}

    @asynccontextmanager
    async def serve(config, port, **opts):
        assert opts["private"] and opts["claude"] and port == 0
        assert config.routing_mode == "strict"
        assert config.responses_optimize is state.get("optimize", False)
        assert bool(config.anthropic_api_key) != opts["subscription"]
        state["token"] = config.gateway_keys["session"].get_secret_value()
        task = asyncio.create_task(asyncio.Event().wait())
        state["task"] = task
        try:
            yield proxy.Listener("http://127.0.0.1:1234/v1", task)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    monkeypatch.setattr(proxy, "serve", serve)
    return state


@pytest.mark.parametrize("mode", ["subscription", "api-key", None])
@pytest.mark.parametrize("native", [[], ["--", "-p", "--model", "unchanged", "$(echo untouched)"]])
def test_foreground_wrapper(mode, native, monkeypatch, capfd, simulated):
    key = secrets.token_hex(32)
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setenv("CONTEXTFLUX_ROUTING_MODE", "shadow")
    settings = Path(".claude/settings.json")
    original = '{"permissions":{"deny":["Write"]}}'
    settings.write_text(original)
    args = ["wrap", "claude"] + (["--auth", mode] if mode else []) + native
    assert cli.main(args) == 37 and simulated["task"].done()
    out, err = capfd.readouterr()
    assert ("foreground api" if mode == "api-key" else "foreground subscription") in out
    assert not any(secret in out + err for secret in (key, simulated["token"], "private-account"))
    assert settings.read_text() == original and "ANTHROPIC_BASE_URL" not in os.environ
    assert os.environ["ANTHROPIC_API_KEY"] == key


def test_claude_optimizer_is_explicit_and_conflict_checked(monkeypatch, simulated, capsys):
    simulated["optimize"] = True
    assert cli.main(["wrap", "claude", "--auth", "subscription", "--optimize"]) == 37
    assert simulated["task"].done()
    simulated.clear()
    with pytest.raises(SystemExit) as error:
        cli.main(["wrap", "claude", "--auth", "subscription", "--optimize", "--passthrough"])
    assert error.value.code == 2
    assert not simulated and "conflicts" in capsys.readouterr().err


def test_doctor_is_local_and_sanitized(capsys, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "private-key")
    assert cli.main(["doctor", "--provider", "claude"]) == 0
    output = capsys.readouterr().out
    assert "2.1.356" in output and "subscription" in output and "private" not in output
    assert "passthrough is default" in output
    assert "experimental JSON tool-result optimization is optional" in output


@pytest.mark.parametrize(
    "status",
    [
        "invalid-private",
        '{"loggedIn":false}',
        '{"loggedIn":true,"authMethod":"api_key"}',
        '{"loggedIn":true,"authMethod":"third_party"}',
        '{"loggedIn":true,"authMethod":"oauth_token"}',
        '{"loggedIn":true,"authMethod":"claude.ai","apiProvider":"bedrock"}',
    ],
)
def test_no_paid_fallback(status, monkeypatch, capsys, simulated):
    monkeypatch.setenv("FAKE_STATUS", status)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "private-key")
    assert cli.main(["wrap", "claude"]) == 2
    assert not simulated and "private" not in capsys.readouterr().err


def test_missing_cli_key_and_version(monkeypatch):
    assert cli.main(["wrap", "claude", "--auth", "api-key"]) == 2
    monkeypatch.setenv("FAKE_VERSION", "bad")
    assert cli.main(["wrap", "claude"]) == 2
    Path("claude").unlink()
    assert cli.main(["wrap", "claude"]) == 127


@pytest.mark.parametrize(
    "name",
    [
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_CUSTOM_HEADERS",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CONTEXTFLUX_ANTHROPIC_URL",
    ],
)
def test_reject_conflicting_environment(name, monkeypatch, capsys, simulated):
    monkeypatch.setenv(name, "https://private.invalid")
    assert cli.main(["wrap", "claude"]) == 2 and not simulated
    assert "private.invalid" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "data",
    [
        '{"apiKeyHelper":"private"}',
        '{"customHeadersHelper":"private"}',
        '{"env":{"ANTHROPIC_BASE_URL":"private"}}',
        '{"env":{"ANTHROPIC_API_KEY":"private"}}',
        '{"env":{},"env":{}}',
        "private",
    ],
)
def test_reject_settings(data, simulated, capsys):
    path = Path(".claude/settings.local.json")
    path.write_text(data)
    assert cli.main(["wrap", "claude"]) == 2 and not simulated
    assert path.read_text() == data and "private" not in capsys.readouterr().err


def test_no_managed_overrides(simulated):
    claude._MANAGED.mkdir()
    (claude._MANAGED / "managed-settings.json").write_text("{}")
    assert cli.main(["wrap", "claude"]) == 2 and not simulated


@pytest.mark.parametrize(
    "arg",
    [
        "--bg",
        "--settings={}",
        "--setting-sources",
        "--remote",
        "--fallback-model",
        "--debug-file",
        "--bare",
        "agents",
        "attach",
        "auth",
        "--worktree",
    ],
)
def test_unsupported_invocations(arg, simulated):
    assert cli.main(["wrap", "claude", "--", arg]) == 2 and not simulated


@pytest.mark.anyio
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, None])
async def test_child_signals_and_cancellation(sig, simulated, monkeypatch):
    monkeypatch.setenv("FAKE_PAUSE", "1")
    token = secrets.token_hex(32)
    config = Settings(gateway_keys={"session": token}, responses_optimize=False)
    old = signal.getsignal(signal.SIGTERM)
    task = asyncio.create_task(
        proxy.supervise(config, integration=claude.Claude.discover(), token=token)
    )
    async with asyncio.timeout(5):
        while not Path("ready").exists():
            await asyncio.sleep(0.01)
        if sig:
            signal.raise_signal(sig)
            assert await task == 40 + sig
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert simulated["task"].done() and old == signal.getsignal(signal.SIGTERM)


@pytest.mark.parametrize("subscription", [True, False])
def test_real_loopback_fake_claude(subscription, monkeypatch, capsys):
    import socket

    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("Sandbox disallows TCP listeners")
    monkeypatch.setenv("FAKE_TCP", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "mock-key")
    monkeypatch.setenv("CONTEXTFLUX_SESSION_SUMMARY", "1")
    create = proxy.create_app
    seen = []

    def upstream(req):
        assert req.url.host == "api.anthropic.com"
        if subscription:
            assert req.headers["authorization"] == "Bearer native-token"
        else:
            assert req.headers["x-api-key"] == "mock-key"
        seen.append(True)
        return httpx.Response(200, json={"type": "message", "content": []})

    monkeypatch.setattr(
        proxy,
        "create_app",
        lambda *a, **kw: create(*a, **kw, transport=httpx.MockTransport(upstream)),
    )
    mode = "subscription" if subscription else "api-key"
    assert cli.main(["wrap", "claude", "--auth", mode, "--diagnostics"]) == 37
    err = capsys.readouterr().err
    assert seen == [True] and "contextflux.claude.http" in err and "1 completed" in err


def test_diagnostics_jsonl_is_private_and_does_not_use_terminal(tmp_path, monkeypatch, capsys):
    import socket
    import stat

    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("Sandbox disallows TCP listeners")
    monkeypatch.setenv("FAKE_TCP", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "mock-key")
    output = tmp_path / "claude-events.jsonl"
    create = proxy.create_app
    monkeypatch.setattr(
        proxy,
        "create_app",
        lambda *a, **kw: create(
            *a,
            **kw,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={"type": "message", "content": []})
            ),
        ),
    )
    assert (
        cli.main(
            [
                "wrap",
                "claude",
                "--auth",
                "subscription",
                "--optimize",
                "--diagnostics-file",
                str(output),
            ]
        )
        == 37
    )
    stdout, stderr = capsys.readouterr()
    assert "contextflux.claude.http" not in stdout + stderr
    event = json.loads(output.read_text().splitlines()[0])
    assert event["event"] == "contextflux.claude.http"
    assert event["optimization_diagnostics"]["continuation"] == "unrecognized_continuation"
    assert event["request_class"] == "unhinted"
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert "synthetic" not in output.read_text() and "native-token" not in output.read_text()


def test_diagnostics_file_refuses_symlink(tmp_path):
    from contextflux.proxy import ProxyError, _open_diagnostics

    target = tmp_path / "target.jsonl"
    target.write_text("private-existing-content\n")
    link = tmp_path / "events.jsonl"
    link.symlink_to(target)
    with pytest.raises(ProxyError, match="safely open"):
        _open_diagnostics(str(link))
    assert target.read_text() == "private-existing-content\n"


def test_old_statistics_still_readable():
    old = {"session_id": "a" * 32, "auth_mode": "subscription", "usage": {"input_tokens": 21}}
    stats = SessionStats.model_validate_json(json.dumps(old))
    assert stats.integration == "codex" and stats.usage.input_tokens == 21
