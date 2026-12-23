"""Codex login probes, process overrides and paid-mode isolation."""

import os
import secrets
import subprocess
import tomllib
from dataclasses import replace

import pytest

from contextflux import cli, proxy
from contextflux.integrations.codex import SESSION, SESSION_HEADER, Codex

CODEX = Codex("codex", "0.168.0", True)


@pytest.fixture
def wrapped(monkeypatch):
    for name in list(os.environ):
        if name.startswith(("CONTEXTFLUX_", "OPENAI_", "CODEX_API_KEY")):
            monkeypatch.delenv(name)
    monkeypatch.setattr(Codex, "discover", lambda: CODEX)
    runs = []

    async def supervise(config, **options):
        runs.append((config, options))
        return 31

    monkeypatch.setattr(proxy, "supervise", supervise)
    return runs


def probe(monkeypatch, text, code=0):
    def run(args, **kwargs):
        assert args == ["codex", "login", "status"]
        assert kwargs["env"].get("CODEX_HOME") == os.getenv("CODEX_HOME")
        assert not {"OPENAI_API_KEY", "CODEX_API_KEY", SESSION} & kwargs["env"].keys()
        assert kwargs["stderr"] == subprocess.STDOUT
        return subprocess.CompletedProcess(args, code, text.encode())

    monkeypatch.setattr(subprocess, "run", run)


@pytest.mark.parametrize("mode", [[], ["--auth", "auto"], ["--auth=subscription"]])
@pytest.mark.parametrize("key", [False, True])
def test_subscription_overrides(wrapped, monkeypatch, mode, key):
    probe(monkeypatch, "Warning\nLogged in using ChatGPT\n")
    other = secrets.token_hex(32)
    if key:
        for name in ["OPENAI_API_KEY", "CONTEXTFLUX_OPENAI_API_KEY", "CODEX_API_KEY"]:
            monkeypatch.setenv(name, other)
        monkeypatch.setenv("CONTEXTFLUX_OPENAI_RESPONSES_URL", "https://other.invalid/responses")
    native = ["exec", "-m", "my-model", "--sandbox", "read-only", "--", "--auth"]
    assert cli.main(["wrap", "codex", *mode, "--", *native]) == 31
    ((config, kw),) = wrapped
    assert config.openai_api_key is None
    adapter = kw["integration"]
    assert adapter.subscription and kw["arguments"] == native
    cmd, env = adapter.launch("http://127.0.0.1:42/v1", kw["token"], native)
    assert env.get("CODEX_HOME") == os.getenv("CODEX_HOME")
    assert env[SESSION] == kw["token"] and env[SESSION] not in repr(cmd)
    assert other not in repr((cmd, env))
    assert cmd[1] == "--no-daemon" and cmd[10:] == native
    opts = tomllib.loads("\n".join(cmd[3:10:2]))
    assert set(opts) == {"model_providers", "model_provider", "features", "openai_base_url"}
    assert opts["openai_base_url"] == "http://127.0.0.1:42/v1"
    provider = opts["model_providers"][opts["model_provider"]]
    assert provider["env_http_headers"] == {SESSION_HEADER: SESSION}
    assert provider["requires_openai_auth"] and "env_key" not in provider
    assert not provider["supports_websockets"]
    assert provider["wire_api"] == "responses" and provider["base_url"] == "http://127.0.0.1:42/v1"


@pytest.mark.parametrize("mode", ["subscription", "auto"])
@pytest.mark.parametrize(
    "text,code",
    [
        ("Not logged in", 1),
        ("Logged in using ChatGPT", 1),
        ("unexpected", 0),
        ("Logged in using ChatGPT\nAPI key configured - hidden", 0),
        ("Logged in using workload identity", 0),
        ("Not logged in using ChatGPT", 0),
    ],
)
def test_no_fallback(wrapped, monkeypatch, mode, text, code, capsys):
    secret = secrets.token_hex(32)
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    probe(monkeypatch, text + "\n" + secret, code)
    assert cli.main(["wrap", "codex", "--auth", mode]) == 2 and not wrapped
    output = capsys.readouterr()
    assert "codex login" in output.err and secret not in output.out + output.err


def test_timeout_and_incompatible_version(wrapped, monkeypatch):
    def timeout(*a, **kw):
        raise subprocess.TimeoutExpired("codex", 10)

    monkeypatch.setattr(subprocess, "run", timeout)
    assert CODEX.login_status() == "unknown"
    assert cli.main(["wrap", "codex"]) == 2
    probe(monkeypatch, "Logged in using ChatGPT")
    for adapter in (replace(CODEX, version="0.169.0"), replace(CODEX, no_daemon=False)):
        monkeypatch.setattr(Codex, "discover", lambda adapter=adapter: adapter)
        assert cli.main(["wrap", "codex", "--auth", "subscription"]) == 2
    assert not wrapped


def test_api_selection_and_redaction(wrapped, monkeypatch, capsys):
    key = secrets.token_hex(32)
    probe(monkeypatch, "API key configured - " + key)
    assert cli.main(["wrap", "codex", "--auth", "subscription"]) == 2
    assert cli.main(["wrap", "codex", "--auth", "api-key"]) == 2
    monkeypatch.setenv("OPENAI_API_KEY", key)
    assert cli.main(["doctor"]) == 0
    assert cli.main(["wrap", "codex"]) == 31
    probe(monkeypatch, "Logged in using ChatGPT")
    assert cli.main(["wrap", "codex", "--auth", "api-key"]) == 31
    assert len(wrapped) == 2
    for config, kw in wrapped:
        assert not kw["integration"].subscription
        assert config.openai_api_key.get_secret_value() == key
    output = capsys.readouterr()
    assert "API mode" in output.err and key not in output.out + output.err


def test_doctor_subscription_without_key(wrapped, monkeypatch, capsys):
    probe(monkeypatch, "Logged in using ChatGPT\nsensitive@example.invalid")
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "Subscription authentication: available" in out and "API key unset" in out
    assert "sensitive" not in out and "SSE" in out and not wrapped


@pytest.mark.parametrize(
    "argument",
    [
        ["-c", "chatgpt_base_url='https://other.invalid'"],
        ["--config=openai_base_url='https://other.invalid'"],
        ["--enable", "enable_request_compression"],
        ["--config", '"model_providers".a.base_url="x"'],
    ],
)
def test_conflict(wrapped, argument):
    with pytest.raises(SystemExit):
        cli.main(["wrap", "codex", "--auth", "subscription", "--", *argument])
    assert not wrapped


@pytest.mark.parametrize("passthrough", [False, True])
def test_diagnostics_override_headroom_only_in_child(wrapped, monkeypatch, passthrough):
    probe(monkeypatch, "Logged in using ChatGPT")
    other = "http://127.0.0.1:8787/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", other)
    monkeypatch.setenv("HEADROOM_PROJECT", "private-project")
    monkeypatch.setenv("CONTEXTFLUX_OPENAI_RESPONSES_URL", other + "/responses")
    flags = ["--passthrough"] if passthrough else []
    native = ["exec", "-m", "gpt-6.3-astra", "-c", 'model_reasoning_effort="high"', "OK"]
    assert (
        cli.main(
            ["wrap", "codex", "--auth", "subscription", "--diagnostics", *flags, "--", *native]
        )
        == 31
    )
    ((cfg, kw),) = wrapped
    assert cfg.responses_optimize is not passthrough
    adapter = kw["integration"]
    assert adapter.diagnostics
    address = "http://127.0.0.1:2345/v1"
    cmd, env = adapter.launch(address, kw["token"], kw["arguments"])
    assert cmd[10:] == native
    assert "OPENAI_BASE_URL" not in env and "HEADROOM_PROJECT" not in env
    assert os.environ["OPENAI_BASE_URL"] == other
    assert os.environ["HEADROOM_PROJECT"] == "private-project"
    opts = tomllib.loads("\n".join(cmd[3:10:2]))
    provider = opts["model_providers"][opts["model_provider"]]
    assert opts["model_provider"] != "headroom"
    assert opts["openai_base_url"] == provider["base_url"] == address
    assert provider["request_max_retries"] == provider["stream_max_retries"] == 0
    assert kw["token"] not in str(cmd)


def test_subscription_diagnostic_flags_do_not_authorize_api_usage(wrapped, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", secrets.token_hex(32))
    probe(monkeypatch, "API key configured - hidden")
    for flag in ("--diagnostics", "--passthrough"):
        with pytest.raises(SystemExit):
            cli.main(["wrap", "codex", flag])
    assert not wrapped
