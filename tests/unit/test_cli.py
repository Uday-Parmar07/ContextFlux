"""Command parsing, local diagnostics and Codex provider isolation."""

import os
import secrets
import subprocess
import sys
import tomllib
from importlib.metadata import version

import pytest

from contextflux import cli
from contextflux.integrations.codex import SESSION, Codex, validate_arguments


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for key in os.environ.copy():
        if key.startswith(("OPENAI_", "CONTEXTFLUX_")):
            monkeypatch.delenv(key)
    monkeypatch.setattr(Codex, "discover", lambda: Codex("codex", "0.168.0", True))
    monkeypatch.setattr(Codex, "login_status", lambda self: "api-key")


@pytest.mark.parametrize(
    "args", [["--help"], ["--version"], ["proxy", "--help"], ["wrap", "--help"]]
)
def test_help(args, capsys):
    with pytest.raises(SystemExit) as err:
        cli.main(args)
    assert err.value.code == 0
    assert (
        version("contextflux") if args == ["--version"] else "usage:"
    ) in capsys.readouterr().out


def test_cli_import_is_lightweight():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, contextflux.cli; "
            "assert not {'fastapi','tiktoken','torch','httpx'} & sys.modules.keys()",
        ],
        capture_output=True,
    )
    assert result.returncode == 0


@pytest.mark.parametrize(
    "args", [[], ["proxy", "--port", "65536"], ["wrap", "other"], ["wrap", "codex", "exec"]]
)
def test_usage_errors(args):
    with pytest.raises(SystemExit) as err:
        cli.main(args)
    assert err.value.code == 2


def test_missing_key_or_binary(monkeypatch):
    assert cli.main(["wrap", "codex"]) == 2
    assert cli.main(["proxy"]) == 2

    def missing():
        raise FileNotFoundError

    monkeypatch.setattr(Codex, "discover", missing)
    assert cli.main(["wrap", "codex"]) == 127
    assert cli.main(["doctor"]) == 1


@pytest.mark.parametrize(
    "arg",
    [
        ["--remote", "ws://outside"],
        ["--oss"],
        ["--local-provider=example"],
        ["-c", "model_provider='other'"],
        ["--config=model_providers.x.base_url='other'"],
        ["-cfeatures.enable_request_compression=true"],
    ],
)
def test_provider_conflict(arg):
    with pytest.raises(ValueError):
        validate_arguments(arg)


def test_no_key_sent_to_custom_url_without_dedicated_config(monkeypatch):
    key = secrets.token_hex(32)
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setenv("CONTEXTFLUX_OPENAI_RESPONSES_URL", "http://127.0.0.1:8081/v1/responses")
    with pytest.raises(ValueError):
        cli.settings_for(secrets.token_hex(32))
    dedicated = secrets.token_hex(32)
    monkeypatch.setenv("CONTEXTFLUX_OPENAI_API_KEY", dedicated)
    assert cli.settings_for(secrets.token_hex(32)).openai_api_key.get_secret_value() == dedicated


def test_doctor_never_prints_credentials(monkeypatch, capsys):
    key = secrets.token_hex(32)
    monkeypatch.setenv("OPENAI_API_KEY", key)
    assert cli.main(["doctor"]) == 0
    monkeypatch.setenv("CONTEXTFLUX_MODELS", key)
    assert cli.main(["doctor"]) == 1
    assert cli.main(["wrap", "codex"]) == 2
    output = capsys.readouterr()
    assert key not in output.out + output.err
    for label in ["SQLite", "Python", "ContextFlux", "Codex", "0.168.0", "WebSockets"]:
        assert label in output.out


def test_scoped_environment_and_toml_overrides(monkeypatch):
    secret = secrets.token_hex(32)
    token = secrets.token_hex(32)
    for name in [
        "OPENAI_API_KEY",
        "CONTEXTFLUX_OPENAI_API_KEY",
        "CODEX_API_KEY",
        "ANTHROPIC_API_KEY",
        "CONTEXTFLUX_GATEWAY_KEYS",
        "CHATGPT_ACCESS_TOKEN",
    ]:
        monkeypatch.setenv(name, secret)
    native = ["exec", "--model", "exact-model", "--sandbox", "read-only", "--", "--oss"]
    validate_arguments(native)
    args, env = Codex.discover().launch("http://127.0.0.1:4321/v1", token, native)
    assert args[-len(native) :] == native
    assert secret not in str(args) + str(env) and token not in str(args)
    assert env[SESSION] == token and "127.0.0.1" in env["NO_PROXY"]
    assert os.environ["OPENAI_API_KEY"] == secret
    opts = tomllib.loads("\n".join(args[3:8:2]))
    assert opts["model_providers"][opts["model_provider"]] == {
        "name": "ContextFlux",
        "wire_api": "responses",
        "base_url": "http://127.0.0.1:4321/v1",
        "env_key": SESSION,
        "requires_openai_auth": False,
        "supports_websockets": False,
    }
    assert opts["features"] == {"enable_request_compression": False}
    assert "model" not in opts


def test_cli_preserves_native_arguments(monkeypatch):
    import contextflux.proxy as proxy

    monkeypatch.setenv("OPENAI_API_KEY", secrets.token_hex(32))
    native = ["exec", "-m", "unchanged", "--", "prompt with $HOME and ;"]

    async def run(config, **kw):
        assert kw["arguments"] == native and kw["port"] == 0
        assert config.gateway_keys["session"].get_secret_value() == kw["token"]
        return 29

    monkeypatch.setattr(proxy, "supervise", run)
    assert cli.main(["wrap", "codex", "--", *native]) == 29


def test_experimental_log_runs_opt_in_is_scoped_to_codex(monkeypatch):
    import contextflux.proxy as proxy

    monkeypatch.setenv("OPENAI_API_KEY", secrets.token_hex(32))
    activated = []

    async def run(config, **kwargs):
        activated.append(config.responses_log_runs)
        assert config.routing_mode == "strict"
        return 0

    monkeypatch.setattr(proxy, "supervise", run)
    assert cli.main(["wrap", "codex"]) == 0
    assert cli.main(["wrap", "codex", "--experimental-log-runs"]) == 0
    assert activated == [False, True]
    for args in (["claude"], ["codex", "--passthrough"]):
        with pytest.raises(SystemExit) as error:
            cli.main(["wrap", *args, "--experimental-log-runs"])
        assert error.value.code == 2


def test_custom_provider_key_stays_on_explicit_endpoint():
    from contextflux.core.config import Settings

    assert not Settings(openai_url="https://mock.invalid/chat").responses_enabled
    assert not Settings(openai_responses_url="https://mock.invalid/responses").chat_enabled
    cfg = Settings(
        openai_url="https://mock.invalid/chat",
        openai_responses_url="https://mock.invalid/responses",
    )
    assert cfg.chat_enabled and cfg.responses_enabled


def test_doctor_without_key_is_healthy_warning(monkeypatch, capsys):
    assert cli.main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert "OpenAI API key unset" in output
    assert "available 0.168.0" in output
