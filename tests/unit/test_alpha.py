"""Wrapper preferences and release security checks."""

import os

import pytest
from starlette.datastructures import Headers

from contextflux import cli, preferences, proxy
from contextflux.gateway.middleware import read_body
from contextflux.integrations.codex import Codex
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.metrics.session import SessionStats
from contextflux.metrics.storage import StatsError, read_sessions, save_session
from contextflux.providers.base import GatewayError


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("CONTEXTFLUX_", "OPENAI_")):
            monkeypatch.delenv(key)


def test_first_run_offline_and_wrapper_only(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.toml").write_text('stats = "on"')
    monkeypatch.setattr(Codex, "discover", lambda: pytest.fail("unexpected native probe"))
    assert cli.main(["config", "show"]) == 0
    out = capsys.readouterr().out
    assert "stats = off" in out and "tokenizer-policy = strict" in out
    assert not preferences.location().exists()
    assert cli.main(["config", "set", "tokenizer-policy", "conservative-estimate"]) == 0
    assert cli.settings_for().tokenizer_policy == "strict"
    assert preferences.location().stat().st_mode & 0o777 == 0o600
    assert cli.main(["config", "reset", "tokenizer-policy"]) == 0
    assert preferences.effective() == preferences.DEFAULTS


def test_precedence_and_paid_auth_is_explicit(monkeypatch):
    monkeypatch.setattr(Codex, "discover", lambda: Codex("fake", "0.168.0", True))
    monkeypatch.setattr(Codex, "login_status", lambda self: "subscription")
    calls = []

    async def run(config, **kwargs):
        calls.append((config, kwargs))
        return 0

    monkeypatch.setattr(proxy, "supervise", run)
    for option, value in (
        ("auth", "subscription"),
        ("tokenizer-policy", "conservative-estimate"),
        ("routing-mode", "shadow"),
        ("stats", "on"),
        ("session-summary", "on"),
    ):
        assert cli.main(["config", "set", option, value]) == 0
    assert cli.main(["wrap", "codex"]) == 0
    cfg, kw = calls[-1]
    assert kw["integration"].subscription and kw["preferences"]["stats"] == "on"
    assert cfg.tokenizer_policy == "conservative-estimate" and cfg.routing_mode == "shadow"
    monkeypatch.setenv("CONTEXTFLUX_STATS", "0")
    monkeypatch.setenv("CONTEXTFLUX_TOKENIZER_POLICY", "strict")
    assert cli.main(["wrap", "codex"]) == 0
    assert calls[-1][0].tokenizer_policy == "strict"
    assert calls[-1][1]["preferences"]["stats"] == "off"
    assert (
        cli.main(
            [
                "wrap",
                "codex",
                "--routing-mode",
                "strict",
                "--tokenizer-policy",
                "conservative-estimate",
            ]
        )
        == 0
    )
    assert calls[-1][0].tokenizer_policy == "conservative-estimate"
    assert calls[-1][0].routing_mode == "strict"
    assert cli.main(["config", "set", "auth", "api-key"]) == 2
    monkeypatch.setattr(Codex, "login_status", lambda self: "api-key")
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    assert cli.main(["wrap", "codex"]) == 2 and len(calls) == 3


@pytest.mark.parametrize(
    "bad",
    [
        'key = "private-value"',
        'auth = "api-key"',
        "stats = true",
        "secret",
        "a" * 4097,
        'stats="on"\nstats="off"',
    ],
)
def test_malformed_configuration_is_private(bad, capsys):
    path = preferences.location()
    path.parent.mkdir()
    path.write_text(bad)
    assert cli.main(["config", "show"]) == 2
    assert cli.main(["wrap", "codex"]) == 2
    assert path.read_text() == bad
    out = capsys.readouterr()
    assert "private-value" not in out.out + out.err


def test_linked_config_refused(tmp_path):
    target = tmp_path / "other"
    target.write_text('stats="on"')
    path = preferences.location()
    path.parent.mkdir()
    path.symlink_to(target)
    assert cli.main(["config", "set", "stats", "off"]) == 2
    assert target.read_text() == 'stats="on"'


@pytest.mark.parametrize("link", ["hard", "symlink"])
def test_linked_stats_refused(tmp_path, monkeypatch, link):
    path = tmp_path / "stats"
    monkeypatch.setenv("CONTEXTFLUX_STATS_DB", str(path))
    save_session(SessionStats(auth_mode="subscription"))
    alias = tmp_path / "other"
    if link == "hard":
        alias.hardlink_to(path)
    else:
        alias.symlink_to(path)
    monkeypatch.setenv("CONTEXTFLUX_STATS_DB", str(alias))
    with pytest.raises(StatsError):
        read_sessions()
    with pytest.raises(StatsError):
        save_session(SessionStats(auth_mode="subscription"))


@pytest.mark.parametrize("cached", [False, True])
def test_vocabularies_checked_without_credentials(cached, monkeypatch, capsys):
    import tiktoken

    from contextflux.core import compatibility

    def unavailable(name):
        raise RuntimeError("private-value")

    monkeypatch.setattr(tiktoken, "get_encoding", unavailable)
    monkeypatch.setattr(compatibility, "locally_available", lambda name: cached)
    assert cli.main(["prepare-tokenizers"]) == int(not cached)
    output = capsys.readouterr()
    assert "private-value" not in output.err
    if cached:
        assert output.out.count("verified") == 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    "extra",
    [
        [(b"content-type", b"text/plain")],
        [(b"content-encoding", b"identity"), (b"content-encoding", b"gzip")],
        [(b"content-length", b"1")],
        [(b"content-length", b"2"), (b"transfer-encoding", b"chunked")],
    ],
)
async def test_reject_conflicting_body_metadata(extra):
    async def receive():
        return {"type": "http.request", "body": b"{}"}

    headers = Headers(raw=[(b"content-type", b"application/json"), *extra])
    with pytest.raises(GatewayError) as exc:
        await read_body(receive, headers, 100, GatewayMetrics())
    assert exc.value.status in (400, 415)
