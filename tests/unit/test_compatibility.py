"""Model evidence, conservative gates, CLI policy selection and aggregate privacy."""

import json
import os
from importlib.metadata import version

import pytest

from contextflux import cli
from contextflux.core.compatibility import ProxyPolicy, TokenizerRegistry
from contextflux.core.config import Settings
from contextflux.core.tokenizer import HeuristicTokenizer, get_tokenizer
from contextflux.integrations.codex import Codex
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.metrics.session import SessionStats
from contextflux.metrics.storage import read_sessions, save_session
from contextflux.metrics.tokens import ProviderUsage
from contextflux.routing.registry import ModelMetadata, ModelRegistry


@pytest.mark.parametrize(
    "model,expected",
    [
        ("gpt-4o", "o200k_base"),
        ("gpt-4", "cl100k_base"),
        ("gpt-4o-2024-08-06", "o200k_base"),
        ("gpt-4o-invented", None),
        ("gpt-50-made-up", None),
        ("fixture-unknown", None),
    ],
)
def test_exact_names_only(model, expected):
    report = TokenizerRegistry(None).inspect(model)
    assert report.encoding == expected and report.installed_version == version("tiktoken")
    assert report.confidence == ("verified" if expected else "unsupported")


def test_operator_alias_is_scoped_and_unverified():
    meta = ModelMetadata(
        model_id="deployment",
        provider="openai",
        tokenizer_alias="gpt-4o",
        tokenizer_provenance="local operators",
        tokenizer_version=version("tiktoken"),
    )
    resolved = TokenizerRegistry(ModelRegistry([meta])).inspect("deployment")
    assert resolved.confidence == "configured" and resolved.encoding == "o200k_base"
    assert resolved.provenance == "local operators"
    assert TokenizerRegistry(None).inspect("deployment").encoding is None


@pytest.mark.parametrize(
    "config",
    [
        {"tokenizer_alias": "deployment", "tokenizer_provenance": "ops"},
        {"tokenizer_alias": "gpt-4o"},
        {"tokenizer_alias": "gpt-4o", "tokenizer_id": "cl100k_base", "tokenizer_provenance": "ops"},
        {"tokenizer_version": "any"},
        {"tokenizer_provenance": "source"},
    ],
)
def test_invalid_mapping(config):
    with pytest.raises(ValueError):
        ModelMetadata(model_id="deployment", provider="openai", **config)


@pytest.mark.parametrize(
    "settings",
    [
        {"tokenizer_version": "0.0.1"},
        {"tokenizer_id": "cl100k_base"},
        {"tokenizer_alias": "missing", "tokenizer_provenance": "ops"},
    ],
)
def test_version_or_conflict_fails_closed(settings):
    model = ModelMetadata(model_id="gpt-4o", provider="openai", **settings)
    assert isinstance(get_tokenizer("gpt-4o", registry=ModelRegistry([model])), HeuristicTokenizer)


@pytest.mark.parametrize(
    "after,removed,reason",
    [
        ((60, 60), 128, None),
        ((60, 68), 128, None),
        ((60, 69), 128, "below_threshold"),
        ((60, 60), 127, "below_threshold"),
        ((40, 60), 512, "estimator_disagreement"),
        ((40, 110), 512, "estimator_disagreement"),
        ((100, 100), 256, "below_threshold"),
    ],
)
def test_both_estimators_and_bytes(after, removed, reason):
    assert ProxyPolicy().rejection((100, 100), after, removed) == reason


@pytest.mark.parametrize(
    "config",
    [
        {"tokenizer_policy": "guess"},
        {"proxy_min_savings_tokens": 0},
        {"proxy_min_savings_bytes": 0},
        {"proxy_max_disagreement": 0.99},
    ],
)
def test_invalid_policy(config):
    with pytest.raises(ValueError):
        Settings(**config)


def test_cli_policy_and_offline_doctor(monkeypatch, capsys, tmp_path):
    from contextflux import proxy

    for key in list(os.environ):
        if key.startswith("CONTEXTFLUX_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(Codex, "discover", lambda: Codex("synthetic", "0.168.0", True))
    monkeypatch.setattr(Codex, "login_status", lambda self: "subscription")
    assert cli.main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert "Tokenizer policy: strict" in output and "gpt-4o verified" in output
    assert "byte heuristic only" in output
    monkeypatch.setenv("CONTEXTFLUX_TOKENIZER_POLICY", "conservative-estimate")
    assert cli.main(["doctor"]) == 0
    assert "prepare both" in capsys.readouterr().out

    async def check(config, **kwargs):
        assert config.tokenizer_policy == "strict" and kwargs["arguments"] == ["exec"]
        return 23

    monkeypatch.setattr(proxy, "supervise", check)
    assert cli.main(["wrap", "codex", "--tokenizer-policy", "strict", "--", "exec"]) == 23


def test_session_methods_cache_coverage_and_privacy(monkeypatch, tmp_path):
    path = tmp_path / "stats.db"
    monkeypatch.setenv("CONTEXTFLUX_STATS_DB", str(path))
    stats = SessionStats(auth_mode="subscription")
    for mode, usage, error in [
        ("verified", ProviderUsage(input_tokens=100, cached_input_tokens=90), None),
        ("proxy", ProviderUsage(input_tokens=10, cached_input_tokens=0), None),
        ("heuristic", ProviderUsage(input_tokens=70), None),
        ("heuristic", ProviderUsage(input_tokens=1, cached_input_tokens=4), "private-message"),
        ("heuristic", ProviderUsage(), "timeout"),
    ]:
        proxy = mode == "proxy"
        stats.record(
            GatewayMetrics(
                operation="responses",
                confidence=mode,
                calls=1,
                unknown_tokenizer=mode != "verified",
                original_estimated_input=200,
                optimized_estimated_input=150 if proxy else 200,
                estimate_basis="o200k_base" if mode == "verified" else "heuristic:utf8-bytes/4",
                proxy_counts={"o200k_base": (200, 150), "cl100k_base": (190, 145)} if proxy else {},
                original_bytes=500,
                optimized_bytes=400 if proxy else 500,
                http_status=502 if error else 200,
                error=error,
                usages=[usage],
            )
        )
    save_session(stats)
    report = read_sessions(last=True)[0].report()
    assert report["estimated_input_saved"] is report["original_estimated_input"] is None
    assert report["by_method"]["proxy:o200k_base"]["saved"] == 50
    assert report["by_method"]["proxy:cl100k_base"]["saved"] == 45
    assert report["verified_requests"] == 1 and report["unknown_tokenizer_requests"] == 4
    assert report["bytes_saved"] == 100 and report["cache_samples"] == 2
    assert report["non_cached_input_tokens"] == 20 and report["cached_input_ratio"] == 90 / 110
    assert report["failures"] == {"timeout": 1, "http_5xx": 1}
    assert report["usage_samples"]["input_tokens"] == 4
    assert (
        "private-message" not in json.dumps(report) and b"private-message" not in path.read_bytes()
    )
