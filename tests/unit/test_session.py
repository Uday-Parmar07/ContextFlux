"""Session arithmetic, privacy, pricing, SQLite lifecycle and CLI regression checks."""

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import Decimal

import pytest

from contextflux.cli import main
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.metrics.session import SessionStats
from contextflux.metrics.storage import StatsError, read_sessions, save_session
from contextflux.metrics.tokens import ProviderUsage
from contextflux.routing.registry import ModelMetadata


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "private" / "stats.db"
    monkeypatch.setenv("CONTEXTFLUX_STATS_DB", str(path))
    return path


def request(**fields):
    return GatewayMetrics(**({"http_status": 200, "operation": "responses", "calls": 1} | fields))


def test_session_weighted_savings_recovery_and_partial_coverage():
    session = SessionStats(auth_mode="subscription")
    session.record(request(operation="models", calls=0, provider_ms=1000))
    a = request(
        original_estimated_input=800,
        optimized_estimated_input=500,
        continuation_estimated_input=400,
        tool_overhead_estimate=25,
        retrieval_calls=1,
        retrieval_ms=3,
        provider_ms=20,
        compression_ms=4,
        strategies=["json_subset"],
        optimization_eligible=True,
        usages=[
            ProviderUsage(
                input_tokens=590,
                cached_input_tokens=310,
                cache_write_input_tokens=80,
                output_tokens=25,
                reasoning_tokens=4,
                total_tokens=615,
                codex_rollout_budget_units=2.5,
            )
        ],
    )
    assert a.estimated_input_saved == -100 and a.compression_ratio == -0.125
    session.record(a)
    session.record(
        request(
            original_estimated_input=200,
            optimized_estimated_input=200,
            skip_reason="missing_tokenizer",
            estimate_basis="heuristic:utf8-bytes/4",
            usages=[ProviderUsage(input_tokens=201, cached_input_tokens=0)],
            provider_ms=10,
            compression_ms=2,
        )
    )
    session.record(request(http_status=429, error="rate_limit_exceeded", provider_ms=6))
    result = session.report()
    assert result["inference_requests"] == 3 and result["discovery_requests"] == 1
    assert result["completed_requests"] == 2 and result["failed_requests"] == 1
    assert result["optimized_requests"] == 1 and result["unmodified_requests"] == 2
    assert result["estimated_requests"] == 2 and result["heuristic_requests"] == 1
    assert result["estimated_input_saved"] == -100 and result["compression_percentage"] == -10
    assert result["usage"]["input_tokens"] == 791 and result["usage"]["total_tokens"] == 615
    assert result["usage"]["cached_input_tokens"] == 310
    assert result["usage_samples"]["total_tokens"] == 1
    assert result["average_optimization_ms"] == 2 and result["average_upstream_ms"] == 12
    assert result["retrieval_ms"] == 3 and result["retrieval_calls"] == 1
    assert "usd" not in json.dumps(result) and "USD" not in session.summary()


def test_zero_and_unknown_totals():
    session = SessionStats(auth_mode="subscription")
    session.record(request(skip_reason="optimization_disabled"))
    assert session.report()["estimated_input_saved"] is None
    assert session.report()["usage"]["total_tokens"] is None
    assert "unavailable" in session.summary()
    session.record(request(original_estimated_input=0, optimized_estimated_input=0))
    assert session.report()["compression_percentage"] is None
    assert session.report()["estimated_input_saved"] == 0


def test_historical_prefix_replay_is_counted_as_nonfresh_decision():
    session = SessionStats(auth_mode="subscription", integration="claude")
    session.record(
        request(
            operation="messages",
            strategies=["anthropic_json_prefix_replay"],
            skip_reason="historical_prefix_replay",
        )
    )
    assert session.skip_counts == {"historical_prefix_replay": 1}
    assert session.optimized_requests == 1


@pytest.mark.parametrize(
    "mode,price,actual,cached,expected",
    [
        ("api-key", 2, "test", 0, Decimal("0.0001")),
        ("api-key", None, "test", 0, None),
        ("api-key", 2, "different", 0, None),
        ("api-key", 2, "test", 10, None),
        ("subscription", 2, "test", 0, None),
    ],
)
def test_configured_input_rate_only(mode, price, actual, cached, expected, db):
    stats = SessionStats(auth_mode=mode)
    metric = request(
        auth_mode=mode,
        requested_model="test",
        actual_model=actual,
        response_models=[actual],
        original_estimated_input=100,
        optimized_estimated_input=50,
        strategies=["json_minify"],
        usages=[
            ProviderUsage(
                input_tokens=50, output_tokens=10, total_tokens=60, cached_input_tokens=cached
            )
        ],
    )
    metric.price(
        ModelMetadata(provider="openai", model_id="test", input_usd_per_million_tokens=price)
    )
    stats.record(metric)
    save_session(stats)
    assert read_sessions(last=True)[0].estimated_input_savings_usd == expected


def test_first_run_read_only(db, capsys):
    assert main(["stats", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [] and not db.exists()
    assert main(["stats", "--last-session"]) == 0 and not db.exists()


def test_storage_and_cli_privacy(db, capsys):
    secret = "private-data-marker"
    first = SessionStats(auth_mode="api-key")
    save_session(first)
    last = SessionStats(auth_mode="subscription")
    m = request(
        requested_model=secret,
        actual_model=secret,
        estimate_basis=secret,
        reasons=[secret],
        skip_reason=secret,
        error=secret,
        usages=[ProviderUsage(input_tokens=33, codex_rollout_budget_units=1.25)],
    )
    last.record(m)
    save_session(last)
    assert main(["stats", "--last-session", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data == [last.report()]
    assert main(["stats", "--session", first.session_id]) == 0
    assert first.session_id in capsys.readouterr().out
    assert main(["stats"]) == 0
    out = capsys.readouterr().out
    assert first.session_id in out and last.session_id in out
    assert secret not in out and secret.encode() not in db.read_bytes()
    assert m.request_id.encode() not in db.read_bytes()
    assert main(["stats", "--session", "' OR 1=1"]) == 2
    assert main(["stats", "--session", "a" * 32]) == 1
    if os.name == "posix":
        assert db.stat().st_mode & 0o777 == 0o600


def test_simultaneous_initialization_and_distinct_sessions(db):
    sessions = [SessionStats(auth_mode="api-key") for _ in range(12)]
    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(save_session, sessions))
    assert {s.session_id for s in read_sessions()} == {s.session_id for s in sessions}
    with pytest.raises(StatsError):
        save_session(sessions[0])
    assert len(read_sessions()) == len(sessions)


@pytest.mark.parametrize("damage", ["file", "version", "row", "other", "unsafe_key"])
def test_corruption_and_schema_guard(db, damage, capsys):
    save_session(SessionStats(auth_mode="api-key"))
    with closing(sqlite3.connect(db)) as connection, connection:
        if damage == "version":
            connection.execute("PRAGMA user_version=99")
        elif damage == "other":
            connection.execute("PRAGMA application_id=13")
        elif damage == "row":
            connection.execute("UPDATE sessions SET totals='private-marker'")
        elif damage == "unsafe_key":
            data = SessionStats(auth_mode="api-key").model_dump()
            data["session_id"] = connection.execute("SELECT id FROM sessions").fetchone()[0]
            data["skip_counts"] = {"private-marker": 1}
            connection.execute("UPDATE sessions SET totals=?", (json.dumps(data),))
    if damage == "file":
        db.write_bytes(b"private-marker")
    before = db.read_bytes()
    assert main(["stats", "--json"]) == 1
    captured = capsys.readouterr()
    assert not captured.out and "private-marker" not in captured.err
    if damage in ("file", "version", "other"):
        with pytest.raises(StatsError):
            save_session(SessionStats(auth_mode="subscription"))
    assert db.read_bytes() == before
