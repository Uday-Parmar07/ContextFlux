"""Offline generation, profile provenance and comparison security contracts."""

import asyncio
import json
from collections import Counter

import pytest

from contextflux import cli
from contextflux.evaluation.comparison import MAX_CALLS, NativeDiagnostics, Plan, report
from contextflux.evaluation.native import read_turn, run_subscription
from contextflux.evaluation.trial import Batch, Trial
from contextflux.evaluation.workload import CATEGORIES, workload
from contextflux.integrations.catalog import CodexCatalog
from contextflux.integrations.codex import Codex
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.metrics.tokens import ProviderUsage
from contextflux.providers.base import GatewayError, encode
from contextflux.routing.complexity import Task
from contextflux.routing.registry import ModelMetadata, ModelRegistry
from contextflux.routing.selection import recommend

PLAN = Plan("gpt-6.3-astra", ("gpt-6.2-sol",), 2, "medium")
CASE = workload()[0]
ACCOUNT = "private-account"
BODY = {"model": PLAN.baseline, "input": CASE.prompt, "reasoning": {"effort": "medium"}}


def catalog(metadata=None, account=ACCOUNT, registry=None, **changes):
    native = CodexCatalog(registry or ModelRegistry())
    rows = [
        {
            "slug": name,
            "visibility": "list",
            "minimal_client_version": "0.168.0",
            "available_access_programs": metadata,
            "supported_reasoning_levels": [{"effort": "medium"}, {"effort": "high"}],
            "context_window": 400000,
        }
        | (changes if name != PLAN.baseline else {})
        for name in PLAN.models
    ]
    native.observe(native.invalidate(), account, {"models": rows})
    return native


@pytest.mark.parametrize(
    "value",
    [
        "available",
        "enrollment_required",
        "unavailable_for_model",
        "default",
        "private-unknown",
        None,
        [],
        {},
    ],
)
def test_extension_recognition_never_clears_inventory_only(value):
    c = catalog({"cyber": ["standard"], "daybreak_availability": value, "private-field": 123})
    d = c.diagnostics(ACCOUNT)
    assert d.with_program_availability == d.with_unknown_program_fields == 2
    assert d.unrecognized_program_availability == (
        0
        if value in ("available", "enrollment_required", "unavailable_for_model", "default")
        else 2
    )
    assert d.inventory_only == d.accepted == 2
    for private in ["daybreak", "private", "enrollment_required", "unavailable_for_model"]:
        assert private not in json.dumps(c.inventory())
    assert recommend(PLAN.baseline, Task("Extract: 5", 20), c.for_account(ACCOUNT)).abstained


def test_profile_does_not_derive_tiers_prices_or_permissions():
    c = catalog({"cyber": [], "daybreak_availability": "available"})
    d = c.diagnostics(ACCOUNT)
    assert d.with_program_availability == 2 and not d.with_unknown_program_fields
    for model in c.for_account(ACCOUNT):
        profile = c.for_account(ACCOUNT).profile(model.model_id)
        assert profile.advertised.reasoning_efforts == ("medium", "high")
        assert not profile.experiments and not profile.operator_assertions
        assert model.input_usd_per_million_tokens is model.output_usd_per_million_tokens is None
        assert model.tier is None and profile.inventory()["tier_source"] == "unknown"
        assert model.inventory_only


def test_measurement_is_ephemeral_and_cannot_override_operator_or_advertised_metadata():
    operator = ModelRegistry(
        ModelMetadata(
            model_id=m,
            provider="openai",
            tier="light",
            capabilities={"coding"},
            context_window=30000,
        )
        for m in PLAN.models
    )
    c = catalog({"cyber": [], "unknown-extension": True}, registry=operator)
    batch = Batch(PLAN)
    trial = Trial(batch, PLAN.baseline, CASE)
    trial.admit(c, ACCOUNT, BODY)
    trial.observe(metric())
    rows = [trial.finish(10, CASE.expected, 0)]
    before = c.inventory()
    data = report(PLAN, rows, batch.profiles, "mock")
    assert data == report(PLAN, rows, batch.profiles, "mock")
    profile = data["models"][PLAN.baseline]["profile"]
    assert profile["tier"] == "light" and profile["operator_assertions"] == ["coding"]
    assert profile["advertised"]["context_window"] == 400000
    assert profile["effective_context_limit"] == 30000 and profile["inventory_only"]
    assert profile["experiments"][0]["correct"] == 1
    assert not profile["experimentally_validated"] and not data["finished_schedule"]
    assert c.inventory()["models"] == before["models"]
    assert batch.profiles.profile(PLAN.baseline).experiments == ()
    assert CASE.prompt not in json.dumps(data)


def test_dataset_and_pairing():
    cases = workload()
    assert cases == workload() and len({c.prompt for c in cases}) == 24
    assert Counter(c.category for c in cases) == dict.fromkeys(CATEGORIES, 4)
    assert all(c.correct(c.expected + "\n") and not c.correct(c.expected + "!") for c in cases)
    assert cases[0].expected == "752" and cases[1].expected == "[390,499,752]"
    assert cases[4].expected == "3" and cases[5].expected == "295"
    assert [name for name, _ in PLAN.schedule()] == [*PLAN.models, *reversed(PLAN.models)]
    for model in PLAN.models:
        assert [task for name, task in PLAN.schedule() if name == model] == list(cases[:2])


@pytest.mark.parametrize(
    "args",
    [
        ["--candidate", "gpt-6.3-astra"],
        ["--candidate", "a", "--candidate", "a"],
        ["--candidate", "a", "--tasks", "0"],
        ["--candidate", "b", "--tasks", "25"],
        ["--candidate", "invalid/name"],
        ["--candidate", "sk-private"],
        ["--candidate", "a", "--candidate", "b", "--candidate", "c", "--candidate", "d"],
        ["--candidate", "a", "--max-request-bytes", "255"],
        ["--candidate", "a", "--max-request-bytes", "4194305"],
        ["--candidate", "a", "--max-request-bytes", "unknown"],
    ],
)
def test_invalid_live_plan_never_probes_auth(monkeypatch, args):
    monkeypatch.setattr(Codex, "discover", lambda: pytest.fail("Unexpected authentication"))
    assert cli.main(["evaluate", "--run-subscription", *args]) == 2


def test_default_only_previews(monkeypatch, capsys):
    monkeypatch.delenv("CONTEXTFLUX_MAX_REQUEST_BYTES", raising=False)
    monkeypatch.delenv("CONTEXTFLUX_EVALUATION_MAX_REQUEST_BYTES", raising=False)
    monkeypatch.setattr(Codex, "discover", lambda: pytest.fail("Unexpected authentication"))
    assert cli.main(["evaluate", "--candidate", "gpt-6.2-sol"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "source": "offline_preview",
        **json.loads(json.dumps(PLAN.preview())),
    }
    with pytest.raises(SystemExit):
        cli.main(["evaluate", "--candidate", "gpt-6.2-sol", "--run-sub"])
    with pytest.raises(ValueError):
        asyncio.run(run_subscription(PLAN))


def test_evaluation_limit_precedence_and_isolation(monkeypatch, capsys):
    from contextflux.core.config import Settings

    monkeypatch.setattr(Codex, "discover", lambda: pytest.fail("Unexpected authentication"))
    args = ["evaluate", "--candidate", "candidate"]
    monkeypatch.setenv("CONTEXTFLUX_MAX_REQUEST_BYTES", "786432")
    monkeypatch.delenv("CONTEXTFLUX_EVALUATION_MAX_REQUEST_BYTES", raising=False)
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["max_request_bytes"] == 786432
    monkeypatch.setenv("CONTEXTFLUX_EVALUATION_MAX_REQUEST_BYTES", "2097152")
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["max_request_bytes"] == 2097152
    assert cli.main(args + ["--max-request-bytes", "3145728"]) == 0
    assert json.loads(capsys.readouterr().out)["max_request_bytes"] == 3145728
    assert Settings().max_request_bytes == 786432
    monkeypatch.setenv("CONTEXTFLUX_EVALUATION_MAX_REQUEST_BYTES", "private-invalid")
    assert cli.main(args + ["--run-subscription"]) == 2
    assert "private-invalid" not in capsys.readouterr().err


def test_live_requires_subscription(monkeypatch, capsys):
    monkeypatch.setattr(Codex, "discover", lambda: Codex("fake", "0.168.0", True))
    monkeypatch.setattr(Codex, "login_status", lambda self: "api-key")
    monkeypatch.setenv("OPENAI_API_KEY", "private-key")
    assert cli.main(["evaluate", "--candidate", "alt", "--run-subscription"]) == 1
    output = capsys.readouterr()
    assert "Live subscription" in output.err and "private-key" not in output.err


@pytest.mark.parametrize(
    "fault,reason",
    [
        ({"model": "other"}, "model_mismatch"),
        ({"reasoning": {}}, "effort_mismatch"),
        ({"reasoning": {"effort": "low"}}, "effort_mismatch"),
        ({"input": "private"}, "task_mismatch"),
        ({"previous_response_id": "private"}, "stateful_request"),
        (
            {"input": [{"type": "item_reference"}, {"role": "user", "content": CASE.prompt}]},
            "stateful_request",
        ),
        (
            {
                "input": [
                    {"role": "user", "content": CASE.prompt},
                    {"type": "configuration_update", "reasoning": {"effort": "high"}},
                ]
            },
            "effort_mismatch",
        ),
    ],
)
def test_guard_blocks_changed_request(fault, reason):
    trial = Trial(Batch(PLAN), PLAN.baseline, CASE)
    with pytest.raises(GatewayError):
        trial.admit(catalog(), ACCOUNT, BODY | fault)
    assert trial.failure == reason and trial.calls == 0


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"disabled": True}, "model_unavailable"),
        ({"visibility": "hide"}, "model_unavailable"),
        ({"supported_reasoning_levels": [{"effort": "high"}]}, "effort_unavailable"),
    ],
)
def test_whole_plan_checked_before_forwarding(changes, reason):
    trial = Trial(Batch(PLAN), PLAN.baseline, CASE)
    with pytest.raises(GatewayError):
        trial.admit(catalog(**changes), ACCOUNT, BODY)
    assert trial.failure == reason and not trial.calls


def test_fresh_catalog_required_across_sessions_and_identity_bound():
    batch = Batch(PLAN)
    assert batch.check(catalog(), ACCOUNT) is None
    assert batch.check(CodexCatalog(ModelRegistry()), ACCOUNT) == "fresh_catalog_required"
    assert batch.check(catalog(account="other"), "other") == "account_changed"
    assert batch.check(catalog(context_window=500), ACCOUNT) == "catalog_changed"
    assert ACCOUNT not in repr(vars(batch))


def metric(actual=PLAN.baseline, usage=True):
    return GatewayMetrics(
        operation="responses",
        http_status=200,
        calls=1,
        actual_model=actual,
        usages=[ProviderUsage(input_tokens=40, output_tokens=3, cached_input_tokens=30)]
        if usage
        else [],
    )


def test_missing_usage_is_not_zero_or_double_counted():
    trial = Trial(Batch(PLAN), PLAN.baseline, CASE)
    c = catalog()
    for i in range(MAX_CALLS):
        trial.admit(c, ACCOUNT, BODY)
        trial.observe(metric(usage=i != 1))
    row = trial.finish(12, CASE.expected, 1)
    assert row.correct and row.input_tokens is row.cache_ratio is None
    with pytest.raises(GatewayError):
        trial.admit(c, ACCOUNT, BODY)
    assert trial.failure == "trial_limit"


def test_wrong_provider_model_never_scored():
    trial = Trial(Batch(PLAN), PLAN.baseline, CASE)
    trial.admit(catalog(), ACCOUNT, BODY)
    trial.observe(metric("private"))
    row = trial.finish(11, CASE.expected, 0)
    assert row.correct is None and row.failure == "model_mismatch" and "private" not in repr(row)


def test_paired_coverage_excludes_missing_usage_and_failed_answers():
    batch = Batch(PLAN)
    results = []
    candidate = PLAN.candidates[0]
    for name, case in PLAN.schedule():
        trial = Trial(batch, name, case)
        trial.admit(catalog(), ACCOUNT, BODY | {"model": name, "input": case.prompt})
        trial.observe(metric(name, usage=name != candidate))
        failure = "timeout" if name == candidate and case != CASE else None
        answer = case.expected if name == candidate else "wrong"
        results.append(trial.finish(4, answer, 0, failure))
    data = report(PLAN, results, batch.profiles, "mock")
    paired = data["comparisons"][candidate]
    assert paired["candidate_only_correct"] == paired["failed_pairs"] == 1
    assert paired["input_tokens"] == {"pairs": 0, "mean_candidate_minus_baseline": None}
    assert paired["latency_ms"]["pairs"] == 1
    assert data["models"][candidate]["accuracy_completed"] == 1
    assert data["models"][candidate]["correct_per_attempt"] == 0.5
    assert data["models"][candidate]["observed_usage"]["cached_input_tokens"]["total"] is None


def test_explicit_programs_are_never_changed_and_different_settings_stop_batch():
    batch = Batch(PLAN)
    trial = Trial(batch, PLAN.baseline, CASE)
    body = BODY | {"access_programs": {"cyber": "standard"}}
    original = encode(body)
    trial.admit(catalog(), ACCOUNT, body)
    assert encode(body) == original and "standard" not in repr(batch._settings)
    second = Trial(batch, PLAN.candidates[0], CASE)
    with pytest.raises(GatewayError):
        second.admit(catalog(), ACCOUNT, BODY | {"model": PLAN.candidates[0]})
    assert second.failure == "settings_changed" and not second.calls


def test_budget_only_when_reported_and_bad_cache_excluded():
    trial = Trial(Batch(PLAN), PLAN.baseline, CASE)
    trial.admit(catalog(), ACCOUNT, BODY)
    m = metric()
    m.usages = [
        ProviderUsage(input_tokens=1, cached_input_tokens=3, codex_rollout_budget_units=0.25)
    ]
    trial.observe(m)
    row = trial.finish(4, CASE.expected, 0)
    assert row.cached_input_tokens is None and row.codex_rollout_budget_units == 0.25


@pytest.mark.anyio
@pytest.mark.parametrize(
    "events,stage",
    [
        ([{"type": "private.event"}], "event_schema"),
        ([{"type": "item.completed", "item": {"type": "private.item"}}], "item_schema"),
        (
            [
                {
                    "type": "item.completed",
                    "item": {"type": "error", "message": {"private": "invalid"}},
                }
            ],
            "item_schema",
        ),
        (
            [{"type": "item.updated", "item": {"type": "error", "message": "private"}}],
            "item_schema",
        ),
        (
            [{"type": "item.completed", "item": {"type": "agent_message", "text": ["private"]}}],
            "answer_extraction",
        ),
        ([{"type": "turn.completed", "error": {"message": "private"}}], "terminal_schema"),
        ([{"type": "turn.completed", "usage": "private"}], "terminal_schema"),
        ([{"type": "turn.failed"}, {"type": "turn.completed"}], "event_sequence"),
        ([{"type": "turn.completed"}, {"type": "turn.completed"}], "event_sequence"),
        ([{"type": "turn.started"}, {"type": "turn.started"}], "event_sequence"),
    ],
)
async def test_invalid_native_stages_are_sanitized(events, stage):
    stream = asyncio.StreamReader()
    for event in events:
        stream.feed_data(encode(event) + b"\n")
    stream.feed_eof()
    diag = NativeDiagnostics()
    with pytest.raises(ValueError) as err:
        await read_turn(stream, diag)
    assert diag.failure_stage == stage
    assert "private" not in repr(diag) + str(err.value)
    if stage == "answer_extraction":
        assert diag.answer_status == "invalid"


@pytest.mark.anyio
async def test_native_line_limit_does_not_leak_text():
    stream = asyncio.StreamReader(limit=64)
    stream.feed_data(b"private" * 64 + b"\n")
    stream.feed_eof()
    diag = NativeDiagnostics()
    with pytest.raises(ValueError) as err:
        await read_turn(stream, diag)
    assert diag.failure_stage == "line_limit"
    assert "private" not in repr(diag) + str(err.value)


@pytest.mark.anyio
async def test_native_stdout_limit_across_valid_lines():
    reader = asyncio.StreamReader(limit=1_048_576)
    item = {"type": "reasoning", "id": "item_0", "text": "private" * 130_000}
    reader.feed_data((encode({"type": "item.completed", "item": item}) + b"\n") * 5)
    reader.feed_eof()
    diag = NativeDiagnostics()
    with pytest.raises(ValueError) as err:
        await read_turn(reader, diag)
    assert diag.failure_stage == "stdout_limit" and diag.item_counts == {"reasoning": 4}
    assert "private" not in repr(diag) + str(err.value)


@pytest.mark.anyio
async def test_native_warning_cannot_replace_answer_or_completion():
    reader = asyncio.StreamReader()
    reader.feed_data(
        encode(
            {
                "type": "item.completed",
                "item": {"id": "item_0", "type": "error", "message": "private"},
            }
        )
        + b"\n"
    )
    reader.feed_eof()
    diag = NativeDiagnostics()
    assert await read_turn(reader, diag) == ("", None, "incomplete")
    assert diag.failure_stage == "terminal_missing" and diag.warning_items == 1
    assert diag.terminal_event is None and diag.answer_status == "missing"


@pytest.mark.anyio
async def test_jsonl_counts_only_distinct_tool_items():
    reader = asyncio.StreamReader()
    for label in (
        "command_execution",
        "file_change",
        "web_search",
        "collab_tool_call",
        "mcp_tool_call",
    ):
        for kind in ("item.started", "item.updated", "item.completed"):
            reader.feed_data(encode({"type": kind, "item": {"type": label, "id": label}}) + b"\n")
    for label, text in [
        ("agent_message", "earlier"),
        ("reasoning", "private"),
        ("agent_message", "17"),
    ]:
        reader.feed_data(
            encode({"type": "item.completed", "item": {"type": label, "text": text}}) + b"\n"
        )
    reader.feed_data(b'{"type":"turn.completed","usage":{"input_tokens":9999}}\n')
    reader.feed_eof()
    assert await read_turn(reader) == ("17", 5, None)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "data",
    [
        b"invalid",
        b'{"type":"item.started","item":null}',
        b'{"type":"turn.completed"}\n{"type":"turn.completed"}',
        b'{"type":"future"}',
    ],
)
async def test_jsonl_malformed(data):
    reader = asyncio.StreamReader()
    reader.feed_data(data)
    reader.feed_eof()
    with pytest.raises(ValueError):
        await read_turn(reader)
