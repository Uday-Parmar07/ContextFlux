"""Task rules, vetoes, catalog provenance and content-free shadow statistics."""

import json
from dataclasses import replace

import pytest
from pydantic import ValidationError

from contextflux import cli
from contextflux.core.config import Settings
from contextflux.core.schemas import RoutingMode
from contextflux.integrations import catalog as native
from contextflux.integrations.codex import Codex
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.metrics.session import SessionStats
from contextflux.metrics.storage import read_sessions, save_session
from contextflux.routing.complexity import Assessment, RuleClassifier, Task, extract_task
from contextflux.routing.registry import ModelMetadata, ModelRegistry
from contextflux.routing.selection import recommend


def model(name="preferred", tier="standard", caps=("text", "responses", "coding"), **kw):
    return ModelMetadata(
        model_id=name,
        tier=tier,
        capabilities=caps,
        provider=kw.pop("provider", "openai"),
        context_window=kw.pop("window", 32000),
        **kw,
    )


BASE = model("original", "advanced")
SIMPLE = extract_task({"input": "Extract the id: private-value"}, 120)


@pytest.mark.parametrize(
    "text,category",
    [
        ("Format: AA BB", "simple"),
        ("Please extract number: 4", "simple"),
        ("Explain this Python function in plain English.", "routine"),
        ("Fix the missing comma in this array.", "routine"),
        ("Explain this distributed algorithm.", "complex"),
        ("Investigate across backend and frontend.", "complex"),
        ("Fix a typo in production authentication code.", "protected"),
        ("Keep my selected model and format: 22", "protected"),
        ("Do not switch models. Return only OK", "protected"),
        ("Extract the name: Pat. Don't downgrade.", "protected"),
        ("Make this better", "clarify"),
        ("", "clarify"),
        ("未知", "clarify"),
    ],
)
def test_rules(text, category):
    task = Task(text, 50)
    result = RuleClassifier().classify(task)
    assert result.category == category and 0 <= result.confidence <= 1
    assert RuleClassifier().classify(task) == result


@pytest.mark.parametrize(
    "extra,reason",
    [
        ({"prompt_cache_key": "cache"}, "stateful"),
        ({"prompt_cache_retention": "24h"}, "stateful"),
        ({"previous_response_id": "resp"}, "stateful"),
        ({"conversation": "c"}, "stateful"),
        ({"context_management": []}, "stateful"),
        ({"input": [{"type": "reasoning", "encrypted_content": "private"}]}, "stateful"),
        ({"input": [{"role": "assistant", "content": "Extract: 42"}]}, "stateful"),
        (
            {
                "input": [
                    {"role": "user", "content": "one"},
                    {"role": "user", "content": "Extract: 2"},
                ]
            },
            "stateful",
        ),
        ({"input": [{"type": "function_call_output", "output": "Extract: 42"}]}, "stateful"),
        ({"input": [{"role": "user", "content": [{"type": "input_image"}]}]}, "unsupported"),
        ({"input": "Echo x" * 2000}, "unsupported"),
        ({"instructions": "private"}, "instructions_pinned"),
        ({"service_tier": "priority"}, "instructions_pinned"),
        ({"reasoning": {"effort": "high"}}, "complex_task"),
        ({"reasoning": {"effort": "future"}}, "unsupported"),
        ({"tools": [{"type": "unknown"}]}, "unsupported"),
        ({"max_output_tokens": 20000}, "long_context"),
    ],
)
def test_protected_fields(extra, reason):
    task = extract_task({"input": "Uppercase hello"} | extra, 100)
    assert recommend("original", task, ModelRegistry([BASE, model()])).reason == reason


def test_requirements_and_separation_of_user_intent():
    task = extract_task(
        {
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Extract name: private"}],
                }
            ],
            "tools": [{"type": "function", "description": "Delete production data"}],
            "parallel_tool_calls": True,
            "reasoning": {"effort": "low", "summary": "auto"},
            "text": {"format": {"type": "json_schema"}},
            "stream": True,
        },
        200,
    )
    assert "private" not in repr(task)
    assert task.required == {
        "text",
        "responses",
        "tools",
        "parallel_tools",
        "structured_output",
        "reasoning_summary",
        "effort:low",
        "streaming",
    }
    assert RuleClassifier().classify(task).category == "simple"
    decision = recommend("original", task, ModelRegistry([BASE, model()]))
    assert decision.capability_rejections == 1 and decision.abstained


def test_context_limits_and_selection_order():
    choices = [
        BASE,
        model("foreign", provider="different"),
        model("too_small", window=1000),
        model("missing", window=None),
        model("alpha"),
        model("zulu"),
        model("tiny", "light"),
    ]
    for order in (choices, reversed(choices)):
        d = recommend("original", SIMPLE, ModelRegistry(order))
        assert d.recommended_model == "alpha" and d.recommended_tier == "standard"
        assert d.context_rejections == 2 and d.compatible == 3
    assert (
        recommend("original", replace(SIMPLE, input_tokens=9000), ModelRegistry(choices)).reason
        == "long_context"
    )
    assert recommend("original", SIMPLE, None).reason == "catalog_unavailable"
    assert recommend("original", SIMPLE, ModelRegistry([model()])).reason == "requested_unavailable"
    assert (
        recommend("original", SIMPLE, ModelRegistry([model("original", None)])).reason
        == "unknown_tier"
    )
    assert (
        recommend("original", SIMPLE, ModelRegistry([model("original", "light")])).reason
        == "no_lower_tier"
    )


def test_injected_classifier_cannot_waive_constraints():
    class Fake:
        def classify(self, task):
            return Assessment("simple", 0.95 if task.text else 0.0, frozenset())

    models = ModelRegistry([BASE, model()])
    for task in [
        replace(SIMPLE, text="Keep the same model."),
        replace(SIMPLE, text="Deploy this to production"),
        replace(SIMPLE, stateful=True),
        replace(SIMPLE, pinned=True),
        replace(SIMPLE, required=frozenset({"tools"})),
    ]:
        assert recommend("original", task, models, classifier=Fake()).abstained
    assert not recommend("original", SIMPLE, models, classifier=Fake()).abstained


ROW = {
    "slug": "test",
    "visibility": "list",
    "context_window": 20000,
    "supported_reasoning_levels": [{"effort": "medium"}],
    "supported_in_api": False,
}


@pytest.mark.parametrize(
    "changes",
    [
        {"visibility": "hide"},
        {"visibility": "none"},
        {"disabled": True},
        {"available": False},
        {"minimal_client_version": [0, 169, 0]},
        {"available_access_programs": {"special": []}},
        {"supported_reasoning_levels": [{"effort": "unknown"}]},
    ],
)
def test_filtered_native_catalog(changes):
    cat = native.CodexCatalog(ModelRegistry())
    cat.observe(cat.invalidate(), "acct", json.dumps({"models": [ROW | changes]}).encode())
    assert not cat.for_account("acct")


def test_native_catalog_isolation_refresh_and_expiration(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(native, "monotonic", lambda: clock[0])
    cat = native.CodexCatalog(ModelRegistry())
    stale = cat.invalidate()
    version = cat.invalidate()
    payload = json.dumps({"models": [ROW | {"description": "private"}]}).encode()
    cat.observe(stale, "acct", payload)
    assert cat.for_account("acct") is None
    cat.observe(version, "acct", payload)
    assert cat.for_account("acct").get("test").tier is None
    assert "effort:medium" in cat.for_account("acct").get("test").capabilities
    assert cat.for_account("other") is None
    assert "private" not in repr(vars(cat))
    clock[0] += 300
    assert cat.for_account("acct") is None
    cat.observe(cat.invalidate(), "acct", json.dumps({"models": [ROW, ROW]}).encode())
    assert cat.for_account("acct") is None


@pytest.mark.parametrize(
    "name,kind,feature",
    [
        ("exec_command", "function", {"shell_type": "unified_exec"}),
        ("shell_command", "function", {"shell_type": "shell_command"}),
        ("apply_patch", "custom", {"apply_patch_tool_type": "freeform"}),
        ("exec", "custom", {"tool_mode": "code_mode"}),
    ],
)
def test_native_capabilities_require_catalog_evidence(name, kind, feature):
    registry = ModelRegistry([BASE, model("test", caps=("tools", "custom_tools"))])
    catalog = native.CodexCatalog(registry)
    task = extract_task({"input": "Uppercase hello", "tools": [{"type": kind, "name": name}]}, 50)
    for supported in (False, True):
        other = {"shell_type": "shell_command" if name == "exec_command" else "unified_exec"}
        rows = [ROW | {"slug": "original"}, ROW | (feature if supported else other)]
        catalog.observe(catalog.invalidate(), "acct", json.dumps({"models": rows}).encode())
        decision = recommend("original", task, catalog.for_account("acct"))
        assert decision.abstained != supported
        assert decision.capability_rejections == int(not supported)


def test_session_round_trip_and_privacy(tmp_path, monkeypatch):
    db = tmp_path / "stats.sqlite"
    monkeypatch.setenv("CONTEXTFLUX_STATS_DB", str(db))
    stats = SessionStats(auth_mode="subscription")
    registry = ModelRegistry([BASE, model("private-model")])
    for stage in ("independent", "continuation"):
        decision = recommend("original", SIMPLE, registry, stage=stage)
        assert "private" not in decision.model_dump_json() + repr(decision)
        stats.record(
            GatewayMetrics(
                operation="responses",
                shadow=decision,
                http_status=200,
                requested_model="private",
                routing_ms=0.25,
            )
        )
    save_session(stats)
    saved = read_sessions(last=True)[0]
    report = saved.report()
    shadow = report["shadow"]
    assert shadow["requested_tiers"] == {"advanced": 2}
    assert shadow["recommended_tiers"] == {"standard": 1}
    assert shadow["counterfactual_tiers"] == {"advanced": 1, "standard": 1}
    assert shadow["mean_recommendation_confidence"] == 0.96
    assert shadow["counterfactual_lower_tier_share"] == 0.5 and shadow["abstentions"] == 1
    assert shadow["routing_ms"] == 0.5
    assert report["estimated_input_saved"] is None and "usd" not in json.dumps(report)
    assert b"private" not in db.read_bytes() and "private" not in saved.summary()
    assert "no switches" in saved.summary()
    assert SessionStats.model_validate(saved.model_dump(exclude={"shadow"})).shadow.evaluated == 0
    with pytest.raises(ValidationError):
        SessionStats(auth_mode="subscription", shadow={"reasons": {"private": 1}})


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["exec", "test"],
        ["exec", "--ephemeral", "resume", "test"],
        ["exec", "--ephemeral", "-m", "model-id"],
        ["exec", "--ephemeral", "--sandbox", "read-only"],
        ["exec", "--ephemeral", "--", "review"],
        ["exec", "--ephemeral", "--image", "file", "Extract: value"],
        ["exec", "--ephemeral"],
        ["exec", "--", "--ephemeral", "test"],
    ],
)
def test_independent_task_requires_ephemeral_exec(monkeypatch, args):
    monkeypatch.setattr(Codex, "discover", lambda: Codex("fake", "0.168.0", True))
    monkeypatch.setattr(Codex, "login_status", lambda _: "subscription")
    with pytest.raises(SystemExit):
        cli.main(["wrap", "codex", "--routing-mode", "shadow", "--independent-task", "--", *args])


def test_cli_shadow(monkeypatch):
    from contextflux import proxy

    monkeypatch.delenv("CONTEXTFLUX_ROUTING_MODE", raising=False)
    assert Settings().routing_mode == RoutingMode.STRICT
    monkeypatch.setattr(Codex, "discover", lambda: Codex("fake", "0.168.0", True))
    monkeypatch.setattr(Codex, "login_status", lambda _: "subscription")
    args = ["exec", "--ephemeral", "--sandbox", "read-only", "Extract: value"]

    async def run(settings, **kw):
        assert settings.routing_mode == RoutingMode.SHADOW and kw["independent_task"]
        assert kw["arguments"] == args
        return 12

    monkeypatch.setattr(proxy, "supervise", run)
    assert (
        cli.main(["wrap", "codex", "--routing-mode", "shadow", "--independent-task", "--", *args])
        == 12
    )
