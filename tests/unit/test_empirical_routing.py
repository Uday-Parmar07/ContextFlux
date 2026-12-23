"""Opt-in evidence import and conservative, task-specific shadow recommendations."""

import json
import time
from dataclasses import replace

import pytest

from contextflux import cli
from contextflux.evaluation.evidence import MAX_AGE, import_report, load_snapshot, save_snapshot
from contextflux.integrations.codex import Codex
from contextflux.routing.complexity import Task
from contextflux.routing.empirical import EvidencePolicy, reduction
from contextflux.routing.registry import Experiment, ModelMetadata, ModelRegistry
from contextflux.routing.selection import recommend

CAPS = frozenset({"text", "responses", "coding", "effort:medium", "effort:low"})
TASK = Task("Extract the number only: count=17", 20, required=frozenset({"text", "effort:medium"}))


def catalog(*, candidate=None):
    return ModelRegistry(
        ModelMetadata(
            model_id=name,
            provider="openai",
            **{
                "tier": "standard" if i else "advanced",
                "capabilities": CAPS,
                "context_window": 100000,
                **(candidate if i and candidate else {}),
            },
        )
        for i, name in enumerate(("large", "private-target", "second"))
    )


def imported(tmp_path, data):
    path = tmp_path / "report.json"
    path.write_text(json.dumps(data))
    return import_report(path)


def test_supplied_astra_sol_totals_do_not_establish_routing_permission():
    common = dict(
        workload="independent-v1",
        source="subscription",
        category="all",
        effort="medium",
        trials=6,
        correct=6,
        failures=0,
    )
    astra = Experiment(**common, input_tokens=116394, output_tokens=93, mean_latency_ms=12900)
    sol = Experiment(**common, input_tokens=157800, output_tokens=190, mean_latency_ms=12020)
    assert astra.codex_rollout_budget_units is sol.codex_rollout_budget_units is None
    assert reduction(sol, astra, "token-efficiency") == pytest.approx(0.26269384)
    assert reduction(astra, sol, "token-efficiency") < 0
    assert reduction(astra, sol, "latency") == pytest.approx(0.06821705)
    assert round(100 * (1 - astra.input_tokens / sol.input_tokens), 2) == 26.24
    registry = ModelRegistry(
        ModelMetadata(model_id=m, provider="openai", inventory_only=True)
        for m in ("gpt-6.3-astra", "gpt-6.2-sol")
    )
    for m, observation in zip(registry, (astra, sol), strict=True):
        registry.record(m.model_id, observation)
        assert registry.get(m.model_id).input_usd_per_million_tokens is None
    assert recommend("gpt-6.3-astra", TASK, registry).reason == "requested_inventory_only"


def test_import_is_offline_private_and_preserves_registry(
    tmp_path, paired_report, capsys, monkeypatch
):
    monkeypatch.setattr(Codex, "discover", lambda: pytest.fail("Unexpected login"))
    source, target = tmp_path / "in", tmp_path / "out"
    data = paired_report()
    data["models"]["large"]["profile"] = {"tier": "private-injection", "inventory_only": False}
    data["trials"][0]["native"]["message"] = "private-injection"
    data["trials"][0]["secret"] = "private-injection"
    source.write_text(json.dumps(data))
    args = ["profiles", "import", str(source), "--out", str(target)]
    assert cli.main(args) == 0
    printed = capsys.readouterr().out
    assert target.stat().st_mode & 0o077 == 0
    assert "private-injection" not in target.read_text() + printed
    assert cli.main(["profiles", "inspect", str(target)]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(printed)
    assert cli.main(args) == 2
    snapshot = load_snapshot(target)
    current = catalog(candidate={"inventory_only": True})
    view = snapshot.registry(current)
    assert view.get("second") is None and len(view) == 2
    assert view.get("private-target").inventory_only
    assert len(view.profile("large").experiments) == 6
    assert not current.profile("large").experiments
    assert view.get("large") == current.get("large")
    assert view.profile("large").experiments[0].trials == 4
    assert not snapshot.registry(ModelRegistry())


def test_wrapper_requires_explicit_independent_subscription_shadow(
    tmp_path, paired_report, monkeypatch
):
    from contextflux import proxy

    file = tmp_path / "snapshot"
    save_snapshot(imported(tmp_path, paired_report()), file)
    monkeypatch.setattr(Codex, "discover", lambda: Codex("fake", "0.168.0", True))
    monkeypatch.setattr(Codex, "login_status", lambda self: "subscription")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.delenv("CONTEXTFLUX_ROUTING_MODE", raising=False)
    args = ["wrap", "codex", "--evidence", str(file)]
    native = ["exec", "--ephemeral", "--sandbox", "read-only", "-m", "large", TASK.text]
    attempts = []

    async def run(config, **kwargs):
        assert config.routing_mode == "shadow" and kwargs["integration"].subscription
        assert kwargs["arguments"] == native
        assert kwargs["evidence"].objective == "latency"
        attempts.append(True)
        return 0

    monkeypatch.setattr(proxy, "supervise", run)
    with pytest.raises(SystemExit):
        cli.main(args)
    args += ["--independent-task", "--objective", "latency"]
    with pytest.raises(SystemExit):
        cli.main([*args, "--", *native])
    args += ["--routing-mode", "shadow"]
    with pytest.raises(SystemExit):
        cli.main([*args, "--auth", "api-key", "--", *native])
    assert not attempts
    assert cli.main([*args, "--auth", "subscription", "--", *native]) == 0
    assert attempts == [True]


def test_legacy_timestamp_is_explicit_and_not_refreshed(tmp_path, paired_report, capsys):
    data = paired_report()
    source, target = tmp_path / "in", tmp_path / "out"
    source.write_text(json.dumps(data))
    args = ["profiles", "import", str(source), "--out", str(target)]
    date = ["--measured-on", "2020-01-01"]
    assert cli.main(args + date) == 2
    del data["measured_at"]
    source.write_text(json.dumps(data))
    assert cli.main(args) == 2 and not target.exists()
    assert cli.main(args + date) == 0
    assert json.loads(capsys.readouterr().out)["expired"]


@pytest.mark.parametrize(
    "invalid",
    [
        "mock",
        "workload",
        "future",
        "schedule",
        "summary",
        "pairs",
        "missing",
        "failure",
        "tokens",
        "cached",
        "confirmed",
        "terminal",
        "extra",
        "model",
        "negative",
        "duplicate",
        "nonfinite",
        "size",
        "anonymous",
    ],
)
def test_invalid_report_never_published(tmp_path, paired_report, invalid, capsys):
    data = paired_report(tasks=2)
    row = data["trials"][0]
    match invalid:
        case "mock":
            data["source"] = "mock"
        case "workload":
            data["workload"] = "old"
        case "future":
            data["measured_at"] += 3600
        case "schedule":
            data["trials"].reverse()
        case "summary":
            data["models"]["large"]["usage_coverage"] = 0
        case "pairs":
            data["comparisons"]["private-target"]["both_correct"] = 0
        case "missing":
            data["trials"].pop()
        case "failure":
            row["failure"] = "sensitive-content"
        case "tokens":
            row["input_tokens"] = True
        case "cached":
            row["cached_input_tokens"] = 2000
        case "confirmed":
            row["model_confirmed"] = 1
        case "terminal":
            row["native"]["event_counts"]["error"] = 1
        case "extra":
            data["trials"].append(row)
        case "model":
            row["model"] = "sk-sensitive-content"
        case "negative":
            row["latency_ms"] = -5
        case "nonfinite":
            row["latency_ms"] = float("inf")
        case "anonymous":
            data["models"] = []
    text = json.dumps(data)
    if invalid == "duplicate":
        text = '{"source":"subscription",' + text[1:]
    if invalid == "size":
        text += " " * 2_097_152
    source, target = tmp_path / "input", tmp_path / "output"
    source.write_text(text)
    assert cli.main(["profiles", "import", str(source), "--out", str(target)]) == 2
    assert not target.exists()
    output = capsys.readouterr()
    assert "sensitive-content" not in output.out + output.err


def test_invalid_snapshot_and_unknown_objective(tmp_path, paired_report):
    snapshot = imported(tmp_path, paired_report())
    with pytest.raises(ValueError):
        EvidencePolicy(snapshot, "price")
    file = tmp_path / "snapshot"
    save_snapshot(snapshot, file)
    data = json.loads(file.read_text())
    data["trials"][1]["model"] = "other"
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_snapshot(file)
    with pytest.raises(SystemExit):
        cli.main(
            [
                "wrap",
                "codex",
                "--evidence",
                str(file),
                "--independent-task",
                "--objective",
                "latency",
            ]
        )


@pytest.mark.parametrize("objective", ["token-efficiency", "latency", "quality-preservation"])
def test_one_pair_per_category_cannot_justify_suggestion(tmp_path, paired_report, objective):
    snapshot = imported(tmp_path, paired_report(tasks=6))
    result = recommend("large", TASK, catalog(), evidence=EvidencePolicy(snapshot, objective))
    assert result.reason == "insufficient_evidence" and result.abstained
    assert result.evidence.pairs == 1 and result.readiness.blockers == (result.reason,)


@pytest.mark.parametrize(
    "change,objective,reason",
    [
        ({}, "latency", "empirical_advantage"),
        ({}, "token-efficiency", "empirical_advantage"),
        ({}, "quality-preservation", "no_demonstrated_benefit"),
        ({"latency_ms": 96}, "latency", "no_demonstrated_benefit"),
        ({"output_tokens": 350}, "token-efficiency", "no_demonstrated_benefit"),
        ({"output_tokens": None}, "token-efficiency", "incomplete_coverage"),
        ({"input_tokens": None, "cached_input_tokens": None}, "latency", "empirical_advantage"),
        ({"model_confirmed": False}, "latency", "incomplete_coverage"),
        ({"tool_calls": 1}, "latency", "incomplete_coverage"),
        ({"correct": False}, "latency", "quality_risk"),
        ({"failure": "timeout", "correct": None}, "latency", "evidence_failure"),
    ],
)
def test_objective_gates_and_coverage(tmp_path, paired_report, change, objective, reason):
    data = paired_report(alter=lambda r: replace(r, **change) if r.model != "large" else r)
    policy = EvidencePolicy(imported(tmp_path, data), objective)
    decision = recommend("large", TASK, catalog(), evidence=policy)
    assert decision.reason == reason
    assert decision.abstained == (reason != "empirical_advantage")
    assert "private-target" not in decision.model_dump_json()
    if not decision.abstained:
        assert decision.recommended_model == "private-target"
        assert decision.evidence.measured_pairs == decision.evidence.wins == 4


def test_matching_category_and_quality_improvement(tmp_path, paired_report):
    def adjust(r):
        if r.category == "extraction" and r.model == "large":
            return replace(r, correct=False)
        if r.model == "private-target" and r.task == "formatting-3":
            return replace(r, latency_ms=105)
        return r

    snap = imported(tmp_path, paired_report(alter=adjust))
    quality = EvidencePolicy(snap, "quality-preservation")
    latency = EvidencePolicy(snap, "latency")
    formatting = replace(TASK, text="Sort numbers: 3, 1, 2")
    assert recommend("large", TASK, catalog(), evidence=quality).reason == "empirical_advantage"
    assert (
        recommend("large", formatting, catalog(), evidence=quality).reason
        == "no_demonstrated_benefit"
    )
    unstable = recommend("large", formatting, catalog(), evidence=latency)
    assert unstable.reason == "uncertain_benefit" and unstable.evidence.wins == 3
    assert recommend("large", TASK, catalog(), evidence=latency).evidence.wins == 4


@pytest.mark.parametrize(
    "task,changes,reason",
    [
        (replace(TASK, stateful=True), {}, "stateful"),
        (replace(TASK, pinned=True), {}, "instructions_pinned"),
        (replace(TASK, required=frozenset({"text"})), {}, "evidence_effort_mismatch"),
        (replace(TASK, required=frozenset({"text", "effort:low"})), {}, "evidence_effort_mismatch"),
        (replace(TASK, text="Echo: hello"), {}, "evidence_task_mismatch"),
        (TASK, {"inventory_only": True}, "no_compatible_model"),
        (TASK, {"context_window": 256}, "context_limit"),
        (TASK, {"capabilities": {"text"}}, "capability_mismatch"),
        (TASK, {"tier": "advanced"}, "no_compatible_model"),
    ],
)
def test_all_existing_guards_still_apply(tmp_path, paired_report, task, changes, reason):
    policy = EvidencePolicy(imported(tmp_path, paired_report()), "latency")
    assert recommend("large", task, catalog(candidate=changes), evidence=policy).reason == reason


@pytest.mark.parametrize(
    "text,category",
    [
        ("Explain this Python loop: for i in range(3)", "explanation"),
        ("Fix the off-by-one in this Python loop: range(len(xs)-1)", "debugging"),
    ],
)
def test_python_categories_do_not_pool_results(tmp_path, paired_report, text, category):
    data = paired_report(
        alter=lambda r: (
            replace(r, latency_ms=120)
            if r.model == "private-target" and r.category == "debugging"
            else r
        )
    )
    decision = recommend(
        "large",
        replace(TASK, text=text),
        catalog(),
        evidence=EvidencePolicy(imported(tmp_path, data), "latency"),
    )
    assert decision.evidence.category == category
    assert decision.evidence.pairs == 4
    assert decision.abstained == (category == "debugging")


def test_expiry_and_multiple_candidates(tmp_path, paired_report):
    data = paired_report(
        candidates=("private-target", "second"),
        alter=lambda r: replace(r, latency_ms=60) if r.model == "second" else r,
    )
    policy = EvidencePolicy(imported(tmp_path, data), "latency")
    assert recommend("large", TASK, catalog(), evidence=policy).recommended_model == "second"
    assert recommend("large", TASK, None, evidence=policy).reason == "catalog_unavailable"
    data["measured_at"] = int(time.time()) - MAX_AGE - 2
    stale = EvidencePolicy(imported(tmp_path, data), "latency")
    assert recommend("large", TASK, catalog(), evidence=stale).reason == "evidence_expired"
