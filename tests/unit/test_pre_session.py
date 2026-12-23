"""Independent Codex prompt binding and protection diagnostics."""

import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from contextflux import proxy
from contextflux.core.config import Settings
from contextflux.integrations.codex import Codex, IndependentExec, independent_exec
from contextflux.integrations.startup import classify_exec, evaluate_start
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.metrics.session import SessionStats
from contextflux.metrics.storage import read_sessions, save_session
from contextflux.routing.complexity import extract_task
from contextflux.routing.registry import ModelMetadata, ModelRegistry
from contextflux.routing.selection import recommend

PROMPT = "Extract the number only: count=17"
ARGS = ["exec", "--ephemeral", "--sandbox", "read-only", "-m", "private-model", PROMPT]
MODELS = ModelRegistry(
    ModelMetadata(
        model_id=slug,
        tier=tier,
        provider="openai",
        context_window=50000,
        capabilities={"text", "responses", "streaming", "codex_initialization"},
    )
    for slug, tier in (("private-model", "advanced"), ("private-target", "standard"))
)
BODY = {"model": "private-model", "input": PROMPT, "stream": True}


@pytest.mark.parametrize(
    "extra",
    [
        ["resume"],
        ["--resume"],
        ["review"],
        ["fork"],
        ["--model="],
        ["--unknown"],
        ["--image", "image"],
        ["-i=image"],
        ["--output-schema", "file"],
        ["--ephemeral"],
        ["-m", "first", "--model=second"],
        ["--sandbox", "unknown"],
        ["--profile", "other"],
        ["-c", "option=true"],
        ["extra prompt"],
    ],
)
def test_uncertain_invocations(extra):
    assert independent_exec(["exec", "--ephemeral", *extra, PROMPT]) is None


@pytest.mark.parametrize(
    "options",
    [
        ["--sandbox=read-only", "--model=private-model", "--"],
        ["--json", "-m", "private-model"],
        ["--cd", "private-directory", "-m=private-model", "--color=never"],
    ],
)
def test_capture_is_exact(options):
    args = ["exec", "--ephemeral", *options, "  " + PROMPT + "\n"]
    before = args.copy()
    result = independent_exec(args)
    assert result.prompt == before[-1] and result.model == "private-model"
    assert "private" not in repr(result) and PROMPT not in repr(result)
    assert args == before


def evaluate(body, headers=None, pre=None, size=23238):
    return evaluate_start(
        pre or classify_exec(independent_exec(ARGS)),
        body,
        headers or {},
        extract_task(body, size),
        MODELS,
    )


@pytest.mark.parametrize(
    "field",
    [
        "previous_response_id",
        "conversation",
        "prompt_cache_retention",
        "prompt_cache_options",
        "prompt_cache_key",
        "context_management",
        "prompt",
        "encrypted_content",
    ],
)
def test_user_classification_does_not_waive_state(field):
    decision = evaluate(BODY | {field: "private"})
    expected = (
        "cache_binding_unverified"
        if field.startswith("prompt_cache")
        else "prior_history"
        if field == "encrypted_content"
        else "conversation_reference"
    )
    assert decision.category == "simple" and decision.reason == expected
    assert field in decision.protections and decision.gateway_guard == "stateful"


@pytest.mark.parametrize(
    "history,flag",
    [
        ({"role": "assistant", "content": "private"}, "assistant_history"),
        ({"role": "user", "content": "private"}, "multiple_users"),
        ({"type": "reasoning", "encrypted_content": "private"}, "reasoning_item"),
        ({"type": "function_call_output", "output": "private"}, "tool_history"),
        ({"type": "private"}, "other_item"),
        ({"role": "private"}, "other_role"),
        (
            {"role": "developer", "content": "private", "encrypted_content": "private"},
            "encrypted_content",
        ),
    ],
)
def test_prior_item_flags(history, flag):
    body = BODY | {"input": [history, {"role": "user", "content": PROMPT}]}
    decision = evaluate(body)
    expected = (
        "unrecognized_prefix"
        if flag in {"other_role", "other_item", "multiple_users"}
        else "prior_history"
    )
    assert decision.abstained and decision.reason == expected and flag in decision.protections
    assert "private" not in decision.model_dump_json()


def test_independent_capacity_and_metadata():
    body = BODY | {
        "input": [
            {"role": "developer", "id": "msg_private", "content": "private"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "# AGENTS.md instructions\n\n"
                        "<INSTRUCTIONS>\nprivate\n</INSTRUCTIONS>",
                    },
                    {
                        "type": "input_text",
                        "text": "<environment_context>private</environment_context>",
                    },
                ],
            },
            {"role": "user", "content": PROMPT},
        ],
        "prompt_cache_key": "private-session",
    }
    before = json.dumps(body)
    assert recommend("private-model", extract_task(body, 23238), MODELS).reason == "stateful"
    headers = {"session-id": "private-session"}
    d = evaluate(body, headers)
    assert d.category == "simple" and d.confidence == 0.96
    assert d.recommended_tier == "standard" and d.gateway_guard == "stateful"
    assert {
        "session_cache_key",
        "message_id",
        "startup_message_id",
        "developer_instructions",
        "multiple_users",
        "agents_md",
        "environment_context",
    } <= set(d.protections)
    assert evaluate(body, headers, size=23977).reason == "context_limit"
    assert evaluate(body, headers | {"session_id": "other"}).reason == "cache_binding_unverified"
    assert evaluate(body | {"conversation": "ref"}, headers).reason == "conversation_reference"
    assert (
        evaluate(body | {"tools": [{"type": "function", "name": "exec_command"}]}, headers).reason
        == "capability_mismatch"
    )
    assert before == json.dumps(body)


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"instructions": "private"}, "instructions_pinned"),
        ({"model": "other"}, "model_mismatch"),
        ({"input": PROMPT + " extra"}, "task_mismatch"),
        ({"input": [{"role": "user", "content": PROMPT, "id": "msg_private"}]}, "task_message_id"),
        ({"input": [{"role": "user", "content": [{"type": "input_image"}]}]}, "unsupported"),
        (
            {
                "input": [
                    {"role": "system", "content": "private"},
                    {"role": "user", "content": PROMPT},
                ]
            },
            "instructions_pinned",
        ),
        ({"reasoning": {"effort": "high"}}, "reasoning_required"),
        ({"tools": [{"type": "future"}]}, "unsupported"),
    ],
)
def test_off_contract(changes, reason):
    d = evaluate(BODY | changes)
    assert d.reason == reason and d.abstained


def test_classification_failure_is_private():
    class Bad:
        def classify(self, task):
            raise RuntimeError("private")

    pre = classify_exec(IndependentExec(PROMPT, None), Bad())
    d = evaluate(BODY, pre=pre)
    assert d.reason == "evaluation_error" and d.abstained
    assert "private" not in pre.report.model_dump_json() + d.model_dump_json()


def test_session_analytics_do_not_double_count_or_store_private_data(monkeypatch, tmp_path):
    db = tmp_path / "stats.db"
    monkeypatch.setenv("CONTEXTFLUX_STATS_DB", str(db))
    pre = classify_exec(independent_exec(ARGS))
    session = SessionStats(auth_mode="subscription")
    session.shadow.pre_session = pre.report
    assert session.shadow.evaluated == 0
    session.record(GatewayMetrics(operation="responses", attempt=1, shadow=evaluate(BODY, pre=pre)))
    save_session(session)
    saved = read_sessions(last=True)[0]
    data = saved.report()["shadow"]
    assert data["classification_stages"] == {"pre_session": 1}
    assert data["pre_session"]["stage"] == "pre_session"
    assert data["first_gateway"]["stage"] == "gateway"
    assert data["first_gateway"]["recommended_tier"] == "standard"
    assert data["catalog_statuses"] == {"available": 1}
    assert data["evaluated"] == data["recommendations"] == 1 and data["abstentions"] == 0
    for value in [b"private", PROMPT.encode(), pre.key.hex().encode(), pre.digest.hex().encode()]:
        assert value not in db.read_bytes() + saved.summary().encode()


@pytest.mark.anyio
async def test_before_child_and_unchanged_args(monkeypatch):
    events = []

    @asynccontextmanager
    async def listener(settings, port, **kw):
        pre = kw["pre_session"]
        assert pre.report.category == "simple" and pre.matches(PROMPT)
        events.append("classified")
        task = asyncio.get_running_loop().create_future()
        try:
            yield proxy.Listener("http://127.0.0.1:3456/v1", task)
        finally:
            task.cancel()

    class Child:
        returncode = 0

        async def wait(self):
            return 0

    async def launch(*argv, env):
        assert list(argv[-len(ARGS) :]) == ARGS
        events.append("launched")
        return Child()

    monkeypatch.setattr(proxy, "serve", listener)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    result = await proxy.supervise(
        Settings(routing_mode="shadow"),
        integration=Codex("fake", "0.168.0", True, subscription=True),
        arguments=ARGS.copy(),
        independent_task=True,
    )
    assert result == 0 and events == ["classified", "launched"]
