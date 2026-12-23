"""Offline subscription comparison through native process and mock HTTP boundaries."""

import asyncio
import json
import secrets
import sys
from contextlib import asynccontextmanager

import httpx
import pytest
from starlette.datastructures import Headers

from contextflux import cli
from contextflux.core.config import MAX_REQUEST_BYTES, Settings
from contextflux.evaluation import native
from contextflux.evaluation.comparison import Plan
from contextflux.evaluation.evidence import import_report, load_snapshot, save_snapshot
from contextflux.evaluation.trial import Batch, Trial
from contextflux.evaluation.workload import workload
from contextflux.gateway.app import create_app
from contextflux.gateway.middleware import read_body
from contextflux.integrations.codex import SESSION_HEADER, Codex
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.providers.base import GatewayError, encode
from contextflux.proxy import Listener, transport_event

PLAN = Plan("baseline", ("candidate",), 2, "medium")
MODELS = {
    "models": [
        {
            "slug": name,
            "visibility": "list",
            "supported_reasoning_levels": [{"effort": "medium"}],
            "available_access_programs": {
                "cyber": ["standard"],
                "daybreak_availability": "default",
            },
        }
        for name in PLAN.models
    ]
}


def startup(model, prompt, tool_count=96):
    """Synthetic Responses Lite envelope. No local files, tools or user data are read."""

    def message(role, text):
        return {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}

    tools = [
        {
            "type": "function",
            "name": f"lookup_{i}",
            "description": "Look up selected attributes in the synthetic inventory.",
            "parameters": {
                "type": "object",
                "properties": {
                    f"attribute_{j}": {
                        "type": "string",
                        "description": f"Optional filter {j} for lookup {i}. "
                        "For multi-region records select the reporting region. "
                        "Omit this field to use the current workspace default.",
                        "enum": ["north", "east", "south", "west"],
                    }
                    for j in range(50)
                },
            },
        }
        for i in range(tool_count)
    ]
    skills = "\n".join(
        f"- sample-{n}: Filter and group synthetic inventory by region. "
        f"(file: /private-fixture/skills/{n}/SKILL.md)"
        for n in range(170)
    )
    return {
        "model": model,
        "stream": True,
        "store": False,
        "instructions": "Follow the user's instructions. Use read-only operations. " * 200,
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "id": "at_1de0c748-c537-5c68-a092-16e623abdd38",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "inventory",
                        "description": "Fixture",
                        "tools": tools,
                    }
                ],
            },
            message("developer", "<skills_instructions>" + skills + "</skills_instructions>"),
            message(
                "user",
                "# AGENTS.md instructions\n<INSTRUCTIONS>\n"
                + "Preserve global security and workspace rules.\n" * 150
                + "</INSTRUCTIONS>",
            ),
            message(
                "user",
                "<environment_context><cwd>/private-fixture/東京</cwd>"
                "<shell>zsh</shell></environment_context>",
            ),
            message("user", prompt),
            {"type": "configuration_update", "reasoning": {"effort": "medium"}},
        ],
    }


NATIVE_FAULTS = {
    # Expected failure category, failure stage, native terminal and answer extraction.
    "exit": ("native_failure", "subprocess_exit", "turn.completed", "extracted"),
    "signal": ("native_failure", "subprocess_signal", "turn.completed", "extracted"),
    "failed": ("native_failure", "turn_failed", "turn.failed", "missing"),
    "fatal": ("native_failure", "native_error", "turn.completed", "extracted"),
    "truncated": ("incomplete", "terminal_missing", None, "extracted"),
    "absent": ("missing_answer", "answer_extraction", "turn.completed", "missing"),
    "empty": ("missing_answer", "answer_extraction", "turn.completed", "empty"),
    "reroute": ("model_mismatch", "model_rerouted", "turn.completed", "extracted"),
    "dropped": ("native_protocol", "events_dropped", None, "missing"),
    "bad_json": ("native_protocol", "jsonl_decode", None, "missing"),
}


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "no_catalog",
        "different_model",
        "rate_limit",
        "old_limit",
        "chunked_limit",
        *NATIVE_FAULTS,
    ],
)
def test_authorized_harness_with_fake_native_process(tmp_path, monkeypatch, capsys, fault):
    binary = tmp_path / "fake-codex"
    binary.write_text(
        f"#!{sys.executable}\nfault={fault!r}\n"
        + r"""
import os,sys,json
args=sys.argv[1:]
if args==["login","status"]:
    print("Logged in using ChatGPT")
elif args==["--version"]:
    print("codex 0.168.0")
elif args==["--help"]:
    print("--config --no-daemon")
else:
    assert "--ephemeral" in args and "--json" in args and "--no-daemon" in args
    assert args[args.index("--sandbox")+1]=="read-only"
    assert args[args.index("-m")+1] in ("candidate","baseline")
    assert 'model_reasoning_effort="medium"' in args
    assert any("request_max_retries=0" in a for a in args)
    assert "OPENAI_API_KEY" not in os.environ
    assert not os.listdir(".")
    assert all("cyber-access-program" not in a for a in args)
    print("private-text",file=sys.stderr)
    def emit(kind, **data):
        print(json.dumps({"type":kind, **data}))
    emit("thread.started",thread_id="private-thread")
    emit("item.completed",item={"type":"error","id":"item_0","message":"private warning"})
    emit("turn.started")
    if fault=="bad_json":
        print("private-invalid-line")
        sys.exit(0)
    if fault=="failed":
        emit("error", message="private error")
        emit("turn.failed",error={"message":"private failure"})
        sys.exit(1)
    if fault=="fatal":
        emit("error",message="private fatal")
    if fault=="reroute":
        emit("item.completed",item={"type":"error","id":"item_1",
                                    "message":"model rerouted: private -> private (reason)"})
    if fault=="dropped":
        emit("item.completed",item={"type":"error","id":"item_1",
            "message":"in-process app-server event stream lagged; dropped 2 events"})
    emit("item.completed",item={"id":"item_2","type":"reasoning","text":"private"})
    if fault!="absent":
        answer="752" if "decimal id" in args[-1] else "wrong-private"
        emit("item.completed",item={"id":"item_3","type":"agent_message",
                                    "text":" " if fault=="empty" else answer})
    if fault!="truncated":
        emit("turn.completed", usage={"input_tokens":100000,"cached_input_tokens":30,
            "cache_write_input_tokens":0,"output_tokens":5,"reasoning_output_tokens":0})
    if fault=="exit":
        sys.exit(7)
    if fault=="signal":
        import signal
        sys.stdout.flush()
        os.kill(os.getpid(), signal.SIGTERM)
"""
    )
    binary.chmod(0o700)
    monkeypatch.setattr("contextflux.integrations.codex.shutil.which", lambda name: str(binary))
    monkeypatch.setenv("OPENAI_API_KEY", "private-key")
    monkeypatch.setenv("CONTEXTFLUX_ROUTING_MODE", "shadow")
    monkeypatch.setenv("CONTEXTFLUX_STATS", "1")
    monkeypatch.setenv("CONTEXTFLUX_STATS_DB", str(tmp_path / "private.sqlite"))
    monkeypatch.setenv("CONTEXTFLUX_MODELS", "[]")
    monkeypatch.delenv("CONTEXTFLUX_MAX_REQUEST_BYTES", raising=False)
    monkeypatch.delenv("CONTEXTFLUX_EVALUATION_MAX_REQUEST_BYTES", raising=False)
    legacy = Settings().max_request_bytes
    assert legacy == 1_048_576
    limit = legacy if fault in ("old_limit", "chunked_limit") else MAX_REQUEST_BYTES
    if limit == legacy:
        monkeypatch.setenv("CONTEXTFLUX_EVALUATION_MAX_REQUEST_BYTES", str(limit))
    sent = []
    tokens = set()

    @asynccontextmanager
    async def fake_listener(config, port, *, private, subscription, trial):
        assert private and subscription and config.routing_mode == "strict"
        assert not config.responses_optimize and not config.openai_api_key
        assert config.max_request_bytes == trial.batch.plan.max_request_bytes == limit
        secret = config.gateway_keys["session"].get_secret_value()
        assert secret not in tokens
        tokens.add(secret)

        def handle(req):
            assert SESSION_HEADER not in req.headers
            if req.method == "GET":
                return httpx.Response(200, json=MODELS)
            body = json.loads(req.content)
            sent.append(body)
            if fault == "rate_limit":
                return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded"}})
            event = {
                "type": "response.completed",
                "response": {
                    "model": trial.model,
                    "status": "completed",
                    "usage": {
                        "input_tokens": 19365 if fault in NATIVE_FAULTS else 50,
                        "output_tokens": 5 if fault in NATIVE_FAULTS else 4,
                        "input_tokens_details": {"cached_tokens": 30},
                    },
                },
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b"data: " + json.dumps(event).encode() + b"\n\n",
            )

        app = create_app(
            config,
            subscription=True,
            responses_only=True,
            trial=trial,
            observe=trial.observe,
            transport=httpx.MockTransport(handle),
        )
        headers = {
            SESSION_HEADER: secret,
            "authorization": "Bearer " + secrets.token_hex(24),
            "chatgpt-account-id": "private-account",
        }
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://localhost", headers=headers
            ) as local,
        ):
            if fault != "no_catalog":
                assert (await local.get("/v1/models?client_version=0.168.0")).status_code == 200
            name = "candidate" if fault == "different_model" else trial.model
            raw = encode(startup(name, trial.case.prompt))
            assert legacy < len(raw) < MAX_REQUEST_BYTES

            async def chunks():
                yield raw[:legacy]
                yield raw[legacy : legacy + 1]
                pytest.fail("Oversized chunked upload was drained")

            response = await local.post(
                "/v1/responses",
                content=chunks() if fault == "chunked_limit" else raw,
                headers={"content-type": "application/json"},
            )
            assert response.status_code == {
                "none": 200,
                "rate_limit": 429,
                "old_limit": 413,
                "chunked_limit": 413,
            }.get(fault, 200 if fault in NATIVE_FAULTS else 403)
            if fault == "none":
                assert encode(sent[-1]) == raw
            yield Listener("http://127.0.0.1:9999/v1", None, app.state.codex_catalog)

    monkeypatch.setattr(native, "serve", fake_listener)
    assert cli.main(
        [
            "evaluate",
            "--candidate",
            "candidate",
            "--baseline",
            "baseline",
            "--tasks",
            "2",
            "--run-subscription",
        ]
    ) == int(fault != "none")
    output = capsys.readouterr()
    data = json.loads(output.out)
    assert data["max_request_bytes"] == limit
    assert all(r["request_sizes"][0]["limit_bytes"] == limit for r in data["trials"])
    assert "private" not in output.err + output.out
    assert "100000" not in output.out and not (tmp_path / "private.sqlite").exists()
    assert all(case.prompt not in output.out for case in workload())
    if fault in NATIVE_FAULTS:
        (row,) = data["trials"]
        failure, stage, terminal, answer = NATIVE_FAULTS[fault]
        assert not data["finished_schedule"] and len(tokens) == len(sent) == 1
        assert row["failure"] == failure and row["correct"] is None
        assert row["model_confirmed"] and row["upstream_calls"] == 1
        assert (row["input_tokens"], row["output_tokens"]) == (19365, 5)
        diag = row["native"]
        assert diag["failure_stage"] == stage and diag["terminal_event"] == terminal
        assert diag["answer_status"] == answer and diag["warning_items"] == 1
        if fault not in ("bad_json", "dropped"):
            assert diag["exit_code"] == {"exit": 7, "failed": 1, "signal": -15}.get(fault, 0)
            assert not diag["terminated_by_harness"]
        assert data["models"]["baseline"]["accuracy_completed"] is None
        return
    if fault == "none":
        # Round-trip the full CLI report, including the inventory-only catalog projection.
        source, target = tmp_path / "report.json", tmp_path / "evidence.json"
        source.write_text(output.out)
        save_snapshot(import_report(source), target)
        snapshot = load_snapshot(target)
        assert snapshot.measured_at == data["measured_at"]
        assert len(snapshot.trials) == 4
        assert snapshot.overview()["models"]["baseline"]["all"]["input_tokens"] == 100
        assert b"inventory_only" not in target.read_bytes()
        assert [body["model"] for body in sent] == [
            "baseline",
            "candidate",
            "candidate",
            "baseline",
        ]
        assert sent[0]["input"] == sent[1]["input"] and sent[2]["input"] == sent[3]["input"]
        assert data["finished_schedule"] and len(tokens) == 4
        assert data["comparisons"]["candidate"]["both_correct"] == 1
        for profile in data["models"].values():
            assert profile["input_tokens"] == 100 and profile["output_tokens"] == 8
            assert profile["confirmed_sessions"] == 2 and profile["cached_input_ratio"] == 0.6
            assert profile["accuracy_completed"] == 0.5
            assert profile["profile"]["inventory_only"] and profile["profile"]["tier"] is None
        for row in data["trials"]:
            assert row["correct"] is (row["category"] == "extraction")
            assert row["failure"] is None
            assert row["native"] == {
                "exit_code": 0,
                "terminated_by_harness": False,
                "terminal_event": "turn.completed",
                "warning_items": 1,
                "answer_status": "extracted",
                "failure_stage": None,
                "event_counts": {
                    "thread.started": 1,
                    "turn.started": 1,
                    "item.completed": 3,
                    "turn.completed": 1,
                },
                "item_counts": {"error": 1, "agent_message": 1, "reasoning": 1},
            }
            (size,) = row["request_sizes"]
            assert size["complete"] and size["rejection_stage"] is None
            assert size["received_bytes"] == size["declared_bytes"] > legacy
    else:
        assert len(sent) == int(fault == "rate_limit")
        assert not data["finished_schedule"] and len(tokens) == 1
        assert (
            data["trials"][0]["failure"]
            == {
                "no_catalog": "fresh_catalog_required",
                "rate_limit": "rate_limit_exceeded",
                "old_limit": "request_size_limit",
                "chunked_limit": "request_size_limit",
                "different_model": "model_mismatch",
            }[fault]
        )
        if limit == legacy:
            (row,) = data["trials"]
            assert row["model"] == "baseline" and row["upstream_calls"] == 0
            assert row["input_tokens"] is None and not row["model_confirmed"]
            (size,) = row["request_sizes"]
            assert not size["complete"]
            if fault == "old_limit":
                assert size["rejection_stage"] == "content_length"
                assert size["received_bytes"] == 0
                assert size["declared_bytes"] == len(
                    encode(startup("baseline", workload()[0].prompt))
                )
            else:
                assert size["rejection_stage"] == "body_read"
                assert size["received_bytes"] == legacy + 1 and size["declared_bytes"] is None


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["exact", "declared", "understated", "chunked"])
async def test_evaluation_hard_boundary_and_diagnostics(mode):
    raw = encode(startup("gpt-6.3-astra", workload()[0].prompt))
    # Include multibyte environment metadata. Trailing JSON whitespace fills the boundary.
    assert len(raw.decode()) < len(raw)
    raw += b" " * (MAX_REQUEST_BYTES - len(raw) + int(mode != "exact"))
    headers = {"content-type": "application/json"}
    if mode != "chunked":
        headers["content-length"] = str(5 if mode == "understated" else len(raw))
    seen = False

    async def receive():
        nonlocal seen
        assert not seen and mode != "declared"
        seen = True
        return {"type": "http.request", "body": raw, "more_body": False}

    metrics = GatewayMetrics()
    if mode == "exact":
        assert await read_body(receive, Headers(headers), MAX_REQUEST_BYTES, metrics) == raw
    else:
        with pytest.raises(GatewayError) as caught:
            await read_body(receive, Headers(headers), MAX_REQUEST_BYTES, metrics)
        assert caught.value.status == 413 and caught.value.code == "request_size_limit"
    event = transport_event(metrics, passthrough=True)
    assert "private-fixture" not in json.dumps(event)
    size = event["request_size"]
    assert size["limit_bytes"] == MAX_REQUEST_BYTES
    assert size["complete"] == seen
    assert size["received_bytes"] == (len(raw) if seen else 0)
    assert event["failure_stage"] == {
        "declared": "request_content_length",
        "exact": None,
    }.get(mode, "request_body_read")


@pytest.mark.anyio
async def test_cancellation_terminates_owned_child(monkeypatch, tmp_path):
    started = asyncio.Event()
    stopped = []

    class Child:
        returncode = None
        stdout = asyncio.StreamReader()

        def send_signal(self, sig):
            stopped.append(sig)
            self.returncode = -sig
            self.stdout.feed_eof()

        async def wait(self):
            return self.returncode

    async def spawn(*args, **kw):
        started.set()
        return Child()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    trial = Trial(Batch(PLAN), "baseline", workload()[0])
    task = asyncio.create_task(
        native._execute(
            Codex("fake", "0.168.0", True, True),
            trial,
            Listener("http://127.0.0.1:8888/v1", None),
            secrets.token_hex(32),
            tmp_path,
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(stopped) == 1
    assert trial.native.terminated_by_harness and trial.native.exit_code == -stopped[0]
