"""Offline paired Codex context benchmark coverage using synthetic providers."""

import asyncio
import json
import shlex
import subprocess
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from contextflux import cli
from contextflux.core.compatibility import VOCABULARIES, TokenizerRegistry, locally_available
from contextflux.core.config import Settings
from contextflux.evaluation import context_benchmark as benchmark
from contextflux.evaluation.context_benchmark import ContextPlan, _preserved, run_offline
from contextflux.evaluation.context_workload import (
    CATEGORIES,
    EXEC_RESULT_HEADER,
    EXTRACTION_CLOSE,
    EXTRACTION_COMMAND,
    EXTRACTION_OPEN,
    EXTRACTION_SWEEP_RECORDS,
    extraction_case,
    workload,
)
from contextflux.gateway.app import create_app
from contextflux.integrations.codex import SESSION_HEADER
from contextflux.providers.base import encode
from contextflux.proxy import Listener


def test_workload_is_fixed_native_shaped_and_contains_all_categories():
    cases = workload()
    assert tuple(case.category for case in cases) == CATEGORIES
    assert tuple(case.key for case in cases) == tuple(case.key for case in workload())
    assert all(case.bodies("gpt-6.3-astra", "medium") for case in cases)
    assert all(
        any(
            item.get("type") == "function_call_output"
            for item in case.bodies("m", "medium")[-1]["input"]
        )
        for case in cases
    )
    assert cases[5].cache_read_fraction == 0.4
    assert len(cases[5].bodies("m", "medium")) == 2


def test_schedule_pairs_same_workload_in_seeded_balanced_order():
    plan = ContextPlan(model="gpt-6.3-astra", tasks=4, seed=17)
    first = list(plan.schedule())
    second = list(plan.schedule())
    assert first == second
    assert all(set(modes) == {"passthrough", "optimized"} for _, modes in first)
    assert sum(modes[0] == "optimized" for _, modes in first) == 2
    for case, _modes in first:
        baseline = case.bodies(plan.model, plan.effort)
        optimized = case.bodies(plan.model, plan.effort)
        assert baseline == optimized


def test_offline_pair_reports_mock_usage_cache_and_private_aggregates():
    result = asyncio.run(
        run_offline(ContextPlan(model="gpt-6.3-astra", tasks=6, tokenizer_policy="strict"))
    )
    assert result["source"] == "mock"
    assert result["completed_pairs"] == 6
    assert result["modes"]["passthrough"]["completed"] == 6
    assert result["modes"]["optimized"]["completed"] == 6
    assert result["correctness_semantics"].startswith("Offline mock emits the fixture oracle")
    assert result["modes"]["optimized"]["usage_source"] == "mock_provider"
    assert result["modes"]["passthrough"]["provider_usage"]["cached_input_tokens"]["total"] > 0
    assert result["modes"]["passthrough"]["provider_usage"]["cache_write_input_tokens"]["total"] > 0
    encoded = json.dumps(result)
    assert all(
        case.prompt not in encoded and case.expected not in encoded
        for case in workload()
        if len(case.expected) > 3
    )
    assert EXTRACTION_COMMAND not in encoded and "record-042" not in encoded
    assert "synthetic-account" not in encoded
    assert "fixture_read" not in encoded


@pytest.mark.parametrize(
    "fault, expected",
    [("rate_limit", "rate_limit_exceeded"), ("interrupted", "upstream_stream_protocol")],
)
def test_offline_pair_records_failure_and_stops_schedule(fault, expected):
    plan = ContextPlan(model="gpt-6.3-astra", tasks=3)
    result = asyncio.run(run_offline(plan, faults={("json-extraction-1", "passthrough", 0): fault}))
    assert not result["finished_schedule"]
    assert result["completed_pairs"] == 0
    assert result["trials"][0]["failure"] == expected
    assert result["trials"][0]["failure_source"] == "provider"
    assert result["trials"][0]["correct"] is None
    assert len(result["trials"]) == 1


def test_offline_global_inference_budget_is_enforced_before_provider_dispatch():
    plan = ContextPlan(model="gpt-6.3-astra", tasks=6, max_inference_requests=12)
    result = asyncio.run(run_offline(plan))
    assert not result["all_trials_complete"]
    assert result["inference_requests"] <= plan.max_inference_requests
    assert any(row["failure"] == "benchmark_request_limit" for row in result["trials"])
    for row in result["trials"]:
        if row["failure"]:
            assert row["failure_source"] == "local_limit"
            assert row["failure_categories"] == {"benchmark_request_limit": 1}
    pair = result["pairs"][-1]
    assert not pair["complete"] and pair["input_tokens_delta"] is None


def test_per_trial_limit_keeps_partial_usage_out_of_task_totals():
    plan = ContextPlan(tasks=1, max_trial_requests=1)
    result = asyncio.run(run_offline(plan))
    failed = result["trials"][-1]
    assert failed["failure"] == "trial_limit"
    assert failed["failure_source"] == "local_limit"
    assert failed["failure_categories"] == {"trial_limit": 1}
    assert failed["upstream_requests"] == failed["inference_admissions"] == 1
    assert failed["request_count"] == 2
    assert failed["provider_usage_scope"] == "partial"
    assert failed["provider_usage"]["input_tokens"]["samples"] == 1
    assert failed["provider_usage"]["input_tokens"]["total"] > 0
    assert failed["provider_total_task_tokens"] is None and failed["correct"] is None
    assert result["completed_pairs"] == 0
    pair = result["pairs"][-1]
    assert pair["provider_total_task_tokens_delta_optimized_minus_passthrough"] is None


@pytest.mark.parametrize("record_count", EXTRACTION_SWEEP_RECORDS)
def test_extraction_command_matches_the_mock_output_and_oracle(tmp_path, record_count):
    case = extraction_case(record_count)
    ((relative, source),) = case.snapshot
    path = tmp_path / relative
    path.parent.mkdir()
    path.write_text(source, encoding="utf-8")
    args = shlex.split(EXTRACTION_COMMAND)
    execution = subprocess.run(
        [sys.executable, *args[1:]], cwd=tmp_path, text=True, capture_output=True, check=True
    )
    output = execution.stdout
    assert execution.stderr == "" and len(output.encode()) == case.expected_stdout_bytes
    assert output == EXTRACTION_OPEN + source + EXTRACTION_CLOSE
    assert case.turns[-1][0].output == EXEC_RESULT_HEADER + output
    rows = json.loads(output.removeprefix(EXTRACTION_OPEN).removesuffix(EXTRACTION_CLOSE))
    assert len(rows) == record_count
    (selected,) = (row["id"] for row in rows if row["count"] == 17)
    assert case.correct(selected) and not case.correct("record-041")


@pytest.mark.parametrize(
    "suffix, reason, completeness, truncation",
    [
        (
            "synthetic-private-result\n",
            "non_json_output",
            "no_complete_json_detected",
            {"no_marker_seen": 1},
        ),
        (
            "Warning: truncated output (original token count: 8123)\n"
            "... 1234 bytes omitted ...\nsynthetic-private-result\n",
            "truncated_output",
            "marked_truncated",
            {"warning": 1, "omission": 1},
        ),
    ],
)
def test_abstention_evidence_survives_paired_report(
    monkeypatch, suffix, reason, completeness, truncation
):
    # Source-shaped truncation plus a short-text reproduction of the live skip.
    # Neither fixture asserts anything about the body of the real live request.
    cases = workload()
    case = cases[0]
    call = replace(case.turns[1][0], output=EXEC_RESULT_HEADER + suffix)
    cases = (replace(case, turns=((), (call,))), *cases[1:])
    monkeypatch.setattr(benchmark, "workload", lambda: cases)
    monkeypatch.setattr(
        TokenizerRegistry,
        "proxies",
        staticmethod(
            lambda: tuple(
                SimpleNamespace(name=name, encode_ordinary=str.encode) for name in VOCABULARIES
            )
        ),
    )
    report = json.loads(
        json.dumps(
            asyncio.run(run_offline(ContextPlan(tasks=1, tokenizer_policy="conservative-estimate")))
        )
    )
    assert report["completed_pairs"] == 1
    for trial in report["trials"]:
        started, after_tool = trial["tool_output_diagnostics"]
        baseline = trial["mode"] == "passthrough"
        assert started["capture_enabled"] and started["body_read_complete"]
        assert started["tool_outputs"]["detection_performed"]
        assert started["tool_outputs"]["decisions"]["output_items"] == 0
        assert started["skip_reason"] == (
            "optimization_disabled" if baseline else "no_tool_outputs"
        )
        assert after_tool["eligible"] in (False, None)
        assert after_tool["skip_reason"] == ("optimization_disabled" if baseline else reason)
        diagnostic = after_tool["tool_outputs"]
        assert diagnostic["analysis_stage"] == ("structural_probe" if baseline else "optimizer")
        assert diagnostic["items"]["function_call_output"] == 1
        assert diagnostic["representations"] == {"string": 1}
        assert diagnostic["formats"] == {"unified_exec": 1}
        assert sum(diagnostic["sizes"].values()) == 1
        assert diagnostic["json_candidate_count"] == 0
        assert diagnostic["payload_completeness"] == {completeness: 1}
        assert diagnostic["truncation"] == truncation
        assert diagnostic["rejected"] == {reason: 1}
        assert trial["request_bytes"]["reduced"] == 0
    encoded = json.dumps(report)
    assert "synthetic-private-result" not in encoded and case.prompt not in encoded
    assert "original token count: 8123" not in encoded and "1234 bytes omitted" not in encoded


@pytest.mark.anyio
async def test_pair_does_not_attribute_provider_delta_to_unexposed_fixture():
    plan = ContextPlan(tasks=1)
    case = workload()[0]
    budget = benchmark._Budget(6)
    rows = []
    profiles = {}
    for mode, output in (
        ("passthrough", '{"id":"record-042","source":"redacted-fixture-control"}'),
        ("optimized", "record-042\n"),
    ):
        trial = benchmark.ContextTrial(plan, case, mode, budget)
        token = "synthetic-gateway-key-" * 4
        app = create_app(
            Settings(
                gateway_keys={"session": token},
                models=[],
                openai_api_key=None,
                anthropic_api_key=None,
                gemini_api_key=None,
                responses_optimize=mode == "optimized",
            ),
            responses_only=True,
            subscription=True,
            diagnostics=True,
            trial=trial,
            observe=trial.observe,
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    content=benchmark._mock_sse(plan.model, case, req.content),
                    headers={"content-type": "text/event-stream"},
                )
            ),
        )
        first, second = case.bodies(plan.model, plan.effort)
        second["input"][-1]["output"] = EXEC_RESULT_HEADER + output
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://local"
            ) as client,
        ):
            for body in (first, second):
                response = await client.post(
                    "/v1/responses",
                    content=encode(body),
                    headers={
                        SESSION_HEADER: token,
                        "authorization": "Bearer synthetic-native",
                        "chatgpt-account-id": "synthetic-account",
                        "content-type": "application/json",
                    },
                )
                assert response.status_code == 200
        rows.append(trial.result(1.0, case.expected))
        profiles[case.key, mode] = trial.exposure.comparison_key()
    report = benchmark.build_report(plan, rows, source="mock", schedule=[], profiles=profiles)
    (pair,) = report["pairs"]
    assert pair["complete"] and pair["opportunity"] == "exposure_incomplete"
    assert pair["fixture_exposure"] == dict.fromkeys(
        ("passthrough", "optimized"), "partial_or_filtered"
    )
    assert pair["input_tokens_delta"] is None and pair["bytes_saved"] is None
    assert rows[1]["optimizer_outcome"] == "abstained" and rows[1]["failure"] is None
    assert all(row["correct"] and row["provider_total_task_tokens"] for row in rows)
    assert "redacted-fixture-control" not in json.dumps(report)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body, status, stage",
    [
        (b'{"private-diagnostic":', 400, "json_decode"),
        (b'{"private-diagnostic":1}', 422, "responses_schema"),
    ],
)
async def test_rejected_requests_keep_fixed_diagnostics_without_tool_scan(body, status, stage):
    plan = ContextPlan(tasks=1)
    trial = benchmark.ContextTrial(plan, workload()[0], "optimized", benchmark._Budget(6))
    token = "synthetic-key-" * 4
    app = create_app(
        Settings(
            gateway_keys={"session": token},
            models=[],
            openai_api_key=None,
            gemini_api_key=None,
            anthropic_api_key=None,
        ),
        responses_only=True,
        subscription=True,
        diagnostics=True,
        observe=trial.observe,
        trial=trial,
        transport=httpx.MockTransport(lambda _: pytest.fail("Unexpected upstream")),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as local,
    ):
        headers = {"content-type": "application/json"}
        assert (await local.post("/v1/responses", headers=headers, content=body)).status_code == 401
        reply = await local.post(
            "/v1/responses", headers=headers | {SESSION_HEADER: token}, content=body
        )
        assert reply.status_code == status
    (record,) = trial.result(0, None)["tool_output_diagnostics"]
    assert record["request"] == 1 and record["body_read_complete"] and record["capture_enabled"]
    assert record["validation_stage"] == stage and record["validation_category"]
    assert not record["tool_outputs"]["detection_performed"]
    assert record["tool_outputs"]["json_candidate_count"] is None
    assert "private-diagnostic" not in json.dumps(record)


@pytest.mark.skipif(
    not all(locally_available(name) for name in VOCABULARIES),
    reason="both offline Tiktoken vocabularies are required",
)
def test_compression_and_negative_controls_verify_actual_forwarded_wires():
    report = asyncio.run(run_offline(ContextPlan(tokenizer_policy="conservative-estimate")))
    assert report["completed_pairs"] == 8 and report["inference_requests"] == 22
    rows = {row["category"]: row for row in report["trials"] if row["mode"] == "optimized"}
    extraction = rows["json_extraction"]
    wire = extraction["request_bytes"]
    assert wire["original"] > 8_000 and wire["reduced"] > wire["original"] * 0.30
    assert extraction["techniques"] == {"json_minify": 1}
    assert extraction["preservation_checks"] == 2 and extraction["correct"]
    first, second = extraction["tool_output_diagnostics"]
    assert first["skip_reason"] == "no_tool_outputs"
    assert second["eligible"] and second["tool_outputs"]["decisions"]["framed_json_candidates"] == 1
    for name in VOCABULARIES:
        assert extraction["local_estimates"][f"proxy:{name}"]["saved"] > 1_000
    debugging = rows["multi_turn_debugging"]
    assert debugging["abstention_reasons"] == {"below_threshold": 1, "non_json_output": 1}
    assert debugging["request_bytes"]["reduced"] == 0 and debugging["preservation_checks"] == 2
    assert debugging["correct"] and debugging["cache_prefix_stable"]
    repeated = rows["repeated_tool_outputs"]
    assert repeated["cache_prefix_stable"] and repeated["cache_replayed_items"] == 1
    assert repeated["preservation_checks"] == 2 and repeated["techniques"] == {"json_minify": 2}


def test_wire_verifier_protects_json_lexemes_native_metadata_and_envelope():
    def wire(result, *, call_id="fixture", enabled=True):
        return encode(
            {
                "native_extension": {"enabled": enabled},
                "input": [{"type": "function_call_output", "call_id": call_id, "output": result}],
            }
        )

    original = wire(EXEC_RESULT_HEADER + '{\n "a": 1e0, "a": true, "b": "a b\\u0020" }\n')
    compact = EXEC_RESULT_HEADER + '{"a":1e0,"a":true,"b":"a b\\u0020"}\n'
    assert _preserved(original, wire(compact), optimized=True)
    assert not _preserved(original, wire(compact), optimized=False)
    for mutation in (
        compact.replace("1e0", "1.0"),
        compact.replace('"a":true,', ""),
        compact.replace('"a":1e0,"a":true', '"a":true,"a":1e0'),
        compact.replace(r"\u0020", " "),
        compact.replace("a b", "ab"),
        compact.replace("code 0", "code 1"),
        compact.rstrip(),
    ):
        assert not _preserved(original, wire(mutation), optimized=True)
    assert not _preserved(original, wire(compact, call_id="wrong"), optimized=True)
    assert not _preserved(original, wire(compact, enabled=1), optimized=True)


def test_multi_turn_provider_failure_stops_before_following_tool_output():
    plan = ContextPlan(model="gpt-6.3-astra", tasks=6)
    _, repeated_modes = next(
        (case, modes) for case, modes in plan.schedule() if case.key == "repeated-tool-outputs-1"
    )
    mode = repeated_modes[0]
    result = asyncio.run(
        run_offline(
            plan,
            faults={("repeated-tool-outputs-1", mode, 0): "rate_limit"},
        )
    )
    assert len(result["trials"]) == 11
    assert result["inference_requests"] == 13
    assert result["trials"][-1]["failure"] == "rate_limit_exceeded"


def test_cli_offline_pair_is_default_and_emits_json(capsys):
    assert cli.main(["evaluate", "--optimization-pair", "--tasks", "1"]) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["source"] == "mock"
    assert report["completed_pairs"] == 1
    assert "no provider was contacted" in captured.err


def test_cli_requires_explicit_flag_for_live_pair(monkeypatch, capsys):
    import contextflux.evaluation.context_benchmark as benchmark

    def forbidden(*args, **kwargs):
        pytest.fail("live runner was called without authorization")

    monkeypatch.setattr(benchmark, "run_subscription", forbidden)
    assert cli.main(["evaluate", "--optimization-pair", "--tasks", "1"]) == 0
    assert "source=mock" in capsys.readouterr().err


@pytest.mark.parametrize(
    "per_trial, shared, expected, counts",
    [(4, 8, None, [4, 4]), (3, 6, "trial_limit", [3]), (4, 6, "benchmark_request_limit", [4, 2])],
)
def test_opt_in_native_pair_uses_same_fixture_and_enforces_both_caps(
    tmp_path, monkeypatch, capsys, per_trial, shared, expected, counts
):
    binary = tmp_path / "fake-codex"
    binary.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
if args == ["--version"]:
    print("codex 0.168.0")
elif args == ["--help"]:
    print("--config --no-daemon")
elif args == ["login", "status"]:
    print("Logged in using ChatGPT")
else:
    assert "--ephemeral" in args and "--no-daemon" in args and "--json" in args
    assert args[args.index("--sandbox") + 1] == "read-only"
    assert args[args.index("-m") + 1] == "gpt-6.3-astra"
    assert "python3 -B -c" in args[-1] and "data/records.json" in args[-1]
    assert "OPENAI_API_KEY" not in os.environ
    assert any("request_max_retries=0" in arg and "stream_max_retries=0" in arg for arg in args)
    rows = json.loads(Path("data/records.json").read_text())
    answer, = (row["id"] for row in rows if row["count"] == 17)
    print(json.dumps({"type":"item.completed", "item":{"type":"command_execution","id":"tool-1"}}))
    print(json.dumps({"type":"item.completed", "item":{"type":"agent_message","text":answer}}))
    print(json.dumps({"type":"turn.completed"}))
""",
        encoding="utf-8",
    )
    binary.chmod(0o700)
    monkeypatch.setattr("contextflux.integrations.codex.shutil.which", lambda name: str(binary))
    monkeypatch.setenv("OPENAI_API_KEY", "private-api-key")
    monkeypatch.setenv("CONTEXTFLUX_MODELS", "[]")
    monkeypatch.delenv("CONTEXTFLUX_MAX_REQUEST_BYTES", raising=False)
    monkeypatch.delenv("CONTEXTFLUX_EVALUATION_MAX_REQUEST_BYTES", raising=False)
    inbound, upstream = [], []

    @asynccontextmanager
    async def fake_serve(config, port, *, private, subscription, diagnostics, trial):
        assert private and subscription and diagnostics and not config.openai_api_key
        assert config.routing_mode == "strict"
        assert config.responses_optimize == (trial.mode == "optimized")
        token = config.gateway_keys["session"].get_secret_value()

        def mock(request):
            assert SESSION_HEADER not in request.headers
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "slug": trial.model,
                                "visibility": "list",
                                "supported_reasoning_levels": [{"effort": trial.effort}],
                            }
                        ]
                    },
                )
            upstream.append(request.content)
            return httpx.Response(
                200,
                content=benchmark._mock_sse(trial.model, trial.case, request.content),
                headers={"content-type": "text/event-stream"},
            )

        app = create_app(
            config,
            responses_only=True,
            subscription=True,
            diagnostics=diagnostics,
            trial=trial,
            observe=trial.observe,
            transport=httpx.MockTransport(mock),
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1",
                headers={
                    SESSION_HEADER: token,
                    "authorization": "Bearer synthetic-native",
                    "chatgpt-account-id": "private-account",
                },
            ) as local,
        ):
            assert (await local.get("/v1/models?client_version=0.168.0")).status_code == 200
            startup, body = trial.case.bodies(trial.model, trial.effort)
            for index in range(4):
                raw = encode(body if index else startup)
                inbound.append(raw)
                reply = await local.post(
                    "/v1/responses",
                    content=raw,
                    headers={"content-type": "application/json", "thread-id": "private-thread"},
                )
                if reply.status_code != 200:
                    assert reply.json()["error"]["code"] == expected
                    break
            yield Listener("http://127.0.0.1:9999/v1", None, app.state.codex_catalog)

    monkeypatch.setattr("contextflux.proxy.serve", fake_serve)
    assert cli.main(
        [
            "evaluate",
            "--optimization-pair",
            "--tasks",
            "1",
            "--run-subscription",
            "--max-trial-requests",
            str(per_trial),
            "--max-inference-requests",
            str(shared),
        ]
    ) == int(expected is not None)
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert "private-" not in output.out + output.err and "record-042" not in output.out
    assert [row["upstream_requests"] for row in report["trials"]] == counts
    assert all(row["native_tool_calls"] == 1 for row in report["trials"])
    assert len(upstream) == sum(counts)
    assert report["trials"][-1]["failure"] == expected
    for row in report["trials"]:
        assert len(row["tool_output_diagnostics"]) == row["request_count"]
        startup, tool_result = row["tool_output_diagnostics"][:2]
        assert startup["capture_enabled"] and startup["tool_outputs"]["detection_performed"]
        assert startup["tool_outputs"]["json_candidate_count"] == 0
        assert startup["tool_outputs"]["decisions"]["output_items"] == 0
        assert tool_result["tool_outputs"]["formats"] == {"unified_exec": 1}
        assert tool_result["tool_outputs"]["json_candidate_count"] == 1
        assert tool_result["tool_outputs"]["payload_completeness"] == {"complete_json": 1}
        assert tool_result["tool_outputs"]["truncation"] == {"no_marker_seen": 1}
    if expected:
        assert report["trials"][-1]["provider_usage_scope"] == "partial"
        assert "observed usage is partial" in output.err
        assert report["completed_pairs"] == 0
        blocked = report["trials"][-1]["tool_output_diagnostics"][-1]
        assert blocked["request_error"] == expected
        assert blocked["tool_outputs"]["detection_performed"]
        assert blocked["tool_outputs"]["analysis_stage"] == "not_run"
    else:
        assert inbound[:4] == inbound[4:]
        assert report["completed_pairs"] == 1
        assert all(row["correct"] for row in report["trials"])


@pytest.mark.parametrize("per_trial, shared", [(0, 2), (13, 2), (2, 5)])
def test_invalid_caps_are_rejected_before_cli_execution(capsys, per_trial, shared):
    assert (
        cli.main(
            [
                "evaluate",
                "--optimization-pair",
                "--tasks",
                "1",
                "--max-trial-requests",
                str(per_trial),
                "--max-inference-requests",
                str(shared),
            ]
        )
        == 2
    )
    assert "cap must be" in capsys.readouterr().err


def test_existing_model_comparison_still_requires_candidate(capsys):
    assert cli.main(["evaluate"]) == 2
    assert "requires at least one --candidate" in capsys.readouterr().err
