"""Private subscription model discovery and Responses Lite startup with synthetic evidence."""

import json
import secrets
from contextlib import asynccontextmanager
from copy import deepcopy

import httpx
import pytest

from contextflux.core.config import Settings
from contextflux.gateway.app import create_app
from contextflux.integrations.codex import SESSION_HEADER, IndependentExec
from contextflux.integrations.startup import classify_exec, evaluate_start
from contextflux.metrics.session import SessionStats
from contextflux.metrics.storage import read_sessions, save_session
from contextflux.providers.base import encode
from contextflux.proxy import transport_event
from contextflux.routing.complexity import extract_task

GET = "/v1/models?client_version=0.168.0"
POST = "/v1/responses"
SECRET = secrets.token_hex(32)
AUTH = secrets.token_hex(32)
HEADERS = {
    SESSION_HEADER: SECRET,
    "authorization": "Bearer " + AUTH,
    "chatgpt-account-id": "private-account",
    "session-id": "private-session",
}
TASK = "Extract the number only: count=17"
BASE = {
    "minimal_client_version": "0.153.0",
    "supported_in_api": False,
    "visibility": "list",
    "support_verbosity": True,
    "shell_type": "unified_exec",
    "input_modalities": ["text", "image"],
    "context_window": 272000,
    "use_responses_lite": True,
    "supports_reasoning_effort_updates": True,
    "supports_parallel_tool_calls": True,
    "tool_mode": "code_mode_only",
    "model_messages": {"instructions_template": "private-model-instructions"},
    "default_reasoning_level": "low",
    "display_name": "private-description",
}
ROWS = [
    BASE
    | {
        "slug": name,
        "supported_reasoning_levels": [{"effort": e, "description": "private"} for e in efforts],
    }
    for name, efforts in [
        ("synthetic-original", ("low", "medium", "high")),
        ("synthetic-alternative", ("low", "medium")),
    ]
]
PAYLOAD = {"models": ROWS}
TOOL = {
    "type": "additional_tools",
    "id": "at_1de0c748-c537-5c68-a092-16e623abdd38",
    "role": "developer",
    "tools": [
        {
            "type": "namespace",
            "name": "functions",
            "description": "",
            "tools": [
                {
                    "type": "custom",
                    "name": "exec",
                    "description": "private-tool",
                    "format": {"type": "grammar", "syntax": "lark", "definition": "private"},
                }
            ],
        }
    ],
}
USER = {
    "type": "message",
    "role": "user",
    "id": "msg_input_d2249287-bbfe-4c16-b901-4b0f63163134",
    "content": [{"type": "input_text", "text": TASK}],
}
PREFIX = [
    TOOL,
    {
        "type": "message",
        "role": "developer",
        "id": "msg_private",
        "content": [{"type": "input_text", "text": "private-instructions"}],
    },
    {
        "type": "message",
        "role": "user",
        "content": [
            {"type": "input_text", "text": "<environment_context>private</environment_context>"}
        ],
    },
    USER,
]


def request(effort):
    return {
        "input": deepcopy(PREFIX)
        + [{"type": "configuration_update", "reasoning": {"effort": effort}}],
        "model": "synthetic-original",
        "prompt_cache_key": "private-session",
        "stream": True,
        "parallel_tool_calls": True,
        "reasoning": {"effort": effort},
        "store": False,
    }


@asynccontextmanager
async def gateway(
    byte_tokenizer, replies, effort="high", only=False, assertions=True, same_tier=False
):
    calls = []
    samples = []

    def handler(req):
        calls.append(req)
        assert req.headers["authorization"] == HEADERS["authorization"]
        assert SESSION_HEADER not in req.headers
        if req.method == "GET":
            return replies.pop(0)
        assert not only
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b'data: {"type":"response.completed","response":{"status":"completed"}}\n\n',
        )

    pre = classify_exec(IndependentExec(TASK, "synthetic-original", effort))
    models = (
        [
            {
                "model_id": row["slug"],
                "provider": "openai",
                "tier": "advanced" if same_tier or row is ROWS[0] else "standard",
                "capabilities": ["codex_initialization", "tool_namespaces", "custom_tools"],
            }
            for row in ROWS
        ]
        if assertions
        else []
    )
    cfg = Settings(
        routing_mode="shadow",
        models=models,
        gateway_keys={"session": SECRET},
        openai_api_key=None,
        anthropic_api_key=None,
        gemini_api_key=None,
    )
    app = create_app(
        cfg,
        subscription=True,
        responses_only=True,
        diagnostics=True,
        independent_task=True,
        pre_session=pre,
        observe=samples.append,
        transport=httpx.MockTransport(handler),
        resolve=lambda *a, **kw: byte_tokenizer,
        catalog_only=only,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost", headers=HEADERS
        ) as c,
    ):
        yield c, calls, samples, app.state.codex_catalog


@pytest.mark.anyio
@pytest.mark.parametrize("effort", ["high", "low"])
async def test_two_200_discoveries_then_startup(byte_tokenizer, effort, monkeypatch, tmp_path):
    body = request(effort)
    responses = [httpx.Response(200, json=PAYLOAD) for _ in range(2)]
    async with gateway(byte_tokenizer, responses, effort) as (local, calls, samples, catalog):
        for _ in range(2):
            assert (await local.get(GET)).json() == PAYLOAD
            r = samples[-1].catalog
            assert r.schema_recognized and r.response_received
            assert r.dotted_versions == r.records_parsed == r.valid == r.accepted == 2
            assert r.publication == "published" and r.binding == "bound"
        assert (await local.post(POST, json=body)).status_code == 200
        assert len(calls) == 3 and calls[-1].content == encode(body)
        m = samples[-1]
        d = m.shadow
        assert d.category == "simple" and d.confidence == 0.96
        assert d.catalog_status == "available" and m.catalog.snapshot_age_seconds is not None
        assert d.gateway_guard == "stateful" and "other_item" not in d.protections
        assert {"additional_tools", "configuration_update", "admitted_user_input"} <= set(
            d.protections
        )
        a = d.readiness
        assert a.catalog_valid and a.requested_identified and not a.switching_enabled
        assert a.candidates == a.initialization_matches == a.context_matches == a.tool_matches == 1
        assert a.cli_effort == a.reasoning_effort == effort
        if effort == "high":
            assert d.reason == "reasoning_required" and d.abstained
            assert a.reasoning_matches == a.joint_matches == 0
            assert "capability_mismatch" in a.blockers
        else:
            assert d.recommended_model == "synthetic-alternative" and not a.blockers
            assert a.reasoning_matches == a.joint_matches == 1
        stats = SessionStats(auth_mode="subscription")
        for metric in samples:
            stats.record(metric)
        db = tmp_path / "db"
        monkeypatch.setenv("CONTEXTFLUX_STATS_DB", str(db))
        save_session(stats)
        saved = read_sessions(last=True)[0]
        assert (
            saved.shadow.first_gateway.readiness == a and saved.shadow.last_discovery.accepted == 2
        )
        telemetry = json.dumps([transport_event(sample, passthrough=False) for sample in samples])
        for value in ["synthetic-original", "synthetic-alternative", TASK, "private", SECRET, AUTH]:
            assert value not in telemetry and value.encode() not in db.read_bytes()
    assert catalog.inventory()["models"] == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "second,status,publication",
    [
        ({"models": []}, 200, "empty"),
        ({"models": [None, {}]}, 200, "rejected"),
        ({"models": [ROWS[0], ROWS[0]]}, 200, "rejected"),
        ({"models": [BASE | {"slug": "hidden", "visibility": "hide"}]}, 200, "rejected"),
        ({"models": [ROWS[0] | {"minimal_client_version": "0.169.0"}]}, 200, "rejected"),
        ({"models": "not a list"}, 502, "invalid_schema"),
        ({"data": []}, 502, "invalid_schema"),
    ],
)
async def test_bad_refresh_drops_previous_snapshot(byte_tokenizer, second, status, publication):
    replies = [httpx.Response(200, json=payload) for payload in [PAYLOAD, second]]
    async with gateway(byte_tokenizer, replies, "low") as (local, _, samples, catalog):
        await local.get(GET)
        assert (await local.get(GET)).status_code == status
        assert samples[-1].catalog.publication == publication
        assert not catalog.inventory()["models"]
        await local.post(POST, json=request("low"))
        assert samples[-1].shadow.abstained
        assert not samples[-1].shadow.readiness.catalog_valid


@pytest.mark.anyio
async def test_native_inventory_can_publish_without_any_shadow_candidates(byte_tokenizer):
    # Synthetic shapes that reproduced nine access_program rejections under the old filter.
    programs = [
        {"cyber": ["daybreak_red"]},
        {"cyber": ["private-future"]},
        {"cyber": ["standard"], "private-extension": []},
    ]
    rows = [
        ROWS[0]
        | {
            "slug": f"synthetic-{i}",
            "visibility": "list" if i < 9 else "hide",
            "available_access_programs": programs[i % 3] if i < 9 else None,
        }
        for i in range(13)
    ]
    payload = encode({"models": rows})
    reply = httpx.Response(200, content=payload, headers={"content-type": "application/json"})
    async with gateway(byte_tokenizer, [reply], only=True, assertions=False) as (
        local,
        calls,
        samples,
        catalog,
    ):
        response = await local.get(GET)
        assert response.status_code == 200 and response.content == payload and len(calls) == 1
        report = samples[-1].catalog
        assert report.records_parsed == report.dotted_versions == report.valid == 13
        assert report.publication == "published" and report.binding == "bound"
        assert report.rejected == {"hidden": 4} and report.availability_rejections == 4
        assert report.accepted == report.inventory_only == 9
        assert report.access_program_shapes == {
            "specialized": 3,
            "unknown_only": 3,
            "standard": 3,
            "null": 4,
        }
        assert report.with_unknown_programs == report.with_extra_program_fields == 3
        inventory = catalog.inventory()
        assert len(inventory["models"]) == 9 and all(
            m["inventory_only"] for m in inventory["models"]
        )
        event = transport_event(samples[-1], passthrough=False)
        assert "private" not in json.dumps([inventory, event])
        assert "synthetic" not in json.dumps(event)
        assert catalog.lookup("private-account")[1] == "available"
        assert catalog.lookup("different") == (None, "unavailable")
        assert not catalog.inventory()["models"]


@pytest.mark.anyio
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("choice", ["daybreak_blue", "private-unknown"])
async def test_inventory_only_blocks_shadow_even_with_operator_capabilities(
    byte_tokenizer, index, choice
):
    rows = deepcopy(ROWS)
    rows[index]["available_access_programs"] = {"cyber": [choice]}
    async with gateway(byte_tokenizer, [httpx.Response(200, json={"models": rows})], "low") as (
        local,
        calls,
        samples,
        catalog,
    ):
        await local.get(GET)
        assert len(catalog.inventory()["models"]) == 2
        body = request("low")
        await local.post(POST, json=body)
        assert calls[-1].content == encode(body)
        d = samples[-1].shadow
        assert d.abstained and d.readiness.catalog_valid and d.readiness.requested_identified
        assert d.reason == ("requested_inventory_only" if index == 0 else "no_compatible_model")
        assert d.readiness.candidates == int(index == 0) and not d.readiness.switching_enabled


@pytest.mark.anyio
@pytest.mark.parametrize("choice", ["standard", "daybreak_blue", "private-unknown"])
async def test_explicit_selection_is_never_rewritten_or_recommended(byte_tokenizer, choice):
    rows = [
        row | {"available_access_programs": {"cyber": ["standard", "daybreak_blue"]}}
        for row in ROWS
    ]
    async with gateway(byte_tokenizer, [httpx.Response(200, json={"models": rows})], "low") as (
        local,
        calls,
        samples,
        _,
    ):
        await local.get(GET)
        body = request("low") | {"access_programs": {"cyber": choice}}
        assert extract_task(body, 100).opaque
        assert (await local.post(POST, json=body)).status_code == 200
        assert calls[-1].content == encode(body)
        d = samples[-1].shadow
        assert d.abstained and d.reason == "unsupported" and "access_programs" in d.protections
        assert "private" not in d.model_dump_json()


@pytest.mark.anyio
async def test_catalog_only_denies_inference(byte_tokenizer):
    async with gateway(byte_tokenizer, [httpx.Response(200, json=PAYLOAD)], only=True) as (
        local,
        calls,
        _,
        catalog,
    ):
        assert (await local.get(GET)).status_code == 200
        assert len(catalog.inventory()["models"]) == 2
        assert (await local.post(POST, json=request("high"))).status_code == 404
        assert len(calls) == 1


@pytest.mark.anyio
async def test_wrong_identity_cannot_inspect_catalog(byte_tokenizer):
    async with gateway(byte_tokenizer, [httpx.Response(200, json=PAYLOAD)], "low") as (
        local,
        _,
        samples,
        catalog,
    ):
        await local.get(GET)
        await local.post(POST, json=request("low"), headers={"chatgpt-account-id": "different"})
        assert samples[-1].catalog.binding == "mismatch"
        assert samples[-1].catalog.accepted == 0
        assert not catalog.inventory()["models"]
        assert samples[-1].shadow.reason == "catalog_unavailable"


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["tool", "window", "protocol", "same_tier", "reasoning"])
async def test_readiness_is_independent_of_primary_veto(byte_tokenizer, failure):
    rows = deepcopy(ROWS)
    if failure == "tool":
        rows[1]["tool_mode"] = "direct"
    elif failure == "window":
        rows[1]["context_window"] = 100
    elif failure == "protocol":
        rows[0]["supports_reasoning_effort_updates"] = False
    elif failure == "reasoning":
        rows[1]["supported_reasoning_levels"] = [{"effort": "medium"}]
        rows[1]["default_reasoning_level"] = "medium"
    async with gateway(
        byte_tokenizer,
        [httpx.Response(200, json={"models": rows})],
        "low",
        same_tier=failure == "same_tier",
    ) as (
        local,
        _,
        samples,
        _,
    ):
        await local.get(GET)
        await local.post(POST, json=request("low"))
        d = samples[-1].shadow
        a = d.readiness
        assert d.abstained and a.candidates == 1 and a.blockers and not a.switching_enabled
        assert a.tool_matches == int(failure != "tool")
        assert a.context_matches == int(failure != "window")
        assert a.reasoning_matches == int(failure != "reasoning")
        if failure == "protocol":
            assert "native_protocol_mismatch" in a.blockers
        if failure == "same_tier":
            assert not a.lower_tier_candidates


@pytest.mark.anyio
async def test_escaped_native_credential_never_reaches_inventory(byte_tokenizer):
    escaped = "".join(f"\\u{ord(char):04x}" for char in AUTH)
    body = encode(PAYLOAD).replace(b"synthetic-original", escaped.encode())
    async with gateway(
        byte_tokenizer,
        [httpx.Response(200, content=body, headers={"content-type": "application/json"})],
    ) as (local, _, samples, catalog):
        response = await local.get(GET)
        assert response.status_code == 502 and AUTH not in response.text
        assert not catalog.inventory()["models"]
        assert samples[-1].failure_stage == "credential_reflection"


@pytest.mark.anyio
async def test_native_discovery_cannot_establish_instruction_compatibility(byte_tokenizer):
    async with gateway(
        byte_tokenizer, [httpx.Response(200, json=PAYLOAD)], "low", assertions=False
    ) as (local, _, samples, _):
        await local.get(GET)
        await local.post(POST, json=request("low"))
        d = samples[-1].shadow
        assert d.catalog_status == "available" and d.abstained
        assert d.readiness.initialization_matches == d.readiness.tool_matches == 0


@pytest.mark.parametrize(
    "item",
    [
        {"type": "configuration_update", "reasoning": {"effort": "low"}},
        TOOL,
        {"type": "arbitrary-private"},
        {"type": "reasoning"},
        {"type": "item_reference"},
        {"type": "function_call_output"},
        {"type": "agent_message"},
        {"type": "context_compaction"},
        {"role": "assistant", "content": "private"},
    ],
)
def test_prior_or_duplicated_control_stays_protected(item):
    body = request("low")
    body["input"].insert(1, item)
    d = evaluate_start(
        classify_exec(IndependentExec(TASK, None)), body, HEADERS, extract_task(body, 20000), None
    )
    assert d.reason in ("unrecognized_prefix", "prior_history") and d.abstained
    assert "private" not in d.model_dump_json()


@pytest.mark.parametrize(
    "fault", ["id", "role", "namespace", "tool", "override", "effort", "config"]
)
def test_strict_additional_tools_and_reasoning_binding(fault):
    body = request("low")
    item = body["input"][0]
    if fault in ("id", "role"):
        item[fault] = "private"
    elif fault == "namespace":
        item["tools"][0]["type"] = "private"
    elif fault == "tool":
        item["tools"][0]["tools"][0]["type"] = "private"
    elif fault == "override":
        body["tools"] = []
    elif fault == "effort":
        body["input"][-1]["reasoning"]["effort"] = "high"
    pre = classify_exec(IndependentExec(TASK, None, "high" if fault == "config" else "low"))
    d = evaluate_start(pre, body, HEADERS, extract_task(body, 20000), None)
    assert d.abstained and d.reason == (
        "reasoning_conflict" if fault in ("effort", "config") else "unrecognized_prefix"
    )
