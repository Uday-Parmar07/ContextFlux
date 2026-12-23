"""Offline Codex catalog projection, publication and explicit inventory checks."""

import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from contextflux import cli, proxy
from contextflux.integrations import catalog as native
from contextflux.integrations.codex import Codex, independent_exec
from contextflux.routing.registry import ModelMetadata, ModelRegistry

ROW = {
    "slug": "synthetic-native",
    "visibility": "list",
    "minimal_client_version": "0.153.0",
    "display_name": "private-name",
    "supported_in_api": False,
    "available_access_programs": {"cyber": []},
    "default_reasoning_level": "low",
    "supported_reasoning_levels": [
        {"effort": v, "description": "private"} for v in ("low", "high")
    ],
    "context_window": 272000,
    "input_modalities": ["text", "image"],
    "supports_parallel_tool_calls": True,
    "supports_reasoning_effort_updates": True,
    "shell_type": "shell_command",
    "use_responses_lite": True,
    "tool_mode": "code_mode_only",
    "model_messages": {"instructions_template": "private-prompt"},
}


def load(rows, registry=None):
    c = native.CodexCatalog(registry or ModelRegistry())
    version, _ = c.begin("private-account")
    report = c.observe(
        version,
        "private-account",
        json.dumps({"models": rows}).encode(),
        session_secret="private-session",
    )
    return c, report


@pytest.mark.parametrize("version", ["0.153.0", "0.168.0", "0.99.999", [0, 168, 0]])
def test_versions_inventory_provenance_and_privacy(version):
    registry = ModelRegistry(
        [
            ModelMetadata(
                model_id=ROW["slug"],
                provider="openai",
                capabilities={"coding", "untrusted", "effort:max"},
                tier="standard",
            )
        ]
    )
    c, report = load([ROW | {"minimal_client_version": version}], registry)
    assert report.binding == "bound" and report.publication == "published"
    assert report.schema_recognized and report.response_received
    assert report.valid == report.accepted == report.records_parsed == 1
    assert report.dotted_versions == int(isinstance(version, str))
    (item,) = c.inventory()["models"]
    assert item["advertised"]["reasoning_efforts"] == ["low", "high"]
    assert "responses_lite" in item["advertised"]["capabilities"]
    assert item["operator_assertions"] == ["coding"]
    assert item["experimentally_validated"] == [] and item["tier_source"] == "operator"
    assert item["effective_context_limit"] == 258400
    assert "private" not in json.dumps(c.inventory())
    assert "synthetic" not in report.model_dump_json()
    assert "effort:max" not in c.for_account("private-account").get(ROW["slug"]).capabilities


@pytest.mark.parametrize(
    "change",
    [
        {"minimal_client_version": v}
        for v in (
            "0.168.1",
            "1.0.0",
            "0.15",
            "v0.153.0",
            "0.0.1-rc",
            "0.153.0\n",
            None,
            True,
            [0, True, 0],
            {},
            [0, 167],
        )
    ]
    + [
        {"visibility": "hide"},
        {"visibility": "none"},
        {"available": False},
        {"available": "false"},
        {"disabled": True},
        {"available_access_programs": {"cyber": [1]}},
        {"supported_reasoning_levels": [{"effort": "future"}]},
        {"supported_reasoning_levels": []},
        {"context_window": True},
        {"context_window": -1},
        {"context_window": "500000"},
        {"default_reasoning_level": "future"},
        {"input_modalities": None},
        {"supports_parallel_tool_calls": 0},
        {"tool_mode": "other"},
        {"slug": "sk-private"},
        {"slug": "private-session"},
        {"slug": "private-account"},
    ],
)
def test_invalid_or_unavailable_rows_cannot_publish(change):
    c, r = load([ROW | change])
    assert c.for_account("private-account") is None and not c.inventory()["models"]
    assert r.publication == "rejected" and sum(r.rejected.values()) == 1


@pytest.mark.parametrize(
    "metadata,shape,inventory_only,unknown",
    [
        (None, "null", False, False),
        ({"cyber": []}, "empty", False, False),
        ({"cyber": ["standard"]}, "standard", False, False),
        ({"cyber": ["daybreak_blue"]}, "specialized", True, False),
        ({"cyber": ["daybreak_red", "daybreak_blue"]}, "specialized", True, False),
        ({"cyber": ["standard", "daybreak_red"]}, "standard_and_specialized", False, False),
        ({"cyber": ["private-future"]}, "unknown_only", True, True),
        ({"cyber": ["private-future", "daybreak_red"]}, "specialized", True, True),
        ({"cyber": ["standard", "private-future"]}, "standard", False, True),
        (
            {"cyber": ["standard", "daybreak_blue", "private-future", "daybreak_red"]},
            "standard_and_specialized",
            False,
            True,
        ),
        ({"cyber": [], "private-field": "private-value"}, "empty", True, False),
    ],
)
def test_explicit_choices_are_separate_from_visibility(metadata, shape, inventory_only, unknown):
    row = ROW | {"available_access_programs": metadata}
    absent = {key: value for key, value in ROW.items() if key != "available_access_programs"}
    c, report = load([row, absent | {"slug": "other"}])
    assert report.access_program_shapes == {shape: 1, "absent": 1}
    assert report.with_unknown_programs == int(unknown)
    assert report.with_extra_program_fields == int("private-field" in (metadata or {}))
    assert report.accepted == 2 and report.inventory_only == int(inventory_only)
    assert not report.rejected and not report.availability_rejections
    models = c.for_account("private-account")
    assert models.get(ROW["slug"]).inventory_only is inventory_only
    assert not models.get("other").inventory_only
    assert "private" not in json.dumps(c.inventory())
    assert "daybreak" not in report.model_dump_json()


@pytest.mark.parametrize(
    "metadata,shape",
    [
        ([], "invalid_object"),
        ("standard", "invalid_object"),
        ({}, "missing_cyber"),
        ({"private-key": []}, "missing_cyber"),
        ({"cyber": None}, "invalid_list"),
        ({"cyber": "standard"}, "invalid_list"),
        ({"cyber": ["standard", False]}, "invalid_item"),
        ({"cyber": [{"private-key": 1}]}, "invalid_item"),
        ({"cyber": ["standard"] * 17}, "oversized"),
    ],
)
def test_invalid_program_metadata_fails_closed(metadata, shape):
    c, report = load([ROW | {"available_access_programs": metadata}])
    assert report.publication == "rejected" and report.invalid == 1
    assert report.access_program_shapes == {shape: 1}
    assert report.rejected == {"invalid_access_program": 1}
    assert report.accepted == report.inventory_only == 0
    assert not c.inventory()["models"] and "private" not in report.model_dump_json()


def test_program_metadata_does_not_override_restrictions():
    row = ROW | {"available_access_programs": {"cyber": ["daybreak_red"]}}
    registry = ModelRegistry([ModelMetadata(model_id="allowed", provider="openai")])
    c, report = load(
        [
            row,
            row | {"slug": "hidden", "visibility": "hide"},
            row | {"slug": "disabled", "disabled": True},
            row | {"slug": "allowed", "available": False},
            row | {"slug": "new", "minimal_client_version": "0.169.0"},
        ],
        registry,
    )
    assert report.rejected == {
        "operator_filter": 1,
        "hidden": 1,
        "unavailable": 2,
        "newer_client": 1,
    }
    assert not c.inventory()["models"] and c.for_account("private-account") is None


def test_historical_access_program_reports_are_readable():
    old = native.CatalogDiagnostics.model_validate_json('{"rejected":{"access_program":9}}')
    assert old.rejected["access_program"] == 9 and old.access_program_shapes == {}


def test_partial_catalog_counts_and_duplicates():
    c, r = load(
        [
            ROW,
            {},
            None,
            ROW | {"slug": "hidden", "visibility": "hide"},
            ROW | {"slug": "future", "supported_reasoning_levels": [{"effort": "unknown"}]},
            ROW | {"slug": "newer", "minimal_client_version": "0.170.0"},
        ]
    )
    assert (r.valid, r.invalid, r.accepted) == (4, 2, 1)
    assert (r.availability_rejections, r.capability_rejections) == (2, 1)
    assert len(c.for_account("private-account")) == 1
    for rows, reason in [([ROW, ROW], "rejected"), ([], "empty"), ([ROW] * 257, "oversized")]:
        c, r = load(rows)
        assert r.publication == reason and r.accepted == 0 and not c.inventory()["models"]


def test_stale_account_and_refresh(monkeypatch):
    now = [10.0]
    monkeypatch.setattr(native, "monotonic", lambda: now[0])
    c, _ = load([ROW])
    assert c.diagnostics("other").binding == "mismatch"
    assert c.diagnostics("other").accepted == 0
    now[0] += 1.25
    assert c.diagnostics("private-account").snapshot_age_seconds == 1.25
    now[0] += 300
    assert c.inventory()["models"] == []
    assert c.lookup("private-account") == (None, "expired")
    old, _ = c.begin("first")
    current, _ = c.begin("second")
    assert c.observe(old, "first", {"models": [ROW]}).publication == "superseded"
    assert c.observe(current, "first", {"models": [ROW]}).binding == "mismatch"
    assert not c.for_account("second")
    assert (
        c.observe(current, "second", b'{"models":[], "models":[]}').publication == "invalid_schema"
    )


def test_native_effort_is_explicit_and_restricted():
    args = [
        "exec",
        "--ephemeral",
        "-m",
        "synthetic",
        "-c",
        'model_reasoning_effort="low"',
        "Echo 17",
    ]
    assert independent_exec(args).effort == "low"
    assert independent_exec(args[:-1] + args[-3:]) is None
    for value in [
        "foo=true",
        'model_reasoning_effort="future"',
        'model_reasoning_effort="low"\nx=1',
    ]:
        assert independent_exec(args[:-2] + [value, args[-1]]) is None


@pytest.mark.parametrize(
    "rows,warning",
    [
        ([ROW], ""),
        (None, "cache"),
        ([], "empty model list"),
        ([ROW | {"visibility": "hide"}], "catalog.rejected"),
        ([ROW | {"available_access_programs": {}}], "catalog.access_program_shapes"),
    ],
)
def test_catalog_command_is_native_discovery_only(monkeypatch, capsys, rows, warning):
    monkeypatch.setattr(Codex, "discover", lambda: Codex("fake", "0.168.0", True))
    monkeypatch.setattr(Codex, "login_status", lambda self: "subscription")

    @asynccontextmanager
    async def serve(settings, port, **kwargs):
        assert kwargs["private"] and kwargs["subscription"] and kwargs["catalog_only"]
        assert settings.openai_api_key is None
        c = load(rows)[0] if rows is not None else native.CodexCatalog(ModelRegistry())
        task = asyncio.get_running_loop().create_future()
        try:
            yield proxy.Listener("http://127.0.0.1:8081/v1", task, c)
        finally:
            task.cancel()

    class Done:
        returncode = 0

        async def wait(self):
            return 0

    async def run(*argv, env, **kwargs):
        assert argv[-2:] == ("debug", "models")
        assert "OPENAI_API_KEY" not in env
        assert all(kwargs[k] == asyncio.subprocess.DEVNULL for k in ("stdin", "stdout", "stderr"))
        return Done()

    monkeypatch.setattr(proxy, "serve", serve)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", run)
    assert cli.main(["catalog"]) == int(bool(warning))
    output = capsys.readouterr()
    assert bool(json.loads(output.out)["models"]) == (not warning)
    assert warning in output.err
    assert ("cache" in output.err) == (rows is None)
    assert "private" not in output.out + output.err


def test_catalog_command_never_uses_api_key(monkeypatch):
    monkeypatch.setattr(Codex, "discover", lambda: Codex("fake", "0.168.0", True))
    monkeypatch.setattr(Codex, "login_status", lambda self: "api-key")
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    assert cli.main(["catalog"]) == 2
