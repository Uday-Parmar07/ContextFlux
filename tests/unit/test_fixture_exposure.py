"""Synthetic exposure checks never depend on native answer text or provider usage."""

import json

import pytest

from contextflux.evaluation.context_workload import EXEC_RESULT_HEADER, extraction_case
from contextflux.evaluation.exposure import FixtureExposure


def _run(output: str | None) -> FixtureExposure:
    case = extraction_case()
    exposure = FixtureExposure(case, b"synthetic-key")
    first, second = case.bodies("fixture-model", "medium")
    exposure.inspect(first)
    if output is not None:
        second["input"][-1]["output"] = EXEC_RESULT_HEADER + output
        if output == "private-output":
            second["input"][-2]["arguments"] = '{"cmd":"opaque-tool"}'
        exposure.inspect(second)
    return exposure


@pytest.mark.parametrize(
    "output, expected",
    [
        (None, "missing"),
        ('{"id":"record-042","result":"private-output"}', "partial_or_filtered"),
        ("record-042", "partial_or_filtered"),
        ("selected output only", "partial_or_filtered"),
        ("", "missing"),
        ("Warning: truncated output\n... 34 bytes omitted ...", "truncated"),
        ("private-output", "unknown"),
    ],
)
def test_noncomplete_fixture_exposure(output, expected):
    result = _run(output)
    assert result.report()["status"] == expected
    assert result.report()["matched_results"] == 0 and result.comparison_key() is None
    assert "private-output" not in json.dumps(result.report())


def test_full_json_can_be_compact_without_the_same_optimization_opportunity():
    case = extraction_case()
    pretty = case.turns[1][0].output.removeprefix(EXEC_RESULT_HEADER)
    document = json.loads(case.snapshot[0][1])
    compact = json.dumps(document, separators=(",", ":"))
    a, b = _run(pretty), _run(compact)
    assert a.report()["status"] == b.report()["status"] == "complete"
    assert a.comparison_key() == _run(pretty).comparison_key()
    assert a.comparison_key() != b.comparison_key()
    assert _run(json.dumps(document[:10])).report()["status"] == "partial_or_filtered"
