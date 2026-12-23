"""Synthetic observations with independently calculated statistics and rarity."""

from decimal import Decimal

import pytest

from contextflux.compressors.policy import CompressionPolicy, ScoreWeights
from contextflux.compressors.statistics import (
    analyze,
    modified_z_score,
    number,
    numeric_stats,
    rarity,
    z_score,
)


def test_population_stats_and_signed_scores():
    stats = numeric_stats(list(map(Decimal, [2, 4, 4, 4, 5, 5, 7, 9])))
    assert (stats.mean, stats.stddev, stats.minimum, stats.maximum) == (5, 2, 2, 9)
    assert (stats.count, stats.median, stats.mad) == (8, Decimal("4.5"), Decimal("0.5"))
    assert z_score(Decimal(2), stats) == Decimal("-1.5")
    assert modified_z_score(Decimal(9), stats) == Decimal("6.07040775")


def test_zero_spread_and_small_sample():
    for values in ([7] * 10, [1, 2, 100]):
        stats = numeric_stats(list(map(Decimal, values)))
        assert z_score(Decimal(100), stats) == modified_z_score(Decimal(100), stats) == 0
    stats = numeric_stats([Decimal(0)] * 20 + [Decimal(10)])
    assert stats.mad == modified_z_score(Decimal(10), stats) == 0
    assert z_score(Decimal(10), stats) > 4


def test_no_coercion_or_rounding():
    prefix = "9" * 80
    stats = numeric_stats([number(prefix + ".123"), number(prefix + ".125")])
    assert stats.mean == Decimal(prefix + ".124")
    assert stats.stddev == stats.mad == Decimal(".001")
    assert z_score(number(prefix + ".125"), stats, min_samples=2) == 1


@pytest.mark.parametrize("bad", ["1e500", "-1e-129", "1" * 129, "NaN", "Infinity"])
def test_numeric_limits(bad):
    with pytest.raises(ValueError):
        number(bad)


def test_typed_frequencies_missingness_and_null():
    result = analyze([{"x": True}, {"x": 1}, {"x": None}, {}, {"x": Decimal("1.0")}])
    field = result.fields["x"]
    assert result.count == 5
    assert (field.present, field.missing, field.unique) == (4, 1, 3)
    assert field.types == {"boolean": 1, "number": 2, "null": 1}
    assert field.numeric.count == 2 and field.numeric.mean == 1
    assert field.frequencies["boolean", True] == 1
    assert not field.categorical


def test_rarity_and_cardinality_filters():
    rows = [
        {
            "status": "odd" if i == 5 else "ok",
            "id": "A" if i else "B",
            "value": str(i),
            "bucket": str(i % 4),
        }
        for i in range(40)
    ]
    summary = analyze(rows)
    assert rarity("odd", summary.fields["status"]) == pytest.approx(0.975)
    assert rarity("ok", summary.fields["status"]) == pytest.approx(0.025)
    assert rarity("B", summary.fields["id"]) == rarity("3", summary.fields["value"]) == 0
    assert summary.fields["bucket"].categorical
    for config in ({"max_categories": 3}, {"max_category_ratio": 0.09}):
        assert not analyze(rows, CompressionPolicy(**config)).fields["bucket"].categorical


@pytest.mark.parametrize(
    "rows,options",
    [
        ([{"x": 1}, {"y": 2}], {"max_fields": 1}),
        ([{}, {}], {"max_records": 1}),
        ([{"x": 1.2}], {}),
        ([{"x": [0]}], {}),
        ([{"x": True, "y": 1}], {"max_fields": 1}),
    ],
)
def test_analysis_limits(rows, options):
    with pytest.raises(ValueError):
        analyze(rows, CompressionPolicy(**options))


@pytest.mark.parametrize(
    "invalid",
    [
        {"mode": "lossy"},
        {"target_tokens": 0},
        {"retention_ratio": 1.1},
        {"max_payload_bytes": 0},
        {"min_savings_tokens": 0},
        {"preserve_indices": frozenset({-1})},
        {"z_threshold": 0},
        {"weights": ScoreWeights().model_dump() | {"numeric": -0.1}},
    ],
)
def test_policy_rejects_unsafe_settings(invalid):
    with pytest.raises(ValueError):
        CompressionPolicy(**invalid)
