"""Ensure duplicate candidates cannot erase distinct claims or protected content."""

import pytest

from contextflux.compressors.deduplication import (
    analyze_duplicates,
    has_negation,
    sensitive_evidence,
)


def test_duplicate_analysis_preserves_order_and_uses_relevance():
    result = analyze_duplicates(["a", "b  c", "a", "b c", "a"], [0.1, 0.5, 0.9, 0.1, 0.2])
    assert [(g.kind, g.representative, g.members) for g in result.groups] == [
        ("exact", 2, (0, 2, 4)),
        ("normalized", 1, (1, 3)),
    ]
    assert not analyze_duplicates(["a", "a"], [1, 1], protected=frozenset({0})).groups


@pytest.mark.parametrize(
    "text",
    [
        "not allowed",
        "never",
        "cannot",
        "won't",
        "No permits",
        "without prior approval",
        "isn’t enabled",
        "disabled",
    ],
)
def test_negation(text):
    assert has_negation(text)


@pytest.mark.parametrize(
    "text",
    [
        "E-42",
        "3.14",
        "2026-01-02",
        "10:22:59",
        "user_id",
        "«quoted»",
        '"exact"',
        "> a passage",
        "value is not valid",
    ],
)
def test_protected_literal(text):
    assert sensitive_evidence(text)
    assert not analyze_duplicates([text, text], [0, 1]).groups


@pytest.mark.parametrize(
    "left,right",
    [
        ("is authorized", "is not authorized"),
        ("pressure 36", "pressure 63"),
        ("2026-01-02", "2026-01-03"),
        ("x E-45", "x E-46"),
        ("Alice approves", "Bob approves"),
        ("Sent Monday", "Sent Tuesday"),
        ("permit", "Permit"),
        ("a\nb", "a b"),
    ],
)
def test_identical_mock_vectors_cannot_merge_changed_facts(left, right):
    result = analyze_duplicates([left, right], [1, 0.5], vectors=[(1.0, 0.0), (1.0, 0.0)])
    assert result.near_pairs == ((0, 1),)
    assert not result.groups and result.protected == {0, 1}
