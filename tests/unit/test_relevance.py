"""Hand-calculated lexical and MMR examples plus explicitly synthetic embedding fixtures."""

import math
from itertools import combinations

import pytest

from contextflux.relevance.bm25 import BM25, identifiers, tokenize
from contextflux.relevance.embeddings import (
    SentenceTransformerBackend,
    cosine,
    normalize,
    semantic_scores,
)
from contextflux.relevance.hybrid import HybridScorer, normalize_scores, reciprocal_rank_fusion
from contextflux.relevance.mmr import mmr_select, redundancy


def test_formula():
    # N=3, df=2, average length 2. Normalizers 1.25, 0.75 at k1=1 and b=0.5.
    docs = ["one one two", "one", "two two"]
    expected = [math.log(1.6) * 4 / 3.25, math.log(1.6) * 2 / 1.75, 0]
    scorer = BM25(k1=1, b=0.5)
    assert scorer.score("one", docs) == pytest.approx(expected)
    assert scorer.score("one one one", docs) == pytest.approx(expected)
    assert scorer.rank("one", docs) == [0, 1, 2]
    assert (
        BM25(b=0).score("one", ["one", "one two"])[0]
        == BM25(b=0).score("one", ["one", "one two"])[1]
    )


def test_empty_and_ties():
    assert BM25().score("x", []) == []
    assert BM25().score("x", ["", ""]) == [0, 0]
    assert BM25().rank("", ["x", "", "x"]) == [0, 1, 2]
    assert BM25().rank("x", ["", "x", "x"]) == [1, 2, 0]
    assert BM25().rank("café", ["Привет", "cafe\u0301", "日本語"]) == [1, 0, 2]


@pytest.mark.parametrize(
    "term",
    [
        "ERR-502",
        "6edfb435-4848-400e-a7c5-5c6a50668c25",
        "/srv/api/v1/main.py",
        r"C:\app\src\main.py",
        "v1.2.4",
        "2026-01-02T12:32:50Z",
        "-7.25e-5",
        "3.14159",
        "42%",
        "1,024.50",
        "trace_id",
    ],
)
def test_technical_terms(term):
    assert tokenize(term) == [term.casefold()]
    assert identifiers(f"look at {term} now") == {term.casefold()}


@pytest.mark.parametrize("kwargs", [{"k1": 0}, {"b": -1}, {"b": 1.1}, {"k1": float("nan")}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        BM25(**kwargs)


@pytest.mark.parametrize(
    "query,docs",
    [("x" * 4097, []), ("x", [""] * 4097), ("x", ["a" * 65537]), ("x", ["x" * 65536] * 17)],
)
def test_bounded_inputs(query, docs):
    with pytest.raises(ValueError):
        BM25().score(query, docs)


class FixtureBackend:
    """Two-dimensional fixtures. These are not pretrained-model measurements."""

    model_id = "fixture"

    def __init__(self):
        self.batches = []

    def encode(self, texts):
        self.batches.append(len(texts))
        return [
            {"car": [3, 0], "automobile": [4, 0], "truck": [0, 1], "zero": [0, 0]}[t] for t in texts
        ]


def test_normalization_batching_and_zero():
    assert cosine([0, 0], [1, 1]) == 0
    assert cosine([-1, 0], [1, 0]) == -1
    assert normalize([3, 4]) == pytest.approx((0.6, 0.8))
    backend = FixtureBackend()
    result = semantic_scores("car", ["automobile", "truck", "zero"], backend, 2)
    assert backend.batches == [2, 2]
    assert result.status == "available" and result.scores == (1, 0, 0)
    assert result.vectors[0] == (1, 0)


@pytest.mark.parametrize("output", [[], [[1], [1, 2]], [[0], [float("nan")]], [[], []]])
def test_bad_backend_fallback(output):
    class Bad:
        def encode(self, texts):
            return output

    result = HybridScorer("semantic", Bad()).score("car", ["car"])
    assert result.semantic.status == "unavailable" and result.scores == (1.0,)


def test_offline_missing_directory(tmp_path):
    backend = SentenceTransformerBackend(tmp_path / "absent")
    result = HybridScorer("weighted", backend).score("query", ["other", "query"])
    assert result.order == [1, 0] and result.semantic.status == "unavailable"
    assert semantic_scores("query", ["text"], None).status == "disabled"
    with pytest.raises(ValueError):
        semantic_scores("q", ["a"], backend, 65)


def test_exact_technical_identifier_channel():
    scorer = HybridScorer(weights=(0, 0, 1))
    assert scorer.score("item-4", ["item-41", "item-4"]).scores == (0, 1)


def test_fusion_and_ties():
    assert normalize_scores([-1, 0, 4, 8]) == (0, 0, 0.5, 1)
    result = HybridScorer("weighted", FixtureBackend(), weights=(0.5, 0.5, 0)).score(
        "car", ["truck", "automobile", "car"]
    )
    assert result.scores == (0, 0.5, 1)
    assert result.order == [2, 1, 0]
    assert reciprocal_rank_fusion([[3, 3, 1, 0], [0, 1, 0, 0]], k=1) == (0.5, 1, 0.25, 0)
    assert HybridScorer("rrf").score("foo", ["foo", "foo", ""]).order == [0, 1, 2]


@pytest.mark.parametrize("lam,expected", [(1, [0, 1]), (0.5, [0, 2])])
def test_mmr_diversity(lam, expected):
    sim = redundancy(["identical", "identical", "different"])
    assert mmr_select([1, 0.95, 0.9], [2, 2, 2], 4, sim, lambda_=lam) == expected


def test_mmr_bounds_cost_and_mandatory():
    pairs = []

    def similarity(i, j):
        pairs.append(tuple(sorted((i, j))))
        return 0

    order = mmr_select([1, 0.8, 0.8, 0], [12, 3, 3, 1], 7, similarity, mandatory=frozenset({3}))
    assert order == [3, 1, 2] and len(pairs) == len(set(pairs)) <= len(
        list(combinations(range(4), 2))
    )
    with pytest.raises(ValueError):
        mmr_select([0.5], [20], 5, similarity, mandatory=frozenset({0}))
    with pytest.raises(ValueError):
        mmr_select([1] * 257, [1] * 257, 257, similarity)
    with pytest.raises(ValueError):
        mmr_select([1], [1], 4, similarity, lambda_=1.1)


def test_lazy_offline_constructor_with_stub(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    calls = []

    class LocalStub:
        def __init__(self, path, **options):
            calls.append((path, options))

        def encode(self, texts, **options):
            return [[3, 4] for _ in texts]

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=LocalStub)
    )
    backend = SentenceTransformerBackend(tmp_path, model_id="fixture")
    assert not calls
    result = semantic_scores("q", ["a", "b"], backend, 1)
    assert result.status == "available"
    assert calls == [
        (
            str(tmp_path.resolve()),
            dict(device="cpu", local_files_only=True, trust_remote_code=False),
        )
    ]
