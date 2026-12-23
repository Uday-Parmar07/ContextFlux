"""End-to-end provenance, budget, opt-in and async publication regressions."""

import asyncio
import json

import pytest
from pydantic import ValidationError

from contextflux.compressors.policy import CompressionPolicy
from contextflux.compressors.rag_compressor import (
    RAGCompressor,
    RAGDocument,
    selected_documents,
    serialize_documents,
)
from contextflux.compressors.statistical_json import StatisticalJSONCompressor
from contextflux.relevance.hybrid import HybridScorer, Ranking
from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.schemas import ContextScope, StoreLimits
from contextflux.retrieval.sqlite import SQLiteContextStore

pytestmark = pytest.mark.anyio


def config(query="secret-query orchard", **options):
    return CompressionPolicy(mode="recoverable_lossy", query=query, **options)


def documents():
    docs = [
        RAGDocument(
            document_id=f"private-{i}",
            source={"book": f"private-book-{i}"},
            citation_id=f"private-cite-{i}",
            content=f"Private filler text about weather in town {chr(65 + i)}. " * 6,
        )
        for i in range(24)
    ]
    updates = {
        3: "orchard fruit harvest",
        8: "orchard fruit harvest",
        10: "The orchard gates are open.",
        11: "The orchard gates are not open.",
        12: "Pressure is 3 bar.",
        13: "Pressure is 4 bar.",
        14: '"Preserve this passage."',
        15: "ERR-20 in worker",
        16: "secret-query harvest",
    }
    for i, text in updates.items():
        docs[i] = docs[i].model_copy(update={"content": text})
    docs[8] = docs[8].model_copy(update={"relevance": 1.0})
    docs[17] = docs[17].model_copy(update={"protected": True})
    return docs


@pytest.mark.parametrize("sqlite", [True, False])
async def test_provenance_recovery_and_isolation(sqlite, scope, byte_tokenizer, tmp_path):
    docs = documents()
    store = SQLiteContextStore(tmp_path / "rag.sqlite") if sqlite else InMemoryContextStore()
    try:
        policy = config(retention_ratio=0.65, preserve_indices=frozenset({18}))
        compressor = RAGCompressor(byte_tokenizer, store, policy)
        original = "\n " + serialize_documents(docs) + " \n"
        result = await compressor.compress(original, scope=scope)
        assert result.strategy == "rag_subset_v1" and result.storage_status == "committed"
        envelope = json.loads(result.optimized_content)
        selected = selected_documents(result)
        indices = envelope["indices"]
        assert indices == sorted(indices)
        assert {0, 11, 12, 13, 14, 15, 16, 17, 18, 23} <= set(indices)
        groups = [item for item in selected if item.duplicates]
        assert len(groups) == 1
        group = groups[0]
        assert {group.document_id, group.duplicates[0].document_id} == {"private-3", "private-8"}
        alias = group.duplicates[0]
        assert alias.source == docs[alias.index].source
        assert alias.citation_id == docs[alias.index].citation_id
        for i, doc in zip(indices, selected, strict=True):
            assert doc.content == docs[i].content and doc.citation_id == docs[i].citation_id
        assert result.accounting.optimized == byte_tokenizer.count_text(result.optimized_content)
        assert result.accounting.optimized.tokens <= policy.budget(
            result.accounting.original.tokens
        )
        ref = result.selection.reference
        for item in [result, alias, group, docs[0], policy]:
            telemetry = item.model_dump_json() + repr(item)
            assert "private-" not in telemetry and ref not in telemetry
            assert "secret-query" not in telemetry and "orchard" not in telemetry
        engine = RecoveryEngine(store)
        assert (await engine.recover(scope=scope, reference=ref)).content == original
        for foreign in [
            ContextScope(tenant_id="other", conversation_id=scope.conversation_id),
            ContextScope(tenant_id=scope.tenant_id, conversation_id="other"),
        ]:
            assert (await engine.recover(scope=foreign, reference=ref)).status == "unavailable"
    finally:
        await store.close()


@pytest.mark.parametrize(
    "policy",
    [
        CompressionPolicy(),
        config(""),
        config("compare orchard reports"),
        config("list every source"),
        config("orchard timeline"),
        config("orchard event history"),
        config(require_complete=True),
        config(target_tokens=10),
        config(preserve_fields=frozenset({"source"})),
        config(max_records=5),
        config(max_payload_bytes=100),
    ],
)
async def test_conservative_passthrough(policy, scope, byte_tokenizer):
    store = InMemoryContextStore()
    result = await RAGCompressor(byte_tokenizer, store, policy).compress_documents(
        documents(), scope=scope
    )
    assert result.optimized_content == serialize_documents(documents())
    assert result.selection is None and not (await store.stats(scope=scope)).entries


@pytest.mark.parametrize(
    "source",
    [
        "[]",
        "not json",
        "[{}]",
        '[{"document_id":"a","document_id":"b"}]',
        serialize_documents(documents()[:2] * 10),
    ],
)
async def test_malformed_or_ambiguous(source, scope, byte_tokenizer):
    result = await RAGCompressor(byte_tokenizer, InMemoryContextStore(), config()).compress(
        source, scope=scope
    )
    assert result.optimized_content == source and not result.applied


def test_document_validation():
    with pytest.raises(ValidationError):
        RAGDocument(document_id=" ", source={}, content="")
    with pytest.raises(ValueError):
        serialize_documents([documents()[0]] * 257)


@pytest.mark.parametrize("failure", ["capacity", "commit", "readback", "cancel"])
async def test_storage_rollback(failure, scope, byte_tokenizer, monkeypatch):
    store = InMemoryContextStore(
        limits=StoreLimits(max_entries=5, max_total_bytes=(1 if failure == "capacity" else 100000))
    )
    compressor = RAGCompressor(byte_tokenizer, store, config(retention_ratio=0.65))
    original = serialize_documents(documents())
    entered = asyncio.Event()
    release = asyncio.Event()
    commit = store.commit

    async def intercept(**kw):
        if failure == "cancel":
            entered.set()
            await release.wait()
            return await commit(**kw)
        return False

    async def missing(**kw):
        return None

    if failure in {"cancel", "commit"}:
        monkeypatch.setattr(store, "commit", intercept)
    if failure == "readback":
        monkeypatch.setattr(store, "get", missing)
    task = asyncio.create_task(compressor.compress(original, scope=scope))
    if failure == "cancel":
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        result = await task
        assert result.optimized_content == original
        assert result.storage_status == ("rejected" if failure == "capacity" else "aborted")
    assert not (await store.stats(scope=scope)).entries


async def test_untrusted_scope(byte_tokenizer):
    with pytest.raises(TypeError):
        await RAGCompressor(byte_tokenizer).compress("[]", scope=None)


async def test_mock_semantic_conflict_protected(byte_tokenizer, scope):
    class FixtureBackend:
        model_id = "fixture"

        def encode(self, texts):
            return [[1, 0] if "orchard gates" in text else [0, 0] for text in texts]

    result = await RAGCompressor(
        byte_tokenizer,
        InMemoryContextStore(),
        config(retention_ratio=0.65),
        HybridScorer(backend=FixtureBackend()),
    ).compress_documents(documents(), scope=scope)
    env = json.loads(result.optimized_content)
    assert env["near_pairs"] == 1 and {10, 11} <= set(env["indices"])
    assert env["semantic"] == "available"


@pytest.mark.parametrize("diversity", [None, 0.75])
async def test_json_scorer_retains_mandatory_and_improves_target(byte_tokenizer, scope, diversity):
    class SyntheticRanking:
        def score(self, query, documents):
            return Ranking(tuple(float(i == 61) for i in range(len(documents))))

    rows = [{"id": i, "state": "failed" if i == 42 else "ok"} for i in range(120)]
    original = json.dumps(rows)
    store = InMemoryContextStore()
    policy = config("find target", target_tokens=500)
    base = await StatisticalJSONCompressor(byte_tokenizer, store, policy).compress(
        original, scope=scope
    )
    assert 61 not in json.loads(base.optimized_content)["indices"]
    updated = await StatisticalJSONCompressor(
        byte_tokenizer, store, policy, SyntheticRanking(), diversity
    ).compress(original, scope=scope)
    assert {0, 42, 61, 119} <= set(json.loads(updated.optimized_content)["indices"])
    assert (
        await RecoveryEngine(store).recover(scope=scope, reference=updated.selection.reference)
    ).content == original


async def test_budget_cannot_replace_best_hit_with_boundaries(scope, byte_tokenizer):
    docs = [
        RAGDocument(
            document_id=f"d{i}",
            source={"owner": "library"},
            content="orchard " * 300 if i == 5 else f"filler {chr(65 + i)}",
        )
        for i in range(12)
    ]
    store = InMemoryContextStore()
    compressor = RAGCompressor(byte_tokenizer, store, config(target_tokens=800))
    result = await compressor.compress_documents(docs, scope=scope)
    assert result.reason == "preservation_budget"
    assert result.optimized_content == serialize_documents(docs)
    assert not (await store.stats(scope=scope)).entries


async def test_source_title_and_real_bm25_json_integration(scope, byte_tokenizer):
    docs = documents()
    docs[7] = docs[7].model_copy(update={"source": {"title": "Field guide"}})
    store = InMemoryContextStore()
    result = await RAGCompressor(
        byte_tokenizer, store, config("orchard Field guide", retention_ratio=0.65)
    ).compress_documents(docs, scope=scope)
    assert any(
        item.document_id == "private-7" and item.reason == "protected"
        for item in selected_documents(result)
    )
    rows = [
        {"id": i, "details": "special habitat" if i == 52 else "ordinary habitat"}
        for i in range(90)
    ]
    policy = config("special", target_tokens=600, preserve_anomalies=False)
    ranked = await StatisticalJSONCompressor(
        byte_tokenizer, store, policy, HybridScorer("bm25")
    ).compress(json.dumps(rows), scope=scope)
    assert 52 in json.loads(ranked.optimized_content)["indices"]
