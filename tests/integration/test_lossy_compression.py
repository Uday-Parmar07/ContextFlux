"""Exercise both CCR backends and interrupt the async publication sequence."""

import asyncio
import json

import pytest

from contextflux.compressors.log_compressor import LogCompressor
from contextflux.compressors.policy import CompressionPolicy
from contextflux.compressors.statistical_json import StatisticalJSONCompressor
from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.schemas import ContextScope, StoreLimits
from contextflux.retrieval.sqlite import SQLiteContextStore

pytestmark = pytest.mark.anyio
JSON = json.dumps(
    [{"id": i, "text": "private-東京\n"} for i in range(120)], indent=2, ensure_ascii=False
)
LOGS = "INFO: private-東京\r\n" * 200
CONFIG = CompressionPolicy(mode="recoverable_lossy", query="synthetic-query", target_tokens=800)


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    "factory,content",
    [(StatisticalJSONCompressor, JSON), (LogCompressor, LOGS)],
    ids=["json", "logs"],
)
async def test_scoped_publication_and_revocation(
    backend, factory, content, scope, byte_tokenizer, tmp_path
):
    now = 3000

    def clock():
        return now

    store = (
        InMemoryContextStore(clock=clock)
        if backend == "memory"
        else SQLiteContextStore(tmp_path / "local.sqlite", clock=clock)
    )
    try:
        engine = RecoveryEngine(store)
        compressor = factory(byte_tokenizer, store, CONFIG)
        for revoke in ("delete", "expire"):
            result = await compressor.compress(content, scope=scope)
            assert result.storage_status == "committed" and result.round_trip_verified
            ref = result.selection.reference
            assert json.loads(result.optimized_content)["reference"] == ref
            stats = await store.stats(scope=scope)
            assert stats.entries == 1 and stats.pending_entries == 0
            assert stats.payload_bytes == len(content.encode())
            assert (await engine.recover(scope=scope, reference=ref)).content == content
            for other in (
                ContextScope(tenant_id="other", conversation_id=scope.conversation_id),
                ContextScope(tenant_id=scope.tenant_id, conversation_id="other"),
            ):
                assert (await engine.recover(scope=other, reference=ref)).status == "unavailable"
            for obj in (CONFIG, result, result.selection):
                text = repr(obj) + obj.model_dump_json() + str(obj.model_dump())
                assert all(
                    secret not in text
                    for secret in (
                        "private-",
                        scope.tenant_id,
                        scope.conversation_id,
                        ref,
                        CONFIG.query,
                    )
                )
            if revoke == "delete":
                assert await store.delete(scope=scope, reference=ref)
            else:
                now = result.selection.expires_at
            assert not (await engine.recover(scope=scope, reference=ref)).success
            assert (await store.stats(scope=scope)).entries == 0
    finally:
        await store.close()


@pytest.mark.parametrize(
    "failure",
    [
        "capacity",
        "admission",
        "commit_false",
        "commit_exception",
        "committed_exception",
        "readback",
        "threshold",
        "abort_error",
    ],
)
async def test_failed_publication_returns_exact_original(
    failure, scope, byte_tokenizer, monkeypatch
):
    store = InMemoryContextStore(
        limits=StoreLimits(max_total_bytes=10 if failure == "capacity" else 100000)
    )
    config = CONFIG

    async def fail(**kwargs):
        raise RuntimeError("private-error")

    async def reject(**kwargs):
        return False

    if failure == "admission":
        monkeypatch.setattr(store, "put", fail)
    elif failure in {"commit_false", "abort_error"}:
        monkeypatch.setattr(store, "commit", reject)
        if failure == "abort_error":
            monkeypatch.setattr(store, "abort", fail)
    elif failure == "commit_exception":
        monkeypatch.setattr(store, "commit", fail)
    elif failure == "committed_exception":
        commit = store.commit

        async def publish_then_fail(**kwargs):
            assert await commit(**kwargs)
            raise RuntimeError("private-error")

        monkeypatch.setattr(store, "commit", publish_then_fail)
    elif failure == "readback":
        monkeypatch.setattr(store, "get", fail)
    elif failure == "threshold":
        config = CompressionPolicy(
            mode="recoverable_lossy", min_savings_tokens=100000, target_tokens=800
        )
    result = await StatisticalJSONCompressor(byte_tokenizer, store, config).compress(
        JSON, scope=scope
    )
    assert not result.applied and result.optimized_content == JSON
    assert result.selection is None and "private-" not in result.model_dump_json()
    assert result.storage_status == {"capacity": "rejected", "admission": "cleanup_failed"}.get(
        failure, "aborted"
    )
    assert (await store.stats(scope=scope)).entries == 0


@pytest.mark.parametrize("failure", ["count_exception", "zero", "growth", "estimate"])
async def test_count_real_reference_before_commit(failure, scope, byte_tokenizer, monkeypatch):
    store = InMemoryContextStore()
    original = byte_tokenizer.count_text(LOGS)
    count = type(byte_tokenizer).count_text

    def measure(self, text):
        if "ccr:v1:" in text:
            if failure == "count_exception":
                raise RuntimeError("private-error")
            if failure == "estimate":
                return original.model_copy(update={"kind": "heuristic_text"})
            return original.model_copy(
                update={"tokens": original.tokens + int(failure == "growth")}
            )
        return count(self, text)

    monkeypatch.setattr(type(byte_tokenizer), "count_text", measure)
    result = await LogCompressor(byte_tokenizer, store, CONFIG).compress(LOGS, scope=scope)
    assert result.storage_status == "aborted" and result.optimized_content == LOGS
    assert (await store.stats(scope=scope)).entries == 0


@pytest.mark.parametrize("stage", ["put", "commit", "get"])
async def test_cancellation_reconciles_inflight_writes(stage, scope, byte_tokenizer, monkeypatch):
    store = InMemoryContextStore()
    entered = asyncio.Event()
    release = asyncio.Event()
    operation = getattr(store, stage)

    async def pause(**kwargs):
        if stage == "put":
            assert kwargs["pending"]
        if stage == "commit":
            assert not await store.exists(**kwargs)
        entered.set()
        await release.wait()
        return await operation(**kwargs)

    monkeypatch.setattr(store, stage, pause)
    task = asyncio.create_task(
        LogCompressor(byte_tokenizer, store, CONFIG).compress(LOGS, scope=scope)
    )
    await asyncio.wait_for(entered.wait(), timeout=5)
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (await store.stats(scope=scope)).entries == 0


async def test_embedded_reference_is_never_resolved(scope, byte_tokenizer, monkeypatch):
    store = InMemoryContextStore()
    other = await store.put(scope=scope, content="unrelated original")
    lookups = []
    get = store.get

    async def track(**kwargs):
        lookups.append(kwargs["reference"])
        return await get(**kwargs)

    monkeypatch.setattr(store, "get", track)
    original = f"INFO: {other.reference}\n" + LOGS
    result = await LogCompressor(byte_tokenizer, store, CONFIG).compress(original, scope=scope)
    assert result.selection.reference != other.reference
    assert lookups == [result.selection.reference]
    assert (await get(scope=scope, reference=other.reference)).content == "unrelated original"
    await store.close()
