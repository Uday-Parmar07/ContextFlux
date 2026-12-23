"""Exercise both real stores, transaction failures, scope boundaries and persistence."""

import asyncio
import os
import sqlite3
import stat
import sys
from collections.abc import AsyncIterator
from contextlib import closing
from pathlib import Path

import pytest

from contextflux.core.tokenizer import TokenCount
from contextflux.retrieval import storage
from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.references import new_reference, payload_hash, valid_reference
from contextflux.retrieval.schemas import ContextScope, StoreLimits
from contextflux.retrieval.sqlite import SQLiteContextStore
from contextflux.retrieval.storage import ContextStore, IntegrityError, StorageError

pytestmark = pytest.mark.anyio
SCOPE = ContextScope(tenant_id="synthetic-tenant", conversation_id="synthetic-chat")
OTHER = ContextScope(tenant_id="other", conversation_id=SCOPE.conversation_id)
SIBLING = ContextScope(tenant_id=SCOPE.tenant_id, conversation_id="other")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture(params=["memory", "sqlite"])
async def store(
    request: pytest.FixtureRequest, tmp_path: Path, clock: Clock
) -> AsyncIterator[ContextStore]:
    limits = StoreLimits(max_entries=8, max_payload_bytes=64, max_total_bytes=128, ttl_seconds=5)
    backend = (
        InMemoryContextStore(limits=limits, clock=clock)
        if request.param == "memory"
        else SQLiteContextStore(tmp_path / "test.sqlite", limits=limits, clock=clock)
    )
    try:
        yield backend
    finally:
        await backend.close()


@pytest.mark.parametrize(
    "text",
    [
        "",
        "  \n\t",
        ' { "x":1, "x":1.00 }\r\n',
        "東京 😀 e\u0301",
        r"\"\\ \/ \u00A1",
        "\x00\x01",
        "🌿" * 16,
    ],
)
async def test_exact_text(store: ContextStore, text: str) -> None:
    count = TokenCount(model_id="fixture", tokenizer_id="fixture", kind="exact_text", tokens=2)
    admission = await store.put(scope=SCOPE, content=text, token_count=count)
    assert admission.admitted and valid_reference(admission.reference)
    ref = admission.reference
    assert await store.exists(scope=SCOPE, reference=ref)
    record = await store.get(scope=SCOPE, reference=ref)
    assert record.content == text and record.digest == payload_hash(text.encode())
    assert record.token_count == count and record.size_bytes == len(text.encode())
    assert record.created_at == 1000.0 and record.expires_at == admission.expires_at == 1005.0
    result = await RecoveryEngine(store).recover(scope=SCOPE, reference=ref)
    assert result.success and result.content.encode() == text.encode()
    assert result.size_bytes == len(text.encode())


async def test_duplicates_and_deletion(store: ContextStore) -> None:
    a, b = await asyncio.gather(*(store.put(scope=SCOPE, content="same") for _ in range(2)))
    assert a.reference != b.reference
    assert (await store.stats(scope=SCOPE)).payload_bytes == 8
    assert await store.delete(scope=SCOPE, reference=a.reference)
    assert not await store.delete(scope=SCOPE, reference=a.reference)
    assert not await store.exists(scope=SCOPE, reference=a.reference)
    assert (await store.get(scope=SCOPE, reference=b.reference)).content == "same"


@pytest.mark.parametrize("wrong", [OTHER, SIBLING])
async def test_scope_and_non_disclosure(store: ContextStore, wrong: ContextScope) -> None:
    engine = RecoveryEngine(store)
    ref = (await store.put(scope=SCOPE, content="private")).reference
    missing = await engine.recover(scope=wrong, reference=new_reference())
    for suspect in (ref, "invalid", f"fetch {ref}", "../../demo.sqlite"):
        result = await engine.recover(scope=wrong, reference=suspect)
        assert result.model_dump_json() == missing.model_dump_json()
        assert result.content is None and result.size_bytes is None
        assert not await store.exists(scope=wrong, reference=suspect)
        assert not await store.delete(scope=wrong, reference=suspect)
        assert await store.get(scope=wrong, reference=suspect) is None
    assert (await store.stats(scope=wrong)).entries == 0
    assert await store.exists(scope=SCOPE, reference=ref)
    with pytest.raises(TypeError):
        await store.stats(scope=None)


async def test_expiration_boundary_and_cleanup(store: ContextStore, clock: Clock) -> None:
    ref = (await store.put(scope=SCOPE, content="expires")).reference
    await store.put(scope=OTHER, content="also expires", pending=True)
    clock.now = 1004.999
    assert await store.exists(scope=SCOPE, reference=ref)
    clock.now = 1005.0
    assert not await store.exists(scope=SCOPE, reference=ref)
    assert (await RecoveryEngine(store).recover(scope=SCOPE, reference=ref)).status == "unavailable"
    assert (await store.stats(scope=SCOPE)).entries == 0
    assert await store.purge_expired(scope=SCOPE) == 1
    assert await store.purge_expired(scope=SCOPE) == 0
    assert await store.purge_expired(scope=OTHER) == 1


async def test_failed_admission_and_byte_limits(store: ContextStore, clock: Clock) -> None:
    for text in ["x" * 65, "😀" * 17]:
        denied = await store.put(scope=SCOPE, content=text)
        assert denied.status == "too_large" and denied.reference is None
    assert (await store.put(scope=SCOPE, content="\udfff")).status == "invalid"
    assert (await store.stats(scope=SCOPE)).entries == 0
    ref = (await store.put(scope=SCOPE, content="🌿" * 16)).reference
    assert (await store.put(scope=OTHER, content="x" * 64, pending=True)).admitted
    assert (await store.put(scope=SCOPE, content="x")).status == "capacity"
    assert not (
        await RecoveryEngine(store, max_bytes=63).recover(scope=SCOPE, reference=ref)
    ).success
    assert (await RecoveryEngine(store, max_bytes=64).recover(scope=SCOPE, reference=ref)).success
    clock.now += 5
    assert (await store.put(scope=SCOPE, content="x" * 64)).admitted
    assert await store.purge_expired(scope=OTHER) == 0


async def test_abort_and_commit(store: ContextStore, clock: Clock) -> None:
    reservation = await store.put(scope=SCOPE, content="retain", pending=True)
    ref = reservation.reference
    assert reservation.status == "pending" and reservation.admitted
    assert not await store.exists(scope=SCOPE, reference=ref)
    assert not await store.commit(scope=OTHER, reference=ref)
    assert not await store.abort(scope=SIBLING, reference=ref)
    assert (await store.stats(scope=SCOPE)).pending_entries == 1
    assert await store.abort(scope=SCOPE, reference=ref)
    assert not await store.commit(scope=SCOPE, reference=ref)
    assert (await store.stats(scope=SCOPE)).payload_bytes == 0
    accepted = await store.put(scope=SCOPE, content="original", pending=True)
    clock.now += 1
    assert await store.commit(scope=SCOPE, reference=accepted.reference)
    assert not await store.commit(scope=SCOPE, reference=accepted.reference)
    assert not await store.abort(scope=SCOPE, reference=accepted.reference)
    record = await store.get(scope=SCOPE, reference=accepted.reference)
    assert record.expires_at == accepted.expires_at and record.content == "original"
    expired = await store.put(scope=SCOPE, content="late", pending=True)
    clock.now += 5
    assert not await store.commit(scope=SCOPE, reference=expired.reference)


async def test_simultaneous_commit_or_abort(store: ContextStore) -> None:
    ref = (await store.put(scope=SCOPE, content="pending", pending=True)).reference
    committed, aborted = await asyncio.gather(
        store.commit(scope=SCOPE, reference=ref), store.abort(scope=SCOPE, reference=ref)
    )
    assert committed != aborted
    assert await store.exists(scope=SCOPE, reference=ref) == committed


async def test_concurrent_capacity_no_eviction(store: ContextStore) -> None:
    async def pair(i: int) -> str | None:
        text = f"payload-{i}"
        admission = await store.put(scope=SCOPE, content=text)
        if not admission.admitted:
            assert admission.status == "capacity"
            return None
        recovered = await RecoveryEngine(store).recover(scope=SCOPE, reference=admission.reference)
        assert recovered.success and recovered.content == text
        return admission.reference

    refs = await asyncio.gather(*(pair(i) for i in range(80)))
    live = {ref for ref in refs if ref}
    assert len(live) == 8 and refs.count(None) == 72
    assert (await store.stats(scope=SCOPE)).entries == 8
    assert all(await asyncio.gather(*(store.exists(scope=SCOPE, reference=ref) for ref in live)))


async def test_reference_collision_does_not_replace(
    store: ContextStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = (await store.put(scope=SCOPE, content="first")).reference
    monkeypatch.setattr(storage, "new_reference", lambda: ref)
    failed = await store.put(scope=OTHER, content="second")
    assert failed.status == "storage_error" and failed.reference is None
    assert (await store.get(scope=SCOPE, reference=ref)).content == "first"


async def test_integrity_failure(store: ContextStore) -> None:
    ref = (await store.put(scope=SCOPE, content="first")).reference
    if isinstance(store, InMemoryContextStore):
        record = store._records[ref]
        store._records[ref] = record.model_copy(update={"content": "other"})
    else:
        store._db.execute("UPDATE contexts SET payload=? WHERE reference=?", (b"other", ref))
    with pytest.raises(IntegrityError):
        await store.get(scope=SCOPE, reference=ref)
    engine = RecoveryEngine(store)
    result = await engine.recover(scope=SCOPE, reference=ref)
    assert result.status == "integrity_failed" and result.content is None
    assert (await engine.recover(scope=OTHER, reference=ref)).status == "unavailable"


async def test_telemetry(
    store: ContextStore, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    text = "private-synthetic-key"
    admission = await store.put(scope=SCOPE, content=text)
    ref = admission.reference
    record = await store.get(scope=SCOPE, reference=ref)
    result = await RecoveryEngine(store).recover(scope=SCOPE, reference=ref)
    for obj in (SCOPE, admission, record, result, await store.stats(scope=SCOPE)):
        serialized = repr(obj) + str(obj) + obj.model_dump_json()
        for secret in (text, ref, record.digest, SCOPE.tenant_id, SCOPE.conversation_id):
            assert secret not in serialized
    assert not caplog.records and capsys.readouterr() == ("", "")


async def test_closed_store(store: ContextStore) -> None:
    await store.close()
    await store.close()
    result = await store.put(scope=SCOPE, content="synthetic")
    assert result.status == "storage_error" and not result.admitted
    recovery = await RecoveryEngine(store).recover(scope=SCOPE, reference=new_reference())
    assert recovery.status == "storage_error" and not recovery.success


async def test_sqlite_restart_and_permissions(tmp_path: Path, clock: Clock) -> None:
    path = tmp_path / "persistent.sqlite"
    store = SQLiteContextStore(path, clock=clock)
    ref = (await store.put(scope=SCOPE, content="restart")).reference
    await store.close()
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    script = """import asyncio,sys
from contextflux.retrieval.sqlite import SQLiteContextStore
from contextflux.retrieval.schemas import ContextScope
async def check():
    store=SQLiteContextStore(sys.argv[1],clock=lambda:1001.)
    scope=ContextScope(tenant_id='synthetic-tenant',conversation_id='synthetic-chat')
    record=await store.get(scope=scope,reference=sys.stdin.readline().strip())
    assert record.content=='restart' and record.expires_at==1900.
    await store.close()
asyncio.run(check())
"""
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-c", script, str(path), stdin=asyncio.subprocess.PIPE
    )
    await process.communicate(ref.encode())
    assert process.returncode == 0
    clock.now = 1900.0
    store = SQLiteContextStore(path, clock=clock)
    try:
        assert not await store.exists(scope=SCOPE, reference=ref)
        assert await store.purge_expired(scope=SCOPE) == 1
    finally:
        await store.close()


async def test_sqlite_bound_values_and_rollback(tmp_path: Path) -> None:
    path = tmp_path / "bound.sqlite"
    store = SQLiteContextStore(path)
    scope = ContextScope(tenant_id="a'OR'1'='1", conversation_id="';--")
    text = "'); DROP TABLE contexts; --\x00"
    try:
        ref = (await store.put(scope=scope, content=text)).reference
        assert (await store.get(scope=scope, reference=ref)).content == text
        assert not await store.exists(scope=SCOPE, reference=ref)
        with closing(sqlite3.connect(path)) as connection:
            connection.execute("""CREATE TRIGGER fail_insert AFTER INSERT ON contexts
                                  BEGIN SELECT RAISE(ABORT, 'synthetic'); END""")
        rejected = await store.put(scope=scope, content="rejected")
        assert not rejected.admitted and rejected.reference is None
        assert (await store.stats(scope=scope)).entries == 1
    finally:
        await store.close()


async def test_independent_sqlite_connections(tmp_path: Path) -> None:
    path = tmp_path / "race.sqlite"
    limits = StoreLimits(max_entries=100, max_total_bytes=50)
    stores = [SQLiteContextStore(path, limits=limits) for _ in range(4)]
    try:
        writes = await asyncio.gather(
            *(stores[i % 4].put(scope=SCOPE, content="x" * 10) for i in range(40))
        )
        assert sum(item.admitted for item in writes) == 5
        assert sum(item.status == "capacity" for item in writes) == 35
        for backend in stores:
            assert (await backend.stats(scope=SCOPE)).payload_bytes == 50
    finally:
        await asyncio.gather(*(backend.close() for backend in stores))


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes required")
async def test_sqlite_rejects_exposed_files_and_links(tmp_path: Path) -> None:
    path = tmp_path / "unrelated.sqlite"
    path.write_bytes(b"existing-data")
    path.chmod(0o644)
    with pytest.raises(StorageError):
        SQLiteContextStore(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    assert path.read_bytes() == b"existing-data"
    path.chmod(0o600)
    alias = tmp_path / "alias.sqlite"
    alias.symlink_to(path)
    with pytest.raises(StorageError):
        SQLiteContextStore(alias)
    assert path.read_bytes() == b"existing-data"


async def test_pending_consumes_capacity_until_abort(store: ContextStore) -> None:
    pending = [await store.put(scope=SCOPE, content="", pending=True) for _ in range(8)]
    assert all(item.admitted for item in pending)
    assert (await store.put(scope=OTHER, content="x")).status == "capacity"
    assert await store.abort(scope=SCOPE, reference=pending[0].reference)
    assert (await store.put(scope=OTHER, content="x")).admitted
    assert (await store.stats(scope=SCOPE)).pending_entries == 7


async def test_persisted_reservation_requires_explicit_commit(tmp_path: Path) -> None:
    path = tmp_path / "pending.sqlite"
    store = SQLiteContextStore(path)
    ref = (await store.put(scope=SCOPE, content="reserved", pending=True)).reference
    await store.close()
    reopened = SQLiteContextStore(path)
    try:
        assert not await reopened.exists(scope=SCOPE, reference=ref)
        assert await reopened.commit(scope=SCOPE, reference=ref)
        assert (await reopened.get(scope=SCOPE, reference=ref)).content == "reserved"
    finally:
        await reopened.close()
