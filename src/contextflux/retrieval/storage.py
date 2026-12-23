"""Async scoped store contract and atomic admission policy shared by local backends."""

import asyncio
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hmac import compare_digest
from threading import Lock
from typing import Protocol

from contextflux.core.tokenizer import TokenCount
from contextflux.retrieval.references import new_reference, payload_hash, valid_reference
from contextflux.retrieval.schemas import (
    AdmissionResult,
    ContextRecord,
    ContextScope,
    StorageStats,
    StoreLimits,
)

Clock = Callable[[], float]
DEFAULT_LIMITS = StoreLimits()


class StorageError(RuntimeError):
    """A backend operation failed without exposing its inputs."""


class IntegrityError(StorageError):
    """A scoped record failed its integrity check."""


class ContextStore(Protocol):
    """Record operations require trusted identity. Close is a backend lifecycle operation."""

    clock: Clock

    async def put(
        self,
        *,
        scope: ContextScope,
        content: str,
        token_count: TokenCount | None = None,
        pending: bool = False,
    ) -> AdmissionResult: ...

    async def get(
        self, *, scope: ContextScope, reference: str, max_bytes: int | None = None
    ) -> ContextRecord | None: ...

    async def exists(self, *, scope: ContextScope, reference: str) -> bool: ...

    async def delete(self, *, scope: ContextScope, reference: str) -> bool: ...

    async def commit(self, *, scope: ContextScope, reference: str) -> bool: ...

    async def abort(self, *, scope: ContextScope, reference: str) -> bool: ...

    async def purge_expired(self, *, scope: ContextScope) -> int: ...

    async def stats(self, *, scope: ContextScope) -> StorageStats: ...

    async def close(self) -> None: ...


def _require_scope(scope: ContextScope) -> None:
    # None is reserved for internal global capacity accounting only.
    if not isinstance(scope, ContextScope):
        raise TypeError("A trusted ContextScope is required")


def verify_integrity(record: ContextRecord) -> None:
    """Check length and SHA-256 over the original bytes, including any whitespace."""
    try:
        data = record.content.encode("utf-8")
    except UnicodeError:
        raise IntegrityError("Invalid payload encoding") from None
    if len(data) != record.size_bytes or not compare_digest(payload_hash(data), record.digest):
        raise IntegrityError("Payload integrity check failed")


class LocalStore(ABC):
    """Run blocking work off the event loop and serialize each backend transaction."""

    def __init__(self, *, limits: StoreLimits = DEFAULT_LIMITS, clock: Clock = time.time) -> None:
        self.limits = limits
        self.clock = clock
        self._lock = Lock()
        self._closed = False

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[float]:
        with self._lock:
            if self._closed:
                raise StorageError("Store closed")
            with self._begin(write):
                now = self.clock()
                if not math.isfinite(now):
                    raise StorageError("Clock unavailable")
                yield now

    @contextmanager
    def _begin(self, write: bool) -> Iterator[None]:
        """The mutex suffices for memory. Persistent stores add a transaction."""
        yield

    @abstractmethod
    def _insert(self, record: ContextRecord) -> None: ...

    @abstractmethod
    def _read(
        self, scope: ContextScope, reference: str, now: float, max_bytes: int, pending: bool
    ) -> ContextRecord | None: ...

    @abstractmethod
    def _remove(
        self, scope: ContextScope, reference: str, now: float, pending_only: bool
    ) -> bool: ...

    @abstractmethod
    def _publish(self, scope: ContextScope, reference: str) -> None: ...

    @abstractmethod
    def _purge(self, scope: ContextScope | None, now: float) -> int: ...

    @abstractmethod
    def _usage(self, scope: ContextScope | None, now: float) -> StorageStats: ...

    @abstractmethod
    def _close(self) -> None: ...

    async def put(
        self,
        *,
        scope: ContextScope,
        content: str,
        token_count: TokenCount | None = None,
        pending: bool = False,
    ) -> AdmissionResult:
        """Reserve storage first. No reference is returned on failure."""
        _require_scope(scope)
        if type(content) is not str or type(pending) is not bool:
            return AdmissionResult(status="invalid")
        if len(content) > self.limits.max_payload_bytes:
            return AdmissionResult(status="too_large")
        if token_count is not None and (
            not isinstance(token_count, TokenCount)
            or len(token_count.model_id) > 128
            or len(token_count.tokenizer_id) > 128
            or token_count.tokens > 2**63 - 1
        ):
            return AdmissionResult(status="invalid")
        try:
            return await asyncio.to_thread(self._admit, scope, content, token_count, pending)
        except UnicodeError:
            return AdmissionResult(status="invalid")
        except StorageError:
            return AdmissionResult(status="storage_error")

    def _admit(
        self, scope: ContextScope, content: str, token_count: TokenCount | None, pending: bool
    ) -> AdmissionResult:
        data = content.encode("utf-8")
        if len(data) > self.limits.max_payload_bytes:
            return AdmissionResult(status="too_large")
        digest = payload_hash(data)
        with self._transaction(write=True) as now:
            self._purge(None, now)
            usage = self._usage(None, now)
            if (
                usage.entries >= self.limits.max_entries
                or usage.payload_bytes + len(data) > self.limits.max_total_bytes
            ):
                return AdmissionResult(status="capacity")
            expires = now + self.limits.ttl_seconds
            if not math.isfinite(expires) or expires <= now:
                return AdmissionResult(status="invalid")
            record = ContextRecord(
                scope=scope,
                reference=new_reference(),
                content=content,
                created_at=now,
                expires_at=expires,
                digest=digest,
                size_bytes=len(data),
                token_count=token_count,
                pending=pending,
            )
            self._insert(record)
            return AdmissionResult(
                status="pending" if pending else "stored",
                reference=record.reference,
                expires_at=expires,
            )

    async def get(
        self, *, scope: ContextScope, reference: str, max_bytes: int | None = None
    ) -> ContextRecord | None:
        """Read only live, committed and integrity-checked records."""
        _require_scope(scope)
        if not valid_reference(reference):
            return None
        limit = self.limits.max_payload_bytes
        if max_bytes is not None:
            if type(max_bytes) is not int or max_bytes < 0:
                raise ValueError("Invalid retrieval limit")
            limit = min(max_bytes, limit)

        def read() -> ContextRecord | None:
            with self._transaction(write=False) as now:
                record = self._read(scope, reference, now, limit, False)
            if record is not None:
                verify_integrity(record)
            return record

        return await asyncio.to_thread(read)

    async def exists(self, *, scope: ContextScope, reference: str) -> bool:
        """Report whether this caller can retrieve the record."""
        return await self.get(scope=scope, reference=reference) is not None

    async def _change(self, scope: ContextScope, reference: str, action: str) -> bool:
        _require_scope(scope)
        if not valid_reference(reference):
            return False

        def change() -> bool:
            with self._transaction(write=True) as now:
                if action == "commit":
                    record = self._read(scope, reference, now, self.limits.max_payload_bytes, True)
                    if record is None:
                        return False
                    verify_integrity(record)
                    self._publish(scope, reference)
                    return True
                return self._remove(scope, reference, now, action == "abort")

        return await asyncio.to_thread(change)

    async def commit(self, *, scope: ContextScope, reference: str) -> bool:
        """Publish a live reservation without extending its lifetime."""
        return await self._change(scope, reference, "commit")

    async def abort(self, *, scope: ContextScope, reference: str) -> bool:
        """Release only a pending reservation. Never revoke a published reference."""
        return await self._change(scope, reference, "abort")

    async def delete(self, *, scope: ContextScope, reference: str) -> bool:
        """Remove a live reservation or published record."""
        return await self._change(scope, reference, "delete")

    async def purge_expired(self, *, scope: ContextScope) -> int:
        _require_scope(scope)

        def purge() -> int:
            with self._transaction(write=True) as now:
                return self._purge(scope, now)

        return await asyncio.to_thread(purge)

    async def stats(self, *, scope: ContextScope) -> StorageStats:
        _require_scope(scope)

        def usage() -> StorageStats:
            with self._transaction(write=False) as now:
                return self._usage(scope, now)

        return await asyncio.to_thread(usage)

    async def close(self) -> None:
        """Close once, synchronized with active operations."""

        def shutdown() -> None:
            with self._lock:
                if not self._closed:
                    self._close()
                    self._closed = True

        await asyncio.to_thread(shutdown)
