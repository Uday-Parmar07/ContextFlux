"""Bounded process-local storage with atomic capacity checks and no live eviction."""

import time

from contextflux.retrieval.schemas import ContextRecord, ContextScope, StorageStats, StoreLimits
from contextflux.retrieval.storage import DEFAULT_LIMITS, Clock, LocalStore, StorageError


class InMemoryContextStore(LocalStore):
    """Keep immutable records under the shared local-store mutex."""

    def __init__(self, *, limits: StoreLimits = DEFAULT_LIMITS, clock: Clock = time.time) -> None:
        super().__init__(limits=limits, clock=clock)
        self._records: dict[str, ContextRecord] = {}

    def _insert(self, record: ContextRecord) -> None:
        if record.reference in self._records:
            raise StorageError("Reference collision")
        self._records[record.reference] = record

    def _read(
        self, scope: ContextScope, reference: str, now: float, max_bytes: int, pending: bool
    ) -> ContextRecord | None:
        record = self._records.get(reference)
        if (
            record is None
            or record.scope != scope
            or record.pending != pending
            or record.expires_at <= now
            or record.size_bytes > max_bytes
        ):
            return None
        return record

    def _publish(self, scope: ContextScope, reference: str) -> None:
        self._records[reference] = self._records[reference].model_copy(update={"pending": False})

    def _remove(self, scope: ContextScope, reference: str, now: float, pending_only: bool) -> bool:
        record = self._records.get(reference)
        if (
            record is None
            or record.scope != scope
            or record.expires_at <= now
            or (pending_only and not record.pending)
        ):
            return False
        del self._records[reference]
        return True

    def _purge(self, scope: ContextScope | None, now: float) -> int:
        expired = [
            ref
            for ref, record in self._records.items()
            if record.expires_at <= now and (scope is None or scope == record.scope)
        ]
        for ref in expired:
            del self._records[ref]
        return len(expired)

    def _usage(self, scope: ContextScope | None, now: float) -> StorageStats:
        entries = size = pending = 0
        for record in self._records.values():
            if record.expires_at > now and (scope is None or scope == record.scope):
                entries += 1
                size += record.size_bytes
                pending += record.pending
        return StorageStats(entries=entries, payload_bytes=size, pending_entries=pending)

    def _close(self) -> None:
        self._records.clear()
