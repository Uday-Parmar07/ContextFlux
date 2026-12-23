"""Explicit full-context recovery from a trusted scope and a single opaque ID."""

from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.references import valid_reference
from contextflux.retrieval.schemas import ContextScope, RecoveryResult
from contextflux.retrieval.storage import (
    DEFAULT_LIMITS,
    ContextStore,
    IntegrityError,
    StorageError,
    verify_integrity,
)


class RecoveryEngine:
    """Use a local volatile store unless a caller explicitly supplies another backend."""

    def __init__(
        self,
        store: ContextStore | None = None,
        *,
        max_bytes: int = DEFAULT_LIMITS.max_payload_bytes,
    ) -> None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("Invalid recovery byte budget")
        self.store = store if store is not None else InMemoryContextStore()
        self.max_bytes = max_bytes

    async def recover(self, *, scope: ContextScope, reference: str) -> RecoveryResult:
        """Verify provenance, TTL, byte budget and integrity before returning any content."""
        unavailable = RecoveryResult(status="unavailable")
        if not isinstance(scope, ContextScope) or not valid_reference(reference):
            return unavailable
        try:
            record = await self.store.get(
                scope=scope, reference=reference, max_bytes=self.max_bytes
            )
            if (
                record is None
                or record.scope != scope
                or record.reference != reference
                or record.pending
                or record.size_bytes > self.max_bytes
                or len(record.content) > self.max_bytes
            ):
                return unavailable
            # A third-party backend may not perform the local stores' checks.
            verify_integrity(record)
            if not self.store.clock() < record.expires_at:
                return unavailable
        except IntegrityError:
            return RecoveryResult(status="integrity_failed")
        except StorageError:
            return RecoveryResult(status="storage_error")
        return RecoveryResult(
            status="recovered", content=record.content, size_bytes=record.size_bytes
        )
