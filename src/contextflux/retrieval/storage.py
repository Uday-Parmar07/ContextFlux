"""Define the storage contract for reversible compression."""

from typing import Protocol


class ContextStore(Protocol):
    """Store originals locally and resolve references within a caller's scope."""

    async def put(self, *, scope: str, content: str) -> str: ...

    async def get(self, *, scope: str, reference: str) -> str | None: ...
