"""Define the common contract for content-specific compressors."""

from typing import Protocol


class Compressor(Protocol):
    """Accept a context segment and return its compressed representation."""

    def compress(self, content: str) -> str: ...
