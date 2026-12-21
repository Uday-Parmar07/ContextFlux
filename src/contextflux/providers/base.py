"""Define the asynchronous boundary for future provider adapters."""

from typing import Protocol

from contextflux.core.schemas import InferenceRequest, InferenceResponse


class Provider(Protocol):
    """Submit a request using its specified model without further routing."""

    async def generate(self, request: InferenceRequest) -> InferenceResponse: ...
