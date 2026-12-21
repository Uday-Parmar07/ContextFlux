"""Expose the ContextFlux ASGI application and its liveness endpoint."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="ContextFlux", openapi_url=None)


class HealthResponse(BaseModel):
    """Report process liveness without exposing runtime configuration."""

    status: Literal["ok"] = "ok"


@app.get("/health")
async def health() -> HealthResponse:
    """Confirm that the gateway can serve HTTP requests."""

    return HealthResponse()
