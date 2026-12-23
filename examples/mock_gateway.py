"""Loopback demo using an in-process fake upstream, even with live credentials present."""

import json
import os
import secrets

import httpx
from fastapi import FastAPI

from contextflux.core.config import Settings
from contextflux.gateway.app import create_app


def create_mock_app() -> FastAPI:
    """Serve one synthetic Chat Completions model without provider access."""
    settings = Settings(
        gateway_keys={"demo": os.environ["GATEWAY_TOKEN"]},
        models=[{"model_id": "mock-chat", "provider": "openai", "tokenizer_id": "o200k_base"}],
        openai_url="https://mock.invalid/v1/chat/completions",
        openai_api_key=secrets.token_urlsafe(32),
        gemini_api_key=None,
        anthropic_api_key=None,
    )

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("stream"):
            return httpx.Response(400)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-local",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Local mock response."},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    return create_app(settings, transport=httpx.MockTransport(respond))
