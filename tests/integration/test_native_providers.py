"""Native text-only request fidelity and rejection of unsupported protocol features."""

import json
import secrets

import httpx
import pytest
from fastapi.testclient import TestClient

from contextflux.core.config import Settings
from contextflux.gateway.app import create_app

AUTH = secrets.token_hex(24)
ANTH = secrets.token_hex(24)
GEM = secrets.token_hex(24)
TEXT = '[ {"sensitive": 100} ]'
A_PATH = "/v1/messages"
G_PATH = "/v1beta/models/gem-fixture:generateContent"
MESSAGES = {
    "model": "claude-fixture",
    "max_tokens": 32,
    "system": "test policy",
    "messages": [{"role": "user", "content": TEXT}],
    "stream": False,
}
CONTENTS = {
    "systemInstruction": {"parts": [{"text": "test policy"}]},
    "contents": [{"role": "user", "parts": [{"text": TEXT}]}],
    "generationConfig": {"maxOutputTokens": 32, "temperature": 0.1},
}


def gateway(handler, metrics):
    config = Settings(
        gateway_keys={"tenant": AUTH},
        anthropic_api_key=ANTH,
        gemini_api_key=GEM,
        models=[
            {"model_id": "claude-fixture", "provider": "anthropic"},
            {"model_id": "gem-fixture", "provider": "gemini"},
        ],
    )
    return TestClient(
        create_app(config, transport=httpx.MockTransport(handler), observe=metrics.append),
        headers={"authorization": "Bearer " + AUTH},
    )


def test_native_messages_and_generate_content():
    metrics = []
    claude = {
        "type": "message",
        "id": "msg_test",
        "role": "assistant",
        "model": "claude-fixture",
        "content": [{"type": "text", "text": "hello"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 14,
            "cache_read_input_tokens": 5,
            "cache_creation_input_tokens": 1,
            "output_tokens": 7,
        },
    }
    gemini = {
        "modelVersion": "gem-snapshot",
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": "hello"}]}, "finishReason": "STOP"}
        ],
        "usageMetadata": {
            "promptTokenCount": 20,
            "candidatesTokenCount": 7,
            "thoughtsTokenCount": 3,
            "totalTokenCount": 30,
        },
    }

    def handler(req):
        assert "authorization" not in req.headers and AUTH not in str(req.url)
        if req.url.host == "api.anthropic.com":
            assert req.url.path == A_PATH and json.loads(req.content) == MESSAGES
            assert req.headers["x-api-key"] == ANTH
            assert req.headers["anthropic-version"] == "2023-06-01"
            assert "x-goog-api-key" not in req.headers
            return httpx.Response(200, json=claude)
        assert req.url.host == "generativelanguage.googleapis.com" and req.url.path == G_PATH
        assert req.headers["x-goog-api-key"] == GEM and "x-api-key" not in req.headers
        assert json.loads(req.content) == CONTENTS
        return httpx.Response(200, json=gemini)

    with gateway(handler, metrics) as c:
        for path, payload, expected in [(A_PATH, MESSAGES, claude), (G_PATH, CONTENTS, gemini)]:
            r = c.post(path, json=payload)
            assert r.json() == expected
            assert r.headers["x-contextflux-input-tokens"] == "20"
            assert r.headers["x-contextflux-output-tokens"] == "7"
            assert r.headers["x-contextflux-estimate-basis"].startswith("heuristic")
            assert metrics[-1].strategies == []
            assert metrics[-1].original_estimated_input == metrics[-1].optimized_estimated_input
        assert metrics[-1].actual_model == "gem-snapshot"
        assert metrics[-1].total_tokens == 30
        assert r.headers["x-contextflux-total-tokens"] == "30"
        assert metrics[-2].total_tokens is None


@pytest.mark.parametrize(
    "path,payload,status",
    [
        (A_PATH, MESSAGES | {"stream": True}, 422),
        (A_PATH, MESSAGES | {"tools": []}, 422),
        (A_PATH, MESSAGES | {"model": "gem-fixture"}, 404),
        (A_PATH, MESSAGES | {"messages": [{"role": "system", "content": "secret"}]}, 422),
        (
            A_PATH,
            MESSAGES | {"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]},
            422,
        ),
        (G_PATH, CONTENTS | {"tools": []}, 422),
        (G_PATH, CONTENTS | {"stream": True}, 422),
        (G_PATH, CONTENTS | {"contents": [{"parts": [{"fileData": {"uri": "private"}}]}]}, 422),
        (G_PATH, CONTENTS | {"model": "bad"}, 422),
        (G_PATH.replace("gem-fixture", "missing"), CONTENTS, 404),
    ],
)
def test_reject_incompatible_requests(path, payload, status):
    with gateway(lambda req: pytest.fail("must not dispatch"), []) as c:
        response = c.post(path, json=payload)
        assert response.status_code == status and "secret" not in response.text


@pytest.mark.parametrize(
    "path,body,bad",
    [
        (A_PATH, MESSAGES, {"error": {"detail": "private"}}),
        (G_PATH, CONTENTS, {"error": {"detail": "private"}}),
        (
            A_PATH,
            MESSAGES,
            {
                "type": "message",
                "role": "assistant",
                "model": "claude-fixture",
                "id": "x",
                "content": [{"type": "text", "text": 4}],
                "stop_reason": "end_turn",
            },
        ),
        (G_PATH, CONTENTS, {"candidates": [{}]}),
        (G_PATH, CONTENTS, {"candidates": [{"content": {"parts": [{"text": 42}]}}]}),
    ],
)
def test_native_bad_response(path, body, bad):
    with gateway(lambda req: httpx.Response(200, json=bad), []) as c:
        response = c.post(path, json=body)
        assert response.status_code == 502 and "private" not in response.text
