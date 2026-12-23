"""Native Gemini generateContent subset for attributed text turns."""

import re
from typing import Literal

from pydantic import Field

from contextflux.metrics.tokens import ProviderUsage
from contextflux.providers.base import HTTPProvider, Reply, Schema


class TextPart(Schema):
    text: str = Field(min_length=1, repr=False)


class Parts(Schema):
    parts: list[TextPart] = Field(min_length=1, max_length=128, repr=False)


class Content(Parts):
    role: Literal["user", "model"] = "user"


class GenerationConfig(Schema):
    temperature: float | None = Field(default=None, ge=0, le=2)
    topP: float | None = Field(default=None, ge=0, le=1)
    maxOutputTokens: int | None = Field(default=None, gt=0)
    stopSequences: list[str] | None = Field(default=None, max_length=5)


class GenerateContent(Schema):
    contents: list[Content] = Field(min_length=1, max_length=512, repr=False)
    systemInstruction: Parts | None = Field(default=None, repr=False)
    generationConfig: GenerationConfig | None = None


class Gemini(HTTPProvider):
    def request(self, body: dict) -> tuple[str, dict, dict]:
        payload = body.copy()
        model = payload.pop("model")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", model):
            raise ValueError("Invalid deployment name")
        GenerateContent.model_validate(payload)
        return (
            f"{self.url.rstrip('/')}/{model}:generateContent",
            {"x-goog-api-key": self.key},
            payload,
        )

    def parse(self, body: dict) -> Reply:
        if (
            "candidates" not in body
            and "promptFeedback" not in body
            or not isinstance(body.get("candidates", []), list)
            or "modelVersion" in body
            and not isinstance(body["modelVersion"], str)
        ):
            raise ValueError
        if "promptFeedback" in body and not isinstance(body["promptFeedback"], dict):
            raise ValueError
        for candidate in body.get("candidates", []):
            if not isinstance(candidate, dict):
                raise ValueError
            if "content" not in candidate and not isinstance(candidate.get("finishReason"), str):
                raise ValueError
            parts = candidate.get("content", {}).get("parts", [])
            if not isinstance(parts, list) or any(
                not isinstance(p, dict) or ("text" in p and not isinstance(p["text"], str))
                for p in parts
            ):
                raise ValueError
        raw = body.get("usageMetadata", {})
        usage = ProviderUsage(
            input_tokens=raw.get("promptTokenCount"),
            output_tokens=raw.get("candidatesTokenCount"),
            total_tokens=raw.get("totalTokenCount"),
        )
        calls = tuple(
            part["functionCall"]
            for candidate in body.get("candidates", [])
            for part in candidate.get("content", {}).get("parts", [])
            if "functionCall" in part
        )
        return Reply(body, body.get("modelVersion"), usage, calls)
