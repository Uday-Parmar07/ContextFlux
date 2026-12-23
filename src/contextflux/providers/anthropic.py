"""Native Anthropic Messages subset with text turns and no protocol translation."""

from typing import Literal

from pydantic import Field

from contextflux.metrics.tokens import ProviderUsage
from contextflux.providers.base import HTTPProvider, Reply, Schema
from contextflux.providers.openai import ModelID


class Turn(Schema):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, repr=False)


class Messages(Schema):
    model: ModelID
    max_tokens: int = Field(gt=0)
    messages: list[Turn] = Field(min_length=1, max_length=512, repr=False)
    system: str | None = Field(default=None, repr=False)
    stream: bool = False
    stop_sequences: list[str] | None = None


class Anthropic(HTTPProvider):
    def request(self, body: dict) -> tuple[str, dict, dict]:
        data = Messages.model_validate(body)
        if data.stream:
            raise ValueError("Streaming unsupported")
        return self.url, {"x-api-key": self.key, "anthropic-version": "2023-06-01"}, body

    def parse(self, body: dict) -> Reply:
        if (
            body["type"] != "message"
            or body["role"] != "assistant"
            or not isinstance(body["model"], str)
            or not isinstance(body["content"], list)
            or not isinstance(body["id"], str)
            or "stop_reason" not in body
        ):
            raise ValueError
        for part in body["content"]:
            if not isinstance(part, dict) or not isinstance(part.get("type"), str):
                raise ValueError
            if part["type"] == "text" and not isinstance(part.get("text"), str):
                raise ValueError
        raw = body.get("usage", {})
        inputs = raw.get("input_tokens")
        if inputs is not None:
            values = [
                inputs,
                raw.get("cache_creation_input_tokens", 0),
                raw.get("cache_read_input_tokens", 0),
            ]
            if any(type(x) is not int or x < 0 for x in values):
                raise ValueError
            inputs = sum(values)
        usage = ProviderUsage(input_tokens=inputs, output_tokens=raw.get("output_tokens"))
        calls = tuple(part for part in body["content"] if part["type"] == "tool_use")
        return Reply(body, body["model"], usage, calls)
