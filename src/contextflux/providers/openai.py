"""Text Chat Completions with function calls and bounded transparent SSE frames."""

import re
from collections.abc import AsyncIterator
from typing import Annotated, Literal, Self

import httpx
from pydantic import Field, model_validator

from contextflux.core.config import MODEL_PATTERN
from contextflux.metrics.tokens import ProviderUsage
from contextflux.providers.base import GatewayError, HTTPProvider, Reply, Schema, chunks, decode

ModelID = Annotated[str, Field(pattern=MODEL_PATTERN)]
Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
CallID = Annotated[str, Field(min_length=1, max_length=256, pattern=r"^\S+$")]


class Function(Schema):
    name: Name
    description: str | None = None
    parameters: dict | None = None
    strict: bool | None = None


class Tool(Schema):
    type: Literal["function"]
    function: Function


class Arguments(Schema):
    name: Name
    arguments: str = Field(repr=False)


class Call(Schema):
    type: Literal["function"]
    id: CallID
    function: Arguments = Field(repr=False)


class Message(Schema):
    role: Literal["developer", "system", "user", "assistant", "tool"]
    content: str | None = Field(default=None, repr=False)
    name: Name | None = None
    tool_calls: list[Call] | None = Field(default=None, min_length=1, max_length=128, repr=False)
    tool_call_id: CallID | None = None

    @model_validator(mode="after")
    def validate_role(self) -> Self:
        if (
            ("tool_call_id" in self.model_fields_set) != (self.role == "tool")
            or (self.role == "tool" and (not self.tool_call_id or "name" in self.model_fields_set))
            or ("tool_calls" in self.model_fields_set and self.role != "assistant")
            or (self.content is None and not self.tool_calls)
        ):
            raise ValueError("Invalid role fields")
        return self


class StreamOptions(Schema):
    include_usage: bool = False


class Chat(Schema):
    model: ModelID
    messages: list[Message] = Field(min_length=1, max_length=512, repr=False)
    tools: list[Tool] | None = Field(default=None, min_length=1, max_length=128, repr=False)
    tool_choice: Literal["auto", "none", "required"] | None = None
    parallel_tool_calls: bool | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    stop: str | list[str] | None = None
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    n: int = Field(default=1, ge=1, le=1)

    @model_validator(mode="after")
    def validate_history(self) -> Self:
        if (
            (self.stream_options and not self.stream)
            or (self.max_tokens and self.max_completion_tokens)
            or (isinstance(self.stop, list) and not 1 <= len(self.stop) <= 4)
            or (
                not self.tools
                and (
                    self.tool_choice in ("auto", "required") or self.parallel_tool_calls is not None
                )
            )
        ):
            raise ValueError("Invalid options")
        names = [t.function.name for t in self.tools or []]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate function")
        pending = set()
        seen = set()
        for message in self.messages:
            if message.role == "tool":
                if message.tool_call_id not in pending:
                    raise ValueError("Unexpected tool response")
                pending.remove(message.tool_call_id)
            elif pending:
                raise ValueError("Unanswered call")
            for call in message.tool_calls or []:
                if call.id in seen:
                    raise ValueError("Duplicate tool call")
                pending.add(call.id)
                seen.add(call.id)
        if pending:
            raise ValueError("Missing tool response")
        return self


def usage(body: dict) -> ProviderUsage:
    raw = body.get("usage")
    if raw is None:
        return ProviderUsage()
    return ProviderUsage(
        input_tokens=raw.get("prompt_tokens"),
        output_tokens=raw.get("completion_tokens"),
        total_tokens=raw.get("total_tokens"),
    )


class OpenAI(HTTPProvider):
    def request(self, body: dict) -> tuple[str, dict, dict]:
        Chat.model_validate(body)
        return self.url, {"authorization": "Bearer " + self.key}, body

    def parse(self, body: dict) -> Reply:
        if (
            body.get("object") != "chat.completion"
            or not isinstance(body["model"], str)
            or not isinstance(body["id"], str)
            or len(body["choices"]) != 1
        ):
            raise ValueError
        choice = body["choices"][0]
        message = choice["message"]
        if message["role"] != "assistant" or not isinstance(choice["finish_reason"], str):
            raise ValueError
        if message.get("content") is not None and not isinstance(message["content"], str):
            raise ValueError
        calls = message.get("tool_calls")
        if calls is None:
            calls = []
        if (
            not isinstance(calls, list)
            or len(calls) > 128
            or (choice["finish_reason"] == "tool_calls" and not calls)
        ):
            raise ValueError
        for call in calls:
            Call.model_validate(call)
        if len({call["id"] for call in calls}) != len(calls):
            raise ValueError
        if (
            not calls
            and not isinstance(message.get("content"), str)
            and not isinstance(message.get("refusal"), str)
            and choice["finish_reason"] != "content_filter"
        ):
            raise ValueError
        return Reply(body, body["model"], usage(body), tuple(calls))

    async def stream(self, body: dict) -> httpx.Response:
        return await self.send(body, stream=True)


_BOUNDARY = re.compile(rb"\r?\n\r?\n")


class TruncatedFrame(GatewayError):
    """The HTTP body ended partway through an SSE frame."""


async def frames(
    response: httpx.Response, limit: int, frame_limit: int
) -> AsyncIterator[tuple[bytes, bytes | None]]:
    """Yield original LF or CRLF frames, inspecting complete events for usage only."""
    async for item in split_frames(chunks(response, limit), frame_limit):
        yield item


async def split_frames(
    source: AsyncIterator[bytes], frame_limit: int
) -> AsyncIterator[tuple[bytes, bytes | None]]:
    """Frame already bounded, incrementally decoded bytes without re-encoding SSE."""
    pending = bytearray()
    try:
        async for chunk in source:
            search_from = max(0, len(pending) - 3)
            pending.extend(chunk)
            offset = 0
            while match := _BOUNDARY.search(pending, search_from):
                end = match.end()
                frame = bytes(pending[offset:end])
                offset = search_from = end
                if len(frame) > frame_limit:
                    raise ValueError
                parts = [
                    line[5:].lstrip(b" ")
                    for line in frame.splitlines()
                    if line.startswith(b"data:")
                ]
                yield frame, b"\n".join(parts) if parts else None
            del pending[:offset]
            if len(pending) > frame_limit:
                raise ValueError
        if pending:
            raise TruncatedFrame(502, "upstream_stream_protocol")
    except ValueError:
        raise GatewayError(502, "upstream_stream_protocol") from None


async def events(response: httpx.Response, limit: int) -> AsyncIterator[tuple[bytes, dict | None]]:
    """Chat completions require a terminal sentinel and choice arrays."""
    try:
        async for frame, data in frames(response, limit, 65536):
            if data == b"[DONE]":
                yield frame, None
                return
            event = decode(data) if data is not None else None
            if data is not None and (
                not isinstance(event, dict)
                or "error" in event
                or not isinstance(event.get("choices"), list)
            ):
                raise ValueError
            if event:
                if "model" in event and not isinstance(event["model"], str):
                    raise ValueError
                usage(event)
            yield frame, event
        raise ValueError
    except (ValueError, TypeError, AttributeError, RecursionError):
        raise GatewayError(502, "upstream_stream_protocol") from None
