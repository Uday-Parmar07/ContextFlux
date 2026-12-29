"""Standalone Messages subset and isolated native Claude Code transport."""

import re
import zlib
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal
from urllib.parse import unquote_to_bytes

import httpx
from pydantic import Field
from starlette.datastructures import Headers

from contextflux.integrations import SESSION_HEADER
from contextflux.integrations.claude import API_MARKER, API_ORIGIN
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.metrics.tokens import ProviderUsage
from contextflux.providers.base import (
    GatewayError,
    HTTPProvider,
    Reply,
    Schema,
    chunks,
    decode,
    encode,
    observe_headers,
)
from contextflux.providers.openai import ModelID, TruncatedFrame, split_frames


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
        usage = anthropic_usage(body.get("usage", {}))
        calls = tuple(part for part in body["content"] if part["type"] == "tool_use")
        return Reply(body, body["model"], usage, calls)


def anthropic_usage(raw: dict) -> ProviderUsage:
    """Anthropic reports disjoint input components. Treat absent cache fields as unknown."""
    if not isinstance(raw, dict):
        raise ValueError
    base = raw.get("input_tokens")
    read = raw.get("cache_read_input_tokens")
    write = raw.get("cache_creation_input_tokens")
    partial = ProviderUsage(
        base_input_tokens=base,
        cached_input_tokens=read,
        cache_write_input_tokens=write,
        output_tokens=raw.get("output_tokens"),
    )
    total = None if base is None else base + (read or 0) + (write or 0)
    return partial.model_copy(update={"input_tokens": total})


ROUTES = {
    ("POST", "/v1/messages"): "messages",
    ("POST", "/v1/messages/count_tokens"): "count_tokens",
    ("GET", "/v1/models"): "models",
}
_REQUEST_HEADERS = {
    "anthropic-version",
    "anthropic-beta",
    "content-type",
    "accept",
    "user-agent",
    "x-app",
    "x-client-request-id",
    "x-claude-code-session-id",
    "x-claude-code-agent-id",
    "x-claude-code-agent-type",
    "x-claude-code-parent-agent-id",
    "x-claude-code-request-class",
    "x-claude-code-compaction",
    "x-claude-code-context-compacted",
}
_RESPONSE_HEADERS = {
    "content-type",
    "retry-after",
    "retry-after-ms",
    "x-should-retry",
    "request-id",
    "x-request-id",
    "anthropic-organization-usage-limit",
}
_USAGE = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


async def decoded_chunks(response: httpx.Response, limit: int) -> AsyncIterator[bytes]:
    """Bound both wire and expanded sizes, including a single highly compressed chunk."""
    coding = response.headers.get("content-encoding", "identity").lower().strip()
    if coding == "identity" or response.is_stream_consumed:
        # In-memory HTTPX responses have already been decoded.
        async for chunk in chunks(response, limit):
            yield chunk
        return
    decoder = zlib.decompressobj(31 if coding == "gzip" else 15)
    wire = decoded = 0
    try:
        async for data in response.aiter_raw():
            wire += len(data)
            if wire > limit:
                raise GatewayError(502, "upstream_size_limit")
            while data:
                chunk = decoder.decompress(data, min(limit - decoded + 1, 65536))
                decoded += len(chunk)
                if decoded > limit:
                    raise GatewayError(502, "upstream_size_limit")
                if decoder.unused_data:
                    raise ValueError
                data = decoder.unconsumed_tail
                if chunk:
                    yield chunk
        if not decoder.eof:
            raise ValueError
    except (ValueError, zlib.error):
        raise GatewayError(502, "upstream_protocol") from None


@dataclass(frozen=True, repr=False)
class ClaudeTransport:
    """One local request. Never borrow credentials, cookies or URLs from another request."""

    client: httpx.AsyncClient
    headers: Headers
    key: str | None
    limit: int
    metrics: GatewayMetrics

    def _headers(self) -> dict[str, str]:
        if "x-api-key" in self.headers:
            raise GatewayError(401, "unexpected_credentials")
        auth = self.headers.getlist("authorization")
        local = self.headers[SESSION_HEADER]
        result = {"accept-encoding": "gzip, deflate"}
        for name in _REQUEST_HEADERS:
            values = self.headers.getlist(name)
            if not values:
                continue
            if (
                len(values) != 1
                or not re.fullmatch(r"[ -~]{1,16384}", values[0])
                or local in values[0]
            ):
                raise GatewayError(400, "invalid_claude_header")
            result[name] = values[0]
        if self.key is None:
            if (
                len(auth) != 1
                or not re.fullmatch(r"Bearer [A-Za-z0-9._~+/-]{1,16384}=*", auth[0])
                or local in auth[0]
                or auth[0] == "Bearer " + API_MARKER
                or auth[0].startswith("Bearer sk-ant-api")
                or not result.get("anthropic-beta", "").strip()
            ):
                raise GatewayError(401, "native_login_required")
            result["authorization"] = auth[0]
        else:
            if auth != ["Bearer " + API_MARKER]:
                raise GatewayError(401, "unexpected_credentials")
            result["x-api-key"] = self.key
        if self.metrics.operation == "models":
            result.setdefault("anthropic-version", "2023-06-01")
        if not result.get("anthropic-version", "").strip():
            raise GatewayError(400, "missing_version")
        return result

    def check_reply(self, data: bytes) -> None:
        credential = self.key or self.headers["authorization"][7:]
        if credential.encode() in data or self.headers[SESSION_HEADER].encode() in data:
            self.metrics.fail_at("credential_reflection")
            raise GatewayError(502, "upstream_protocol")

    def validate_request(self, method: str, path: str, query: bytes, wire: bytes) -> dict[str, str]:
        if (method, path) not in ROUTES:
            raise GatewayError(404, "invalid_route")
        headers = self._headers()
        local = self.headers[SESSION_HEADER].encode()
        if (
            len(query) > 8192
            or not re.fullmatch(rb"[!-~]*", query)
            or b"#" in query
            or local in unquote_to_bytes(query)
            or local in wire
        ):
            raise GatewayError(400, "invalid_request")
        return headers

    async def send(self, method: str, path: str, query: bytes, wire: bytes) -> httpx.Response:
        headers = self.validate_request(method, path, query, wire)
        target = httpx.URL(API_ORIGIN + path).copy_with(query=query or None)
        request = httpx.Request(method, target, headers=headers, content=wire or None)
        self.metrics.destination = API_ORIGIN + path
        self.metrics.calls = 1
        response = await self.client.send(request, stream=True, follow_redirects=False)
        self.client.cookies.clear()
        observe_headers(response, self.metrics)
        return response

    def reply_headers(self, response: httpx.Response) -> dict[str, str]:
        status = response.status_code
        if status != 200 and not 400 <= status <= 599:
            raise GatewayError(502, "upstream_status")
        if self.metrics.content_encoding not in {"identity", "missing", "gzip", "deflate"}:
            raise GatewayError(502, "upstream_protocol")
        expected = "text/event-stream" if self.metrics.stream_requested else "application/json"
        if status == 200 and self.metrics.content_type != expected:
            raise GatewayError(502, "upstream_protocol")
        result = {}
        for name, value in response.headers.items():
            if (
                name in _RESPONSE_HEADERS or name.startswith("anthropic-ratelimit-")
            ) and re.fullmatch(r"[ -~]{1,8192}", value):
                self.check_reply(value.encode())
                result[name] = value
        return result

    async def read(self, response: httpx.Response) -> bytes:
        body = bytearray()
        async for chunk in decoded_chunks(response, self.limit):
            body.extend(chunk)
        wire = bytes(body)
        self.check_reply(wire)
        try:
            data = decode(wire)
        except (ValueError, RecursionError):
            if response.is_error:
                return wire
            raise GatewayError(502, "upstream_protocol") from None
        self.check_reply(encode(data))
        if response.is_error:
            return wire
        if not isinstance(data, dict):
            raise GatewayError(502, "upstream_protocol")
        if self.metrics.operation == "messages":
            if data.get("type") != "message" or not isinstance(data.get("content"), list):
                raise GatewayError(502, "upstream_protocol")
            self._usage(data.get("usage"))
        elif self.metrics.operation == "models":
            if not isinstance(data.get("data"), list):
                raise GatewayError(502, "upstream_protocol")
        elif type(data.get("input_tokens")) is not int or data["input_tokens"] < 0:
            raise GatewayError(502, "upstream_protocol")
        return wire

    def _usage(self, raw) -> None:
        try:
            self.metrics.usages[:] = [anthropic_usage(raw)]
        except ValueError:
            # A telemetry schema change cannot invalidate an otherwise valid message.
            self.metrics.usages.clear()

    async def events(self, response: httpx.Response) -> AsyncIterator[bytes]:
        """Observe cumulative usage once, only after a complete message."""
        metrics = self.metrics
        started = delta = False
        blocks: set[int] = set()
        usage = {}
        try:
            source = decoded_chunks(response, self.limit)
            async for frame, data in split_frames(source, min(self.limit, 1048576)):
                self.check_reply(frame)
                if data is None:
                    if any(
                        line and not line.startswith((b":", b"retry:", b"id:"))
                        for line in frame.splitlines()
                    ):
                        raise ValueError
                    yield frame
                    continue
                item = decode(data)
                if (
                    not isinstance(item, dict)
                    or not isinstance(kind := item.get("type"), str)
                    or not kind
                ):
                    raise ValueError
                names = [
                    line[6:].strip() for line in frame.splitlines() if line.startswith(b"event:")
                ]
                if names and names != [kind.encode()]:
                    raise ValueError
                self.check_reply(encode(item))
                metrics.first_sse_event = True
                if kind == "error":
                    metrics.error = "upstream_error"
                    metrics.stream_status = "failed"
                    yield frame
                    return
                if kind == "message_start":
                    if started or not isinstance(item.get("message"), dict):
                        raise ValueError
                    started = True
                if kind in ("message_delta", "message_stop") and not started:
                    raise ValueError
                if kind in ("content_block_start", "content_block_delta", "content_block_stop"):
                    index = item.get("index")
                    if not started or type(index) is not int or index < 0:
                        raise ValueError
                    if kind == "content_block_start":
                        if index in blocks or not isinstance(item.get("content_block"), dict):
                            raise ValueError
                        blocks.add(index)
                    elif index not in blocks:
                        raise ValueError
                    elif kind == "content_block_stop":
                        blocks.remove(index)
                    elif not isinstance(item.get("delta"), dict):
                        raise ValueError
                if kind in ("message_start", "message_delta"):
                    source_item = item["message"] if kind == "message_start" else item
                    raw = source_item.get("usage")
                    if isinstance(raw, dict):
                        usage.update({k: raw[k] for k in _USAGE if k in raw})
                    if kind == "message_start":
                        # Output at start is provisional, even when no final count arrives.
                        usage.pop("output_tokens", None)
                    delta |= kind == "message_delta"
                if kind == "message_stop":
                    if not delta or blocks:
                        raise ValueError
                    self._usage(usage)
                    metrics.stream_status = "completed"
                    yield frame
                    return
                yield frame
            raise TruncatedFrame(502, "upstream_stream_protocol")
        except (ValueError, RecursionError, AttributeError):
            metrics.fail_at("sse_event")
            raise GatewayError(502, "upstream_stream_protocol") from None
        except (TruncatedFrame, httpx.HTTPError):
            metrics.premature_close = True
            metrics.fail_at("stream_read")
            raise
