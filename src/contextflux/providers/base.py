"""Async inference boundary and bounded, credential-isolated HTTP transport."""

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

import httpx
from pydantic import BaseModel, ConfigDict

from contextflux.metrics.tokens import ProviderUsage

if TYPE_CHECKING:
    from contextflux.metrics.gateway import GatewayMetrics


class GatewayError(Exception):
    """Only static error codes may cross the HTTP boundary."""

    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status = status
        self.code = code


class Schema(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, hide_input_in_errors=True, allow_inf_nan=False
    )


def encode(data: object) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def decode(data: bytes | str):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate field")
        return result

    value = json.loads(data.decode() if isinstance(data, bytes) else data, object_pairs_hook=unique)
    encode(value)  # reject non-finite numbers and invalid Unicode
    return value


@dataclass(frozen=True, repr=False)
class Reply:
    body: dict
    model: str | None
    usage: ProviderUsage
    calls: tuple[dict, ...] = ()
    wire: bytes | None = None


class Provider(Protocol):
    async def generate(self, body: dict) -> Reply: ...
    async def stream(self, body: dict) -> httpx.Response: ...


async def chunks(response: httpx.Response, limit: int) -> AsyncIterator[bytes]:
    total = 0
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > limit:
            raise GatewayError(502, "upstream_size_limit")
        yield chunk


@dataclass(frozen=True, repr=False)
class HTTPProvider:
    client: httpx.AsyncClient
    url: str
    key: str
    request_limit: int
    response_limit: int

    def request(self, body: dict) -> tuple[str, dict, dict | bytes]:
        raise NotImplementedError

    def parse(self, body: dict) -> Reply:
        raise NotImplementedError

    async def send(self, body: dict, *, stream: bool = False) -> httpx.Response:
        url, headers, payload = self.request(body)
        content = payload if isinstance(payload, bytes) else encode(payload)
        if len(content) > self.request_limit:
            raise GatewayError(413, "upstream_request_limit")
        # Construct a clean request. Never forward caller headers or pooled cookies.
        req = httpx.Request(
            "POST",
            url,
            content=content,
            headers={
                "content-type": "application/json",
                "accept-encoding": "identity",
                "accept": "text/event-stream" if stream else "application/json",
                **headers,
            },
        )
        response = await self.client.send(req, stream=True, follow_redirects=False)
        self.client.cookies.clear()
        if not response.is_success:
            await response.aclose()
            raise GatewayError(
                response.status_code if response.status_code >= 400 else 502, "upstream_error"
            )
        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if response.headers.get("content-encoding", "identity") != "identity" or content_type != (
            "text/event-stream" if stream else "application/json"
        ):
            await response.aclose()
            raise GatewayError(502, "upstream_protocol")
        return response

    async def generate(self, body: dict) -> Reply:
        response = await self.send(body)
        try:
            data = bytearray()
            async for chunk in chunks(response, self.response_limit):
                data.extend(chunk)
            obj = decode(bytes(data))
            if not isinstance(obj, dict) or obj.get("error") is not None:
                raise ValueError
            return replace(self.parse(obj), wire=bytes(data))
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, RecursionError):
            raise GatewayError(502, "upstream_protocol") from None
        finally:
            await response.aclose()

    async def stream(self, body: dict) -> httpx.Response:
        raise GatewayError(422, "stream_unsupported")


_MEDIA_TYPES = {
    "text/event-stream",
    "application/json",
    "application/problem+json",
    "text/html",
    "application/octet-stream",
    "text/plain",
}
_ENCODINGS = {"identity", "gzip", "deflate", "br", "zstd"}


def observe_headers(response: httpx.Response, metrics: "GatewayMetrics") -> None:
    """Record only known tokens. Header parameters and unknown values may contain secrets."""
    metrics.upstream_status = response.status_code
    version = response.http_version
    metrics.http_version = (
        version if version in {"HTTP/1.0", "HTTP/1.1", "HTTP/2", "HTTP/3"} else "other"
    )
    types = response.headers.get_list("content-type")
    media = types[0].partition(";")[0].strip().lower() if len(types) == 1 else ""
    metrics.content_type = media if media in _MEDIA_TYPES else ("other" if types else "missing")
    coding = response.headers.get("content-encoding")
    if coding is None:
        metrics.content_encoding = "missing"
    elif "," in coding:
        metrics.content_encoding = "stacked"
    else:
        coding = coding.strip().lower()
        metrics.content_encoding = coding if coding in _ENCODINGS else "other"
