"""Private HTTP transport for a native Codex ChatGPT session."""

import asyncio
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx
from starlette.datastructures import Headers

from contextflux.integrations.codex import SESSION_HEADER, SUBSCRIPTION_VERSION
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.providers.base import GatewayError, chunks, decode, encode
from contextflux.providers.responses import response_events

# Codex rust-v0.168.0, model-provider-info/src/lib.rs. Never derive this
# destination from the request, a deployment URL, a token or an environment setting.
_BACKEND = "https://chatgpt.com/backend-api/codex"
_AMBIGUOUS = {"missing", "application/octet-stream", "text/plain"}
_MEDIA_TYPES = {
    "text/event-stream",
    "application/json",
    "application/problem+json",
    "text/html",
    "application/octet-stream",
    "text/plain",
}
_ENCODINGS = {"identity", "gzip", "deflate", "br", "zstd"}


def _observe_headers(response: httpx.Response, metrics: GatewayMetrics) -> None:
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


_REQUEST = frozenset(
    {
        "authorization",
        "chatgpt-account-id",
        "originator",
        "user-agent",
        "version",
        "session-id",
        "thread-id",
        "session_id",
        "conversation_id",
        "conversation-id",
        "x-client-request-id",
        "x-codex-installation-id",
        "x-codex-window-id",
        "x-codex-turn-state",
        "x-codex-turn-metadata",
        "x-codex-parent-thread-id",
        "x-codex-routing-hint",
        "x-codex-beta-features",
        "x-oai-attestation",
        "x-openai-subagent",
        "x-openai-internal-codex-residency",
        "x-responsesapi-include-timing-metrics",
        "openai-beta",
    }
)
_RESPONSE = frozenset(
    {
        "x-codex-turn-state",
        "x-request-id",
        "openai-model",
        "x-reasoning-included",
        "x-codex-safety-buffering-enabled",
        "x-codex-safety-buffering-faster-model",
        "retry-after",
        "x-codex-active-limit",
        "x-codex-rate-limit-reached-type",
        "etag",
        "x-codex-credits-has-credits",
        "x-codex-credits-unlimited",
        "x-codex-credits-balance",
    }
)

# Codex 0.168.0 uses error.type and error.code to distinguish terminal
# subscription limits from a generic retryable 429. Never relay free text.
_LIMIT_TYPES = ("usage_limit_reached", "usage_not_included", "insufficient_quota")
_LIMIT_CODES = (
    *_LIMIT_TYPES,
    "credit_balance_exhausted",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    "flex_unavailable",
    "rate_limit_exceeded",
    "slow_down",
)


class CodexLimit(GatewayError):
    """Sanitized native 429 response with optional numeric limit metadata."""

    def __init__(self, category: str, details: dict | None = None):
        super().__init__(429, category)
        self.details = details or {}


async def _limit_error(response: httpx.Response, limit: int, metrics: GatewayMetrics) -> CodexLimit:
    """Identify only explicit rate-limit signals. An edge request ID alone proves nothing."""
    generic = CodexLimit("rate_limit_exceeded")
    media = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    if response.headers.get("cf-mitigated") == "challenge":
        metrics.limit_signal = "edge_challenge"
        return generic
    if media == "text/html":
        metrics.limit_signal = "html_response"
        return generic
    metrics.limit_signal = "unclassified"
    if response.headers.get("content-encoding", "identity") != "identity":
        return generic
    if media != "application/json" and not media.endswith("+json"):
        return generic
    try:
        data = bytearray()
        async with asyncio.timeout(1):
            async for chunk in chunks(response, min(16384, limit)):
                data.extend(chunk)
        body = decode(bytes(data))
    except (ValueError, RecursionError, GatewayError, httpx.HTTPError, TimeoutError):
        return generic
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return generic
    kind, code = error.get("type"), error.get("code")
    # Some deployments identify a terminal limit with code alone.
    category = kind if kind in _LIMIT_TYPES or code not in _LIMIT_CODES else code
    if category not in _LIMIT_CODES:
        return generic
    metrics.limit_signal = "provider_error"
    details = {}
    if category == "usage_limit_reached":
        for field, maximum in (("resets_at", 253402300799), ("limit_window_minutes", 65535)):
            value = error.get(field)
            if type(value) is int and 0 <= value <= maximum:
                details[field] = value
    return CodexLimit(category, details)


_LIMIT = re.compile(
    r"x-codex(?:-[a-z0-9-]{1,64})?-(?:(?:primary|secondary)-(?:used-percent|window-minutes|reset-at)|limit-name)"
    r"|x-ratelimit-(?:limit|remaining|reset)-(?:requests|tokens)"
)


def native_headers(headers: Headers) -> dict[str, str]:
    """Accept a single native identity after middleware authenticates the session."""
    if any(name in headers for name in ("x-openai-fedramp", "x-openai-actor-authorization")):
        raise GatewayError(403, "unsupported_account_transport")
    result = {}
    for name in _REQUEST:
        values = headers.getlist(name)
        if not values:
            continue
        if (
            len(values) != 1
            or not re.fullmatch(r"[ -~]{1,16384}", values[0])
            or headers[SESSION_HEADER] in values[0]
        ):
            raise GatewayError(400, "invalid_codex_header")
        result[name] = values[0]
    auth = result.get("authorization", "")
    if (
        not re.fullmatch(r"Bearer [A-Za-z0-9._~+/-]+=*", auth)
        or auth.startswith("Bearer sk-")
        or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,256}", result.get("chatgpt-account-id", ""))
    ):
        raise GatewayError(401, "native_chatgpt_login_required")
    return result


@dataclass(frozen=True, repr=False)
class CodexSubscription:
    """Request-local credentials. Only the HTTP connection pool spans requests."""

    client: httpx.AsyncClient
    headers: dict[str, str]
    reply_headers: dict[str, str]
    original: bytes | None
    request_limit: int
    response_limit: int
    metrics: GatewayMetrics

    def _reflected(self, content: bytes) -> bool:
        bearer = self.headers["authorization"][7:].encode()
        attestation = self.headers.get("x-oai-attestation", "").encode()
        return bearer in content or bool(attestation and attestation in content)

    def check_reply(self, content: bytes) -> None:
        """Fail closed if an upstream response reflects the native credential."""
        if self._reflected(content):
            error = GatewayError(502, "upstream_protocol")
            self.metrics.fail_at("credential_reflection", error)
            raise error

    async def stream(self, body: dict) -> httpx.Response:
        content = self.original if self.original is not None else encode(body)
        if len(content) > self.request_limit:
            raise GatewayError(413, "upstream_request_limit")
        return await self._send(content)

    async def validated_events(
        self, response: httpx.Response
    ) -> AsyncIterator[tuple[bytes, dict | None]]:
        """Probe ambiguous MIME types on the same iterator that will supply the stream."""
        events = response_events(response, self.response_limit, subscription=self.metrics)
        if self.metrics.content_type == "text/event-stream":
            return events

        # Do not publish HTTP 200 for generic JSON/HTML or a stream of keepalives.
        # The first data frame is subject to the normal decoded response size limit.
        prefix = bytearray()
        while True:
            frame, payload = await anext(events)
            if self.metrics.first_sse_event:
                break
            if len(prefix) + len(frame) > 16384:
                error = GatewayError(502, "upstream_protocol")
                self.metrics.fail_at("sse_preamble", error)
                raise error
            prefix.extend(frame)

        async def replay() -> AsyncIterator[tuple[bytes, dict | None]]:
            if prefix:
                yield bytes(prefix), None
            yield frame, payload
            async for item in events:
                yield item

        return replay()

    async def catalog(self) -> tuple[bytes, dict]:
        """Pass the native catalog through without synthesizing account capabilities."""
        self.metrics.stream_requested = False
        response = await self._send(None)
        try:
            data = bytearray()
            async for chunk in chunks(response, self.response_limit):
                data.extend(chunk)
            self.check_reply(data)
            result = decode(bytes(data))
            if not isinstance(result, dict) or not isinstance(result.get("models"), list):
                raise ValueError
            # JSON escape sequences must not hide reflected credentials from the inventory.
            self.check_reply(encode(result))
            return bytes(data), result
        except (ValueError, RecursionError) as exc:
            self.metrics.fail_at("catalog_json", exc)
            raise GatewayError(502, "upstream_protocol") from None
        finally:
            await response.aclose()

    async def _send(self, content: bytes | None) -> httpx.Response:
        catalog = content is None
        accept = "application/json" if catalog else "text/event-stream"
        url = (
            _BACKEND + "/models?client_version=" + SUBSCRIPTION_VERSION
            if catalog
            else _BACKEND + "/responses"
        )
        request = httpx.Request(
            "GET" if catalog else "POST",
            url,
            content=content,
            headers=self.headers
            | {"accept": accept, "accept-encoding": "identity", "content-type": "application/json"},
        )
        self.metrics.destination = _BACKEND + ("/models" if catalog else "/responses")
        try:
            response = await self.client.send(request, stream=True, follow_redirects=False)
        except httpx.HTTPError as exc:
            self.metrics.fail_at("upstream_headers", exc)
            raise
        _observe_headers(response, self.metrics)
        # HTTPX collects Set-Cookie on receipt even for manually built requests.
        self.client.cookies.clear()
        # Only relay protocol metadata. Discard cookies, arbitrary errors and redirects.
        status = response.status_code
        if catalog and self.metrics.catalog is not None:
            self.metrics.catalog.response_received = True
        if status == 200 or status >= 400:
            for name, value in response.headers.items():
                if (
                    (name in _RESPONSE or _LIMIT.fullmatch(name))
                    and re.fullmatch(r"[ -~]{1,8192}", value)
                    and not self._reflected(value.encode())
                ):
                    self.reply_headers[name] = value
        if status != 200:
            try:
                if status == 429:
                    raise await _limit_error(response, self.response_limit, self.metrics)
                code = "native_auth_expired" if status == 401 else "upstream_error"
                raise GatewayError(status if 400 <= status < 600 else 502, code)
            except GatewayError as exc:
                self.metrics.fail_at("upstream_status", exc)
                raise
            finally:
                await response.aclose()
        # HTTPX aiter_bytes decodes these once, before the decoded byte limit and
        # SSE parser. HTTPX silently ignores unknown codings, so reject them here.
        allowed = {"missing", "identity"} if catalog else {"missing", "identity", "gzip", "deflate"}
        if self.metrics.content_encoding not in allowed:
            stage = "content_encoding"
        elif self.metrics.content_type != accept and (
            catalog or self.metrics.content_type not in _AMBIGUOUS
        ):
            stage = "content_type"
        else:
            return response
        error = GatewayError(502, "upstream_protocol")
        self.metrics.fail_at(stage, error)
        await response.aclose()
        raise error
