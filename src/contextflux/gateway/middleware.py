"""ASGI request bounds, tenant authentication, deadlines and safe telemetry."""

import asyncio
import hmac
import re
import secrets
from contextlib import suppress
from time import perf_counter

import httpx
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from contextflux.core.config import Settings
from contextflux.integrations import SESSION_HEADER
from contextflux.metrics.gateway import GatewayMetrics, RequestSize, ToolDiagnostics
from contextflux.providers.anthropic import ROUTES
from contextflux.providers.base import GatewayError, decode
from contextflux.retrieval.schemas import ContextScope


def error(status: int, code: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": code, "type": "gateway_error", "code": code}},
        status_code=status,
        headers={"cache-control": "no-store"},
    )


def authenticate(
    headers: Headers, settings: Settings, *, subscription: bool = False
) -> ContextScope:
    auth = headers.getlist(SESSION_HEADER if subscription else "authorization")
    prefix = "" if subscription else "Bearer "
    if len(auth) != 1 or not auth[0].startswith(prefix):
        raise GatewayError(401, "unauthorized")
    token = auth[0][len(prefix) :].encode()
    tenant = None
    for name, key in settings.gateway_keys.items():
        if hmac.compare_digest(token, key.get_secret_value().encode()):
            tenant = name
    if tenant is None:
        raise GatewayError(401, "unauthorized")
    conversations = headers.getlist("x-conversation-id")
    if len(conversations) > 1 or (
        conversations and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", conversations[0])
    ):
        raise GatewayError(400, "invalid_conversation")
    return ContextScope(
        tenant_id=tenant,
        conversation_id=(conversations[0] if conversations else secrets.token_hex(16)),
    )


async def read_body(receive, headers: Headers, limit: int, metrics: GatewayMetrics) -> bytes:
    size = RequestSize(limit_bytes=limit)
    metrics.request_size = size
    if (
        len(headers.getlist("content-type")) != 1
        or len(headers.getlist("content-encoding")) > 1
        or headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json"
        or headers.get("content-encoding", "identity") != "identity"
    ):
        raise GatewayError(415, "json_required")
    lengths = headers.getlist("content-length")
    if lengths and (
        len(lengths) > 1
        or "transfer-encoding" in headers
        or not re.fullmatch(r"[0-9]{1,12}", lengths[0])
    ):
        raise GatewayError(400, "invalid_length")
    size.declared_bytes = int(lengths[0]) if lengths else None
    if size.declared_bytes is not None and size.declared_bytes > limit:
        size.rejection_stage = "content_length"
        metrics.fail_at("request_content_length")
        raise GatewayError(413, "request_size_limit")
    data = bytearray()
    while True:
        event = await receive()
        if event["type"] == "http.disconnect":
            raise GatewayError(499, "disconnected")
        chunk = event.get("body", b"")
        size.received_bytes = len(data) + len(chunk)
        size.complete = not event.get("more_body", False)
        if size.received_bytes > limit:
            size.rejection_stage = "body_read"
            metrics.fail_at("request_body_read")
            raise GatewayError(413, "request_size_limit")
        data.extend(chunk)
        if size.complete:
            break
    if size.declared_bytes is not None and size.received_bytes != size.declared_bytes:
        raise GatewayError(400, "invalid_length")
    try:
        decoded = decode(bytes(data))
    except (ValueError, UnicodeError, RecursionError):
        metrics.validation_stage = "json_decode"
        metrics.validation_category = "invalid_json"
        metrics.fail_at("request_validation")
        raise GatewayError(400, "invalid_json") from None
    if not isinstance(decoded, dict):
        metrics.validation_stage = "json_root"
        metrics.validation_category = "root_not_object"
        metrics.fail_at("request_validation")
        raise GatewayError(400, "invalid_json")
    return bytes(data)


async def run_until_disconnect(app, scope, receive, send, body: bytes, metrics: GatewayMetrics):
    """Keep a single ASGI receive consumer, including while awaiting upstream headers."""
    disconnected = asyncio.Event()
    delivered = False

    async def replay():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def watch():
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                disconnected.set()
                return

    handler = asyncio.create_task(app(scope, replay, send))
    watcher = asyncio.create_task(watch())
    try:
        done, _ = await asyncio.wait({handler, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if handler in done:
            return await handler
        metrics.error = "disconnected"
        metrics.fail_at("client_disconnect")
    finally:
        for task in (handler, watcher):
            if not task.done():
                task.cancel()
        await asyncio.gather(handler, watcher, return_exceptions=True)


class Controls:
    def __init__(
        self,
        app,
        settings: Settings,
        observe,
        subscription: bool = False,
        claude_only: bool = False,
        tool_diagnostics: bool = False,
    ):
        self.claude_only = claude_only
        self.app = app
        self.settings = settings
        self.observe = observe
        self.subscription = subscription
        self.tool_diagnostics = tool_diagnostics
        self.session_id = secrets.token_hex(16)
        self.attempts = dict.fromkeys(("responses", "models", "messages", "count_tokens"), 0)
        self.slots = asyncio.Semaphore(settings.max_concurrency)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] in ("/health", "/ready"):
            return await self.app(scope, receive, send)
        metrics = GatewayMetrics(
            session_id=self.session_id, auth_mode="subscription" if self.subscription else "api-key"
        )
        if self.claude_only:
            if scope["method"] == "HEAD" and scope["path"] == "/api/hello":
                return await self.app(scope, receive, send)
            metrics.operation = ROUTES.get((scope["method"], scope["path"]))
            metrics.provider = "anthropic"
        elif (scope["method"], scope["path"]) in {("GET", "/v1/models"), ("POST", "/v1/responses")}:
            path = scope["path"]
            metrics.operation = "responses" if path == "/v1/responses" else "models"
            metrics.provider = (
                "openai" if self.subscription or metrics.operation == "responses" else None
            )
        elif scope["path"] == "/v1/chat/completions" and scope["method"] == "POST":
            metrics.operation = "chat"
            metrics.provider = "openai"
        state = scope.setdefault("state", {})
        state["metrics"] = metrics
        started = False
        code = None

        async def track(event):
            nonlocal started
            if event["type"] == "http.response.start":
                started = True
                metrics.http_status = event["status"]
                event["headers"].append((b"cache-control", b"no-store"))
            await send(event)

        try:
            headers = Headers(scope=scope)
            state["identity"] = authenticate(
                headers, self.settings, subscription=self.subscription or self.claude_only
            )
            if self.claude_only:
                if not metrics.operation or scope.get("raw_path") != scope["path"].encode():
                    raise GatewayError(404, "invalid_route")
                if scope["method"] == "GET" and (
                    headers.getlist("content-length") not in ([], ["0"])
                    or "transfer-encoding" in headers
                ):
                    raise GatewayError(400, "invalid_length")
            if metrics.operation in self.attempts:
                # Unauthenticated probes must not consume the first independent turn.
                self.attempts[metrics.operation] += 1
                metrics.attempt = self.attempts[metrics.operation]
            if self.tool_diagnostics and metrics.operation == "responses":
                metrics.tool_diagnostics = ToolDiagnostics()
            if self.slots.locked():
                raise GatewayError(429, "concurrency_limit")
            async with self.slots, asyncio.timeout(self.settings.timeout_seconds):
                body = (
                    await read_body(receive, headers, self.settings.max_request_bytes, metrics)
                    if scope["method"] == "POST"
                    else b""
                )
                if scope["method"] == "POST" or self.claude_only:
                    await run_until_disconnect(self.app, scope, receive, track, body, metrics)
                else:
                    await self.app(scope, receive, track)
                return
        except GatewayError as exc:
            status, code = exc.status, exc.code
        except (TimeoutError, httpx.TimeoutException) as exc:
            metrics.fail_at("timeout", exc)
            status, code = 504, "timeout"
        except httpx.HTTPError as exc:
            metrics.fail_at("upstream_connection", exc)
            status, code = 502, "upstream_connection"
        except asyncio.CancelledError as exc:
            metrics.error = "cancelled"
            metrics.fail_at("cancelled", exc)
            raise
        except Exception:
            status, code = 500, "internal_error"
        finally:
            if "upstream" in state:
                with suppress(Exception):
                    await asyncio.shield(state["upstream"].aclose())
            metrics.elapsed_ms = (perf_counter() - metrics.started) * 1000
            if code is not None:
                metrics.error = code
                if not started:
                    metrics.http_status = status
            if metrics.stream_requested and metrics.stream_status is None:
                metrics.stream_status = (
                    "cancelled"
                    if metrics.error in ("disconnected", "cancelled")
                    else "interrupted"
                    if started and metrics.http_status == 200
                    else "failed"
                )
            if not metrics.error and metrics.stream_status in ("incomplete", "cancelled"):
                metrics.error = "response_" + metrics.stream_status
            if (
                metrics.operation == "responses"
                and not metrics.strategies
                and not metrics.skip_reason
            ):
                metrics.skip_reason = (
                    "unsupported_format" if metrics.error == "invalid_request" else "not_evaluated"
                )
            if self.observe:
                with suppress(Exception):
                    self.observe(metrics)
        if status == 499:
            return
        if not started:
            response = error(status, code)
            response.headers.update(state.get("codex_headers", {}))
            await response(scope, receive, send)
        elif "stream_error" in state:
            with suppress(OSError):
                await send(
                    {
                        "type": "http.response.body",
                        "body": state["stream_error"],
                    }
                )
