"""Routes mounted exclusively on an owned, single-session Claude Code listener."""

from time import perf_counter

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse

from contextflux.core.config import Settings
from contextflux.integrations import SESSION_HEADER
from contextflux.providers.anthropic import ClaudeTransport
from contextflux.providers.base import GatewayError, decode, encode

_INTERRUPTED = (
    b'event: error\ndata: {"type":"error","error":{"type":"api_error",'
    b'"message":"stream_interrupted"}}\n\n'
)


def _validate(body: dict, *, count: bool, metrics) -> None:
    """Bound only the stable outer envelope. Anthropic validates native inner objects."""
    checks = (
        ("request_object", isinstance(body, dict)),
        ("model", isinstance(body.get("model"), str) and 1 <= len(body["model"]) <= 256),
        ("messages", isinstance(body.get("messages"), list) and 1 <= len(body["messages"]) <= 4096),
    )
    if not count:
        checks += (
            ("max_tokens", type(body.get("max_tokens")) is int and body["max_tokens"] > 0),
            ("stream", "stream" not in body or type(body["stream"]) is bool),
        )
    for category, valid in checks:
        if not valid:
            metrics.validation_stage = "messages_envelope"
            metrics.validation_category = category
            metrics.fail_at("request_validation")
            raise GatewayError(422, "invalid_request")


def register(api: FastAPI, config: Settings) -> None:
    @api.head("/api/hello")
    async def hello():
        # Native best-effort warmup can arrive without credentials.
        return Response(status_code=204)

    @api.get("/v1/models")
    @api.post("/v1/messages/count_tokens")
    @api.post("/v1/messages")
    async def relay(request: Request):
        metrics = request.state.metrics
        provider = ClaudeTransport(
            api.state.claude_client,
            request.headers,
            config.anthropic_api_key.get_secret_value() if config.anthropic_api_key else None,
            config.max_response_bytes,
            metrics,
        )
        wire = b""
        if request.method == "POST":
            wire = await request.body()
            try:
                body = decode(wire)
            except (ValueError, UnicodeError, RecursionError):
                metrics.validation_stage = "json_decode"
                metrics.validation_category = "invalid_json"
                metrics.fail_at("request_validation")
                raise GatewayError(400, "invalid_json") from None
            _validate(body, count=metrics.operation == "count_tokens", metrics=metrics)
            if request.headers[SESSION_HEADER].encode() in encode(body):
                metrics.validation_stage = "credential_boundary"
                metrics.validation_category = "local_credential_in_body"
                metrics.fail_at("request_validation")
                raise GatewayError(400, "invalid_request")
            metrics.stream_requested = body.get("stream", False)
            if metrics.operation == "messages":
                metrics.original_bytes = len(wire)
                output = wire
                metrics.optimization_eligible = False
                metrics.skip_reason = "optimization_disabled"
                if config.responses_optimize:
                    from contextflux.gateway.claude_optimization import ClaudePrefixTracker

                    provider.validate_request(
                        request.method, request.scope["path"], request.scope["query_string"], wire
                    )
                    tracker: ClaudePrefixTracker = api.state.claude_prefixes
                    result = tracker.optimize(
                        wire,
                        body,
                        request.headers.get("x-claude-code-session-id"),
                        headers=request.headers,
                        query=request.scope["query_string"],
                    )
                    output = result.wire
                    metrics.optimization_eligible = bool(result.eligible)
                    metrics.cache_replayed = result.replayed
                    metrics.cache_protected = result.protected
                    metrics.optimization_diagnostics = result.diagnostics
                    metrics.compression_ms = result.latency_ms
                    metrics.skip_reason = result.skip_reason
                    if result.optimized:
                        if result.diagnostics.get("fresh_optimized", 0):
                            metrics.strategies.append("anthropic_json_minify")
                        else:
                            metrics.strategies.append("anthropic_json_prefix_replay")
                metrics.optimized_bytes = len(output)
                wire = output
        started = perf_counter()
        streaming = False
        try:
            upstream = await provider.send(
                request.method, request.scope["path"], request.scope["query_string"], wire
            )
            request.state.upstream = upstream
            headers = provider.reply_headers(upstream)
            if upstream.is_error or not metrics.stream_requested:
                if upstream.is_error:
                    metrics.error = {401: "native_auth_expired", 429: "rate_limit_exceeded"}.get(
                        upstream.status_code, "upstream_error"
                    )
                return Response(await provider.read(upstream), upstream.status_code, headers)

            async def forward():
                try:
                    async for frame in provider.events(upstream):
                        yield frame
                except (httpx.HTTPError, GatewayError) as exc:
                    metrics.error = (
                        exc.code if isinstance(exc, GatewayError) else "stream_interrupted"
                    )
                    metrics.stream_status = "interrupted"
                    yield _INTERRUPTED
                finally:
                    metrics.provider_ms = (perf_counter() - started) * 1000

            request.state.stream_error = _INTERRUPTED
            streaming = True
            return StreamingResponse(forward(), headers=headers | {"x-accel-buffering": "no"})
        finally:
            if not streaming:
                metrics.provider_ms = (perf_counter() - started) * 1000
