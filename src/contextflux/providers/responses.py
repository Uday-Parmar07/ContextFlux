"""Native OpenAI Responses envelopes and typed, bounded SSE events."""

from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx
from pydantic import BaseModel, ConfigDict, Field

from contextflux.metrics.gateway import GatewayMetrics
from contextflux.metrics.tokens import ProviderUsage
from contextflux.providers.base import GatewayError, HTTPProvider, Reply, decode, encode
from contextflux.providers.openai import ModelID, TruncatedFrame, frames


class ResponseRequest(BaseModel):
    """Validate the dispatch boundary. Leave the provider's item vocabulary open."""

    model_config = ConfigDict(strict=True, extra="allow", hide_input_in_errors=True)
    model: ModelID
    stream: bool = False
    input: str | list[dict] | None = Field(default=None, repr=False)
    previous_response_id: str | None = Field(default=None, repr=False)


def response_usage(body: dict) -> ProviderUsage:
    raw = body.get("usage")
    if raw is None:
        return ProviderUsage()
    if not isinstance(raw, dict):
        raise ValueError("Invalid usage")
    inputs = raw.get("input_tokens_details")
    outputs = raw.get("output_tokens_details")
    inputs = inputs if isinstance(inputs, dict) else {}
    outputs = outputs if isinstance(outputs, dict) else {}
    return ProviderUsage(
        input_tokens=raw.get("input_tokens"),
        output_tokens=raw.get("output_tokens"),
        total_tokens=raw.get("total_tokens"),
        cached_input_tokens=inputs.get("cached_tokens"),
        cache_write_input_tokens=inputs.get("cache_write_tokens"),
        reasoning_tokens=outputs.get("reasoning_tokens"),
        codex_rollout_budget_units=raw.get("codex_rollout_budget_units"),
    )


@dataclass(frozen=True, repr=False)
class Responses(HTTPProvider):
    """Request-scoped adapter sharing the gateway client and operator endpoint."""

    original: bytes | None = None

    def request(self, body: dict) -> tuple[str, dict, dict | bytes]:
        ResponseRequest.model_validate(body)
        return self.url, {"authorization": "Bearer " + self.key}, self.original or body

    def parse(self, body: dict) -> Reply:
        if (
            body.get("object") != "response"
            or not isinstance(body.get("id"), str)
            or not isinstance(body.get("model"), str)
            or not isinstance(body.get("output"), list)
            or not all(isinstance(item, dict) for item in body["output"])
        ):
            raise ValueError
        calls = tuple(item for item in body["output"] if item.get("type") == "function_call")
        return Reply(body, body["model"], response_usage(body), calls)

    async def stream(self, body: dict) -> httpx.Response:
        return await self.send(body, stream=True)


INTERRUPTED = (
    b'event: error\ndata: {"type":"error","code":"stream_interrupted",'
    b'"message":"stream_interrupted"}\n\n'
)
_TERMINAL = {"response.completed", "response.incomplete", "response.cancelled"}


class MissingTerminalEvent(GatewayError):
    """The HTTP body ended on a frame boundary without a terminal Responses event."""


async def response_events(
    response: httpx.Response,
    limit: int,
    *,
    subscription: GatewayMetrics | None = None,
    metrics: GatewayMetrics | None = None,
) -> AsyncIterator[tuple[bytes, dict | None]]:
    """Forward successful frames verbatim. Never relay arbitrary upstream error text."""
    accounting = subscription if subscription is not None else metrics
    try:
        # A final response can repeat the entire accumulated output.
        async for frame, data in frames(response, limit, limit):
            if subscription is not None and (
                data is None or subscription.content_type != "text/event-stream"
            ):
                # Do not relay arbitrary non-SSE bodies as comment-only frames.
                if any(
                    line and not line.startswith((b":", b"event:", b"id:", b"retry:", b"data:"))
                    for line in frame.splitlines()
                ):
                    raise ValueError
            if data is None:
                yield frame, None
                continue
            event = decode(data)
            if (
                not isinstance(event, dict)
                or not isinstance(event.get("type"), str)
                or not event["type"]
            ):
                raise ValueError
            kind = event["type"]
            if kind == "response.failed":
                failed = {
                    "status": "failed",
                    "error": {"code": "server_error", "message": "upstream_error"},
                }
                original = event.get("response")
                if isinstance(original, dict) and isinstance(original.get("error"), dict):
                    code = original["error"].get("code")
                    if code in (
                        "rate_limit_exceeded",
                        "usage_limit_reached",
                        "context_length_exceeded",
                        "slow_down",
                    ):
                        failed["error"] = {"code": code, "message": code}
                if isinstance(original, dict) and original.get("usage") is not None:
                    reported = response_usage(original)
                    failed["usage"] = reported.model_dump(
                        include={"input_tokens", "output_tokens", "total_tokens"}, exclude_none=True
                    )
                    if accounting is not None:
                        accounting.usages[:] = [reported]
                if accounting is not None:
                    accounting.stream_status = "failed"
                safe = {"type": kind, "response": failed}
                if type(event.get("sequence_number")) is int:
                    safe["sequence_number"] = event["sequence_number"]
                if subscription is not None:
                    subscription.first_sse_event = True
                    subscription.fail_at("provider_event")
                yield b"event: response.failed\ndata: " + encode(safe) + b"\n\n", failed
                return
            if kind == "error" or event.get("error") is not None:
                error = GatewayError(502, "upstream_error")
                if subscription is not None:
                    subscription.first_sse_event = True
                    subscription.fail_at("provider_event", error)
                raise error
            payload = event.get("response")
            if payload is not None:
                if not isinstance(payload, dict) or payload.get("error") is not None:
                    raise ValueError
                if "model" in payload and not isinstance(payload["model"], str):
                    raise ValueError
                reported = response_usage(payload)
            if kind in _TERMINAL and payload is None:
                raise ValueError
            if subscription is not None:
                if (
                    not subscription.first_sse_event
                    and subscription.content_type != "text/event-stream"
                    and not kind.startswith(("response.", "codex."))
                ):
                    raise ValueError
                subscription.first_sse_event = True
            if kind in _TERMINAL and accounting is not None:
                # Earlier usage may be provisional. The first terminal ends this iterator.
                accounting.stream_status = kind.removeprefix("response.")
                if payload.get("usage") is not None:
                    accounting.usages[:] = [reported]
            yield frame, payload
            if kind in _TERMINAL:
                return
        raise MissingTerminalEvent(502, "upstream_stream_protocol")
    except (ValueError, TypeError, RecursionError) as exc:
        if subscription is not None:
            subscription.fail_at("sse_event", exc)
        raise GatewayError(502, "upstream_stream_protocol") from None
    except (TruncatedFrame, MissingTerminalEvent) as exc:
        if subscription is not None:
            subscription.premature_close = True
            subscription.fail_at("sse_eof", exc)
        raise
    except GatewayError as exc:
        if subscription is not None:
            subscription.fail_at(
                "decoded_size" if exc.code == "upstream_size_limit" else "sse_frame", exc
            )
        raise
    except (httpx.HTTPError, httpx.StreamError) as exc:
        if subscription is not None:
            subscription.premature_close = isinstance(
                exc, (httpx.ReadError, httpx.RemoteProtocolError, httpx.StreamClosed)
            )
            if isinstance(exc, httpx.DecodingError):
                stage = "content_decoding"
            elif isinstance(exc, httpx.StreamError):
                stage = "stream_lifecycle"
            else:
                stage = "stream_read"
            subscription.fail_at(stage, exc)
        if isinstance(exc, httpx.StreamError):
            raise GatewayError(502, "upstream_stream_protocol") from None
        raise
