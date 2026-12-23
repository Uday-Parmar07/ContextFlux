"""Strict-model execution and bounded, request-authorized retrieval continuations."""

import asyncio
from time import perf_counter

from contextflux.core.config import Settings
from contextflux.core.engine import Prepared, estimate
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.providers.base import GatewayError, Provider, Reply, decode
from contextflux.providers.openai import Chat
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.schemas import ContextScope
from contextflux.routing.registry import ModelMetadata

NAME = "contextflux_retrieve_v1"
TOOL = {
    "type": "function",
    "function": {
        "name": NAME,
        "description": (
            "ContextFlux incomplete tool results are subsets. Retrieve the full "
            "original by its reference before making claims requiring omitted evidence."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"reference": {"type": "string"}},
            "required": ["reference"],
            "additionalProperties": False,
        },
    },
}


def allowed_tool(body: dict, metadata: ModelMetadata, settings: Settings) -> dict | None:
    tools = body.get("tools") or []
    if (
        body.get("stream")
        or not settings.max_retrieval_rounds
        or len(body["messages"]) + 2 * settings.max_retrieval_rounds > 512
        or "tools" not in metadata.capabilities
        or body.get("tool_choice") not in (None, "auto")
        or len(tools) >= 128
        or any(t["function"]["name"] == NAME for t in tools)
        or any(
            c["function"]["name"] == NAME
            for m in body["messages"]
            for c in m.get("tool_calls") or []
        )
    ):
        return None
    return TOOL


async def invoke(provider: Provider, body: dict, metrics: GatewayMetrics) -> Reply:
    started = perf_counter()
    metrics.calls += 1
    try:
        reply = await provider.generate(body)
        metrics.actual_model = reply.model
        metrics.response_models.append(reply.model)
        metrics.usages.append(reply.usage)
        return reply
    finally:
        metrics.provider_ms += (perf_counter() - started) * 1000


async def infer(
    provider: Provider,
    prepared: Prepared,
    recovery: RecoveryEngine,
    scope: ContextScope,
    metrics: GatewayMetrics,
    settings: Settings,
) -> dict:
    body = prepared.body
    retrieved = set()
    deadline = None
    while True:
        async with asyncio.timeout(None if deadline is None else deadline - perf_counter()):
            reply = await invoke(provider, body, metrics)
        internal = [c for c in reply.calls if c["function"]["name"] == NAME]
        if not prepared.references or not internal:
            return reply.body
        if len(internal) != 1 or len(reply.calls) != 1:
            raise GatewayError(502, "mixed_or_parallel_retrieval")
        if metrics.retrieval_calls >= settings.max_retrieval_rounds:
            raise GatewayError(502, "retrieval_round_limit")
        choice = reply.body["choices"][0]
        message = choice["message"]
        if choice["finish_reason"] != "tool_calls" or any(
            k not in {"role", "content", "tool_calls"} and v not in (None, [])
            for k, v in message.items()
        ):
            raise GatewayError(502, "invalid_retrieval_response")
        call = internal[0]
        arguments = call["function"]["arguments"]
        try:
            if len(arguments) > 256:
                raise ValueError
            parsed = decode(arguments)
            if (
                not isinstance(parsed, dict)
                or set(parsed) != {"reference"}
                or type(parsed["reference"]) is not str
                or parsed["reference"] not in prepared.references
            ):
                raise ValueError
        except (ValueError, RecursionError):
            raise GatewayError(502, "invalid_retrieval_call") from None
        ref = parsed["reference"]
        if ref in retrieved:
            raise GatewayError(502, "repeated_retrieval")
        retrieved.add(ref)
        started = perf_counter()
        deadline = deadline or started + settings.retrieval_seconds
        metrics.retrieval_calls += 1
        try:
            async with asyncio.timeout(deadline - perf_counter()):
                result = await recovery.recover(scope=scope, reference=ref)
                if not result.success:
                    raise GatewayError(502, "recovery_unavailable")
                assistant = {
                    k: message[k] for k in ("role", "content", "tool_calls") if k in message
                }
                body = body | {
                    "messages": [
                        *body["messages"],
                        assistant,
                        {"role": "tool", "tool_call_id": call["id"], "content": result.content},
                    ]
                }
                try:
                    Chat.model_validate(body)
                except ValueError:
                    raise GatewayError(502, "invalid_continuation") from None
                try:
                    extra = await asyncio.to_thread(estimate, prepared.tokenizer, body)
                except (RuntimeError, ValueError, OSError):
                    raise GatewayError(502, "continuation_measurement_failed") from None
                if extra + metrics.continuation_estimated_input > settings.max_retrieval_tokens:
                    raise GatewayError(502, "retrieval_token_limit")
                metrics.continuation_estimated_input += extra
        finally:
            metrics.retrieval_ms += (perf_counter() - started) * 1000
