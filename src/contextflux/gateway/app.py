"""Authenticated local optimization, scoped retrieval and strict-model inference."""

import asyncio
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException

from contextflux.core.compatibility import ProxyPolicy
from contextflux.core.config import Settings
from contextflux.core.engine import Engine, estimate
from contextflux.core.schemas import RoutingMode
from contextflux.core.tokenizer import HeuristicTokenizer, get_tokenizer
from contextflux.core.tool_outputs import INTEGRITY_HEADERS, describe, probe_tool_outputs
from contextflux.gateway import claude
from contextflux.gateway.inference import allowed_tool, infer, invoke
from contextflux.gateway.middleware import Controls, error
from contextflux.gateway.requests import ChatRequest, CompressRequest, RetrieveRequest
from contextflux.integrations import SESSION_HEADER
from contextflux.integrations.catalog import CodexCatalog
from contextflux.integrations.claude import MESSAGES_URL
from contextflux.integrations.codex import SUBSCRIPTION_VERSION
from contextflux.integrations.startup import PreSession, evaluate_start
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.providers.anthropic import Anthropic, Messages
from contextflux.providers.base import GatewayError, encode
from contextflux.providers.codex import CodexLimit, CodexSubscription, native_headers
from contextflux.providers.gemini import Gemini, GenerateContent
from contextflux.providers.openai import OpenAI, events, usage
from contextflux.providers.responses import (
    INTERRUPTED,
    ResponseRequest,
    Responses,
    response_events,
)
from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.storage import ContextStore
from contextflux.routing.complexity import Classifier, extract_task
from contextflux.routing.policies import Decision, Stage
from contextflux.routing.registry import ModelMetadata, ModelRegistry
from contextflux.routing.selection import recommend

if TYPE_CHECKING:
    from contextflux.evaluation.trial import Trial


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


def require_conversation(request: Request) -> None:
    if not request.headers.get("x-conversation-id"):
        raise GatewayError(400, "conversation_required")


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    responses_only: bool = False,
    claude_only: bool = False,
    diagnostics: bool = False,
    independent_task: bool = False,
    pre_session: PreSession | None = None,
    classifier: Classifier | None = None,
    authenticated_model_ids: Mapping[str, frozenset[str]] | None = None,
    subscription: bool = False,
    catalog_only: bool = False,
    trial: "Trial | None" = None,
    store: ContextStore | None = None,
    resolve=get_tokenizer,
    observe: Callable[[GatewayMetrics], None] | None = None,
) -> FastAPI:
    config = settings or Settings()
    if claude_only and (
        responses_only
        or set(config.gateway_keys) != {"session"}
        or config.openai_api_key
        or config.gemini_api_key
        or subscription == bool(config.anthropic_api_key)
        or config.anthropic_url != MESSAGES_URL
        or config.routing_mode != RoutingMode.STRICT
        or trial
        or catalog_only
        or independent_task
        or pre_session
    ):
        raise ValueError("Claude requires a dedicated strict private listener")
    if (
        subscription
        and not claude_only
        and (
            not responses_only
            or set(config.gateway_keys) != {"session"}
            or config.openai_api_key
            or config.anthropic_api_key
            or config.gemini_api_key
        )
    ):
        raise ValueError("Subscription transport requires an isolated, keyless wrapper")
    registry = ModelRegistry(config.models)
    shadow = config.routing_mode == RoutingMode.SHADOW
    terminal_logs = responses_only and config.responses_log_runs
    if pre_session and pre_session.evidence and not (subscription and independent_task and shadow):
        raise ValueError("Comparison evidence requires independent subscription shadow mode")
    if trial and (
        not subscription
        or config.routing_mode != RoutingMode.STRICT
        or (config.responses_optimize and not getattr(trial, "optimization_enabled", False))
        or catalog_only
    ):
        raise ValueError("Trials require strict private subscription transport")
    catalog = (
        CodexCatalog(registry)
        if subscription and not claude_only and (shadow or diagnostics or trial)
        else None
    )
    if catalog_only and (not shadow or not catalog):
        raise ValueError("Discovery requires an isolated subscription wrapper in shadow mode")

    def evaluate(request: Request, body: dict, *, account: str | None = None) -> None:
        """A read-only observation. Recommendations cannot reach the dispatch path."""
        if not shadow:
            return
        metrics = request.state.metrics
        started = perf_counter()
        try:
            stage: Stage = "independent"
            header_flags = ()
            if responses_only:
                header_flags = tuple(
                    label
                    for key, label in (
                        ("x-codex-turn-state", "turn_state"),
                        ("x-openai-subagent", "subagent"),
                        ("x-codex-parent-thread-id", "parent_thread"),
                        ("x-codex-routing-hint", "routing_hint"),
                    )
                    if key in request.headers
                )
                if not independent_task:
                    stage = "interactive"
                elif metrics.attempt != 1 or header_flags:
                    stage = "continuation"
            expired = False
            if subscription:
                models, status = (
                    catalog.lookup(account) if catalog and account else (None, "unavailable")
                )
                expired = status == "expired"
                if catalog and account:
                    metrics.catalog = catalog.diagnostics(account)
            else:
                # An injected provider snapshot is tenant scoped. Configuration alone
                # does not prove availability, even for a registered deployment.
                tenant = request.state.identity.tenant_id
                ids = (authenticated_model_ids or {}).get(tenant, frozenset())
                models = (
                    ModelRegistry(
                        m for m in registry if m.provider == "openai" and m.model_id in ids
                    )
                    if ids and len(registry) <= 256
                    else None
                )
            tokens = max(
                (n for n, _ in metrics.proxy_counts.values()),
                default=metrics.original_estimated_input or metrics.original_bytes or 0,
            )
            task = extract_task(body, tokens, protocol=metrics.operation)
            if header_flags:
                task = replace(task, protections=task.protections + header_flags)
            if responses_only and pre_session and stage == "independent":
                metrics.shadow = evaluate_start(
                    pre_session, body, request.headers, task, models, expired=expired
                )
                return
            metrics.shadow = recommend(
                metrics.requested_model,
                task,
                models,
                classifier=classifier,
                stage=stage,
                expired=expired,
            )
        except Exception:
            # Never forward arbitrary classifier errors or disrupt an inference request.
            metrics.shadow = Decision(category="protected", confidence=0, reason="evaluation_error")
        finally:
            metrics.routing_ms = (perf_counter() - started) * 1000

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        backend = store if store is not None else InMemoryContextStore()
        try:
            async with httpx.AsyncClient(
                transport=transport,
                trust_env=False,
                timeout=config.timeout_seconds,
                follow_redirects=False,
                limits=httpx.Limits(max_connections=config.max_concurrency),
            ) as client:
                if claude_only:
                    app.state.claude_client = client
                    from contextflux.gateway.claude_optimization import ClaudePrefixTracker

                    app.state.claude_prefixes = ClaudePrefixTracker()
                    yield
                    return
                policy = None
                if config.tokenizer_policy == "conservative-estimate":
                    policy = ProxyPolicy(
                        config.proxy_min_savings_tokens,
                        config.proxy_min_savings_bytes,
                        config.proxy_max_disagreement,
                    )
                app.state.engine = Engine(
                    registry,
                    backend,
                    resolve,
                    proxy_policy=policy,
                    terminal_logs=terminal_logs,
                )
                if subscription:
                    app.state.codex_client = client
                app.state.recovery = RecoveryEngine(backend)
                providers = {}
                for name, adapter in (
                    ("openai", OpenAI),
                    ("anthropic", Anthropic),
                    ("gemini", Gemini),
                ):
                    credential = getattr(config, name + "_api_key")
                    if credential and (name != "openai" or config.chat_enabled):
                        providers[name] = adapter(
                            client,
                            getattr(config, name + "_url"),
                            credential.get_secret_value(),
                            config.max_request_bytes,
                            config.max_response_bytes,
                        )
                if config.openai_api_key and config.responses_enabled:
                    app.state.responses = Responses(
                        client,
                        config.openai_responses_url,
                        config.openai_api_key.get_secret_value(),
                        config.max_request_bytes,
                        config.max_response_bytes,
                    )
                app.state.providers = providers
                yield
        finally:
            if catalog:
                catalog.invalidate()
            if store is None:
                await backend.close()

    api = FastAPI(title="ContextFlux", openapi_url=None, lifespan=lifespan, redirect_slashes=False)
    api.state.codex_catalog = catalog
    api.add_middleware(
        Controls,
        settings=config,
        observe=observe,
        subscription=subscription,
        claude_only=claude_only,
        tool_diagnostics=diagnostics,
    )

    @api.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        metrics = request.state.metrics
        metrics.error = "invalid_request"
        if metrics.operation == "responses":
            metrics.validation_stage = "responses_schema"
            metrics.validation_category = "invalid_request"
        return error(422, "invalid_request")

    @api.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return error(exc.status_code, "http_error")

    @api.get("/health")
    async def health() -> HealthResponse:
        return HealthResponse()

    @api.get("/ready")
    async def ready():
        if not config.gateway_keys or not hasattr(
            api.state, "claude_client" if claude_only else "engine"
        ):
            return error(503, "not_ready")
        return {"status": "ready"}

    if claude_only:
        claude.register(api, config)
        return api

    async def stream_reply(request, provider, body, metadata, *, native: bool):
        metrics = request.state.metrics
        failure = (
            INTERRUPTED
            if native
            else b'event: error\ndata: {"error":{"code":"stream_interrupted"}}\n\n'
        )
        request.state.stream_error = failure
        start = perf_counter()
        metrics.calls = 1
        try:
            upstream = await provider.stream(body)
            # Register ownership before a MIME probe can read, fail or be cancelled.
            request.state.upstream = upstream
            if subscription:
                stream = await provider.validated_events(upstream)
            elif native:
                stream = response_events(upstream, config.max_response_bytes, metrics=metrics)
            else:
                stream = events(upstream, config.max_response_bytes)
        except BaseException:
            metrics.provider_ms = (perf_counter() - start) * 1000
            raise

        async def forward():
            try:
                async for frame, event in stream:
                    if subscription:
                        provider.check_reply(frame)
                    if event:
                        if isinstance(event.get("model"), str):
                            metrics.actual_model = event["model"]
                        if not native and event.get("usage") is not None:
                            metrics.usages[:] = [usage(event)]
                        if native and event.get("status") == "failed":
                            metrics.error = "upstream_error"
                            if subscription and event.get("error"):
                                # response_events emits only allowlisted error codes.
                                metrics.error = event["error"]["code"]
                    yield frame
                if not native:
                    metrics.stream_status = "completed"
            except (GatewayError, httpx.HTTPError) as exc:
                metrics.error = exc.code if isinstance(exc, GatewayError) else "stream_interrupted"
                yield failure
            finally:
                metrics.provider_ms = (perf_counter() - start) * 1000
                metrics.response_models.append(metrics.actual_model)
                if not subscription:
                    metrics.price(metadata)

        return StreamingResponse(
            forward(),
            media_type="text/event-stream",
            headers=metrics.headers()
            | {"x-accel-buffering": "no"}
            | getattr(request.state, "codex_headers", {}),
        )

    def codex_transport(request: Request):
        request.state.codex_headers = {}
        return CodexSubscription(
            api.state.codex_client,
            native_headers(request.headers),
            request.state.codex_headers,
            None,
            config.max_request_bytes,
            config.max_response_bytes,
            request.state.metrics,
        )

    if subscription:

        @api.exception_handler(CodexLimit)
        async def codex_limit(request: Request, exc: CodexLimit):
            request.state.metrics.error = exc.code
            return JSONResponse(
                {"error": {"type": exc.code, "code": exc.code, "message": exc.code, **exc.details}},
                status_code=429,
                headers=request.state.codex_headers,
            )

        @api.get("/v1/models")
        async def codex_models(request: Request):
            if request.scope["query_string"] != f"client_version={SUBSCRIPTION_VERSION}".encode():
                raise GatewayError(400, "unsupported_catalog_version")
            transport = codex_transport(request)
            account = transport.headers["chatgpt-account-id"]
            metrics = request.state.metrics
            if catalog:
                generation, metrics.catalog = catalog.begin(account)
            try:
                payload, decoded = await transport.catalog()
            except BaseException:
                if metrics.catalog:
                    metrics.catalog.publication = (
                        "invalid_schema" if metrics.failure_stage == "catalog_json" else "failed"
                    )
                raise
            if catalog:
                try:
                    metrics.catalog = catalog.observe(
                        generation, account, decoded, session_secret=request.headers[SESSION_HEADER]
                    )
                except Exception:
                    # Advisory validation cannot interrupt the native catalog response.
                    metrics.catalog.publication = "failed"
            return Response(
                payload, media_type="application/json", headers=request.state.codex_headers
            )

    if catalog_only:
        return api

    @api.post("/v1/responses")
    async def responses(request: Request, data: ResponseRequest):
        metrics = request.state.metrics
        metrics.requested_model = data.model
        metrics.stream_requested = data.stream
        body = await request.json()
        raw = await request.body()
        if metrics.tool_diagnostics is not None:
            describe(body.get("input"), metrics.tool_diagnostics)
        metadata = registry.get(data.model)
        if responses_only and not config.models:
            # A private single-user session follows the model selected by the native client.
            metadata = ModelMetadata(model_id=data.model, provider="openai")
        if not metadata or metadata.provider != "openai":
            raise GatewayError(404, "unknown_model")
        if not subscription and not hasattr(api.state, "responses"):
            raise GatewayError(503, "provider_unavailable")
        metrics.original_bytes = metrics.optimized_bytes = len(raw)
        optimize = config.responses_optimize
        if subscription:
            if (
                not data.stream
                or request.scope["query_string"]
                or request.headers[SESSION_HEADER].encode() in raw
            ):
                raise GatewayError(400, "unsupported_codex_request")
            provider = codex_transport(request)
            if trial:
                trial.admit(catalog, provider.headers["chatgpt-account-id"], body)
            if not optimize:
                metrics.reasons.append("disabled")
                metrics.skip_reason = "optimization_disabled"
                if metrics.tool_diagnostics is not None:
                    await asyncio.to_thread(
                        probe_tool_outputs, body.get("input"), metrics.tool_diagnostics
                    )
                evaluate(request, body, account=provider.headers["chatgpt-account-id"])
                return await stream_reply(
                    request, replace(provider, original=raw), body, metadata, native=True
                )
        else:
            provider = api.state.responses
        if (subscription or terminal_logs) and (
            request.headers.get("x-openai-subagent") == "compact"
            or "context_management" in body
            or isinstance(data.input, list)
            and any(item.get("type") in ("compaction", "context_compaction") for item in data.input)
        ):
            optimize = False
            metrics.skip_reason = "protected_content"
            metrics.optimization_eligible = False
        if optimize and any(header in request.headers for header in INTEGRITY_HEADERS):
            optimize = False
            metrics.skip_reason = "integrity_protected"
            metrics.optimization_eligible = False
            if metrics.tool_diagnostics:
                metrics.tool_diagnostics.rejected["integrity_protected"] += 1
        # Request identifiers partition decisions only. They never authorize access.
        thread = request.headers.get("x-conversation-id") or request.headers.get("thread-id")
        wire = await api.state.engine.responses_wire(
            body,
            raw,
            request.state.identity,
            metrics,
            enabled=optimize,
            thread=thread
            or ("wrapper" if responses_only else request.state.identity.conversation_id),
        )
        if (
            metrics.tool_diagnostics is not None
            and metrics.tool_diagnostics.analysis_stage == "not_run"
        ):
            await asyncio.to_thread(probe_tool_outputs, body.get("input"), metrics.tool_diagnostics)
        evaluate(
            request, body, account=provider.headers["chatgpt-account-id"] if subscription else None
        )
        provider = replace(provider, original=wire)
        if data.stream:
            return await stream_reply(request, provider, body, metadata, native=True)
        reply = await invoke(provider, body, metrics)
        if reply.body.get("status") in ("cancelled", "incomplete", "failed"):
            metrics.error = "response_" + reply.body["status"]
        metrics.price(metadata)
        return Response(reply.wire, media_type="application/json", headers=metrics.headers())

    if responses_only:
        return api

    @api.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [
                {"id": m.model_id, "object": "model", "owned_by": m.provider}
                for m in config.models
                if m.provider in api.state.providers
                or (m.provider == "openai" and hasattr(api.state, "responses"))
            ],
        }

    @api.post("/v1/compress")
    async def compress(request: Request, data: CompressRequest):
        options = data.contextflux
        if options.mode == "recoverable_lossy":
            require_conversation(request)
        engine = api.state.engine
        metrics = request.state.metrics
        metrics.requested_model = data.model if registry.get(data.model) else None
        tokenizer = await engine.tokenizer(data.model)
        result = await engine.compress(
            data.content,
            data.content_type,
            tokenizer,
            request.state.identity,
            options.policy(data.query, True),
            options.mode != "off",
        )
        metrics.compression_ms = result.latency_ms
        if result.accounting:
            metrics.original_estimated_input = result.accounting.original.tokens
            metrics.optimized_estimated_input = result.accounting.optimized.tokens
            metrics.estimate_basis = result.accounting.original.kind
        metrics.strategies.append(result.strategy.value)
        metrics.reasons.append(result.reason)
        response = result.model_dump(mode="json") | {"optimized_content": result.optimized_content}
        if result.selection:
            response["selection"]["reference"] = result.selection.reference
        if len(encode(response)) > config.max_response_bytes:
            if result.selection:
                await engine.release(request.state.identity, {result.selection.reference})
            raise GatewayError(413, "response_size_limit")
        return JSONResponse(response)

    @api.post("/v1/retrieve")
    async def retrieve(request: Request, data: RetrieveRequest):
        require_conversation(request)
        metrics = request.state.metrics
        metrics.retrieval_calls = 1
        start = perf_counter()
        result = await api.state.recovery.recover(
            scope=request.state.identity, reference=data.reference
        )
        metrics.retrieval_ms = (perf_counter() - start) * 1000
        if not result.success:
            raise GatewayError(404, "context_unavailable")
        output = {"content": result.content, "size_bytes": result.size_bytes}
        if len(encode(output)) > config.max_response_bytes:
            raise GatewayError(413, "response_size_limit")
        return JSONResponse(output)

    def provider_for(model: str, provider: str):
        metadata = registry.get(model)
        if metadata is None or metadata.provider != provider:
            raise GatewayError(404, "unknown_model")
        if provider not in api.state.providers:
            raise GatewayError(503, "provider_unavailable")
        return metadata, api.state.providers[provider]

    async def native(request: Request, name: str, model: str, body: dict):
        metadata, provider = provider_for(model, name)
        metrics = request.state.metrics
        metrics.requested_model = model
        metrics.provider = name
        tokenizer = HeuristicTokenizer(model, "No native tokenizer")
        metrics.estimate_basis = tokenizer.tokenizer_id
        metrics.confidence = "heuristic"
        metrics.unknown_tokenizer = True
        metrics.original_estimated_input = metrics.optimized_estimated_input = estimate(
            tokenizer, body
        )
        metrics.reasons.append("estimate_only")
        reply = await invoke(provider, body | {"model": model}, metrics)
        metrics.price(metadata)
        return JSONResponse(reply.body, headers=metrics.headers())

    @api.post("/v1/messages")
    async def messages(request: Request, data: Messages):
        if data.stream:
            raise GatewayError(422, "stream_unsupported")
        return await native(request, "anthropic", data.model, data.model_dump(exclude_unset=True))

    @api.post("/v1beta/models/{model}:generateContent")
    async def generate(request: Request, model: str, data: GenerateContent):
        return await native(request, "gemini", model, data.model_dump(exclude_unset=True))

    @api.post("/v1/chat/completions")
    async def chat(request: Request, data: ChatRequest):
        metrics = request.state.metrics
        metadata, provider = provider_for(data.model, "openai")
        metrics.requested_model = data.model
        metrics.stream_requested = data.stream
        options = data.contextflux
        body = data.model_dump(exclude_unset=True, exclude={"contextflux"})
        tool = allowed_tool(body, metadata, config)
        if options.mode == "recoverable_lossy" and tool:
            require_conversation(request)
        engine = api.state.engine
        scope = request.state.identity
        prepared = await engine.prepare(
            body, options, scope, metrics, tool=tool, rag_ids=frozenset(options.rag_tool_call_ids)
        )
        evaluate(request, body)
        if data.stream:
            return await stream_reply(request, provider, prepared.body, metadata, native=False)
        try:
            output = await infer(provider, prepared, api.state.recovery, scope, metrics, config)
            metrics.price(metadata)
            return JSONResponse(output, headers=metrics.headers())
        except BaseException:
            await asyncio.shield(engine.release(scope, prepared.references))
            raise

    return api


app = create_app()
