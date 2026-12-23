"""Own a loopback listener, an ASGI lifespan and optionally one foreground CLI."""

import asyncio
import json
import os
import signal
import socket
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import asdict, dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING

import httpx
import uvicorn

from contextflux.core.config import Settings
from contextflux.gateway.app import create_app
from contextflux.integrations import Integration
from contextflux.integrations.catalog import CodexCatalog
from contextflux.integrations.codex import independent_exec
from contextflux.integrations.startup import PreSession, classify_exec
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.metrics.session import SessionStats
from contextflux.metrics.tokens import ProviderUsage

if TYPE_CHECKING:
    from contextflux.evaluation.trial import Trial
    from contextflux.routing.empirical import EvidencePolicy


class ProxyError(Exception):
    """Static diagnostic suitable for the terminal."""


def _catalog_warning(report: dict) -> str:
    if report["publication"] == "not_observed" and report["binding"] == "unbound":
        return (
            "No live discovery observed. Codex may have used a cache. "
            "Try --show-catalog during a subscription session."
        )
    if report["response_received"] and report["publication"] == "rejected":
        return (
            "Live catalog received, but no inventory was published. "
            "Check catalog.rejected and catalog.access_program_shapes."
        )
    if report["publication"] == "empty":
        return "Live catalog received with an empty model list."
    return "No verified inventory. Check catalog.publication and catalog.binding."


class _Server(uvicorn.Server):
    def capture_signals(self):
        # The session supervisor owns forwarding signals and restoring handlers.
        return nullcontext()


@dataclass
class Listener:
    base_url: str
    task: asyncio.Task
    catalog: CodexCatalog | None = None


def transport_event(metrics: GatewayMetrics, *, passthrough: bool) -> dict:
    """Emit only local IDs, fixed labels and numerical observations."""
    if metrics.upstream_status is not None:
        source = "upstream"
    elif metrics.destination:
        source = "transport"
    else:
        source = "local"
    return {
        "event": "contextflux.codex.http",
        **({"catalog": metrics.catalog.model_dump()} if metrics.catalog else {}),
        **(
            {"shadow": metrics.shadow.model_dump(), "routing_ms": round(metrics.routing_ms, 3)}
            if metrics.shadow
            else {}
        ),
        **(
            {"tool_outputs": metrics.tool_diagnostics.model_dump()}
            if metrics.tool_diagnostics
            else {}
        ),
        "session_id": metrics.session_id,
        "request_id": metrics.request_id,
        "provider": metrics.provider,
        "auth_mode": metrics.auth_mode,
        "outcome": metrics.outcome,
        "stream_status": metrics.stream_status,
        "skip_reason": metrics.skip_reason,
        "eligible": metrics.optimization_eligible,
        "confidence": metrics.confidence,
        "estimate_basis": metrics.estimate_basis
        if metrics.confidence in ("verified", "proxy", "heuristic")
        else None,
        "proxy_counts": metrics.proxy_counts,
        "unknown_tokenizer": metrics.unknown_tokenizer,
        "cache_protected": metrics.cache_protected,
        "cache_replayed": metrics.cache_replayed,
        "original_bytes": metrics.original_bytes,
        "request_size": asdict(metrics.request_size) if metrics.request_size else None,
        "optimized_bytes": metrics.optimized_bytes,
        "original_estimated_input": metrics.original_estimated_input,
        "optimized_estimated_input": metrics.optimized_estimated_input,
        "estimated_input_saved": metrics.estimated_input_saved,
        "compression_ratio": metrics.compression_ratio,
        "techniques": metrics.strategies,
        "recovery_tokens": metrics.continuation_estimated_input,
        "tokenization_ms": round(metrics.tokenization_ms, 3),
        "optimization_ms": round(metrics.compression_ms, 3),
        "upstream_ms": round(metrics.provider_ms, 3),
        "usage": {key: metrics.total(key) for key in ProviderUsage.model_fields},
        "operation": metrics.operation,
        "attempt": metrics.attempt,
        "source": source,
        "status": metrics.http_status,
        "upstream_status": metrics.upstream_status,
        "destination": metrics.destination,
        "error": metrics.error,
        "limit_signal": metrics.limit_signal,
        "content_type": metrics.content_type,
        "content_encoding": metrics.content_encoding,
        "http_version": metrics.http_version,
        "stream_requested": metrics.stream_requested,
        "failure_stage": metrics.failure_stage,
        "exception_class": metrics.exception_class,
        "first_sse_event": metrics.first_sse_event,
        "premature_close": metrics.premature_close,
        "optimized": bool(metrics.strategies),
        "passthrough": passthrough,
    }


@asynccontextmanager
async def serve(
    settings: Settings,
    port: int,
    *,
    private: bool,
    subscription: bool = False,
    diagnostics: bool = False,
    independent_task: bool = False,
    pre_session: PreSession | None = None,
    catalog_only: bool = False,
    trial: "Trial | None" = None,
    preferences: dict[str, str] | None = None,
) -> AsyncIterator[Listener]:
    """Keep the original socket from allocation through shutdown to avoid port races."""
    regular = private and not catalog_only and not trial
    report = regular and os.getenv("CONTEXTFLUX_SESSION_SUMMARY") == "1"
    persist = regular and os.getenv("CONTEXTFLUX_STATS") == "1"
    if regular and preferences:
        report = preferences["session-summary"] == "on"
        persist = preferences["stats"] == "on"
    session = SessionStats(auth_mode="subscription" if subscription else "api-key")
    if pre_session and settings.routing_mode == "shadow" and private and independent_task:
        session.shadow.pre_session = pre_session.report
        if diagnostics:
            event = {
                "event": "contextflux.codex.pre_session",
                "session_id": session.session_id,
                "shadow": pre_session.report.model_dump(),
            }
            print(json.dumps(event, separators=(",", ":")), file=sys.stderr, flush=True)
    started = None

    def observe(metrics: GatewayMetrics) -> None:
        metrics.session_id = session.session_id
        if metrics.operation in ("models", "responses") and metrics.error != "unauthorized":
            session.record(metrics)
        if diagnostics and metrics.operation:
            event = transport_event(metrics, passthrough=not settings.responses_optimize)
            print(json.dumps(event, separators=(",", ":")), file=sys.stderr, flush=True)

    app = create_app(
        settings,
        responses_only=private,
        diagnostics=diagnostics,
        independent_task=independent_task,
        pre_session=pre_session,
        catalog_only=catalog_only,
        subscription=subscription,
        trial=trial,
        observe=trial.observe if trial else observe if report or diagnostics or persist else None,
    )
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        access_log=False,
        log_level="critical",
        proxy_headers=False,
        server_header=False,
        ws="none",
        lifespan="on",
        timeout_graceful_shutdown=2,
    )
    server = _Server(config)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            raise ProxyError(
                "Cannot bind loopback port. Check permissions or choose another port."
            ) from exc
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            try:
                async with asyncio.timeout(10):
                    while not server.started:
                        if task.done():
                            raise ProxyError("Local proxy failed during startup.")
                        await asyncio.sleep(0.02)
                    async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
                        response = await client.get(url + "/ready")
                        if response.status_code != 200 or response.json() != {"status": "ready"}:
                            raise ProxyError("Local proxy is not ready.")
            except (TimeoutError, ValueError, httpx.HTTPError) as exc:
                raise ProxyError("Local proxy readiness check failed.") from exc
            started = perf_counter()
            yield Listener(url + "/v1", task, app.state.codex_catalog)
        finally:
            if started is not None:
                session.duration_ms = (perf_counter() - started) * 1000
            server.should_exit = True
            with suppress(Exception, asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            if started is not None and report:
                if subscription:
                    print(
                        f"ContextFlux subscription streams forwarded: {session.completed_requests}",
                        file=sys.stderr,
                    )
                print(session.summary(), file=sys.stderr)
            if started is not None and persist:
                try:
                    from contextflux.metrics.storage import save_session

                    await asyncio.to_thread(save_session, session)
                except Exception:
                    # Optional statistics must never change the child's exit code.
                    print("ContextFlux could not save session statistics.", file=sys.stderr)


async def _stop(child: asyncio.subprocess.Process, sig: int) -> int:
    if child.returncode is None:
        with suppress(ProcessLookupError):
            child.send_signal(sig)
        try:
            return await asyncio.wait_for(child.wait(), 3)
        except TimeoutError:
            with suppress(ProcessLookupError):
                child.kill()
    return await child.wait()


async def supervise(
    settings: Settings,
    *,
    port: int = 0,
    integration: Integration | None = None,
    token: str = "",
    arguments: list[str] | None = None,
    independent_task: bool = False,
    catalog_only: bool = False,
    show_catalog: bool = False,
    evidence: "EvidencePolicy | None" = None,
    preferences: dict[str, str] | None = None,
) -> int:
    """Wait for the native process, an interrupt, or an unexpected server exit."""
    pre_session = None
    if evidence and not (
        integration
        and integration.subscription
        and independent_task
        and settings.routing_mode == "shadow"
        and not catalog_only
    ):
        raise ProxyError("Subscription evidence requires an independent shadow session.")
    if catalog_only or show_catalog:
        if not integration or not integration.subscription or settings.routing_mode != "shadow":
            raise ProxyError("Catalog inspection requires subscription shadow mode.")
    if catalog_only:
        arguments = ["debug", "models"]
    if integration and independent_task and settings.routing_mode == "shadow":
        invocation = independent_exec(arguments or [])
        if invocation is None:
            raise ProxyError("Expected an independent Codex exec task.")
        pre_session = classify_exec(invocation)
        if evidence:
            pre_session = replace(pre_session, evidence=evidence)
    loop = asyncio.get_running_loop()
    stopped = loop.create_future()

    def interrupt(signum, frame):
        if not stopped.done():
            stopped.set_result(signum)

    handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        async with serve(
            settings,
            port,
            private=integration is not None,
            subscription=bool(integration and integration.subscription),
            diagnostics=bool(integration and integration.diagnostics),
            **({"catalog_only": True} if catalog_only else {}),
            **({"preferences": preferences} if preferences else {}),
            **({"independent_task": True, "pre_session": pre_session} if pre_session else {}),
        ) as listener:
            if stopped.done():
                return 128 + stopped.result()
            if integration is None:
                print(f"ContextFlux listening on {listener.base_url}", file=sys.stderr, flush=True)
                await asyncio.wait([listener.task, stopped], return_when=asyncio.FIRST_COMPLETED)
                if stopped.done():
                    return 128 + stopped.result()
                raise ProxyError("Local proxy stopped unexpectedly.")
            argv, env = integration.launch(listener.base_url, token, arguments or [])
            # Never consume native debug output. It may contain cached or bundled entries.
            io = (
                dict.fromkeys(("stdin", "stdout", "stderr"), asyncio.subprocess.DEVNULL)
                if catalog_only
                else {}
            )
            child = await asyncio.create_subprocess_exec(*argv, env=env, **io)
            wait = asyncio.create_task(child.wait())
            try:
                await asyncio.wait(
                    [wait, listener.task, stopped],
                    return_when=asyncio.FIRST_COMPLETED,
                    timeout=settings.timeout_seconds + 10 if catalog_only else None,
                )
                if wait.done():
                    code = wait.result()
                elif stopped.done():
                    code = await _stop(child, stopped.result())
                elif catalog_only and not listener.task.done():
                    raise ProxyError("Native model discovery timed out.")
                else:
                    raise ProxyError("Local proxy stopped unexpectedly.")
                if (catalog_only or show_catalog) and listener.catalog:
                    inventory = listener.catalog.inventory()
                    print(
                        json.dumps(inventory, indent=2),
                        file=sys.stdout if catalog_only else sys.stderr,
                    )
                    if catalog_only and not code and not inventory["models"]:
                        print(_catalog_warning(inventory["catalog"]), file=sys.stderr)
                        return 1
                return code if code >= 0 else 128 - code
            finally:
                if child.returncode is None:
                    await _stop(child, signal.SIGTERM)
                await wait
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        stopped.cancel()
