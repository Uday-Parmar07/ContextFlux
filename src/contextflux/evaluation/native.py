"""Opt-in subscription trials using an isolated native Codex process for each case."""

import asyncio
import secrets
import signal
import sys
from dataclasses import replace
from tempfile import TemporaryDirectory
from time import perf_counter, time

from contextflux.core.schemas import RoutingMode
from contextflux.evaluation.comparison import NativeDiagnostics, Plan, report
from contextflux.evaluation.trial import Batch, Trial
from contextflux.integrations.codex import Codex
from contextflux.providers.base import decode
from contextflux.proxy import _stop, serve

_TOOLS = {"command_execution", "mcp_tool_call", "collab_tool_call", "web_search", "file_change"}
_ITEMS = _TOOLS | {"agent_message", "reasoning", "todo_list", "error"}
_ITEM_EVENTS = {"item.started", "item.updated", "item.completed"}
_EVENTS = _ITEM_EVENTS | {
    "thread.started",
    "turn.started",
    "turn.completed",
    "turn.failed",
    "error",
}


async def read_turn(stream, diagnostics: NativeDiagnostics | None = None):
    """Count distinct native tool items once. Usage comes exclusively from proxy SSE."""
    diag = diagnostics or NativeDiagnostics()
    tools = set()
    answer = ""
    size = 0

    def invalid(stage):
        diag.failure_stage = stage
        raise ValueError("Invalid native event stream") from None

    while True:
        try:
            line = await stream.readline()
        except ValueError:
            invalid("line_limit")
        if not line:
            break
        size += len(line)
        if size > 4_194_304:
            invalid("stdout_limit")
        try:
            event = decode(line)
        except (ValueError, TypeError, RecursionError):
            invalid("jsonl_decode")
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            invalid("event_schema")
        kind = event.get("type")
        if kind not in _EVENTS:
            invalid("event_schema")
        diag.event_counts[kind] = diag.event_counts.get(kind, 0) + 1
        if diag.terminal_event or (
            kind in ("thread.started", "turn.started") and diag.event_counts[kind] > 1
        ):
            invalid("event_sequence")
        if kind in ("turn.completed", "turn.failed"):
            diag.terminal_event = kind
            if kind == "turn.completed" and (
                event.get("error") is not None
                or ("usage" in event and not isinstance(event["usage"], dict))
            ):
                invalid("terminal_schema")
        elif kind in _ITEM_EVENTS:
            item = event.get("item")
            if not isinstance(item, dict):
                invalid("item_schema")
            label = item.get("type")
            if not isinstance(label, str) or label not in _ITEMS:
                invalid("item_schema")
            diag.item_counts[label] = diag.item_counts.get(label, 0) + 1
            if label in _TOOLS:
                if not isinstance(item.get("id"), str) or not item["id"]:
                    invalid("item_schema")
                tools.add(item["id"])
            elif label == "agent_message" and kind == "item.completed":
                answer = item.get("text")
                if not isinstance(answer, str):
                    diag.answer_status = "invalid"
                    invalid("answer_extraction")
                diag.answer_status = "extracted" if answer.strip() else "empty"
            elif label == "error":
                # Codex 0.168.0 emits warnings as completed ErrorItems. A model
                # reroute uses this same envelope and invalidates a pinned trial.
                message = item.get("message")
                if kind != "item.completed" or not isinstance(message, str):
                    invalid("item_schema")
                if message.startswith("in-process app-server event stream lagged; dropped "):
                    # Missing events can hide tool calls, errors or a model reroute.
                    invalid("events_dropped")
                if message.startswith("model rerouted:"):
                    diag.failure_stage = "model_rerouted"
                else:
                    diag.warning_items += 1
    if diag.failure_stage == "model_rerouted":
        return "", len(tools), "model_mismatch"
    if diag.terminal_event == "turn.failed" or diag.event_counts.get("error"):
        diag.failure_stage = (
            "turn_failed" if diag.terminal_event == "turn.failed" else "native_error"
        )
        return "", len(tools), "native_failure"
    if diag.terminal_event != "turn.completed":
        diag.failure_stage = "terminal_missing"
        return "", None, "incomplete"
    return answer, len(tools), None


async def _execute(adapter, trial, listener, token, directory):
    diag = trial.native = NativeDiagnostics()
    args = [
        "exec",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--json",
        "-m",
        trial.model,
        "-c",
        f'model_reasoning_effort="{trial.batch.plan.effort}"',
        trial.case.prompt,
    ]
    argv, env = adapter.launch(listener.base_url, token, args)
    child = await asyncio.create_subprocess_exec(
        *argv,
        env=env,
        cwd=directory,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=1_048_576,
    )
    try:
        answer, tools, failure = await read_turn(child.stdout, diag)
        diag.exit_code = await child.wait()
        if diag.exit_code and failure in (None, "incomplete"):
            diag.failure_stage = "subprocess_signal" if diag.exit_code < 0 else "subprocess_exit"
            failure = "native_failure"
        return answer, tools, failure
    finally:
        if child.returncode is None:
            diag.terminated_by_harness = True

            # Drain the bounded pipe during termination so a full buffer cannot hang wait().
            async def drain():
                while await child.stdout.read(65536):
                    pass

            reader = asyncio.create_task(drain())
            try:
                await _stop(child, signal.SIGTERM)
            finally:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
        if diag.exit_code is None:
            diag.exit_code = child.returncode


async def _run_one(adapter, trial, config, token):
    answer, tools, failure = "", None, None
    with TemporaryDirectory(prefix="contextflux-eval-") as directory:
        async with serve(config, 0, private=True, subscription=True, trial=trial) as listener:
            start = perf_counter()
            try:
                async with asyncio.timeout(180):
                    answer, tools, failure = await _execute(
                        adapter, trial, listener, token, directory
                    )
            except TimeoutError:
                failure = "timeout"
                trial.native.failure_stage = "timeout"
            except (ValueError, TypeError, RecursionError):
                failure = "native_protocol"
                trial.native.failure_stage = trial.native.failure_stage or "native_configuration"
            except OSError:
                failure = "launch_failure"
                trial.native.failure_stage = (
                    "subprocess_io" if trial.native.exit_code is not None else "launch"
                )
            elapsed = (perf_counter() - start) * 1000
    # Read measurements after the proxy has drained its last middleware callback.
    return trial.finish(elapsed, answer, tools, failure)


async def run_subscription(plan: Plan, *, authorized: bool = False):
    if authorized is not True:
        raise ValueError("Subscription comparison requires explicit authorization")
    from contextflux.cli import select_auth, settings_for

    adapter = replace(select_auth(Codex.discover(), "subscription"), diagnostics=True)
    batch = Batch(plan)
    results = []
    for model, case in plan.schedule():
        token = secrets.token_urlsafe(32)
        config = settings_for(token, subscription=True).model_copy(
            update={
                "routing_mode": RoutingMode.STRICT,
                "responses_optimize": False,
                "max_request_bytes": plan.max_request_bytes,
            }
        )
        trial = Trial(batch, model, case)
        result = await _run_one(adapter, trial, config, token)
        results.append(result)
        print(
            f"Trial {len(results)} · {case.key} · {result.failure or 'completed'}",
            file=sys.stderr,
            flush=True,
        )
        # Never retry, route around an error, or burn remaining quota on a broken setup.
        if result.failure:
            break
    return {
        **report(plan, results, batch.profiles, "subscription"),
        "measured_at": int(time()),
    }
