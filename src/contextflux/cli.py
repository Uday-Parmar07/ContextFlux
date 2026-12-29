"""Command-line entry point. Import the web stack only when starting a proxy."""

import argparse
import asyncio
import os
import platform
import secrets
import subprocess
import sys
from dataclasses import replace
from importlib.metadata import version
from importlib.util import find_spec

from contextflux.integrations import claude
from contextflux.integrations.codex import (
    SUBSCRIPTION_VERSION,
    Codex,
    independent_exec,
    validate_arguments,
)
from contextflux.preferences import CHOICES, DEFAULTS, PreferenceError, effective, load, update


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="contextflux",
        description="Optimize eligible tool outputs without switching models.",
        epilog="Start with contextflux doctor, then contextflux wrap codex --auth subscription. "
        "Pass native arguments after --. See contextflux config --help for preferences.",
        allow_abbrev=False,
    )
    root.add_argument("--version", action="version", version=f"%(prog)s {version('contextflux')}")
    commands = root.add_subparsers(dest="command", required=True)
    config = commands.add_parser(
        "config",
        help="Manage wrapper preferences in ~/.contextflux/config.toml",
        description="Stats and summary apply to both wrappers. "
        "Other preferences apply to Codex. Flags override environment and saved values. "
        "Do not enter credentials. "
        + ". ".join(f"{k} ({', '.join(v)})" for k, v in CHOICES.items()),
    )
    actions = config.add_subparsers(dest="action", required=True)
    actions.add_parser("show", help="Show defaults, saved values and environment overrides")
    set_value = actions.add_parser("set", help="Save one non-secret preference")
    set_value.add_argument("key", choices=CHOICES)
    set_value.add_argument("value")
    reset = actions.add_parser("reset", help="Remove a saved preference")
    reset.add_argument("key", choices=CHOICES)
    commands.add_parser(
        "prepare-tokenizers", help="Download and verify two public Tiktoken vocabularies"
    )
    profiles = commands.add_parser("profiles", help="Manage offline comparison evidence")
    actions = profiles.add_subparsers(dest="action", required=True)
    ingest = actions.add_parser("import", help="Validate a subscription report offline")
    ingest.add_argument("report", help="JSON stdout of an existing evaluation")
    ingest.add_argument("--out", required=True, help="New private numerical evidence file")
    ingest.add_argument("--measured-on", help="Original UTC date YYYY-MM-DD for undated reports")
    inspect = actions.add_parser("inspect", help="Show validated numerical measurements offline")
    inspect.add_argument("snapshot")
    evaluate = commands.add_parser(
        "evaluate",
        allow_abbrev=False,
        help="Run offline workloads or explicitly compare native Codex execution",
        description="Offline by default. --optimization-pair measures passthrough against "
        "optimized context. --run-subscription authorizes bounded live ChatGPT usage.",
    )
    evaluate.add_argument("--baseline", default="gpt-6.3-astra", help="Default gpt-6.3-astra")
    evaluate.add_argument(
        "--candidate",
        action="append",
        help="Existing model-comparison candidate. Repeat for up to three alternatives.",
    )
    evaluate.add_argument(
        "--optimization-pair",
        action="store_true",
        help="Compare passthrough and optimized ContextFlux requests for one fixed model",
    )
    evaluate.add_argument("--model", default="gpt-6.3-astra", help="Model for optimization pair")
    evaluate.add_argument(
        "--tokenizer-policy",
        choices=("strict", "conservative-estimate"),
        default="strict",
        help="Token policy shared by both modes (default strict)",
    )
    evaluate.add_argument("--seed", type=int, default=713, help="Deterministic pair order seed")
    evaluate.add_argument(
        "--max-inference-requests",
        type=int,
        help="Shared inference request cap for both modes (optimization pair only)",
    )
    evaluate.add_argument(
        "--max-trial-requests",
        type=int,
        help="Inference request cap per mode per task (optimization pair only, 1-12, default 3)",
    )
    evaluate.add_argument("--effort", choices=("low", "medium", "high"), default="medium")
    evaluate.add_argument(
        "--tasks",
        type=int,
        default=2,
        help="Task count (model comparison 1-24; optimization pair 1-8; default 2)",
    )
    evaluate.add_argument(
        "--max-request-bytes",
        help="HTTP body limit for every evaluation request (256 to 4194304 bytes, "
        "default 4 MiB unless configured).",
    )
    evaluate.add_argument(
        "--run-subscription",
        action="store_true",
        help="Authorize live inference and subscription usage for this run",
    )
    catalog = commands.add_parser(
        "catalog",
        help="Inspect authenticated Codex models without inference",
        description="Run native Codex 0.168.0 model discovery using ChatGPT login. "
        "Print JSON diagnostics and verified inventory. No inference. "
        "Exit 1 if no live inventory is published, including filtered or cached results.",
    )
    catalog.set_defaults(
        auth="subscription",
        diagnostics=False,
        passthrough=False,
        routing_mode="shadow",
        independent_task=False,
        show_catalog=False,
        tokenizer_policy=None,
    )
    proxy = commands.add_parser("proxy", help="Run the configured gateway on loopback")
    proxy.add_argument(
        "--port", type=int, default=8000, help="Local port (default 8000, 0 selects a free port)"
    )
    doctor_command = commands.add_parser(
        "doctor", help="Check local dependencies and configuration without inference"
    )
    doctor_command.add_argument(
        "--provider",
        choices=["claude"],
        help="Check Claude Code login and gateway compatibility only",
    )
    stats = commands.add_parser("stats", help="Read local session statistics (latest 100)")
    selection = stats.add_mutually_exclusive_group()
    selection.add_argument("--last-session", action="store_true", help="Latest saved session")
    selection.add_argument("--session", metavar="SESSION_ID", help="One saved session")
    stats.add_argument("--json", action="store_true", help="Emit a JSON array")
    wrap = commands.add_parser(
        "wrap",
        help="Run a native CLI through an isolated private proxy",
        usage="contextflux wrap {codex,claude} [--auth {auto,subscription,api-key}] "
        "[--diagnostics] [--show-catalog] [--passthrough] [--optimize] [--tokenizer-policy POLICY] "
        "[--routing-mode {strict,shadow}] [--independent-task] [--experimental-log-runs] "
        "[--evidence FILE --objective OBJECTIVE] [-- NATIVE_ARGS ...]",
        description="Claude uses native login unless --auth api-key is explicit. "
        "Claude supports --diagnostics and opt-in --optimize. "
        "Other controls are Codex-only.",
        allow_abbrev=False,
    )
    wrap.add_argument("integration", choices=["codex", "claude"])
    wrap.add_argument("--evidence", help="Imported numerical snapshot for subscription shadow mode")
    wrap.add_argument(
        "--objective",
        choices=("token-efficiency", "latency", "quality-preservation"),
        help="Require measured benefit for this objective with --evidence",
    )
    wrap.add_argument(
        "--show-catalog",
        action="store_true",
        help="Print the verified subscription inventory after a shadow session exits.",
    )
    for command in (wrap, proxy):
        command.add_argument(
            "--routing-mode",
            choices=("strict", "shadow"),
            help="Evaluate alternatives in shadow mode. Always send the requested model.",
        )
    wrap.add_argument(
        "--independent-task",
        action="store_true",
        help="Classify a fresh exec --ephemeral task before launch. Shadow mode only.",
    )
    for command in (doctor_command, wrap):
        command.add_argument(
            "--tokenizer-policy",
            choices=("strict", "conservative-estimate"),
            help="Responses token policy (default strict, overrides environment)",
        )
    wrap.add_argument(
        "--auth",
        choices=("auto", "subscription", "api-key"),
        default=None,
        help="Follow native login (default), require a subscription, or use a paid API key",
    )
    wrap.add_argument(
        "--diagnostics",
        action="store_true",
        help="Print sanitized transport events. Also disables Codex subscription provider retries.",
    )
    wrap.add_argument(
        "--diagnostics-file",
        metavar="PATH",
        help="Append sanitized Claude request events as private JSONL without terminal output",
    )
    wrap.add_argument(
        "--passthrough",
        action="store_true",
        help="Forward validated subscription request bytes without tokenization or optimization",
    )
    wrap.add_argument(
        "--optimize",
        action="store_true",
        help="Experimental Claude mode: minify eligible fresh JSON tool results",
    )
    wrap.add_argument(
        "--experimental-log-runs",
        action="store_true",
        help="Experimental Codex opt-in: fold recoverable repeats in direct shell progress logs",
    )
    return root


def settings_for(token: str | None = None, *, subscription: bool = False):
    from contextflux.core.config import RESPONSES_URL, Settings

    if not token:
        return Settings()
    if subscription:
        return Settings(
            gateway_keys={"session": token},
            openai_api_key=None,
            anthropic_api_key=None,
            gemini_api_key=None,
        )
    key = os.getenv("CONTEXTFLUX_OPENAI_API_KEY")
    if not key:
        if os.getenv("CONTEXTFLUX_OPENAI_RESPONSES_URL") not in (None, "", RESPONSES_URL):
            raise ValueError("Custom endpoint requires a dedicated key")
        key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("Missing API key")
    config = Settings(
        gateway_keys={"session": token},
        openai_api_key=key,
        anthropic_api_key=None,
        gemini_api_key=None,
    )
    if not config.responses_enabled:
        raise ValueError("Custom Chat endpoint requires an explicit Responses URL")
    if config.models and not any(m.provider == "openai" for m in config.models):
        raise ValueError("No OpenAI deployment configured")
    return config


def select_auth(adapter: Codex, mode: str) -> Codex:
    """Choose once before startup. A failed status probe never authorizes billing."""
    if mode == "api-key":
        return adapter
    status = adapter.login_status()
    if status == "subscription":
        if not adapter.compatible:
            raise ValueError(
                f"Subscription mode requires Codex {SUBSCRIPTION_VERSION} "
                "with --no-daemon. No API fallback."
            )
        return replace(adapter, subscription=True)
    if mode == "auto" and status == "api-key":
        print(
            "Codex reports API-key login. Using API mode, which can incur charges.", file=sys.stderr
        )
        return adapter
    raise ValueError(
        "No confirmed ChatGPT session. Run codex login, then codex login status. "
        "For paid API use, explicitly select --auth api-key."
    )


def claude_doctor() -> int:
    print(
        "Claude transport: foreground Messages HTTP/SSE; passthrough is default; "
        "experimental JSON tool-result optimization is optional."
    )
    print("Explicit Anthropic API key:", "configured" if claude_key() else "unset")
    try:
        adapter = claude.Claude.discover()
        print("Claude Code available", adapter.version)
        claude.check_configuration()
        if os.getenv("CONTEXTFLUX_ANTHROPIC_URL") not in (
            None,
            "",
            claude.MESSAGES_URL,
        ):
            raise claude.ClaudeError("Custom Anthropic destinations are unsupported.")
        status = adapter.login_status()
        print("Native Claude authentication:", status)
        if status != "subscription":
            print("For subscription mode, check claude auth status and claude auth login.")
        return 0
    except claude.ClaudeError as exc:
        print(str(exc))
    except (OSError, subprocess.SubprocessError):
        print("Claude Code unavailable. Check PATH and claude --version.")
    return 1


def claude_key() -> str | None:
    return os.getenv("CONTEXTFLUX_ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_API_KEY")


def claude_session(options, native, token):
    from contextflux.core.config import Settings

    claude.validate_arguments(native)
    claude.check_configuration()
    adapter = claude.Claude.discover()
    key = None
    if options.auth == "api-key":
        key = claude_key()
        if not key:
            raise claude.ClaudeError("Set ANTHROPIC_API_KEY for explicit paid API mode.")
        print("Claude API-key mode can incur charges.", file=sys.stderr)
    elif adapter.login_status() != "subscription":
        raise claude.ClaudeError(
            "No confirmed claude.ai login. Run claude auth login and claude auth status. "
            "No API fallback. For paid usage select --auth api-key."
        )
    config = Settings(
        gateway_keys={"session": token},
        openai_api_key=None,
        gemini_api_key=None,
        anthropic_api_key=key,
        models=[],
        responses_optimize=options.optimize,
        routing_mode="strict",
        tokenizer_policy="strict",
    )
    if config.anthropic_url != claude.MESSAGES_URL:
        raise claude.ClaudeError("Custom Anthropic destinations are unsupported for wrap claude.")
    return replace(adapter, subscription=key is None, diagnostics=options.diagnostics), config


def doctor(policy: str | None = None) -> int:
    print("Claude Code: run contextflux doctor --provider claude for login and gateway checks.")
    print("Python", platform.python_version())
    print("ContextFlux", version("contextflux"))
    ok = True
    try:
        codex = Codex.discover()
        print("Codex available", codex.version)
        status = codex.login_status()
        print("Native authentication:", status)
        print(
            "Subscription authentication:",
            "available (login detected)"
            if status == "subscription" and codex.compatible
            else "unavailable",
        )
        if not codex.compatible:
            print(f"Warning: subscription requires Codex {SUBSCRIPTION_VERSION} with --no-daemon.")
        if status != "subscription":
            print("For subscription access, run codex login and select ChatGPT.")
        if not codex.no_daemon:
            print("Warning: Codex does not advertise --no-daemon. Check session isolation.")
    except (OSError, ValueError, subprocess.SubprocessError):
        print("Codex unavailable or incompatible. Check PATH and codex --help.")
        ok = False
    for name in ("tiktoken", "sentence_transformers", "numpy", "sklearn", "redis", "psycopg"):
        print(name, "available" if find_spec(name) else "absent")
    try:
        import sqlite3
        from contextlib import closing

        with closing(sqlite3.connect(":memory:")) as db:
            if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise RuntimeError
        print("SQLite in-memory check passed. Persistent storage is opt-in.")
    except ImportError:
        print("SQLite module unavailable.")
        ok = False
    except (RuntimeError, OSError, sqlite3.Error):
        print("SQLite check failed.")
        ok = False
    try:
        config = settings_for()
        from contextflux.core.compatibility import (
            VOCABULARIES,
            TokenizerRegistry,
            locally_available,
        )
        from contextflux.routing.registry import ModelRegistry

        preferences = effective()
        selected = policy or preferences["tokenizer-policy"]
        print("Tokenizer policy:", selected)
        print("Routing mode:", preferences["routing-mode"], "(model switching disabled)")
        print("Wrapper authentication preference:", preferences["auth"])
        print("Exit summary:", preferences["session-summary"], "Local stats:", preferences["stats"])
        registry = TokenizerRegistry(ModelRegistry(config.models))
        print("Tiktoken", version("tiktoken"))
        available = {name: locally_available(name) for name in VOCABULARIES}
        for model in ("gpt-4o", "gpt-4", "gpt-6.3-astra"):
            capability = registry.inspect(model)
            print(model, capability.confidence, capability.encoding or "no verified tokenizer")
        for i, model in enumerate(config.models, 1):
            capability = registry.inspect(model.model_id)
            print(
                "Configured model", i, capability.confidence, capability.encoding or "unavailable"
            )
            if capability.confidence == "unsupported":
                print("Warning: mapping unavailable", capability.provenance)
        for name, ready in available.items():
            print(name, "cached" if ready else "not cached")
        print(
            "Approximate estimators:",
            "dual BPE available" if all(available.values()) else "byte heuristic only",
        )
        print("Warning: unverified tokenizers cannot authorize strict compression.")
        if selected == "strict":
            print(
                "To estimate JSON savings on unsupported models, opt in with "
                "--tokenizer-policy conservative-estimate."
            )
        if selected == "conservative-estimate":
            print("Proxy estimates are approximate. Only eligible JSON whitespace can change.")
            if not all(available.values()):
                print("Warning: prepare both vocabularies with contextflux prepare-tokenizers.")
        print(
            "Gateway configuration valid. Authentication",
            "configured" if config.gateway_keys else "unset",
        )
        for name in ("openai", "anthropic", "gemini"):
            print(
                name,
                "upstream key configured"
                if getattr(config, name + "_api_key")
                else "upstream key unset",
            )
        if config.models and not any(m.provider == "openai" for m in config.models):
            print("Warning: catalog has no OpenAI models.")
        explicit_key = os.getenv("CONTEXTFLUX_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
        if explicit_key:
            settings_for(secrets.token_urlsafe(32))
            print("Explicit OpenAI API key configured (not verified online).")
        else:
            print("Explicit OpenAI API key unset. Required only in API mode.")
    except PreferenceError as exc:
        print(str(exc))
        ok = False
    except (ValueError, ImportError):
        print("Configuration invalid. Check CONTEXTFLUX_ settings and provider endpoints.")
        ok = False
    print("Compatibility: HTTP Responses and SSE only. No WebSockets. No live inference check.")
    return 0 if ok else 1


def show_stats(options: argparse.Namespace) -> int:
    import json
    import re

    if options.session is not None and not re.fullmatch("[a-f0-9]{32}", options.session):
        print("Expected a 32-character lowercase hexadecimal session ID.", file=sys.stderr)
        return 2
    try:
        from contextflux.metrics.storage import StatsError, read_sessions
    except ImportError:
        print("Statistics require SQLite and the ContextFlux dependencies.", file=sys.stderr)
        return 1
    try:
        sessions = read_sessions(session_id=options.session, last=options.last_session)
    except StatsError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if options.json:
        print(json.dumps([s.report() for s in sessions], indent=2))
    elif sessions:
        print("\n\n".join(s.summary() for s in sessions))
    else:
        print("No matching sessions. To save future totals, run contextflux config set stats on.")
    return int(bool(options.session and not sessions))


def evaluate_models(options: argparse.Namespace) -> int:
    import json
    import re
    import signal

    from contextflux.core.config import MAX_REQUEST_BYTES
    from contextflux.evaluation.comparison import MAX_CALLS, Plan

    limit = getattr(options, "max_request_bytes", None)
    if limit is None:
        limit = (
            os.getenv("CONTEXTFLUX_EVALUATION_MAX_REQUEST_BYTES")
            or os.getenv("CONTEXTFLUX_MAX_REQUEST_BYTES")
            or str(MAX_REQUEST_BYTES)
        )
    if not re.fullmatch(r"[0-9]{1,12}", limit):
        print("Expected an integer evaluation body limit in bytes.", file=sys.stderr)
        return 2

    if getattr(options, "optimization_pair", False):
        from contextflux.evaluation.context_benchmark import (
            ContextPlan,
            run_offline,
            terminal_summary,
        )

        if getattr(options, "candidate", None):
            print(
                "--candidate belongs to model comparison; omit it with --optimization-pair.",
                file=sys.stderr,
            )
            return 2
        try:
            context_plan = ContextPlan(
                model=options.model,
                tasks=options.tasks,
                effort=options.effort,
                tokenizer_policy=options.tokenizer_policy,
                max_request_bytes=int(limit),
                max_inference_requests=options.max_inference_requests,
                max_trial_requests=(
                    MAX_CALLS if options.max_trial_requests is None else options.max_trial_requests
                ),
                seed=options.seed,
            )
        except (ValueError, TypeError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if options.run_subscription:
            from contextflux.evaluation.context_benchmark import run_subscription
            from contextflux.proxy import ProxyError

            print(
                "Live subscription usage explicitly authorized: up to "
                f"{context_plan.max_inference_requests} upstream inference requests total, "
                f"up to {context_plan.max_trial_requests} per trial.",
                file=sys.stderr,
                flush=True,
            )
            try:

                async def launch_context_pair():
                    task = asyncio.current_task()
                    loop = asyncio.get_running_loop()
                    previous = signal.getsignal(signal.SIGTERM)
                    loop.add_signal_handler(signal.SIGTERM, task.cancel)
                    try:
                        return await run_subscription(context_plan, authorized=True)
                    finally:
                        loop.remove_signal_handler(signal.SIGTERM)
                        signal.signal(signal.SIGTERM, previous)

                result = asyncio.run(launch_context_pair())
            except asyncio.CancelledError:
                return 128 + signal.SIGTERM
            except KeyboardInterrupt:
                return 130
            except (ValueError, OSError, ProxyError, subprocess.SubprocessError):
                print(
                    "Cannot start paired Codex benchmark. Check native login, version "
                    "and proxy settings.",
                    file=sys.stderr,
                )
                return 1
        else:
            result = asyncio.run(run_offline(context_plan))
        print(terminal_summary(result), file=sys.stderr)
        print(json.dumps(result, indent=2))
        return int(any(row["failure"] for row in result["trials"]))

    if options.max_trial_requests is not None or options.max_inference_requests is not None:
        print("Request cap flags require --optimization-pair.", file=sys.stderr)
        return 2
    if not getattr(options, "candidate", None):
        print("Existing model comparison requires at least one --candidate.", file=sys.stderr)
        return 2

    try:
        plan = Plan(
            options.baseline,
            tuple(options.candidate),
            options.tasks,
            options.effort,
            max_request_bytes=int(limit),
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not options.run_subscription:
        print(json.dumps({"source": "offline_preview", **plan.preview()}, indent=2))
        return 0
    from contextflux.evaluation.native import run_subscription
    from contextflux.proxy import ProxyError

    print(
        f"Live subscription usage authorized for {plan.preview()['planned_sessions']} Codex "
        f"sessions, up to {plan.preview()['max_inference_requests']} inference requests.",
        file=sys.stderr,
        flush=True,
    )

    async def launch():
        task = asyncio.current_task()
        loop = asyncio.get_running_loop()
        previous = signal.getsignal(signal.SIGTERM)
        loop.add_signal_handler(signal.SIGTERM, task.cancel)
        try:
            return await run_subscription(plan, authorized=options.run_subscription)
        finally:
            loop.remove_signal_handler(signal.SIGTERM)
            signal.signal(signal.SIGTERM, previous)

    try:
        result = asyncio.run(launch())
    except asyncio.CancelledError:
        return 128 + signal.SIGTERM
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, ProxyError, subprocess.SubprocessError):
        print(
            "Cannot start comparison. Check codex login status, version and proxy settings.",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result, indent=2))
    return int(any(row["failure"] for row in result["trials"]))


def manage_profiles(options: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from contextflux.evaluation.evidence import import_report, load_snapshot, save_snapshot

    try:
        if options.action == "import":
            snapshot = import_report(Path(options.report), measured_on=options.measured_on)
            save_snapshot(snapshot, Path(options.out))
        else:
            snapshot = load_snapshot(Path(options.snapshot))
    except FileExistsError:
        print("Choose a new output file. Existing evidence was preserved.", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        print(
            "Invalid or unreadable comparison evidence. Check the report, output directory "
            "and original measurement date (--measured-on for undated reports).",
            file=sys.stderr,
        )
        return 2
    print(json.dumps(snapshot.overview(), indent=2))
    return 0


def prepare_tokenizers() -> int:
    try:
        import tiktoken

        from contextflux.core.compatibility import VOCABULARIES, locally_available

        for name in VOCABULARIES:
            if not locally_available(name):
                tiktoken.get_encoding(name)
            if not locally_available(name):
                raise RuntimeError
            print(name, "verified")
    except Exception:
        print(
            "Could not verify vocabularies. Check network and TIKTOKEN_CACHE_DIR.", file=sys.stderr
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = parser()
    native = []
    if args[:1] == ["wrap"] and "--" in args:
        separator = args.index("--")
        native = args[separator + 1 :]
        args = args[:separator]
    options = root.parse_args(args)
    if options.command == "prepare-tokenizers":
        return prepare_tokenizers()
    preferences = None
    try:
        if options.command == "config":
            if options.action == "show":
                saved, active = load(), effective()
                print("Wrapper preferences. Claude uses stats and summary only.")
                for name, default in DEFAULTS.items():
                    print(
                        f"{name} = {active[name]} (saved {saved.get(name, 'unset')}, "
                        f"default {default})"
                    )
            else:
                update(options.key, getattr(options, "value", None))
                print("Preferences updated. Run contextflux config show to check active values.")
            return 0
        is_claude = options.command == "wrap" and options.integration == "claude"
        if is_claude and (
            options.routing_mode
            or options.tokenizer_policy
            or options.evidence
            or options.objective
            or options.independent_task
            or options.show_catalog
            or (options.optimize and options.passthrough)
        ):
            root.error("Claude optimization conflicts with routing controls or --passthrough.")
        if is_claude and options.experimental_log_runs:
            root.error("--experimental-log-runs is only available for wrap codex.")
        if options.command == "wrap" and not is_claude and options.optimize:
            root.error("--optimize is only available for wrap claude.")
        if options.command == "wrap" and options.experimental_log_runs and options.passthrough:
            root.error("--experimental-log-runs requires optimization enabled.")
        if options.command == "wrap" and not is_claude and options.diagnostics_file:
            root.error("--diagnostics-file is only available for wrap claude.")
        if options.command == "wrap":
            preferences = effective()
            if is_claude:
                preferences = preferences | {
                    "routing-mode": "strict",
                    "tokenizer-policy": "strict",
                    "auth": "subscription",
                }
            options.auth = options.auth or preferences["auth"]
            options.routing_mode = options.routing_mode or preferences["routing-mode"]
            options.tokenizer_policy = options.tokenizer_policy or preferences["tokenizer-policy"]
    except (PreferenceError, OSError, RuntimeError) as exc:
        print(
            str(exc) if isinstance(exc, PreferenceError) else "Cannot access user preferences.",
            file=sys.stderr,
        )
        return 2
    if options.command == "profiles":
        return manage_profiles(options)
    evidence = None
    if options.command == "wrap" and (options.evidence is not None or options.objective):
        if not (options.evidence and options.objective and options.independent_task):
            root.error("Use --evidence and --objective together with --independent-task.")
        from pathlib import Path

        from contextflux.evaluation.evidence import load_snapshot
        from contextflux.routing.empirical import EvidencePolicy

        try:
            evidence = EvidencePolicy(load_snapshot(Path(options.evidence)), options.objective)
        except (OSError, ValueError, TypeError, RecursionError, OverflowError):
            root.error("Cannot use evidence. Check the imported snapshot with profiles inspect.")
    if options.command == "evaluate":
        return evaluate_models(options)
    if options.command == "doctor":
        return claude_doctor() if options.provider == "claude" else doctor(options.tokenizer_policy)
    if options.command == "stats":
        return show_stats(options)
    token = None
    adapter = None
    if is_claude:
        token = secrets.token_urlsafe(32)
        try:
            adapter, config = claude_session(options, native, token)
        except FileNotFoundError:
            print("Claude Code not found. Install claude and check PATH.", file=sys.stderr)
            return 127
        except claude.ClaudeError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        except (OSError, subprocess.SubprocessError, ValueError):
            print(
                "Cannot verify Claude configuration. Run contextflux doctor --provider claude.",
                file=sys.stderr,
            )
            return 2
    elif options.command in ("wrap", "catalog"):
        try:
            adapter = Codex.discover()
        except FileNotFoundError:
            print("Codex CLI not found. Install codex and check PATH.", file=sys.stderr)
            return 127
        except (ValueError, OSError, subprocess.SubprocessError):
            print("Cannot verify Codex. Check codex --version and --help.", file=sys.stderr)
            return 1
        try:
            validate_arguments(native)
        except ValueError:
            root.error("Native provider and remote overrides conflict with the private proxy.")
        try:
            adapter = select_auth(adapter, options.auth)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if options.diagnostics or options.passthrough:
            if not adapter.subscription:
                root.error("Transport diagnostics and passthrough require a ChatGPT login.")
            adapter = replace(adapter, diagnostics=options.diagnostics)
        token = secrets.token_urlsafe(32)
    elif not 0 <= options.port <= 65535:
        root.error("Port must be between 0 and 65535.")
    try:
        if not is_claude:
            config = settings_for(token, subscription=bool(adapter and adapter.subscription))
    except ValueError:
        if adapter and adapter.subscription:
            print(
                "Invalid CONTEXTFLUX_ configuration. Subscription startup stopped.", file=sys.stderr
            )
            return 2
        print(
            "Invalid configuration. Set OPENAI_API_KEY for wrap, or use "
            "CONTEXTFLUX_OPENAI_API_KEY for an explicitly configured endpoint. "
            "Check CONTEXTFLUX_ settings.",
            file=sys.stderr,
        )
        return 2
    if not config.gateway_keys:
        print("Configure CONTEXTFLUX_GATEWAY_KEYS for proxy authentication.", file=sys.stderr)
        return 2
    if adapter and options.passthrough:
        config = config.model_copy(update={"responses_optimize": False})
    if options.command == "wrap" and options.experimental_log_runs:
        if not config.responses_optimize:
            root.error("--experimental-log-runs requires optimization enabled.")
        config = config.model_copy(update={"responses_log_runs": True})
    if adapter and options.tokenizer_policy:
        config = config.model_copy(update={"tokenizer_policy": options.tokenizer_policy})
    if options.routing_mode:
        from contextflux.core.schemas import RoutingMode

        config = config.model_copy(update={"routing_mode": RoutingMode(options.routing_mode)})
    independent = bool(adapter and options.independent_task)
    if evidence and not adapter.subscription:
        root.error("Subscription comparison evidence cannot be used for API-key sessions.")
    if (
        adapter
        and options.show_catalog
        and (not adapter.subscription or config.routing_mode != "shadow")
    ):
        root.error("--show-catalog requires subscription authentication and shadow mode.")
    if independent and (config.routing_mode != "shadow" or not independent_exec(native)):
        root.error(
            "--independent-task requires shadow mode and a supported fresh invocation, "
            "e.g. exec --ephemeral --sandbox read-only -m MODEL 'TASK'."
        )
    try:
        from contextflux.proxy import ProxyError, supervise
    except (ImportError, ValueError):
        print("Gateway import failed. Check installation and settings.", file=sys.stderr)
        return 1

    try:
        return asyncio.run(
            supervise(
                config,
                port=0 if adapter else options.port,
                integration=adapter,
                token=token or "",
                arguments=native,
                **({"catalog_only": True} if options.command == "catalog" else {}),
                **({"show_catalog": True} if adapter and options.show_catalog else {}),
                **({"independent_task": True} if independent else {}),
                **({"evidence": evidence} if evidence else {}),
                **({"preferences": preferences} if preferences else {}),
                **(
                    {"diagnostics_file": options.diagnostics_file}
                    if is_claude and options.diagnostics_file
                    else {}
                ),
            )
        )
    except (ProxyError, claude.ClaudeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except OSError:
        print(
            "Cannot launch the local proxy or native CLI. Check executable permissions.",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
