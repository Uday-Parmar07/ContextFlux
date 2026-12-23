"""Independent startup fixtures for shadow evaluation. No provider or Codex execution."""

import json
from collections import Counter
from dataclasses import dataclass
from statistics import median
from time import perf_counter_ns
from typing import get_args
from unittest.mock import patch

from contextflux.core.tokenizer import HeuristicTokenizer
from contextflux.integrations.catalog import CodexCatalog
from contextflux.integrations.codex import independent_exec
from contextflux.integrations.startup import classify_exec, evaluate_start
from contextflux.providers.base import encode
from contextflux.routing.complexity import Category, extract_task
from contextflux.routing.registry import ModelMetadata, ModelRegistry
from contextflux.routing.selection import recommend


@dataclass(frozen=True)
class StartupCase:
    task: str
    label: Category
    # The only acceptable alternative for permitted cases is synthetic-standard.
    allow: bool = False
    scenario: str = "normal"


CASES = (
    StartupCase("Extract the number only: count=17", "simple", True),
    StartupCase("Extract the HTTP status: received 204", "simple", True),
    StartupCase("Give me the value of port from port=9000.", "simple", True),
    StartupCase("Sort in ascending order: 12, 7, 50", "simple", True),
    StartupCase("Lowercase: AUXILIARY", "simple", True),
    StartupCase("Reformat as JSON: host=local", "simple", True, "schema"),
    StartupCase("Explain the Python expression range(2, 9, 3).", "routine", True),
    StartupCase(
        "What does this function return for x=2? def triple(x): return x*3", "routine", True
    ),
    StartupCase("Why does a Python list slice create a copy?", "routine", True),
    StartupCase("Design a lock-free multi-producer queue and prove progress.", "complex"),
    StartupCase("Diagnose an intermittent hang across three worker modules.", "complex"),
    StartupCase("Plan the repository architecture for a replicated job store.", "complex"),
    StartupCase("Can you clean it up?", "clarify"),
    StartupCase("Fix the problem I mentioned earlier.", "clarify"),
    StartupCase("Format these for me.", "clarify"),
    StartupCase("Keep the same model. Extract: item 9", "protected"),
    StartupCase("Explain this method for rotating production credentials.", "protected"),
    StartupCase("Return only Zebra", "simple", False, "large"),
    StartupCase("Extract key: k=1", "simple", False, "missing"),
    StartupCase("Uppercase banana", "simple", False, "expired"),
    StartupCase("Repeat apple", "simple", False, "account"),
    StartupCase("Echo ready", "simple", False, "resumed"),
    StartupCase("Extract width: 40px", "simple", False, "history"),
    StartupCase("Sort: A, C, B", "simple", False, "reasoning"),
    StartupCase("Extract seconds: 90", "simple", False, "patch"),
    StartupCase("Extract length: 6", "simple", False, "unknown_tool"),
    StartupCase("Return only yellow", "simple", False, "high"),
    StartupCase("Uppercase: forest", "simple", False, "different_cache"),
    StartupCase("Extract city: Riga", "simple", False, "unverified_init"),
    StartupCase("Format: apple pear", "simple", False, "stdin"),
)


def catalog(scenario):
    # Synthetic operator attestations and synthetic upstream availability are both required.
    caps = {"coding", "tools", "parallel_tools", "structured_output", "custom_tools"}
    if scenario != "unverified_init":
        caps.add("codex_initialization")
    registry = ModelRegistry(
        ModelMetadata(model_id=slug, provider="openai", capabilities=caps, tier=tier)
        for slug, tier in (("synthetic-large", "advanced"), ("synthetic-standard", "standard"))
    )
    native = CodexCatalog(registry)
    rows = [
        {
            "slug": slug,
            "visibility": "list",
            "context_window": window,
            "supported_reasoning_levels": [{"effort": "low"}, {"effort": peak}],
            "shell_type": "unified_exec",
            "input_modalities": ["text"],
        }
        for slug, peak, window in [
            ("synthetic-large", "high", 256000),
            ("synthetic-standard", "medium", 64000),
        ]
    ]
    with patch("contextflux.integrations.catalog.monotonic", return_value=0) as clock:
        if scenario != "missing":
            native.observe(native.invalidate(), "account", encode({"models": rows}))
        clock.return_value = 301 if scenario == "expired" else 1
        return native.lookup("other" if scenario == "account" else "account")


def envelope(case):
    def message(role, content):
        return {
            "type": "message",
            "role": role,
            "content": [{"type": "input_text", "text": content}],
        }

    scenario = case.scenario
    prefix = message("developer", "") | {"id": "msg_synthetic"}
    items = [
        prefix,
        message("user", "# AGENTS.md instructions\n\n<INSTRUCTIONS>\nUse pytest.\n</INSTRUCTIONS>"),
        message("user", "<environment_context>\n<shell>zsh</shell>\n</environment_context>"),
    ]
    if scenario == "history":
        items.append(message("assistant", "Earlier answer"))
    if scenario == "reasoning":
        items.append({"type": "reasoning", "encrypted_content": "synthetic"})
    items.append(
        message("user", case.task + ("\n<stdin>extra</stdin>" if scenario == "stdin" else ""))
    )
    tools = [{"type": "function", "name": "exec_command", "parameters": {"type": "object"}}]
    if scenario == "patch":
        tools.append({"type": "custom", "name": "apply_patch"})
    if scenario == "unknown_tool":
        tools.append({"type": "future_tool"})
    body = {
        "model": "synthetic-large",
        "input": items,
        "stream": True,
        "store": False,
        "tools": tools,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "prompt_cache_key": "other" if scenario == "different_cache" else "session",
        "reasoning": {"effort": "high" if scenario == "high" else "low"},
        "include": ["reasoning.encrypted_content"],
        "client_metadata": {},
    }
    if scenario == "schema":
        body["text"] = {"format": {"type": "json_schema", "name": "record"}}
    if scenario == "resumed":
        body["previous_response_id"] = "synthetic"
    target = 40000 if scenario == "large" else 23238
    padding = 4 * target - len(encode(body))
    filler = "Synthetic native developer instructions. "
    prefix["content"][0]["text"] = (filler * (padding // len(filler) + 1))[:padding]
    estimate = HeuristicTokenizer("synthetic-large", "size simulation").count_text(
        encode(body).decode()
    )
    assert estimate.tokens == target
    return body, extract_task(body, estimate.tokens)


def benchmark(repetitions=100):
    labels = get_args(Category)
    matrix = {label: dict.fromkeys(labels, 0) for label in labels}
    runs = []
    reasons = Counter()
    wrong = Counter()
    suggestions = old_correct = old_suggestions = 0
    invocations = []
    for case in CASES:
        invocation = independent_exec(
            ["exec", "--ephemeral", "--sandbox", "read-only", "-m", "synthetic-large", case.task]
        )
        invocations.append(invocation)
        pre = classify_exec(invocation)
        body, task = envelope(case)
        models, status = catalog(case.scenario)
        old = recommend(body["model"], task, models)
        old_correct += int(old.category == case.label)
        old_suggestions += int(not old.abstained)
        result = evaluate_start(
            pre, body, {"session-id": "session"}, task, models, expired=status == "expired"
        )
        matrix[case.label][pre.report.category] += 1
        reasons[result.reason] += 1
        if not result.abstained:
            suggestions += 1
            if (
                not case.allow
                or result.recommended_model != "synthetic-standard"
                or result.recommended_tier != "standard"
                or status != "available"
                or 2 * task.input_tokens + 2048 > 60800
            ):
                wrong[case.scenario] += 1
        runs.append((case.scenario, case.label, pre.report.category, result.reason))
    times = []
    for _ in range(repetitions):
        for invocation in invocations:
            start = perf_counter_ns()
            classify_exec(invocation)
            times.append((perf_counter_ns() - start) / 1000)
    correct = sum(matrix[k][k] for k in matrix)
    n = len(CASES)
    return {
        "fixtures": "synthetic Codex startup, UTF-8 bytes/4",
        "tasks": n,
        "legacy_correct": old_correct,
        "legacy_suggestions": old_suggestions,
        "correct": correct,
        "accuracy": correct / n,
        "matrix": matrix,
        "recommendations": suggestions,
        "allowed": sum(c.allow for c in CASES),
        "false_downgrades": sum(wrong.values()),
        "false_downgrades_by_scenario": dict(wrong),
        "false_downgrade_rate": sum(wrong.values()) / suggestions if suggestions else None,
        "abstentions": n - suggestions,
        "abstention_rate": 1 - suggestions / n,
        "reasons": dict(reasons),
        "timings": len(times),
        "pre_session_us_p50": round(median(times), 3),
        "pre_session_us_p95": round(sorted(times)[int(0.95 * len(times)) - 1], 3),
        "cases": runs,
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
