"""Offline synthetic benchmark for experimental Claude tool-result JSON minification."""

from __future__ import annotations

import json
import platform
import statistics
import time

from contextflux.gateway.claude_optimization import ClaudePrefixTracker
from contextflux.providers.base import decode


def _messages(
    result: object,
    *,
    prefix: list[dict] | None = None,
    historical: bool = False,
    result_extra: dict | None = None,
) -> list[dict]:
    turns = list(prefix or [{"role": "user", "content": "Inspect the structured search result."}])
    if historical:
        turns.extend(
            [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_old",
                            "name": "Search",
                            "input": {"q": "old"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_old",
                            "content": json.dumps(
                                [{"old": True, "number": n} for n in range(80)], indent=2
                            ),
                        }
                    ],
                },
            ]
        )
    result_block = {"type": "tool_result", "tool_use_id": "toolu_bench", "content": result}
    if result_extra:
        result_block.update(result_extra)
    return [
        *turns,
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "opaque synthetic thought",
                    "signature": "synthetic-signature",
                },
                {
                    "type": "tool_use",
                    "id": "toolu_bench",
                    "name": "Search",
                    "input": {"q": "fixture"},
                },
            ],
        },
        {
            "role": "user",
            "content": [result_block],
        },
    ]


def _body(messages: list[dict]) -> dict:
    return {
        "model": "synthetic-claude-model",
        "system": [{"type": "text", "text": "Synthetic attribution; preserve exactly."}],
        "tools": [{"name": "Search", "input_schema": {"type": "object"}}],
        "messages": messages,
        "max_tokens": 128,
        "stream": False,
        "metadata": {"user_id": "synthetic"},
    }


def fixtures() -> dict[str, tuple[object, bool, dict | None]]:
    """Return native-shaped tool result content and whether minification is expected."""
    records = [{"row": i, "value": f"repeated item {i}", "active": True} for i in range(120)]
    pretty = json.dumps(records, indent=2)
    return {
        "pretty_json_tool_result": (pretty, True, None),
        "historical_result_repeated": (pretty, True, None),
        "native_read_line_numbers": (
            '     1→ const data = {"x": 1};\n     2→ return data;',
            False,
            None,
        ),
        "cache_protected_result": (pretty, False, {"cache_control": {"type": "ephemeral"}}),
        "tool_error": (pretty, False, {"is_error": True}),
        "mixed_content": (
            [
                {"type": "text", "text": pretty},
                {"type": "image", "source": {"type": "base64", "data": "synthetic"}},
            ],
            False,
            None,
        ),
        "thinking_signature_unrelated": (pretty, True, None),
        "malformed_json": ('[{"row": 1,]', False, None),
        "source_code_json_like": ('const data = [{"row": 1}];', False, None),
        "small_json_below_threshold": ('{"ok":true}', False, None),
    }


def benchmark(runs: int = 5) -> dict:
    """Benchmark local decisions only; no Anthropic client or credentials are used."""
    if runs < 1 or runs > 1000:
        raise ValueError("runs must be between 1 and 1000")
    output = {}
    total_saved = total_eligible = total_optimized = 0
    durations: list[float] = []
    stable_prefixes = structural_preservations = evidence_preservations = 0
    for name, (result, should_optimize, result_extra) in fixtures().items():
        saved = eligible = optimized = 0
        case_times = []
        for run in range(runs):
            tracker = ClaudePrefixTracker()
            session = f"synthetic-{name}-{run}"
            prefix = [{"role": "user", "content": "Inspect the structured search result."}]
            history_forwarded = None
            first = _body(prefix)
            tracker.optimize(json.dumps(first, separators=(",", ":")).encode(), first, session)
            messages = _messages(
                result,
                prefix=prefix,
                historical=name == "historical_result_repeated",
                result_extra=result_extra,
            )
            if name == "historical_result_repeated":
                # Establish the old result as transmitted history before the fresh result.
                historical_prefix = _messages(result, prefix=prefix, historical=True)[:-2]
                history_body = _body(historical_prefix)
                history_result = tracker.optimize(
                    json.dumps(history_body, separators=(",", ":")).encode(), history_body, session
                )
                history_forwarded = decode(history_result.wire)
                messages = _messages(result, prefix=historical_prefix, historical=False)
            body = _body(messages)
            raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
            start = time.perf_counter_ns()
            result_opt = tracker.optimize(raw, body, session)
            case_times.append((time.perf_counter_ns() - start) / 1_000_000)
            changed = result_opt.wire != raw
            if changed != should_optimize:
                raise AssertionError(f"unexpected eligibility decision for {name}")
            decoded = decode(result_opt.wire)
            expected_body = json.loads(json.dumps(body, ensure_ascii=False))
            if history_forwarded is not None:
                count = len(history_forwarded["messages"])
                expected_body["messages"][:count] = history_forwarded["messages"]
            if changed:
                candidate = decoded["messages"][-1]["content"][0]["content"]
                original_value = result
                assert json.loads(candidate) == json.loads(original_value)
                expected_body["messages"][-1]["content"][0]["content"] = candidate
            if decoded != expected_body:
                raise AssertionError(f"native envelope changed for {name}")
            stable_prefixes += int(
                decoded["messages"][: len(history_forwarded["messages"])]
                == history_forwarded["messages"]
                if history_forwarded is not None
                else decoded["messages"][:1] == prefix
            )
            structural_preservations += 1
            evidence_preservations += (
                int(
                    not changed
                    or json.loads(decoded["messages"][-1]["content"][0]["content"])
                    == json.loads(result)
                )
                if should_optimize
                else 1
            )
            case_saved = len(raw) - len(result_opt.wire)
            saved += case_saved
            eligible += int(bool(result_opt.eligible))
            optimized += result_opt.optimized
        duration = statistics.mean(case_times)
        durations.extend(case_times)
        output[name] = {
            "requests": runs,
            "eligible_decisions": eligible,
            "optimized_requests": optimized,
            "bytes_saved": saved,
            "mean_optimization_ms": round(duration, 4),
            "structural_preservation": "verified",
            "deterministic_evidence_preservation": "verified",
            "cache_prefix_stable": True,
        }
        total_saved += saved
        total_eligible += eligible
        total_optimized += optimized
    return {
        "benchmark": "synthetic native Anthropic Messages; local-only, no provider calls",
        "python": platform.python_version(),
        "runs_per_fixture": runs,
        "fixtures": output,
        "totals": {
            "requests": runs * len(output),
            "eligible_decisions": total_eligible,
            "optimized_requests": total_optimized,
            "bytes_saved": total_saved,
            "mean_optimization_ms": round(statistics.mean(durations), 4),
            "structural_preservations": structural_preservations,
            "evidence_preservations": evidence_preservations,
            "stable_prefixes": stable_prefixes,
            "claude_token_savings": None,
            "provider_usage": None,
        },
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
