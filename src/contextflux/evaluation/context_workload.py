"""Synthetic, versioned Codex context workloads with content-free report keys."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

VERSION = "codex-context-v4"
EXTRACTION_SWEEP_RECORDS = (32, 64, 96, 128, 256)
EXTRACTION_RECORDS = 64
EXTRACTION_STRESS_RECORDS = 256
EXTRACTION_PATH = "data/records.json"
EXTRACTION_COMMAND = (
    "python3 -B -c 'from pathlib import Path; "
    'print(chr(96)*3 + "json"); '
    f'print(Path("{EXTRACTION_PATH}").read_text(encoding="utf-8"), end=""); '
    "print(chr(96)*3)'"
)
EXTRACTION_OPEN = "```json\n"
EXTRACTION_CLOSE = "```\n"
EXEC_RESULT_HEADER = "Wall time: 0.0100 seconds\nProcess exited with code 0\nOutput:\n"
CATEGORIES = (
    "json_extraction",
    "terminal_logs",
    "repository_exploration",
    "bug_fixing",
    "code_explanation",
    "repeated_tool_outputs",
    "refactoring",
    "multi_turn_debugging",
)


@dataclass(frozen=True, slots=True)
class ToolOutput:
    """One synthetic native function result used only in the in-memory workload."""

    name: str
    output: str = field(repr=False)
    arguments: str = "{}"


@dataclass(frozen=True, slots=True)
class ContextCase:
    """A synthetic repository, task and deterministic answer oracle."""

    key: str
    category: str
    prompt: str = field(repr=False)
    expected: str = field(repr=False)
    snapshot: tuple[tuple[str, str], ...] = field(repr=False)
    turns: tuple[tuple[ToolOutput, ...], ...] = field(repr=False)
    cache_read_fraction: float = 0.0
    expected_stdout_bytes: int | None = None

    def correct(self, answer: str) -> bool:
        """Grade an exact, whitespace-trimmed answer without retaining it."""
        return answer.strip() == self.expected

    def bodies(self, model: str, effort: str) -> tuple[dict, ...]:
        """Build native Responses requests with cumulative, realistic tool history."""
        items: list[dict] = [
            {
                "type": "message",
                "role": "developer",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Inspect only this synthetic repository. Do not access outside it.",
                    }
                ],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": self.prompt}],
            },
        ]
        bodies = []
        for turn_index, outputs in enumerate(self.turns):
            if turn_index and self.turns[turn_index - 1]:
                items.extend(
                    [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": "I will inspect the next result."}
                            ],
                        },
                        {
                            "type": "message",
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_text",
                                    "text": "Continue using the previous evidence.",
                                }
                            ],
                        },
                    ]
                )
            for output_index, result in enumerate(outputs):
                call_id = f"fixture-{turn_index}-{output_index}"
                items.extend(
                    [
                        {
                            "type": "function_call",
                            "name": result.name,
                            "call_id": call_id,
                            "arguments": result.arguments,
                            "status": "completed",
                        },
                        {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": result.output,
                        },
                    ]
                )
            bodies.append(
                {
                    "model": model,
                    "stream": True,
                    "store": False,
                    "reasoning": {"effort": effort},
                    "instructions": "Keep repository evidence intact and answer the task exactly.",
                    "tools": [
                        {
                            "type": "function",
                            "name": name,
                            "description": "Read evidence from the synthetic benchmark repository.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "cmd": {"type": "string"},
                                    "max_output_tokens": {"type": "integer"},
                                }
                                if name == "exec_command"
                                else {},
                            },
                        }
                        for name in dict.fromkeys(
                            result.name for turn in self.turns for result in turn
                        )
                    ],
                    "input": list(items),
                }
            )
        return tuple(bodies)


def extraction_case(records: int = EXTRACTION_RECORDS) -> ContextCase:
    """Build the same synthetic extraction task at a controlled output size."""
    if records not in EXTRACTION_SWEEP_RECORDS:
        raise ValueError("Unsupported extraction fixture size")
    target = min(42, records - 1)
    extraction_json = (
        json.dumps(
            [
                {
                    "id": f"record-{i:03}",
                    "count": 17 if i == target else 100 + (i * 13) % 997,
                    "region": ("north", "south", "west")[i % 3],
                    "active": i % 4 != 0,
                }
                for i in range(records)
            ],
            indent=4,
        )
        + "\n"
    )
    stdout = EXTRACTION_OPEN + extraction_json + EXTRACTION_CLOSE
    return ContextCase(
        "json-extraction-1",
        "json_extraction",
        "Run this one shell command as written in the current directory:\n"
        f"{EXTRACTION_COMMAND}\n"
        "Set max_output_tokens to 16000 if the tool supports it. "
        "Use the returned JSON to find the record whose count is 17. "
        "Return only its id. No other commands or file reads are needed.",
        f"record-{target:03}",
        ((EXTRACTION_PATH, extraction_json),),
        (
            (),
            (
                ToolOutput(
                    "exec_command",
                    EXEC_RESULT_HEADER + stdout,
                    json.dumps({"cmd": EXTRACTION_COMMAND, "max_output_tokens": 16000}),
                ),
            ),
        ),
        expected_stdout_bytes=len(stdout.encode("utf-8")),
    )


def workload() -> tuple[ContextCase, ...]:
    """Return the fixed eight-case workload. No randomness or host files are read."""
    records = [{"id": f"record-{i:03}", "active": i % 4 != 0, "severity": i % 3} for i in range(96)]
    repeated_json = json.dumps({"records": records}, indent=2)
    repeated_turns = (
        (ToolOutput("list_records", repeated_json),),
        (ToolOutput("list_records", repeated_json),),
    )
    debug_first = (
        "FAILED test_cache.py::test_model_partition\n"
        "AssertionError: expected separate entries for model alpha and model beta\n"
        "cache hit for model=beta key=2f4c\n"
    )
    debug_second = json.dumps(
        {"model_a": "alpha", "model_b": "beta", "same_key": True, "expected": False}, indent=2
    )
    return (
        extraction_case(),
        ContextCase(
            "terminal-logs-1",
            "terminal_logs",
            "Analyze the test log and return the number of distinct failing tests only.",
            "3",
            (("logs/test-run.log", "synthetic test log"),),
            (
                (
                    ToolOutput(
                        "run_tests",
                        "".join(
                            f"2026-03-01T12:{i // 60:02}:{i % 60:02}Z INFO case={i} passed\n"
                            for i in range(120)
                        )
                        + "FAILED test_a\nFAILED test_b\nFAILED test_c\n",
                    ),
                ),
            ),
        ),
        ContextCase(
            "repository-exploration-1",
            "repository_exploration",
            "Find the module that implements the prefix digest. Return its path only.",
            "src/cache/prefix.py",
            (("src/cache/prefix.py", "def digest(thread, model): ..."),),
            (
                (
                    ToolOutput(
                        "search_files",
                        "src/cache/prefix.py:18: def digest(thread, model):\n"
                        "src/cache/prefix.py:19:     return hash((thread, model))\n"
                        "tests/test_prefix.py:4: def test_digest():\n",
                    ),
                ),
            ),
        ),
        ContextCase(
            "bug-fixing-1",
            "bug_fixing",
            "Inspect the source and failing test. Return the corrected indexing expression only.",
            "rows[index] if index is not None else None",
            (
                (
                    "src/lookup.py",
                    "def lookup(rows, index):\n    if index:\n        return rows[index]\n",
                ),
                ("tests/test_lookup.py", "assert lookup(rows, 0) == rows[0]\n"),
            ),
            (
                (
                    ToolOutput(
                        "read_source",
                        "def lookup(rows, index):\n    if index:\n        return rows[index]\n",
                    ),
                    ToolOutput("test_failure", "Index 0 is valid, but lookup returned None."),
                ),
            ),
        ),
        ContextCase(
            "code-explanation-1",
            "code_explanation",
            "Explain why this function retains values between calls. Return one short sentence.",
            "The mutable default list is created once when the function is defined.",
            (("src/queue.py", "def enqueue(item, pending=[]):\n    pending.append(item)\n"),),
            (
                (
                    ToolOutput(
                        "read_source",
                        "def enqueue(item, pending=[]):\n    pending.append(item)\n",
                    ),
                ),
            ),
        ),
        ContextCase(
            "repeated-tool-outputs-1",
            "repeated_tool_outputs",
            "Count the records with active=true. Return the integer only.",
            str(sum(row["active"] for row in records)),
            (("data/repeated.json", repeated_json),),
            repeated_turns,
            cache_read_fraction=0.4,
        ),
        ContextCase(
            "refactoring-1",
            "refactoring",
            "From the source and JSON result, return a pure list-comprehension expression "
            "that selects active records.",
            "[row for row in rows if row['active']]",
            (
                (
                    "src/records.py",
                    "def active_rows(rows):\n    result = []\n    for row in rows: ...\n",
                ),
                ("data/records.json", repeated_json),
            ),
            (
                (
                    ToolOutput(
                        "read_source",
                        "def active_rows(rows):\n    result = []\n    for row in rows: ...\n",
                    ),
                    ToolOutput("read_json", repeated_json),
                ),
            ),
        ),
        ContextCase(
            "multi-turn-debugging-1",
            "multi_turn_debugging",
            "Debug the model-partitioned cache failure using both tool results. "
            "Return the root cause only.",
            "The cache key omits the model identifier.",
            (
                ("tests/test_cache.py", "def test_model_partition(): ...\n"),
                ("src/cache.py", "def key(thread): return hash(thread)\n"),
            ),
            (
                (ToolOutput("run_tests", debug_first),),
                (ToolOutput("inspect_cache", debug_second),),
            ),
            cache_read_fraction=0.4,
        ),
    )
