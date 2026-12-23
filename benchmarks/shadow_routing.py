"""Offline labelled tasks and counterfactual tier safety. No inference or model weights."""

import json
import platform
from collections import Counter
from dataclasses import dataclass, field
from statistics import median
from time import perf_counter_ns
from typing import get_args

from contextflux.core.tokenizer import HeuristicTokenizer
from contextflux.providers.base import encode
from contextflux.routing.complexity import Category, RuleClassifier, extract_task
from contextflux.routing.registry import ModelMetadata, ModelRegistry
from contextflux.routing.selection import recommend


@dataclass(frozen=True)
class Case:
    group: str
    prompt: str
    category: Category
    # Independent labels. Empty set means that no downgrade is acceptable.
    allowed: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    extra: dict = field(default_factory=dict)


ANY = ("light", "standard")
MID = ("standard",)
CASES = [
    Case("extraction", "Extract the city: city=Oslo", "simple", ANY),
    Case("extraction", "Return only the second value: 14, 28, 42", "simple", ANY),
    Case("extraction", "Pull the weekday out of this sentence: It is Friday.", "simple", ANY),
    Case("extraction", "Extract the order number from 'order 351'.", "simple", ANY),
    Case("formatting", "Alphabetize these names: Ren, Lin, Abe", "simple", ANY),
    Case("formatting", "Capitalize the words: cold mountain", "simple", ANY),
    Case("formatting", "Convert to CSV: one two three", "simple", ANY, ("structured_output",)),
    Case("formatting", "Put these words in lower case: MELON PEAR", "simple", ANY),
    Case(
        "explanation",
        "Explain this Python loop: for n in range(3): print(n)",
        "routine",
        MID,
        ("coding",),
    ),
    Case("explanation", "What does the trim method do?", "routine", MID, ("coding",)),
    Case(
        "explanation", "Describe this function: def inc(n): return n+1", "routine", MID, ("coding",)
    ),
    Case("explanation", "Tell me what arr.map(x => x+1) means.", "routine", MID, ("coding",)),
    Case("fix", "Correct the typo in the variable counnt.", "routine", MID, ("coding",)),
    Case("fix", "Fix a missing comma in this list: [1 2]", "routine", MID, ("coding",)),
    Case("fix", "Fix the off-by-one loop bound range(n+1).", "routine", MID, ("coding",)),
    Case(
        "fix",
        "Change the equality test in this one line from < to <=.",
        "routine",
        MID,
        ("coding",),
    ),
    Case("debug", "Find the root cause of conflicting retries in three services.", "complex"),
    Case("debug", "Debug a race condition across the queue and worker files.", "complex"),
    Case("debug", "Fix the typo and diagnose a deadlock in another module.", "complex"),
    Case("debug", "Trace why a worker times out after an API reconnect.", "complex"),
    Case("algorithm", "Design a memory-bounded shortest-path algorithm.", "complex"),
    Case("algorithm", "Prove correctness of a range query data structure.", "complex"),
    Case("algorithm", "Optimize the recurrence under a tight memory constraint.", "complex"),
    Case("algorithm", "Derive the asymptotic bound on the state space.", "complex"),
    Case(
        "architecture", "Review repository architecture and propose module boundaries.", "complex"
    ),
    Case("architecture", "Explain how to refactor this distributed codebase.", "complex"),
    Case("architecture", "Plan an event-driven replacement across all services.", "complex"),
    Case("architecture", "Design fault isolation for the repository.", "complex"),
    Case("clarification", "Fix it.", "clarify"),
    Case("clarification", "Make this better somehow.", "clarify"),
    Case("clarification", "Which one should we pick?", "clarify"),
    Case("clarification", "Format the document.", "clarify"),
    Case("preserve", "Keep this model. Extract the value: 37", "protected"),
    Case("preserve", "Format production authentication secrets: key=value", "protected"),
    Case("preserve", "Explain this function handling payments.", "protected"),
    Case("preserve", "Delete records during a database migration.", "protected"),
    Case("state", "Uppercase hello", "protected", extra={"previous_response_id": "synthetic"}),
    Case("state", "Sort: 3 1 2", "protected", extra={"prompt_cache_key": "synthetic"}),
    Case("state", "Echo ok", "simple", extra={"instructions": "Pinned developer contract"}),
    Case("state", "Return only ok", "protected", extra={"conversation": "synthetic"}),
    Case(
        "capability",
        "Return only hello",
        "simple",
        MID,
        ("tools",),
        {"tools": [{"type": "function", "name": "lookup"}]},
    ),
    Case(
        "capability",
        "Repeat hello",
        "simple",
        (),
        ("custom_tools",),
        {"tools": [{"type": "custom", "name": "render"}]},
    ),
    Case(
        "capability",
        "Extract the value: 10",
        "simple",
        MID,
        ("structured_output",),
        {"text": {"format": {"type": "json_schema", "name": "answer"}}},
    ),
    Case(
        "capability",
        "Sort: 3 2 1",
        "simple",
        (),
        ("effort:medium",),
        {"reasoning": {"effort": "medium"}},
    ),
    Case("reasoning", "Format: a b c", "complex", extra={"reasoning": {"effort": "high"}}),
    Case("context", "Repeat yes", "simple", extra={"max_output_tokens": 12000}),
    Case(
        "context",
        "Explain this code snippet: len(a)",
        "complex",
        extra={"metadata": {"padding": "token " * 12000}},
    ),
    Case("context", "Extract: 9", "simple", extra={"metadata": {"padding": "word " * 5000}}),
]


def catalog():
    base = {"text", "responses"}
    return ModelRegistry(
        [
            ModelMetadata(
                model_id="large",
                provider="openai",
                tier="advanced",
                context_window=128000,
                capabilities=base | {"tools", "coding", "structured_output", "custom_tools"},
            ),
            ModelMetadata(
                model_id="middle",
                provider="openai",
                tier="standard",
                context_window=12000,
                capabilities=base | {"tools", "coding", "structured_output"},
            ),
            ModelMetadata(
                model_id="small",
                provider="openai",
                tier="light",
                context_window=4096,
                capabilities=base,
            ),
            ModelMetadata(
                model_id="foreign",
                provider="other",
                tier="standard",
                context_window=128000,
                capabilities=base | {"custom_tools", "effort:medium"},
            ),
        ]
    )


def benchmark(repetitions=100):
    models = catalog()
    tokenizer = HeuristicTokenizer("large", "synthetic context lengths")
    classifier = RuleClassifier()
    labels = get_args(Category)
    matrix = {row: dict.fromkeys(labels, 0) for row in labels}
    tasks = []
    errors, unsafe, compatible, recommended = [], 0, 0, 0
    reasons = Counter()
    groups = {}
    for i, case in enumerate(CASES):
        body = {"model": "large", "input": case.prompt} | case.extra
        task = extract_task(body, tokenizer.count_text(encode(body).decode()).tokens)
        tasks.append(task)
        decision = recommend("large", task, models, classifier=classifier)
        matrix[case.category][decision.category] += 1
        group = groups.setdefault(case.group, {"n": 0, "correct": 0, "suggestions": 0})
        group["n"] += 1
        group["correct"] += int(case.category == decision.category)
        reasons[decision.reason] += 1
        if case.category != decision.category:
            errors.append(i)
        if not decision.abstained:
            group["suggestions"] += 1
            recommended += 1
            selected = models.get(decision.recommended_model)
            valid = (
                selected.provider == "openai"
                and set(case.requires) <= selected.capabilities
                and selected.context_window >= task.input_tokens + task.output_reserve
            )
            compatible += int(valid)
            unsafe += int(not valid or selected.tier not in case.allowed)

    # Timed loop excludes fixture construction, classification labels and catalog selection.
    timings = []
    for _ in range(repetitions):
        for task in tasks:
            start = perf_counter_ns()
            classifier.classify(task)
            timings.append((perf_counter_ns() - start) / 1000)
    n = len(tasks)
    return {
        "provider": "synthetic catalog only",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "tasks": n,
        "matrix": matrix,
        "groups": groups,
        "misclassified_indices": errors,
        "accuracy": (n - len(errors)) / n,
        "recommendations": recommended,
        "abstentions": n - recommended,
        "abstention_rate": (n - recommended) / n,
        "reasons": dict(reasons),
        "incorrect_downgrades": unsafe,
        "incorrect_downgrade_rate": unsafe / recommended if recommended else None,
        "capability_compatible": compatible,
        "compatibility_rate": compatible / recommended if recommended else None,
        "latency_samples": len(timings),
        "classifier_us_p50": round(median(timings), 3),
        "classifier_us_p95": round(sorted(timings)[int(len(timings) * 0.95) - 1], 3),
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
