"""Offline policy checks. Keep supplied aggregates separate from synthetic paired trials."""

import json
import time
from typing import get_args

from contextflux.evaluation.comparison import Plan
from contextflux.evaluation.evidence import Sample, Snapshot
from contextflux.evaluation.workload import VERSION
from contextflux.routing.complexity import Task
from contextflux.routing.empirical import EvidencePolicy, reduction
from contextflux.routing.policies import Objective
from contextflux.routing.registry import Experiment, ModelMetadata, ModelRegistry
from contextflux.routing.selection import recommend


def observed():
    """Only the six-task aggregate supplied by the developer is available."""
    common = dict(
        source="subscription",
        workload=VERSION,
        effort="medium",
        category="all",
        trials=6,
        correct=6,
        failures=0,
    )
    astra = Experiment(**common, input_tokens=116394, output_tokens=93, mean_latency_ms=12900)
    sol = Experiment(**common, input_tokens=157800, output_tokens=190, mean_latency_ms=12020)
    catalog = ModelRegistry(
        ModelMetadata(model_id=m, provider="openai", inventory_only=True)
        for m in ("gpt-6.3-astra", "gpt-6.2-sol")
    )
    decision = recommend("gpt-6.3-astra", Task("Extract number: 17", 10), catalog)
    return {
        "astra_input_reduction_vs_sol": 1 - astra.input_tokens / sol.input_tokens,
        "astra_total_reduction_vs_sol": reduction(sol, astra, "token-efficiency"),
        "sol_latency_reduction_vs_astra": reduction(astra, sol, "latency"),
        "accuracy_gain": (sol.correct - astra.correct) / astra.trials,
        "budget_units": None,
        "inventory_guard": decision.reason,
        "pairs_per_category": 1,
        "trial_rows_available": False,
    }


def scripted(case: str) -> Snapshot:
    """Synthetic native-shaped data constructed in memory only for deterministic tests."""
    plan = Plan("mock-requested", ("mock-alternative",), 6 if case == "small" else 24, "medium")
    trials = []
    for model, task in plan.schedule():
        alt = model != plan.baseline
        latency = 80 if alt else 100
        if case == "unstable" and alt and task.key == "extraction-2":
            latency = 110
        failed = case == "failure" and not alt and task.key == "reasoning-4"
        correct = not ((case == "regression" and alt) or (case == "better" and not alt))
        trials.append(
            Sample(
                model=model,
                task=task.key,
                category=task.category,
                failure="failed" if failed else None,
                correct=None if failed else correct,
                latency_ms=latency,
                input_tokens=None
                if case == "missing" and alt
                else (800 if case == "efficient" and alt else 1000),
                output_tokens=10,
                cached_input_tokens=None,
                codex_rollout_budget_units=None,
                model_confirmed=True,
                upstream_calls=1,
                tool_calls=0,
            )
        )
    return Snapshot(
        version="contextflux-evidence-v1",
        source="subscription",
        workload=VERSION,
        measured_at=int(time.time()),
        baseline=plan.baseline,
        candidates=plan.candidates,
        tasks_per_model=plan.tasks,
        effort=plan.effort,
        trials=tuple(trials),
    )


def run():
    outcomes = {}
    for case in (
        "small",
        "tie",
        "efficient",
        "unstable",
        "missing",
        "regression",
        "better",
        "failure",
        "inventory",
        "incompatible",
        "stateful",
    ):
        snapshot = scripted(case)
        required = frozenset({"text", "responses", "effort:medium"})
        task = Task("Extract number: 17", 10, required=required, stateful=case == "stateful")
        catalog = ModelRegistry(
            ModelMetadata(
                model_id=model,
                provider="openai",
                context_window=32000,
                capabilities=required if case != "incompatible" or not i else {"text"},
                tier="standard" if i else "advanced",
                inventory_only=case == "inventory",
            )
            for i, model in enumerate((snapshot.baseline, *snapshot.candidates))
        )
        outcomes[case] = {
            objective: recommend(
                snapshot.baseline, task, catalog, evidence=EvidencePolicy(snapshot, objective)
            ).reason
            for objective in get_args(Objective)
        }
    return {
        "supplied_aggregates": observed(),
        "synthetic_policy_checks": outcomes,
        "switching_enabled": False,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
