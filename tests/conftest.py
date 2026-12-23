"""Shared offline fixtures for scoped compression with byte-level BPE."""

import pytest

from contextflux.core.tokenizer import TiktokenTokenizer
from contextflux.retrieval.schemas import ContextScope


@pytest.fixture(autouse=True)
def isolated_preferences(monkeypatch, tmp_path):
    # Never read or change the developer's saved wrapper preferences.
    monkeypatch.setattr(
        "contextflux.preferences.location", lambda: tmp_path / ".contextflux" / "config.toml"
    )


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def paired_report():
    """Generate native-shaped synthetic JSON with coherent derived summaries."""
    import time

    from contextflux.evaluation.comparison import NativeDiagnostics, Plan, Result, report
    from contextflux.routing.registry import ModelRegistry

    def build(*, tasks=24, alter=None, candidates=("private-target",)):
        plan = Plan("large", candidates, tasks, "medium")
        rows = []
        for model, case in plan.schedule():
            candidate = model != plan.baseline
            row = Result(
                model=model,
                task=case.key,
                category=case.category,
                failure=None,
                correct=True,
                latency_ms=80 if candidate else 100,
                tool_calls=0,
                upstream_calls=1,
                input_tokens=700 if candidate else 1000,
                output_tokens=10,
                cached_input_tokens=500,
                codex_rollout_budget_units=None,
                model_confirmed=True,
                native=NativeDiagnostics(
                    exit_code=0,
                    terminal_event="turn.completed",
                    answer_status="extracted",
                    event_counts={"turn.completed": 1, "item.completed": 1},
                    item_counts={"agent_message": 1},
                ),
            )
            row = alter(row) if alter else row
            rows.append(row)
            if row.failure:
                break
        return {
            **report(plan, rows, ModelRegistry(), "subscription"),
            "measured_at": int(time.time()),
        }

    return build


@pytest.fixture
def scope() -> ContextScope:
    return ContextScope(tenant_id="tenant-example", conversation_id="chat-example")


@pytest.fixture
def byte_tokenizer() -> TiktokenTokenizer:
    tiktoken = pytest.importorskip("tiktoken")
    encoding = tiktoken.Encoding(
        name="fixture",
        pat_str=r"(?s).",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={},
    )
    return TiktokenTokenizer("synthetic", encoding)
