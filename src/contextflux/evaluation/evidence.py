"""Opt-in, bounded numerical projections of independent subscription comparisons."""

import os
import time
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from contextflux.evaluation.comparison import MAX_CALLS, Plan, Result, report, summarize
from contextflux.evaluation.workload import CATEGORIES, VERSION
from contextflux.providers.base import decode, encode
from contextflux.routing.registry import ModelRegistry

MAX_BYTES = 2 * 1024 * 1024
MAX_AGE = 30 * 86400


class _Strict(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class Sample(_Strict):
    """Never retain subprocess output, failure text, account data or capability claims."""

    model: str
    task: str
    category: str
    failure: Literal["failed"] | None
    correct: bool | None
    model_confirmed: bool
    upstream_calls: int = Field(ge=0, le=MAX_CALLS)
    latency_ms: float = Field(gt=0, le=600_000)
    input_tokens: int | None = Field(ge=1, le=10**9)
    cached_input_tokens: int | None = Field(ge=0, le=10**9)
    output_tokens: int | None = Field(ge=0, le=10**9)
    tool_calls: int | None = Field(ge=0, le=100_000)
    codex_rollout_budget_units: float | None = Field(ge=0, le=10**12)

    @model_validator(mode="after")
    def consistent(self):
        if (self.correct is None) != (self.failure is not None):
            raise ValueError("Inconsistent outcome")
        if not self.failure and (not self.upstream_calls or self.tool_calls is None):
            raise ValueError("Unverified trial")
        if not self.upstream_calls and (
            self.model_confirmed or self.input_tokens is not None or self.output_tokens is not None
        ):
            raise ValueError("Inconsistent transport")
        if self.cached_input_tokens is not None and (
            self.input_tokens is None or self.cached_input_tokens > self.input_tokens
        ):
            raise ValueError("Invalid usage")
        return self


class Snapshot(_Strict):
    """One comparison only. Replays and overlapping workloads cannot inflate sample size."""

    version: Literal["contextflux-evidence-v1"]
    source: Literal["subscription"]
    workload: str
    measured_at: int = Field(gt=0)
    baseline: str
    candidates: tuple[str, ...]
    tasks_per_model: int
    effort: str
    trials: tuple[Sample, ...]

    @model_validator(mode="after")
    def validate_schedule(self):
        if self.workload != VERSION or self.measured_at > time.time():
            raise ValueError("Invalid workload or date")
        plan = Plan(self.baseline, self.candidates, self.tasks_per_model, self.effort)
        schedule = list(plan.schedule())
        if not self.trials or len(self.trials) > len(schedule):
            raise ValueError("Unexpected number of measurements")
        for i, row in enumerate(self.trials):
            model, case = schedule[i]
            if (row.model, row.task, row.category) != (model, case.key, case.category):
                raise ValueError("Unexpected pairing")
            if row.failure and i != len(self.trials) - 1:
                raise ValueError("Unexpected trials after failure")
        if len(self.trials) != len(schedule) and not self.trials[-1].failure:
            raise ValueError("Incomplete comparison")
        return self

    def registry(self, catalog: ModelRegistry) -> ModelRegistry:
        """Project measurements onto a separate view of existing authenticated profiles."""
        view = ModelRegistry()
        for model in catalog:
            if model.provider != "openai" or model.model_id not in (
                self.baseline,
                *self.candidates,
            ):
                continue
            view.register_profile(
                catalog.profile(model.model_id).model_copy(update={"experiments": ()})
            )
            for category in CATEGORIES:
                rows = [
                    r for r in self.trials if r.model == model.model_id and r.category == category
                ]
                if rows:
                    view.record(model.model_id, summarize(rows, self.effort, self.source, category))
        return view

    def overview(self):
        return {
            "workload": self.workload,
            "source": self.source,
            "measured_at": self.measured_at,
            "expired": time.time() - self.measured_at > MAX_AGE,
            "effort": self.effort,
            "switching_enabled": False,
            "models": {
                model: {
                    category: summarize(rows, self.effort, self.source, category).model_dump()
                    for category in (*CATEGORIES, "all")
                    if (
                        rows := [
                            r
                            for r in self.trials
                            if r.model == model and category in (r.category, "all")
                        ]
                    )
                }
                for model in (self.baseline, *self.candidates)
            },
        }


def _read(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected regular file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Oversized file")
    data = decode(raw)
    if not isinstance(data, dict):
        raise ValueError("Invalid document")
    return data


def _validated(data: dict) -> Snapshot:
    # JSON arrays become immutable tuples. Strict Python validation rejects coerced scalars.
    for key in ("candidates", "trials"):
        if not isinstance(data.get(key), list):
            raise ValueError("Invalid collection")
        data[key] = tuple(data[key])
    return Snapshot.model_validate(data)


def load_snapshot(path: Path) -> Snapshot:
    return _validated(_read(path))


def import_report(path: Path, *, measured_on: str | None = None) -> Snapshot:
    """Recompute the schedule, numerical summaries and pair comparisons from trial rows."""
    raw = _read(path)
    stamp = raw.get("measured_at")
    if measured_on is not None:
        if "measured_at" in raw:
            raise ValueError("Cannot override report date")
        stamp = (date.fromisoformat(measured_on) - date(1970, 1, 1)).days * 86400
    if not isinstance(raw.get("trials"), list) or len(raw["trials"]) > 96:
        raise ValueError("Invalid trial count")
    trials = []
    for item in raw["trials"]:
        if not isinstance(item, dict):
            raise ValueError("Invalid trial")
        row = {k: item[k] for k in Sample.model_fields}
        if row["failure"] is not None:
            if not isinstance(row["failure"], str) or not row["failure"]:
                raise ValueError("Invalid failure")
            row["failure"] = "failed"
        else:
            native = item.get("native")
            if not isinstance(native, dict) or (
                type(native.get("exit_code")) is not int
                or native["exit_code"] != 0
                or native.get("terminated_by_harness") is not False
                or native.get("terminal_event") != "turn.completed"
                or native.get("answer_status") != "extracted"
                or native["failure_stage"] is not None
                or not isinstance(native.get("event_counts"), dict)
                or native["event_counts"].get("turn.completed") != 1
                or native["event_counts"].get("error")
                or native["event_counts"].get("turn.failed")
            ):
                raise ValueError("Unverified completion")
        trials.append(row)
    snapshot = _validated(
        {
            "version": "contextflux-evidence-v1",
            "measured_at": stamp,
            "trials": trials,
            **{
                k: raw[k]
                for k in (
                    "source",
                    "workload",
                    "baseline",
                    "candidates",
                    "tasks_per_model",
                    "effort",
                )
            },
        }
    )
    plan = Plan(
        snapshot.baseline,
        snapshot.candidates,
        snapshot.tasks_per_model,
        snapshot.effort,
        raw["max_request_bytes"],
    )
    results = [
        Result(**(r.model_dump() | {"failure": item["failure"]}))
        for r, item in zip(snapshot.trials, raw["trials"], strict=True)
    ]
    expected = report(plan, results, ModelRegistry(), snapshot.source)
    # Exclude untrusted profile claims. No capabilities are imported from disk.
    if not isinstance(raw.get("models"), dict):
        raise ValueError("Invalid model summaries")
    for summary in raw["models"].values():
        if not isinstance(summary, dict):
            raise ValueError("Invalid model summary")
        summary["profile"] = None
    for key, value in expected.items():
        if key != "trials" and raw[key] != decode(encode(value)):
            raise ValueError("Inconsistent report")
    return snapshot


def save_snapshot(snapshot: Snapshot, path: Path) -> None:
    """Publish a complete, owner-only file without overwriting existing evidence."""
    with NamedTemporaryFile(dir=path.parent, mode="wb") as stream:
        stream.write(snapshot.model_dump_json().encode())
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)
