"""Bind one manual trial to authenticated discovery and trusted, content-free metrics."""

import hashlib
import json
import secrets

from contextflux.evaluation.comparison import MAX_CALLS, NativeDiagnostics, Plan, Result
from contextflux.evaluation.workload import Case
from contextflux.integrations.catalog import CodexCatalog
from contextflux.metrics.gateway import GatewayMetrics, RequestSize
from contextflux.metrics.session import SessionStats
from contextflux.providers.base import GatewayError
from contextflux.routing.complexity import extract_task
from contextflux.routing.registry import ModelRegistry


class Batch:
    """Comparison-local profiles. No account identifiers or login material are retained."""

    def __init__(self, plan: Plan):
        self.plan = plan
        self.profiles = ModelRegistry()
        self._key = secrets.token_bytes(32)
        self._scope = None
        self._settings = None

    def consistent_settings(self, body: dict) -> bool:
        """Keep native program and service selections intact and compare only within a run."""
        options = [body.get("access_programs"), body.get("service_tier")]
        digest = hashlib.blake2b(
            json.dumps(options, sort_keys=True).encode(), key=self._key
        ).digest()
        if self._settings is None:
            self._settings = digest
        return self._settings == digest

    def check(self, catalog: CodexCatalog, account: str) -> str | None:
        scope = hashlib.blake2b(account.encode(), key=self._key).digest()
        if self._scope is not None and scope != self._scope:
            return "account_changed"
        current = catalog.for_account(account)
        if not current:
            return "fresh_catalog_required"
        for name in self.plan.models:
            model = current.get(name)
            if not model:
                return "model_unavailable"
            if "effort:" + self.plan.effort not in model.capabilities:
                return "effort_unavailable"
            if self._scope and current.profile(name) != self.profiles.profile(name):
                return "catalog_changed"
        if self._scope is None:
            self._scope = scope
            for name in self.plan.models:
                self.profiles.register_profile(current.profile(name))
        return None


class Trial:
    """Restrict a private strict-mode listener to a single explicit model and task."""

    def __init__(self, batch: Batch, model: str, case: Case):
        if model not in batch.plan.models:
            raise ValueError("Unplanned model")
        self.batch, self.model, self.case = batch, model, case
        self.failure = None
        self.calls = 0
        self.confirmed = 0
        self.request_sizes: list[RequestSize] = []
        self.native: NativeDiagnostics | None = None
        self.stats = SessionStats(auth_mode="subscription")

    def admit(self, catalog: CodexCatalog, account: str, body: dict):
        reason = self.failure or self.batch.check(catalog, account) or self._validate(body)
        if reason:
            self.failure = reason
            raise GatewayError(403, "trial_blocked")
        self.calls += 1

    def _validate(self, body):
        if self.calls >= MAX_CALLS:
            return "trial_limit"
        if self.calls != self.stats.completed_requests:
            return "concurrent_trial"
        if body.get("model") != self.model:
            return "model_mismatch"
        if any(body.get(k) is not None for k in ("previous_response_id", "conversation")):
            return "stateful_request"
        task = extract_task(body, 1)
        if self.calls == 0 and set(task.protections) & {
            "tool_history",
            "assistant_history",
            "item_reference",
            "agent_message",
            "reasoning_item",
            "compaction_item",
            "encrypted_content",
        }:
            return "stateful_request"
        if task.text != self.case.prompt:
            return "task_mismatch"
        reasoning = [body.get("reasoning")]
        items = body.get("input")
        if isinstance(items, list):
            reasoning.extend(
                item.get("reasoning")
                for item in items
                if item.get("type") == "configuration_update"
            )
        if any(x is not None and not isinstance(x, dict) for x in reasoning):
            return "effort_mismatch"
        efforts = [r["effort"] for r in reasoning if r and "effort" in r]
        if not efforts or any(e != self.batch.plan.effort for e in efforts):
            return "effort_mismatch"
        if not self.batch.consistent_settings(body):
            return "settings_changed"
        return None

    def observe(self, metrics: GatewayMetrics):
        if metrics.operation != "responses" or metrics.error == "unauthorized":
            return
        # At most the admitted calls and one terminal rejection. Never retain payloads.
        if metrics.request_size and len(self.request_sizes) < MAX_CALLS + 1:
            self.request_sizes.append(metrics.request_size)
        self.stats.record(metrics)
        if metrics.actual_model:
            if metrics.actual_model != self.model:
                self.failure = "model_mismatch"
            else:
                self.confirmed += 1
        if metrics.outcome != "completed" and not self.failure:
            self.failure = next(iter(self.stats.failures), "provider_failure")

    def finish(self, elapsed, answer, tools, failure=None) -> Result:
        stats = self.stats
        error = self.failure or failure
        if not error and (not self.calls or self.calls != stats.completed_requests):
            error = "unverified_transport"
        if not error and not answer.strip():
            error = "missing_answer"
            if self.native:
                self.native.failure_stage = "answer_extraction"

        def measured(field):
            if self.calls and stats.usage_samples.get(field) == self.calls:
                return getattr(stats.usage, field)
            return None

        inputs = measured("input_tokens")
        cached = measured("cached_input_tokens")
        if inputs is None or stats.cache_samples != self.calls:
            cached = None
        return Result(
            model=self.model,
            task=self.case.key,
            category=self.case.category,
            failure=error,
            correct=None if error else self.case.correct(answer),
            latency_ms=round(elapsed, 3),
            tool_calls=tools,
            upstream_calls=self.calls,
            input_tokens=inputs,
            cached_input_tokens=cached,
            output_tokens=measured("output_tokens"),
            codex_rollout_budget_units=measured("codex_rollout_budget_units"),
            model_confirmed=bool(self.calls and self.confirmed == self.calls),
            request_sizes=tuple(self.request_sizes),
            native=self.native,
        )
