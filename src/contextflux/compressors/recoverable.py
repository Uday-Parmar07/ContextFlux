"""Budgeted subset encoding and the shared, cancellation-safe CCR publication path."""

import asyncio
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from time import perf_counter_ns

from contextflux.compressors.base import CompressionResult, CompressionStrategy, SelectionMetadata
from contextflux.compressors.policy import DEFAULT_POLICY, CompressionPolicy
from contextflux.core.tokenizer import TokenCount, Tokenizer
from contextflux.metrics.tokens import TokenAccounting
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.schemas import ContextScope
from contextflux.retrieval.storage import ContextStore


@dataclass(frozen=True, repr=False)
class SelectionPlan:
    """Each entry is one complete JSON lexeme indexed by original zero-based position."""

    strategy: CompressionStrategy
    total: int
    entries: dict[int, str]
    mandatory: set[int]
    scores: dict[int, float]
    metadata: dict[str, object]

    def render(self, selected: list[int], reference: str) -> str:
        header = {
            "$contextflux": self.strategy.value,
            "incomplete": True,
            "total": self.total,
            "retained": len(selected),
            "omitted": self.total - len(selected),
            "reference": reference,
            "indices": selected,
            **self.metadata,
        }
        prefix = json.dumps(header, ensure_ascii=False, separators=(",", ":"))
        return prefix[:-1] + ',"records":[' + ",".join(self.entries[i] for i in selected) + "]}"

    def choose(self, tokenizer: Tokenizer, budget: int) -> list[int]:
        """Find a fitting ranked prefix. Reserve the full ASCII reference width plus margin."""
        optional = sorted(self.entries.keys() - self.mandatory, key=lambda i: (-self.scores[i], i))
        low, high = 0, min(len(optional), self.total - 1 - len(self.mandatory))
        chosen = []
        while low <= high:
            mid = (low + high) // 2
            indices = sorted(self.mandatory.union(optional[:mid]))
            count = tokenizer.count_text(self.render(indices, ""))
            if count.kind != "exact_text":
                raise ValueError("Exact token counts required")
            if count.tokens + 75 <= budget:
                chosen = indices
                low = mid + 1
            else:
                high = mid - 1
        return chosen


def passthrough(
    text: str, reason: str, start: int, count: TokenCount | None = None, *, status: str = "unused"
) -> CompressionResult:
    """Return the exact original on rejection, without including it in telemetry."""
    return CompressionResult(
        optimized_content=text,
        strategy=CompressionStrategy.PASSTHROUGH,
        reason=reason,
        storage_status=status,
        round_trip_verified=None,
        accounting=TokenAccounting(original=count, optimized=count) if count else None,
        latency_ms=(perf_counter_ns() - start) / 1e6,
    )


@dataclass(frozen=True)
class RecoverableCompressor(ABC):
    """Implement common gates once for explicit, scoped JSON and log operations."""

    tokenizer: Tokenizer
    store: ContextStore | None = None
    policy: CompressionPolicy = DEFAULT_POLICY

    @abstractmethod
    def _baseline(self, content: str, start: int) -> CompressionResult: ...

    @abstractmethod
    def _plan(self, content: str) -> SelectionPlan | None: ...

    async def compress(self, content: str, *, scope: ContextScope) -> CompressionResult:
        """Evaluate full-content alternatives before any storage operation."""
        if not isinstance(scope, ContextScope):
            raise TypeError("Trusted context scope required")
        start = perf_counter_ns()
        policy = self.policy
        original = None
        try:
            if (
                len(content) > policy.max_payload_bytes
                or len(content.encode()) > policy.max_payload_bytes
            ):
                return passthrough(content, "size_limit", start)
            baseline = await asyncio.to_thread(self._baseline, content, start)
            if (
                not policy.allows_subset
                or baseline.accounting is None
                or baseline.round_trip_verified is False
            ):
                return baseline
            original = baseline.accounting.original
            budget = policy.budget(original.tokens)
            if original.kind != "exact_text" or baseline.accounting.optimized.tokens <= budget:
                return baseline
            if self.store is None:
                return passthrough(content, "storage_required", start, original)
            plan = await asyncio.to_thread(self._plan, content)
            if plan is None:
                return baseline
            selected = await asyncio.to_thread(plan.choose, self.tokenizer, budget)
            if not selected or not plan.mandatory.issubset(selected):
                return passthrough(content, "preservation_budget", start, original)
        except Exception:
            return passthrough(content, "analysis_failed", start, original)

        return await self._publish(
            content, scope, original, baseline.accounting.optimized.tokens, plan, selected, start
        )

    async def _publish(
        self,
        content: str,
        scope: ContextScope,
        original: TokenCount,
        lossless_tokens: int,
        plan: SelectionPlan,
        selected: list[int],
        start: int,
    ) -> CompressionResult:
        """Shield storage operations and reconcile their outcomes before discarding a candidate."""
        store = self.store
        assert store is not None
        admission = asyncio.create_task(
            store.put(scope=scope, content=content, token_count=original, pending=True)
        )
        commit = None
        keep = False
        reason = "admission_failed"
        status = "rejected"

        async def cleanup() -> str:
            # A cancelled await may leave a worker-thread write still in flight.
            try:
                receipt = await admission
                if receipt.reference is None:
                    return "rejected"
                ref = receipt.reference
                if commit is not None:
                    try:
                        await commit
                    except (Exception, asyncio.CancelledError):
                        pass
                try:
                    if await store.abort(scope=scope, reference=ref):
                        return "aborted"
                except Exception:
                    # An unused reservation can also be released with scoped deletion.
                    pass
                if await store.delete(scope=scope, reference=ref):
                    return "aborted"
                if store.clock() >= receipt.expires_at:
                    return "aborted"
            except (Exception, asyncio.CancelledError):
                pass
            return "cleanup_failed"

        try:
            receipt = await asyncio.shield(admission)
            ref = receipt.reference
            if receipt.status == "pending" and ref is not None:
                reason = "candidate_rejected"
                output = plan.render(selected, ref)
                measured = await asyncio.to_thread(self.tokenizer.count_text, output)
                accounting = TokenAccounting(original=original, optimized=measured)
                if (
                    measured.kind == "exact_text"
                    and plan.mandatory.issubset(selected)
                    and measured.tokens <= self.policy.budget(original.tokens)
                    and measured.tokens < lossless_tokens
                    and accounting.tokens_saved >= self.policy.min_savings_tokens
                ):
                    reason = "commit_failed"
                    commit = asyncio.create_task(store.commit(scope=scope, reference=ref))
                    if await asyncio.shield(commit):
                        reason = "recovery_failed"
                        recovered = await RecoveryEngine(
                            store, max_bytes=self.policy.max_payload_bytes
                        ).recover(scope=scope, reference=ref)
                        if recovered.success and recovered.content == content:
                            result = CompressionResult(
                                optimized_content=output,
                                accounting=accounting,
                                strategy=plan.strategy,
                                round_trip_verified=True,
                                storage_status="committed",
                                reason="budgeted_subset",
                                selection=SelectionMetadata(
                                    total=plan.total,
                                    retained=len(selected),
                                    mandatory=len(plan.mandatory),
                                    reference=ref,
                                    expires_at=receipt.expires_at,
                                ),
                                latency_ms=(perf_counter_ns() - start) / 1e6,
                            )
                            keep = True
                            return result
        except Exception:
            # Provider-independent failure codes only. Never surface backend inputs.
            reason = "transaction_failed"
        finally:
            if not keep:
                status = await asyncio.shield(cleanup())
        return passthrough(content, reason, start, original, status=status)
