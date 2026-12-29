"""Scoped context optimization with complete wire-size estimates and safe fallback."""

import asyncio
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter, perf_counter_ns
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from contextflux.cache.prefix_tracking import PrefixTracker, splice_outputs
from contextflux.compressors.base import CompressionResult
from contextflux.compressors.json_compressor import JSONCompressor
from contextflux.compressors.log_compressor import LogCompressor
from contextflux.compressors.policy import CompressionPolicy
from contextflux.compressors.rag_compressor import RAGCompressor
from contextflux.compressors.recoverable import passthrough
from contextflux.compressors.statistical_json import StatisticalJSONCompressor
from contextflux.core.compatibility import ProxyPolicy, TokenizerRegistry
from contextflux.core.detector import detect_content
from contextflux.core.tokenizer import HeuristicTokenizer, Tokenizer, get_tokenizer
from contextflux.core.tool_outputs import OUTPUTS, analyze, format_sensitive, integrity_protected
from contextflux.metrics.gateway import GatewayMetrics
from contextflux.relevance.hybrid import HybridScorer, RelevanceScorer
from contextflux.retrieval.schemas import ContextScope
from contextflux.retrieval.storage import ContextStore, StorageError
from contextflux.routing.registry import ModelRegistry

Kind = Literal["auto", "json", "logs", "rag"]


class Options(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", hide_input_in_errors=True, allow_inf_nan=False
    )
    mode: Literal["off", "lossless_only", "recoverable_lossy"] = "lossless_only"
    retention_ratio: float = Field(default=0.5, gt=0, le=1)
    target_tokens: int | None = Field(default=None, gt=0)
    min_savings_tokens: int = Field(default=2, ge=1)
    require_complete: bool = False

    def policy(self, query: str, lossy: bool) -> CompressionPolicy:
        return CompressionPolicy(
            mode="recoverable_lossy"
            if lossy and self.mode == "recoverable_lossy"
            else "lossless_only",
            require_complete=self.require_complete or len(query) > 4096,
            query=query[:4096],
            retention_ratio=self.retention_ratio,
            target_tokens=self.target_tokens,
            min_savings_tokens=self.min_savings_tokens,
        )


def expensive_run(text: str) -> bool:
    """Avoid expensive BPE merges on long runs before invoking the tokenizer."""
    return len(text) > 8192 and any(
        m.end() - m.start() > 8192 for m in re.finditer(r"\w+|\s+|[^\w\s]+", text)
    )


def estimate(tokenizer: Tokenizer, body: dict) -> int:
    """Proxy for input size including roles, tools and IDs. Never provider billing."""
    wire = _wire(body)
    if not isinstance(tokenizer, HeuristicTokenizer) and expensive_run(wire):
        raise ValueError("Tokenization work limit")
    return tokenizer.count_text(wire).tokens


@dataclass(repr=False)
class Prepared:
    body: dict
    tokenizer: Tokenizer
    references: set[str] = field(default_factory=set)


class Engine:
    def __init__(
        self,
        registry: ModelRegistry,
        store: ContextStore,
        resolve: Callable[..., Tokenizer] = get_tokenizer,
        scorer: RelevanceScorer | None = None,
        *,
        proxy_policy: ProxyPolicy | None = None,
        terminal_logs: bool = False,
    ):
        self.registry = registry
        self.store = store
        self.resolve = resolve
        self.scorer = scorer or HybridScorer()
        self.proxy_policy = proxy_policy
        self.terminal_logs = terminal_logs
        self.prefixes = PrefixTracker()

    async def tokenizer(self, model: str, *, allow_configured_estimate: bool = False) -> Tokenizer:
        try:
            tokenizer = await asyncio.to_thread(self.resolve, model, registry=self.registry)
            if (
                not allow_configured_estimate
                and getattr(tokenizer, "confidence", None) == "configured"
            ):
                return HeuristicTokenizer(model, "Unverified mapping")
            return tokenizer
        except (RuntimeError, ValueError, ImportError, OSError):
            return HeuristicTokenizer(model, "Tokenizer unavailable")

    async def compress(
        self,
        content: str,
        kind: Kind,
        tokenizer: Tokenizer,
        scope: ContextScope,
        policy: CompressionPolicy,
        enabled: bool = True,
        *,
        minify_only: bool = False,
    ) -> CompressionResult:
        start_ns = perf_counter_ns()
        try:
            if expensive_run(content):
                return passthrough(content, "tokenization_work_limit", start_ns)
            count = await asyncio.to_thread(tokenizer.count_text, content)
            if not enabled or count.kind != "exact_text":
                return passthrough(
                    content, "disabled" if not enabled else "estimate_only", start_ns, count
                )
            if kind == "auto":
                detection = await asyncio.to_thread(detect_content, content)
                if detection.truncated:
                    return passthrough(content, "truncated_detection", start_ns, count)
                kind = {"json_array": "json", "json_object": "json", "logs": "logs"}.get(
                    detection.content_type.value, "auto"
                )
            if minify_only:
                if kind != "json":
                    return passthrough(content, "unsupported_context", start_ns, count)
                codec = JSONCompressor(tokenizer, policy.min_savings_tokens, enable_factoring=False)
                return await asyncio.to_thread(codec.compress, content)
            if kind == "json":
                compressor = StatisticalJSONCompressor(tokenizer, self.store, policy, self.scorer)
            elif kind == "logs":
                compressor = LogCompressor(tokenizer, self.store, policy)
            elif kind == "rag":
                compressor = RAGCompressor(tokenizer, self.store, policy, self.scorer)
            else:
                return passthrough(content, "unsupported_context", start_ns, count)
            return await compressor.compress(content, scope=scope)
        except (RuntimeError, ValueError, ImportError, OSError):
            return passthrough(content, "optimizer_unavailable", start_ns)

    async def release(self, scope: ContextScope, references: set[str]) -> None:
        for ref in tuple(references):
            try:
                await self.store.delete(scope=scope, reference=ref)
            except StorageError:
                pass  # The issued record remains bounded by its original TTL.
            references.discard(ref)

    async def prepare(
        self,
        body: dict,
        options: Options,
        scope: ContextScope,
        metrics: GatewayMetrics,
        *,
        tool: dict | None = None,
        rag_ids: frozenset[str] = frozenset(),
    ) -> Prepared:
        """Only tool results are eligible. All other messages are copied unchanged."""
        started = perf_counter()
        tokenizer = await self.tokenizer(body["model"])
        result = Prepared(body, tokenizer)
        try:
            metrics.estimate_basis = tokenizer.tokenizer_id
            try:
                original = await asyncio.to_thread(estimate, tokenizer, body)
            except (RuntimeError, ValueError, OSError):
                tokenizer = HeuristicTokenizer(body["model"], "Exact measurement unavailable")
                result.tokenizer = tokenizer
                metrics.estimate_basis = tokenizer.tokenizer_id
                original = estimate(tokenizer, body)
            metrics.confidence = getattr(tokenizer, "confidence", "heuristic")
            metrics.unknown_tokenizer = isinstance(tokenizer, HeuristicTokenizer)
            metrics.original_estimated_input = metrics.optimized_estimated_input = original
            if options.mode == "off" or isinstance(tokenizer, HeuristicTokenizer):
                metrics.reasons.append("disabled" if options.mode == "off" else "estimate_only")
                return result
            messages = body["messages"]
            query = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            policy = options.policy(query, tool is not None and bool(query.strip()))
            if options.mode == "recoverable_lossy" and not policy.allows_subset:
                metrics.reasons.append("lossy_disabled")
            replacements = []
            complete = []
            for message in messages:
                if message["role"] != "tool":
                    replacements.append(message)
                    complete.append(message)
                    continue
                text = message["content"]
                kind = "rag" if message["tool_call_id"] in rag_ids else "auto"
                compressed = await self.compress(text, kind, tokenizer, scope, policy)
                if compressed.selection:
                    result.references.add(compressed.selection.reference)
                    lossless = await self.compress(
                        text, kind, tokenizer, scope, options.policy(query, False)
                    )
                else:
                    lossless = compressed
                complete.append(message | {"content": lossless.optimized_content})
                replacements.append(message | {"content": compressed.optimized_content})
                if compressed.applied:
                    metrics.strategies.append(compressed.strategy.value)
                else:
                    metrics.reasons.append(compressed.reason)
            if not metrics.strategies:
                if not metrics.reasons:
                    metrics.reasons.append("no_context")
                return result
            candidate = body | {"messages": replacements}
            size = await asyncio.to_thread(estimate, tokenizer, candidate)
            if result.references:
                candidate["tools"] = [*(body.get("tools") or []), tool]
                full = await asyncio.to_thread(estimate, tokenizer, candidate)
                baseline = await asyncio.to_thread(
                    estimate, tokenizer, body | {"messages": complete}
                )
                if full >= baseline or original - full < options.min_savings_tokens:
                    await self.release(scope, result.references)
                    metrics.strategies.clear()
                    metrics.reasons.append("tool_overhead")
                    return result
                metrics.tool_overhead_estimate = full - size
                size = full
            if original - size < options.min_savings_tokens:
                metrics.strategies.clear()
                metrics.reasons.append("wire_threshold")
                return result
            metrics.optimized_estimated_input = size
            result.body = candidate
            return result
        except asyncio.CancelledError:
            await asyncio.shield(self.release(scope, result.references))
            raise
        except (ValueError, RuntimeError, OSError):
            await self.release(scope, result.references)
            metrics.strategies.clear()
            metrics.reasons.append("optimizer_unavailable")
            return result
        finally:
            metrics.compression_ms = (perf_counter() - started) * 1000

    async def responses_wire(
        self,
        body: dict,
        raw: bytes,
        scope: ContextScope,
        metrics: GatewayMetrics,
        *,
        enabled: bool,
        thread: str,
    ) -> bytes:
        """Serialize decisions per local scope. No upstream I/O while holding a lock."""
        metrics.original_bytes = metrics.optimized_bytes = len(raw)
        group = self.prefixes.digest(scope.tenant_id, thread, body["model"])
        async with self.prefixes.lock(group):
            pending: dict[int, tuple[bytes, bytes]] = {}
            log_runs: set[int] = set()
            prepared = await self.prepare_responses(
                body,
                raw,
                scope,
                metrics,
                enabled=enabled,
                group=group,
                pending=pending,
                log_runs=log_runs,
            )
            if prepared is body:
                items = body.get("input")
                if (
                    metrics.skip_reason
                    in {
                        "protected_content",
                        "unsupported_format",
                        "integrity_protected",
                        "format_sensitive_instruction",
                        "unsupported_output_metadata",
                    }
                    and isinstance(items, list)
                    and len(items) <= 512
                ):
                    self.prefixes.protect(group, items)
                return raw
            start = perf_counter()
            try:
                wire = await asyncio.to_thread(splice_outputs, raw, body, prepared, log_runs)
            except (ValueError, TypeError, RecursionError, IndexError, StopIteration):
                metrics.strategies.clear()
                metrics.optimized_estimated_input = metrics.original_estimated_input
                metrics.proxy_counts = {k: (a, a) for k, (a, _) in metrics.proxy_counts.items()}
                metrics.skip_reason = "safety_rejection"
                return raw
            finally:
                metrics.compression_ms += (perf_counter() - start) * 1000
            metrics.optimized_bytes = len(wire)
            self.prefixes.remember(pending, body["input"], prepared["input"])
            return wire

    async def prepare_responses(
        self,
        body: dict,
        raw: bytes,
        scope: ContextScope,
        metrics: GatewayMetrics,
        *,
        enabled: bool,
        group: bytes | None = None,
        pending: dict[int, tuple[bytes, bytes]] | None = None,
        log_runs: set[int] | None = None,
    ) -> dict:
        """Transform only verified output strings. Preserve native item structure."""
        started = perf_counter()
        try:
            tokenizer = await self.tokenizer(body["model"], allow_configured_estimate=True)
            metrics.confidence = getattr(tokenizer, "confidence", "heuristic")
            metrics.unknown_tokenizer = metrics.confidence in ("configured", "heuristic")
            proxies = None
            if (
                enabled
                and metrics.unknown_tokenizer
                and self.proxy_policy
                and (
                    metrics.confidence == "configured"
                    or getattr(tokenizer, "reason", None) in {"unknown_mapping", "Unknown model"}
                )
            ):
                try:
                    proxies = await asyncio.to_thread(TokenizerRegistry.proxies)
                except (OSError, RuntimeError, ValueError, ImportError):
                    metrics.skip_reason = "estimators_unavailable"
            try:
                if proxies:
                    baseline = await asyncio.to_thread(_proxy_counts, proxies, body)
                    original = baseline[0]
                    metrics.confidence = "proxy"
                    metrics.proxy_counts = {
                        p.name: (n, n) for p, n in zip(proxies, baseline, strict=True)
                    }
                else:
                    original = await asyncio.to_thread(estimate, tokenizer, body)
            except (ValueError, RuntimeError, OSError):
                if enabled:
                    # A tokenizer was resolved, but the request could not be measured safely.
                    metrics.skip_reason = "safety_rejection"
                tokenizer = HeuristicTokenizer(body["model"], "Exact measurement unavailable")
                proxies = None
                metrics.confidence = "heuristic"
                original = estimate(tokenizer, body)
            metrics.estimate_basis = (
                "proxy:o200k_base+cl100k_base" if proxies else tokenizer.tokenizer_id
            )
            metrics.original_estimated_input = metrics.optimized_estimated_input = original
            metrics.tokenization_ms = (perf_counter() - started) * 1000
            items = body.get("input")
            if not enabled or (metrics.confidence in ("heuristic", "configured") and not proxies):
                metrics.reasons.append("disabled" if not enabled else "estimate_only")
                metrics.skip_reason = metrics.skip_reason or (
                    "optimization_disabled" if not enabled else "missing_tokenizer"
                )
                return body
            metrics.optimization_eligible = False
            if (
                body.get("previous_response_id") is not None
                or body.get("conversation") is not None
                or isinstance(items, list)
                and len(items) <= 512
                and any(item.get("type") == "item_reference" for item in items)
            ):
                if metrics.tool_diagnostics:
                    metrics.tool_diagnostics.rejected["stateful"] += 1
                    if isinstance(items, list) and len(items) <= 512:
                        metrics.tool_diagnostics.decisions["protected_outputs"] = sum(
                            v.get("type") in OUTPUTS for v in items
                        )
                metrics.reasons.append("opaque_or_stateful")
                metrics.skip_reason = "protected_content"
                return body
            if not isinstance(items, list) or len(items) > 512:
                metrics.reasons.append("opaque_or_stateful")
                metrics.skip_reason = (
                    "no_tool_outputs" if isinstance(items, str) else "unsupported_format"
                )
                return body
            report = metrics.tool_diagnostics
            if integrity_protected(body):
                metrics.skip_reason = "integrity_protected"
                if report:
                    report.rejected[metrics.skip_reason] += 1
                return body
            candidates, reason = await asyncio.to_thread(
                analyze, items, proxy=bool(proxies), report=report, terminal_logs=self.terminal_logs
            )
            if candidates and format_sensitive(body, items):
                metrics.skip_reason = "format_sensitive_instruction"
                if report:
                    report.rejected[metrics.skip_reason] += len(candidates)
                return body
            group = group or self.prefixes.digest(
                scope.tenant_id, scope.conversation_id, body["model"]
            )
            indices = [i for i, item in enumerate(items) if item.get("type") in OUTPUTS]
            fresh, replay, changed = self.prefixes.plan(
                group, items, indices, {key: value for key, value in body.items() if key != "input"}
            )
            if report:
                report.decisions["fresh_outputs"] = len(fresh)
                report.decisions["historical_outputs"] = len(indices) - len(fresh)
            if not candidates:
                metrics.reasons.append("no_context")
                metrics.skip_reason = reason
                return body
            if changed:
                metrics.cache_protected = len(candidates)
                metrics.skip_reason = "cache_prefix"
                if report:
                    report.rejected["changed_prefix"] += 1
                return body
            fresh = {i: key for i, key in fresh.items() if i in candidates}
            replay = [i for i in replay if i in candidates]
            metrics.cache_protected = len(candidates) - len(fresh) - len(replay)
            metrics.cache_replayed = len(replay)
            if report:
                report.decisions["protected_items"] = len(items) - len(fresh) - len(replay)
            if report and metrics.cache_protected:
                report.rejected["cache_prefix"] += metrics.cache_protected
                report.decisions["protected_outputs"] += metrics.cache_protected
            if not fresh and not replay:
                metrics.reasons.append("cache_prefix")
                metrics.skip_reason = "cache_prefix"
                return body
            metrics.optimization_eligible = True
            updated = items.copy()
            rejected = set()
            applied = {}
            for index in [*replay, *fresh]:
                candidate = candidates[index]
                text = candidate.text
                reason = None
                if expensive_run(text):
                    reason = "unsafe"
                elif text == candidate.compact:
                    reason = "already_compact"
                elif index in fresh:
                    if proxies:
                        reason = await asyncio.to_thread(
                            _proxy_gate, self.proxy_policy, proxies, text, candidate.compact
                        )
                    elif candidate.strategy == "terminal_log_runs":
                        before, after = await asyncio.to_thread(
                            lambda original=text, folded=candidate.compact: (
                                tokenizer.count_text(original),
                                tokenizer.count_text(folded),
                            )
                        )
                        if before.kind != "exact_text" or after.kind != "exact_text":
                            reason = "unsafe"
                        elif before.tokens - after.tokens < 2:
                            reason = "below_threshold"
                    else:
                        result = await self.compress(
                            text, "auto", tokenizer, scope, CompressionPolicy(), minify_only=True
                        )
                        if not result.applied or result.optimized_content != candidate.compact:
                            reason = result.reason if not result.applied else "unsafe"
                if report:
                    report.threshold(reason, index in replay)
                if reason:
                    rejected.add(reason)
                    continue
                updated[index] = candidate.replace(items[index])
                applied[index] = candidate.strategy
            if updated == items:
                metrics.reasons.append("unchanged")
                if rejected <= {
                    "below_threshold",
                    "no_token_savings",
                    "already_compact",
                    "duplicate_keys",
                }:
                    metrics.skip_reason = "below_threshold"
                elif "unsupported_context" in rejected:
                    metrics.skip_reason = "unsupported_format"
                elif "estimator_disagreement" in rejected:
                    metrics.skip_reason = "estimator_disagreement"
                else:
                    metrics.skip_reason = "safety_rejection"
                return body
            # A re-encoded request must preserve even numbers in unknown extensions.
            canonical = _wire(body)
            if json.loads(raw, parse_float=str, parse_int=str) != json.loads(
                canonical, parse_float=str, parse_int=str
            ):
                metrics.reasons.append("numeric_fidelity")
                metrics.skip_reason = "safety_rejection"
                return body
            candidate = body | {"input": updated}
            measuring = perf_counter()
            try:
                if proxies:
                    counts = await asyncio.to_thread(_proxy_counts, proxies, candidate)
                    removed = len(canonical.encode()) - len(_wire(candidate).encode())
                    rejection = self.proxy_policy.rejection(baseline, counts, removed)
                    if rejection:
                        if report:
                            report.thresholds["request_" + rejection] += 1
                        metrics.skip_reason = rejection
                        metrics.reasons.append(rejection)
                        return body
                    size = counts[0]
                    metrics.proxy_counts = {
                        p.name: (a, b) for p, a, b in zip(proxies, baseline, counts, strict=True)
                    }
                else:
                    size = await asyncio.to_thread(estimate, tokenizer, candidate)
            finally:
                metrics.tokenization_ms += (perf_counter() - measuring) * 1000
            if original - size < 2:
                metrics.reasons.append("wire_threshold")
                metrics.skip_reason = "below_threshold"
                return body
            metrics.strategies.extend(sorted(set(applied.values())))
            if log_runs is not None:
                log_runs.update(
                    i for i, strategy in applied.items() if strategy == "terminal_log_runs"
                )
            metrics.optimized_estimated_input = size
            if pending is None:
                self.prefixes.remember(fresh, items, updated)
            else:
                pending.update(fresh)
            return candidate
        except (ValueError, TypeError, RecursionError, RuntimeError, OSError):
            metrics.reasons.append("optimizer_unavailable")
            metrics.skip_reason = "optimizer_unavailable"
            return body
        finally:
            metrics.compression_ms = (perf_counter() - started) * 1000


def _wire(body: dict) -> str:
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _proxy_counts(encodings, value: str | dict) -> tuple[int, int]:
    text = value if isinstance(value, str) else _wire(value)
    if expensive_run(text):
        raise ValueError("Tokenization work limit")
    first, second = encodings
    return len(first.encode_ordinary(text)), len(second.encode_ordinary(text))


def _proxy_gate(policy: ProxyPolicy, encodings, before: str, after: str) -> str | None:
    return policy.rejection(
        _proxy_counts(encodings, before),
        _proxy_counts(encodings, after),
        len(before.encode()) - len(after.encode()),
    )
