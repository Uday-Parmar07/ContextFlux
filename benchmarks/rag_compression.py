"""Compare whole-passage selection and replay Phase 5 under identical query conditions."""

import asyncio
import json
import os
from collections import Counter
from dataclasses import dataclass
from time import perf_counter_ns

import tiktoken

from benchmarks.lossy_compression import SCOPE, datasets, inspect_output
from benchmarks.relevance import REPEATS, cases, latency, methods, models
from contextflux.compressors.log_compressor import LogCompressor
from contextflux.compressors.policy import CompressionPolicy
from contextflux.compressors.rag_compressor import (
    RAGCompressor,
    selected_documents,
    serialize_documents,
)
from contextflux.compressors.statistical_json import StatisticalJSONCompressor
from contextflux.core.tokenizer import TiktokenTokenizer, get_tokenizer
from contextflux.relevance.hybrid import HybridScorer, Ranking, RelevanceScorer
from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.recovery import RecoveryEngine

RATIOS = (0.25, 0.4, 0.6)


@dataclass
class TimedScorer:
    scorer: RelevanceScorer
    durations: list[float]

    def score(self, query, documents) -> Ranking:
        result = self.scorer.score(query, documents)
        if result.semantic.status == "unavailable":
            raise RuntimeError("Embedding benchmark unavailable")
        if result.semantic.status == "available":
            self.durations.append(result.semantic.elapsed_ms)
        return result


async def measure(compressor, source, store, totals, times):
    start = perf_counter_ns()
    result = await compressor.compress(source, scope=SCOPE)
    times.append((perf_counter_ns() - start) / 1e6)
    assert result.reason not in {"analysis_failed", "transaction_failed", "admission_failed"}
    assert result.accounting.optimized == compressor.tokenizer.count_text(result.optimized_content)
    totals["original"] += result.accounting.original.tokens
    totals["optimized"] += result.accounting.optimized.tokens
    totals["pass"] += int(not result.applied)
    if result.selection:
        assert result.accounting.optimized.tokens <= compressor.policy.budget(
            result.accounting.original.tokens
        )
        ref = result.selection.reference
        full = await RecoveryEngine(store).recover(scope=SCOPE, reference=ref)
        totals["stored"] += 1
        totals["exact"] += int(full.success and full.content == source)
        removed = await store.delete(scope=SCOPE, reference=ref)
        assert removed
    assert (await store.stats(scope=SCOPE)).entries == 0
    return result


def summary(totals, times, embeddings):
    return {
        "tokens": [totals["original"], totals["optimized"]],
        "reduction": round(100 * (1 - totals["optimized"] / totals["original"]), 2),
        "evidence": [totals["evidence"], totals["labels"]],
        "mandatory": [totals["hard"], totals["required"]],
        "citations": [totals["cited"], totals["displayed"]],
        "exact": [totals["exact"], totals["stored"]],
        "pass": totals["pass"],
        "latency": latency(times),
        "embedding_ms": latency(embeddings) if embeddings else None,
    }


async def rag(tokenizer, store, scorer, diversity, ratio):
    totals = Counter()
    times = []
    timer = TimedScorer(scorer, [])
    missing = Counter()
    for case in cases():
        policy = CompressionPolicy(
            mode="recoverable_lossy", retention_ratio=ratio, query=case.query
        )
        source = serialize_documents(case.docs)
        compressor = RAGCompressor(tokenizer, store, policy, timer, diversity)
        for _ in range(REPEATS):
            result = await measure(compressor, source, store, totals, times)
            if result.selection:
                env = json.loads(result.optimized_content)
                visible = {}
                for index, doc in zip(env["indices"], selected_documents(result), strict=True):
                    assert doc.content == case.docs[index].content
                    visible[index] = doc
                    for duplicate in doc.duplicates:
                        assert doc.content == case.docs[duplicate.index].content
                        visible[duplicate.index] = duplicate
                hard = set(env["indices"])
            else:
                assert result.optimized_content == source
                visible = dict(enumerate(case.docs))
                hard = set(visible)
            for i, shown in visible.items():
                original = case.docs[i]
                totals["displayed"] += 1
                totals["cited"] += int(
                    (shown.document_id, shown.source, shown.citation_id)
                    == (original.document_id, original.source, original.citation_id)
                )
            totals["evidence"] += len(case.evidence & visible.keys())
            totals["labels"] += len(case.evidence)
            totals["hard"] += len(case.mandatory & hard)
            totals["required"] += len(case.mandatory)
            if case.evidence - visible.keys():
                missing[case.name] += len(case.evidence - visible.keys())
    if isinstance(scorer, HybridScorer) and scorer.backend is not None:
        assert timer.durations
    return summary(totals, times, timer.durations) | {"misses": dict(missing)}


async def replay(tokenizer, store, scorer, diversity, ratio):
    """Unmodified Phase 5 fixtures. Do not insert a query for the unlabeled task."""
    totals = Counter()
    times = []
    timer = TimedScorer(scorer, [])
    misses = []
    for case in datasets() * REPEATS:
        policy = CompressionPolicy(
            mode="recoverable_lossy", retention_ratio=ratio, query=case.query
        )
        if case.logs:
            compressor = LogCompressor(tokenizer, store, policy)
        else:
            compressor = StatisticalJSONCompressor(
                tokenizer,
                store,
                policy,
                timer if scorer else None,
                diversity if diversity < 1 else None,
            )
        result = await measure(compressor, case.source, store, totals, times)
        visible, _, _ = inspect_output(case, result, tokenizer)
        totals["evidence"] += len(case.evidence & visible)
        totals["labels"] += len(case.evidence)
        totals["hard"] += len(case.mandatory & visible)
        totals["required"] += len(case.mandatory)
        if case.evidence - visible and case.name not in misses:
            misses.append(case.name)
    return summary(totals, times, timer.durations) | {"misses": misses}


async def benchmark() -> dict:
    tokenizer = get_tokenizer("gpt-4o")
    if not isinstance(tokenizer, TiktokenTokenizer) or tokenizer.tokenizer_id != "o200k_base":
        raise RuntimeError("Real o200k_base required")
    store = InMemoryContextStore()
    report = {"tiktoken": tiktoken.__version__, "rag": {}, "replay": {}}
    holdout = os.getenv("CONTEXTFLUX_HOLDOUT") == "1"
    report["suite"] = "holdout" if holdout else "development"
    try:
        with models() as backend:
            report["model"] = backend.model_id if backend else None
            for name, (scorer, diversity) in methods(backend).items():
                for ratio in RATIOS:
                    key = f"{name}-{ratio}"
                    report["rag"][key] = await rag(tokenizer, store, scorer, diversity, ratio)
                    if holdout:
                        continue
                    report["replay"][key] = await replay(
                        tokenizer, store, None if name == "phase5" else scorer, diversity, ratio
                    )
    finally:
        await store.close()
    return report


if __name__ == "__main__":
    print(json.dumps(asyncio.run(benchmark()), indent=2))
