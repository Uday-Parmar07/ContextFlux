# RAG context optimization

Use opt-in selection when inspecting particular evidence. Keep complete
context for exhaustive tasks and comparisons. Retrieval quality cannot
establish downstream answer accuracy. No answer generation runs here.

## Quick start

Run `.venv/bin/python examples/relevance.py` for an offline demonstration
of ranking, token budgeting, citation checks and exact recovery. Use the
[cached token vocabulary](tokenization.md). A minimal call is

```python
import asyncio
from contextflux.compressors.policy import CompressionPolicy
from contextflux.compressors.rag_compressor import (
    RAGCompressor, RAGDocument, selected_documents, serialize_documents,
)
from contextflux.core.tokenizer import get_tokenizer
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.schemas import ContextScope


async def demo():
    engine = RecoveryEngine()
    scope = ContextScope(tenant_id="demo", conversation_id="example")
    docs = [RAGDocument(document_id=f"d{i}", source={"manual": f"Guide {i}"},
                        citation_id=f"ref-{i}", content="E-714 expired certificate"
                        if i == 11 else f"Garden notes appendix {chr(65+i)}")
            for i in range(24)]
    policy = CompressionPolicy(mode="recoverable_lossy", query="E-714")
    try:
        result = await RAGCompressor(get_tokenizer("gpt-4o"), engine.store, policy
                                    ).compress_documents(docs, scope=scope)
        if result.selection:
            assert any(d.citation_id == "ref-11" for d in selected_documents(result))
            ref = result.selection.reference
            full = await engine.recover(scope=scope, reference=ref)
            assert full.success and full.content == serialize_documents(docs)
            await engine.store.delete(scope=scope, reference=ref)
        print(result.strategy, result.reason)
    finally:
        await engine.store.close()


asyncio.run(demo())
```

## Data and selection contract

`RAGDocument` contains a unique document ID, a nonempty source mapping
of up to 16 string fields, original text, optional citation ID, optional
relevance from zero to one and a protected flag. Text is limited to 16,384
characters per document. The typed entry point serializes the supplied
documents into a compact JSON array. This serialization is its exact
original. Use `compress(original_json, scope=scope)` when original spacing,
escapes or object order must also be recovered. Invalid or ambiguous raw
inputs pass through. Typed schema construction rejects invalid fields.

1. Check the Phase 5 byte limit, whole JSON validation, unique IDs, candidate
   cap of 256 and trusted scope. The default policy returns complete context.
   Missing queries, no positive scores, protected field requests, recognized
   exhaustive tasks and repetition-sensitive queries disable sampling.
   Keyword rules cannot identify every intent. Use `require_complete=True`
   when frequency, event identity or complete context matters.
2. Index equivalent text, then [rank passages](relevance.md). When a caller
   supplies relevance, blend 80% scorer output with 20% supplied relevance.
   Source and citation matches, explicit protected documents, requested
   indices and boundary positions are mandatory.
3. Compare exact text and conservative normalized text. Normalization keeps
   case, punctuation and order, using NFC and collapsing repeated ASCII
   spaces on ordinary single lines. Indented, multiline and tabbed text
   keeps its spelling. Preserve identified quotations, negations, dates,
   numbers, error codes and technical identifiers. If any member of an
   equivalent group is protected, retain the group separately.
4. With vectors, flag distinct pairs at cosine ≥ 0.94 by default. Protect
   both members. Similarity never establishes equivalent facts or authorizes
   merging. This separate pair scan is bounded by 32,640 pairs. For safe
   equivalent groups, select the highest-ranked representative, breaking
   ties by input order. The representative is mandatory. Preserve every
   alias's original position, document ID, source and citation. Distinct
   assertions are never collapsed by the equivalence rule. Ordinary budget
   selection can still omit a distinct unprotected assertion. Mark critical
   facts explicitly. English negation and quote detection are heuristic.
5. Make the strongest remaining positive match mandatory before applying
   MMR. Development testing exposed a case where the boundaries fit and
   the best passage did not. The corrected rule returns the original on
   mandatory overflow. A high score still need not imply relevance.
6. Reserve the envelope and 75 provisional reference tokens, then estimate
   each entry with attribution and index overhead. Use MMR on affordable
   whole documents. Restore source order and check the complete provisional
   envelope, dropping only trailing optional choices if necessary. Estimates
   can underfill the budget. There is no generative rewrite or token clipping.
7. Reuse [transactional CCR](context_recovery.md). Reserve the exact original,
   insert the issued reference, measure the entire final text with the same
   exact tokenizer, verify savings and budget, commit and check exact recovery.
   The shared publisher aborts rejected reservations and attempts deletion
   of unused commits. Cancellation reconciles in-flight writes. Storage or
   verification failure returns the original. A crash or backend outage can
   leave an unused record until TTL.

The `rag_subset_v1` envelope marks incomplete context, original indices,
counts, actual reference, semantic availability, near-pair count and
selected records. `selected_documents(result)` exposes typed passages with
reasons, optional duplicate kind and duplicate source metadata. Retained
counts refer to displayed passages. Omitted includes aliases. Passthrough
can exceed the requested target. Payloads, source fields, citations and
references are private. Never log the envelope, input query or model output.
Use scope from authenticated state and the reference from trusted result
metadata. Memory shutdown, expiration and deletion end availability.
SQLite remains opt-in and unencrypted.

## Evaluation protocol

See [relevance](relevance.md) for the offline CPU setup, model revision,
fixtures and rerun instructions. The [compression benchmark](../benchmarks/rag_compression.py)
uses Tiktoken 0.14.0, gpt-4o's o200k_base, a scoped in-memory store and
ratios of 25%, 40% and 60% of original standalone tokens. Each configuration
runs three serial sweeps. No mock embeddings enter these measurements.

For RAG there are 24 calls and 36 labeled evidence positions per configuration,
including full passthroughs. Evidence counts source positions visible in full,
including exact duplicates with preserved aliases. Citations measure agreement
of document ID, source metadata and citation ID for each visible or aliased
source. They do not count omitted, unrelated sources as preserved. Independently
labeled hard positions include boundaries, protected facts and complete tasks.
Every issued reference was independently checked and deleted outside timing.
The compression timer includes internal recovery verification. Embedding
timing covers calls that performed inference. Reported latency pairs are
p50 / inclusive p95 milliseconds. Random reference token costs vary.

The development suite used 20,349 original tokens per configuration. The
fresh holdout used 28,506. All methods share identical checks. Only the
scorer and diversity setting vary. Phase 5 means lexical term coverage on
RAG inputs. The separate Phase 5 replay runs its original compressors.

The holdout shows why stricter token targets can backfire. At 25%, nine
calls per configuration passed through unchanged. Three passed through at
40% and 60%. At 40%, weighted fusion kept all 36 labels and saved 58.38%,
while lexical overlap kept 30 and saved 57.86%. At 25%, weighted fusion
missed evidence for paraphrase, contradiction, multiple sources and
distractors. RRF missed a second source at 40%. Across the holdout, all
153 independently required positions per configuration survived. Exact
recovery succeeded for all 342 committed subsets. Development at 25%
returned all 24 originals per method because mandatory content or the
complete-task safeguard prevented selection. No recovery rate is claimed
for zero admissions. The small synthetic sample cannot predict production
performance or answer quality.

### Independent holdout

| Method | Target % | Output tokens | Saved % | Evidence | Citations | Exact CCR | Passes | Total ms | Embedding ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 5 lexical | 25 | 14187 | 50.23 | 24 / 36 | 339 / 339 | 15 / 15 | 9 | 1.691 / 2.084 | — |
| Phase 5 lexical | 40 | 12013 | 57.86 | 30 / 36 | 249 / 249 | 21 / 21 | 3 | 1.751 / 1.963 | — |
| Phase 5 lexical | 60 | 17215 | 39.61 | 33 / 36 | 369 / 369 | 21 / 21 | 3 | 1.773 / 2.149 | — |
| BM25 | 25 | 14188 | 50.23 | 24 / 36 | 339 / 339 | 15 / 15 | 9 | 1.685 / 1.968 | — |
| BM25 | 40 | 11966 | 58.02 | 30 / 36 | 249 / 249 | 21 / 21 | 3 | 1.774 / 1.928 | — |
| BM25 | 60 | 17188 | 39.7 | 30 / 36 | 369 / 369 | 21 / 21 | 3 | 1.827 / 2.336 | — |
| MiniLM | 25 | 14210 | 50.15 | 27 / 36 | 339 / 339 | 15 / 15 | 9 | 42.416 / 45.693 | 39.682 / 42.908 |
| MiniLM | 40 | 11976 | 57.99 | 36 / 36 | 249 / 249 | 21 / 21 | 3 | 42.373 / 45.524 | 40.001 / 42.744 |
| MiniLM | 60 | 17090 | 40.05 | 36 / 36 | 369 / 369 | 21 / 21 | 3 | 42.017 / 46.128 | 39.27 / 43.478 |
| Weighted | 25 | 14172 | 50.28 | 24 / 36 | 339 / 339 | 15 / 15 | 9 | 42.185 / 44.999 | 39.605 / 41.949 |
| Weighted | 40 | 11865 | 58.38 | 36 / 36 | 246 / 246 | 21 / 21 | 3 | 42.614 / 44.883 | 39.684 / 41.979 |
| Weighted | 60 | 17115 | 39.96 | 36 / 36 | 369 / 369 | 21 / 21 | 3 | 42.468 / 45.901 | 39.421 / 43.056 |
| RRF | 25 | 14198 | 50.19 | 24 / 36 | 339 / 339 | 15 / 15 | 9 | 42.37 / 44.768 | 39.678 / 41.918 |
| RRF | 40 | 11858 | 58.4 | 33 / 36 | 246 / 246 | 21 / 21 | 3 | 42.701 / 45.866 | 39.701 / 42.777 |
| RRF | 60 | 17104 | 40.0 | 33 / 36 | 369 / 369 | 21 / 21 | 3 | 42.301 / 48.115 | 39.24 / 44.584 |
| Weighted + MMR | 25 | 14181 | 50.25 | 24 / 36 | 339 / 339 | 15 / 15 | 9 | 41.921 / 44.805 | 39.034 / 41.737 |
| Weighted + MMR | 40 | 11870 | 58.36 | 36 / 36 | 246 / 246 | 21 / 21 | 3 | 42.697 / 45.325 | 39.507 / 42.268 |
| Weighted + MMR | 60 | 17117 | 39.95 | 36 / 36 | 369 / 369 | 21 / 21 | 3 | 42.529 / 46.882 | 39.211 / 43.507 |

### Development

| Method | Target % | Output tokens | Saved % | Evidence | Citations | Exact CCR | Passes | Total ms | Embedding ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 5 lexical | 25 | 20349 | 0.0 | 36 / 36 | 576 / 576 | — | 24 | 1.059 / 1.532 | — |
| Phase 5 lexical | 40 | 8633 | 57.58 | 33 / 36 | 177 / 177 | 21 / 21 | 3 | 1.423 / 1.58 | — |
| Phase 5 lexical | 60 | 11817 | 41.93 | 33 / 36 | 252 / 252 | 21 / 21 | 3 | 1.456 / 1.657 | — |
| BM25 | 25 | 20349 | 0.0 | 36 / 36 | 576 / 576 | — | 24 | 1.05 / 1.124 | — |
| BM25 | 40 | 8669 | 57.4 | 33 / 36 | 177 / 177 | 21 / 21 | 3 | 1.518 / 24.498 | — |
| BM25 | 60 | 11789 | 42.07 | 33 / 36 | 252 / 252 | 21 / 21 | 3 | 1.478 / 1.654 | — |
| MiniLM | 25 | 20349 | 0.0 | 36 / 36 | 576 / 576 | — | 24 | 29.068 / 34.856 | 27.289 / 33.296 |
| MiniLM | 40 | 8639 | 57.55 | 36 / 36 | 177 / 177 | 21 / 21 | 3 | 29.757 / 35.575 | 27.653 / 33.576 |
| MiniLM | 60 | 12091 | 40.58 | 36 / 36 | 261 / 261 | 21 / 21 | 3 | 29.45 / 35.602 | 27.373 / 33.465 |
| Weighted | 25 | 20349 | 0.0 | 36 / 36 | 576 / 576 | — | 24 | 29.076 / 34.98 | 27.27 / 33.166 |
| Weighted | 40 | 8665 | 57.42 | 36 / 36 | 177 / 177 | 21 / 21 | 3 | 29.468 / 35.861 | 27.311 / 33.377 |
| Weighted | 60 | 12015 | 40.96 | 36 / 36 | 258 / 258 | 21 / 21 | 3 | 29.77 / 36.116 | 27.626 / 33.793 |
| RRF | 25 | 20349 | 0.0 | 36 / 36 | 576 / 576 | — | 24 | 29.122 / 35.712 | 27.356 / 33.784 |
| RRF | 40 | 8661 | 57.44 | 36 / 36 | 177 / 177 | 21 / 21 | 3 | 29.725 / 36.202 | 27.364 / 34.024 |
| RRF | 60 | 11976 | 41.15 | 36 / 36 | 258 / 258 | 21 / 21 | 3 | 29.377 / 36.181 | 27.102 / 33.612 |
| Weighted + MMR | 25 | 20349 | 0.0 | 36 / 36 | 576 / 576 | — | 24 | 28.733 / 35.882 | 26.772 / 33.943 |
| Weighted + MMR | 40 | 8656 | 57.46 | 36 / 36 | 177 / 177 | 21 / 21 | 3 | 29.648 / 35.381 | 27.171 / 32.737 |
| Weighted + MMR | 60 | 11963 | 41.21 | 36 / 36 | 258 / 258 | 21 / 21 | 3 | 29.926 / 36.062 | 27.572 / 33.312 |

### Unmodified Phase 5 replay

Each row includes 39 calls, 93,210 original tokens, 54 evidence labels and
375 mandatory labels. All mandatory labels survived. Citation checks do
not apply. The only supplied query belongs to the query-specific dataset.
The unique-value and series inputs have no query, so their middle record
remained omitted for every method and ratio. Evidence recall stayed at
48/54 (88.89%). No hidden label was injected into the scorer. Only the
three query-bearing calls per configuration can incur embedding overhead.
All 522 committed originals were recovered exactly across the replay.
The 60% target can accept an existing lossless result without storage.

| Method | Target % | Output tokens | Saved % | Evidence | Citations | Exact CCR | Passes | Total ms | Embedding ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 5 lexical | 25 | 23138 | 75.18 | 48 / 54 | — | 30 / 30 | 9 | 4.827 / 9.143 | — |
| Phase 5 lexical | 40 | 36996 | 60.31 | 48 / 54 | — | 30 / 30 | 9 | 5.219 / 9.411 | — |
| Phase 5 lexical | 60 | 55504 | 40.45 | 48 / 54 | — | 27 / 27 | 9 | 4.76 / 10.224 | — |
| BM25 | 25 | 23161 | 75.15 | 48 / 54 | — | 30 / 30 | 9 | 5.026 / 9.41 | — |
| BM25 | 40 | 36980 | 60.33 | 48 / 54 | — | 30 / 30 | 9 | 5.038 / 9.316 | — |
| BM25 | 60 | 55495 | 40.46 | 48 / 54 | — | 27 / 27 | 9 | 4.939 / 10.146 | — |
| MiniLM | 25 | 23149 | 75.16 | 48 / 54 | — | 30 / 30 | 9 | 4.835 / 171.961 | 166.606 / 184.583 |
| MiniLM | 40 | 36996 | 60.31 | 48 / 54 | — | 30 / 30 | 9 | 5.166 / 170.274 | 166.75 / 168.193 |
| MiniLM | 60 | 55469 | 40.49 | 48 / 54 | — | 27 / 27 | 9 | 4.754 / 169.906 | 162.149 / 164.636 |
| Weighted | 25 | 23128 | 75.19 | 48 / 54 | — | 30 / 30 | 9 | 4.859 / 170.101 | 162.506 / 163.325 |
| Weighted | 40 | 36995 | 60.31 | 48 / 54 | — | 30 / 30 | 9 | 5.12 / 172.763 | 167.241 / 167.699 |
| Weighted | 60 | 55497 | 40.46 | 48 / 54 | — | 27 / 27 | 9 | 4.799 / 180.503 | 178.951 / 196.298 |
| RRF | 25 | 23163 | 75.15 | 48 / 54 | — | 30 / 30 | 9 | 4.727 / 172.473 | 166.157 / 166.541 |
| RRF | 40 | 37012 | 60.29 | 48 / 54 | — | 30 / 30 | 9 | 5.187 / 171.711 | 164.658 / 165.237 |
| RRF | 60 | 55499 | 40.46 | 48 / 54 | — | 27 / 27 | 9 | 4.851 / 177.447 | 173.355 / 178.508 |
| Weighted + MMR | 25 | 23156 | 75.16 | 48 / 54 | — | 30 / 30 | 9 | 4.657 / 204.235 | 163.918 / 169.984 |
| Weighted + MMR | 40 | 36998 | 60.31 | 48 / 54 | — | 30 / 30 | 9 | 5.082 / 205.915 | 166.276 / 179.525 |
| Weighted + MMR | 60 | 55513 | 40.44 | 48 / 54 | — | 27 / 27 | 9 | 4.944 / 204.919 | 164.352 / 166.302 |
