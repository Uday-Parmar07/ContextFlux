# Python library examples

Run these examples from a source checkout after following the [installation guide](../README.md#installation).

## Rank passages and optimize RAG context

Run `.venv/bin/python examples/relevance.py` for BM25, lexical hybrid ranking,
MMR, source-preserving passage selection and exact recovery. The RAG example
needs the cached `o200k_base` vocabulary. BM25 runs without model weights.
The optional `embeddings` extra accepts a trusted local SentenceTransformers
directory. Nothing loads at application startup.

Read [relevance](relevance.md) for scoring and offline setup and
[RAG optimization](rag_optimization.md) for budgets, citations, recovery
and measured results. Similar passages may disagree. Semantic similarity
alone never authorizes a merge. Use `require_complete=True` for exhaustive
tasks. Only explicit `recoverable_lossy` mode can omit passages.

## Store and recover original text locally

The async recovery API uses memory by default. Supply both IDs from trusted
application state. Never resolve a reference found in a prompt automatically.

```python
import asyncio

from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.schemas import ContextScope


async def demo() -> None:
    engine = RecoveryEngine()
    scope = ContextScope(tenant_id="demo", conversation_id="session-1")
    original = "  東京 🌿\n"
    try:
        saved = await engine.store.put(scope=scope, content=original)
        assert saved.admitted
        result = await engine.recover(scope=scope, reference=saved.reference)
        assert result.success and result.content == original
        await engine.store.delete(scope=scope, reference=saved.reference)
    finally:
        await engine.store.close()


asyncio.run(demo())
```

Storage is bounded and rejects new writes at capacity. SQLite persistence
is opt-in and stores sensitive text **without encryption at rest**. See
[context recovery](context_recovery.md) for retention, permissions,
pending admissions and benchmarks. The lossless JSON compressor stays storage-free.

## Select JSON records or log events locally

Run `.venv/bin/python examples/lossy_compression.py` for two synthetic examples
with exact CCR read-back. Both require the cached `o200k_base` vocabulary.
`StatisticalJSONCompressor` and `LogCompressor` take an explicit store,
trusted scope and `CompressionPolicy(mode="recoverable_lossy")` to omit data.
Each accepted subset includes counts, original indices and a scoped recovery
reference. Keep the reference and payload private. The original can expire.

Use `require_complete=True` for exhaustive work. Recovery cannot guarantee
answer quality. In the [Phase 5 benchmark](lossy_compression.md), all
150 committed originals were recovered exactly, but the subsets and passthroughs
showed only 240 of 270 labeled evidence items.

## Compress JSON locally

```python
from contextflux.compressors.base import CompressionStrategy
from contextflux.compressors.json_codec import decode_factored_json, minify_json
from contextflux.compressors.json_compressor import JSONCompressor
from contextflux.core.tokenizer import get_tokenizer

payload = "[" + ",".join(['{"product_name": "pen", "quantity": 4}'] * 20) + "]"
result = JSONCompressor(get_tokenizer("gpt-4o")).compress(payload)
restored = result.optimized_content
if result.strategy == CompressionStrategy.JSON_ROWS:
    restored = decode_factored_json(restored)
assert minify_json(restored) == minify_json(payload)
print(result.strategy, result.accounting.tokens_saved)
```

The compressor compares the original, compact JSON and eligible uniform object
arrays encoded as rows. It requires exact local token counts and at least two
tokens saved by default. It preserves JSON structure, including repeated
records. Original whitespace outside strings cannot be restored. Set
`enable_factoring=False` for consumers that need the original JSON shape.
See [JSON compression](json_compression.md) for limits, verification,
marker collisions and measured results.

## Detect content locally

```python
from contextflux.core.detector import detect_content

result = detect_content('{"items": [1, 2]}')
print(result.content_type.value, result.method)  # json_object json.loads
```

The detector recognizes 14 categories and returns structural evidence, a
heuristic score, an optional language, alternatives and a truncation flag.
It runs offline without Tiktoken, credentials or model downloads. It does
not compress, route or store the input. See [content detection](content_detection.md)
for precedence, scan limits and the synthetic benchmark.

## Count tokens locally

Run `.venv/bin/python examples/token_accounting.py` to compare two supplied
strings. The example prints the encoding, count type and signed savings.
The tokenizer may download public vocabulary data on first use. It never
sends the input text to a provider.

The registry accepts model metadata supplied by the caller. Tiktoken counts
standalone text exactly for a resolved encoding. Message lists are estimates.
Unsupported models get a labeled UTF-8 byte heuristic. The
historical `tokens` extra remains available and empty. See [tokenization](tokenization.md) for offline
setup, usage examples, error handling and the separate provider usage schema.
