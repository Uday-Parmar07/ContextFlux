# Phase 6 relevance

The local API ranks passages in a supplied order. It performs no retrieval
from arbitrary files or networks. Use the optional backend only with an
operator-provisioned local directory. Run the [complete example](../examples/relevance.py)
with `.venv/bin/python examples/relevance.py` after caching the token vocabulary.

```python
from contextflux.relevance.bm25 import BM25
from contextflux.relevance.hybrid import HybridScorer
from contextflux.relevance.mmr import mmr_select, redundancy

docs = ["garden", "E-714 certificate failure", "E-714 certificate failure"]
query = "E-714"
print(BM25().rank(query, docs))
ranking = HybridScorer().score(query, docs)
print(ranking.order, ranking.semantic.status)
print(mmr_select(ranking.scores, [1, 3, 3], 4, redundancy(docs),
                 mandatory=frozenset({1}), lambda_=0.75))
```

## BM25

The tokenizer uses Unicode NFC composition, case folding and whole compound
tokens. It preserves forms such as `/srv/api.py`, `ERR-502`, UUIDs, versions,
timestamps, and signed scientific notation. Word segmentation is heuristic.
It provides no stemming, language-specific word breaking or case-sensitive
path resolution. Compound terms are not expanded into substrings.

For N documents including empty ones, let df(t) count documents containing
term t and f(t,d) count its occurrences in d. Let L be document length in
terms and A be the mean length. The positive, smoothed IDF variant is

```text
idf(t) = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))
BM25(q,d) = Σ idf(t) × f(t,d)(k1 + 1) /
                     (f(t,d) + k1(1 − b + b L/A))
```

Sum over distinct query terms. Repetition in the query cannot inflate a
score. Default k1 = 1.2 controls frequency saturation and b = 0.75 controls
length normalization. Absent terms, empty documents and empty queries
contribute zero. For an all-empty corpus use A = 1. Positional ties favor
earlier documents. Only query-term counts are retained during scoring.
The limits are 4,096 query characters, 4,096 documents, 65,536 characters
per document and 1,048,576 document characters combined.

## Embeddings and fallback

An `EmbeddingBackend` supplies a model identifier and `encode(texts)`.
`semantic_scores` batches the query and passages in input order. The default
batch size is 16 with a maximum of 64. Limit inference to 256 documents and
4,096 vector dimensions. Normalize each vector to unit Euclidean length,
then use the dot product, equivalent to cosine x·y / (‖x‖ ‖y‖). Zero vectors
give zero similarity. Empty document text scores zero. Nonfinite values,
inconsistent dimensions, failed inference and oversized inference requests
yield an unavailable status. No vectors or queries are cached. Keep the
returned request-local ranking private and release it after use.

Install `.venv/bin/python -m pip install -e '.[embeddings]'` only in an
environment that needs the optional backend. Supply trusted local weights,
for example the complete `sentence-transformers/all-MiniLM-L6-v2` snapshot.

```python
from pathlib import Path
from contextflux.relevance.embeddings import SentenceTransformerBackend
from contextflux.relevance.hybrid import HybridScorer

backend = SentenceTransformerBackend(Path("/opt/models/all-MiniLM-L6-v2"))
result = HybridScorer("weighted", backend).score("car", ["automobile", "garden"])
print(result.semantic.status, result.order)
```

The backend imports SentenceTransformers and loads the model under a lock
on first use. It specifies CPU, local files only and disabled remote code.
The configurable model ID is a label. There is no startup download. The
status is `disabled` when no backend or no query/documents were supplied,
`available` for successful inference and `unavailable` on failure. In
semantic-only mode the fallback is BM25. Fusion retains available lexical
and identifier channels. Model context limits can truncate scoring inputs.
The original document remains intact for selection and recovery.

## Fusion and diversity

The `RelevanceScorer` protocol returns a `Ranking` with one score per input
and optional semantic results. Hybrid scores are uncalibrated ranking signals.
BM25 and cosine channels clip negative values to zero and divide by the
largest positive score per channel. A channel without positive values is zero.
The exact channel is the fraction of distinct technical query terms matched
as whole normalized tokens. Default weights are 0.50 BM25, 0.35 semantic and
0.15 identifier. Remove unavailable embeddings and absent query identifiers,
then divide by remaining weight. A zero remaining weight falls back to BM25.

Reciprocal rank fusion sums 1/(k + rank) across channels with a positive hit,
uses one-based competition ranks for ties and scales by the largest fused
score. Default k = 60. Final ties follow original index. RRF can lose strong
score margins when a weak lexical match ranks first.

Maximal marginal relevance (MMR) adds the highest-scoring affordable document
i to the selected set S using

```text
λ relevance(i) − (1 − λ) max similarity(i,j) for j in S
```

Start with all mandatory positions. Use zero redundancy for an empty set,
nonnegative cosine for normalized vectors and Jaccard over token sets without
vectors. Default λ = 0.75. At λ = 1 only relevance matters. Resolve ties by
higher query relevance and then earlier position. Mandatory overflow fails
selection. For n candidates and m selected items, cached maximum penalties
take O(nm) comparisons, at most n(n−1)/2 similarity calls, and O(n) extra
space beyond inputs. A cosine comparison costs O(vector dimension).
Candidate count is capped at 256. Selection is greedy and cannot guarantee
optimal coverage or factual consistency.

## Statistical JSON integration

Pass `scorer=HybridScorer("bm25")` or a configured hybrid scorer to
`StatisticalJSONCompressor`. Without a scorer or a nonblank query, Phase 5
behavior remains unchanged. Otherwise each flat row becomes a field/value
search document. The optional priority averages the Phase 5 score and the
new score equally. Explicit `mmr_lambda` reranks up to 256 records before
the existing envelope budget search. Larger arrays skip MMR. Hard retention
and lossless checks remain authoritative. No new storage path is introduced.

## Measured ranking

The [benchmark](../benchmarks/relevance.py) uses eight questions with 24
documents each in development. The separate [holdout](../benchmarks/holdout.py)
uses eight new questions with 32 documents each, written after the selection
logic was frozen. No weights or thresholds were fitted to either set. Each
suite includes paraphrase, identifier, conflict, numeric, duplicate, multi-source,
distractor and exhaustive cases. Duplicate sources have separately labeled IDs.

The lexical baseline is Phase 5's query term overlap component. Phase 5 had
no passage ranker. The MMR configuration reranks weighted hybrid with unit
costs for retrieval evaluation. Recall@3 is the mean per-query fraction of
relevant IDs in the first three. Precision@3 is the mean hit count divided
by three. MRR averages reciprocal first relevant positions in the full order.
These metrics assess ranking before budget enforcement. Each timing distribution
uses three calls per question, with a warm model, median and inclusive p95
in milliseconds. The embedding interval includes local batching, transport,
normalization and cosine. It is part of the total time.

### Reproduce

Run `.venv/bin/python -m benchmarks.relevance` and
`.venv/bin/python -m benchmarks.rag_compression`. Set
`CONTEXTFLUX_HOLDOUT=1` for the independent evaluation. Without a configured
model these commands omit semantic-only runs and use lexical fallback for
fusion. Set `CONTEXTFLUX_MINILM` to a trusted local MiniLM snapshot for CPU
inference. With the embeddings extra the default runner uses SentenceTransformers.

This machine had cached MiniLM weights but no SentenceTransformers in the
project environment. System SentenceTransformers failed on a SciPy binary
import. For the measured runs, `CONTEXTFLUX_BENCH_PYTHON` selected a local
Python 3.10.8 executable with PyTorch 2.10.0 and Transformers 5.12.1. The
[benchmark-only worker](../benchmarks/local_minilm.py) disables those optional
scientific imports, uses offline AutoModel and AutoTokenizer, one CPU thread,
256 input tokens, attention-mask mean pooling and request-local normalization
in the parent. Only synthetic text enters this process. The snapshot revision
was `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`. The parent ran Python
3.12.14 on macOS 27.0.1 arm64. The measurements use actual pretrained weights.
Injected unit-test vectors and constructor stubs contribute no benchmark data.
The optional SentenceTransformers wrapper was not measured with real weights.
See [RAG optimization](rag_optimization.md) for compression and CCR outcomes.

### Independent holdout

| Method | Recall@3 | Precision@3 | MRR | Total ms | Embedding ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 5 lexical | 0.8125 | 0.4167 | 0.8095 | 0.061 / 0.067 | — |
| BM25 | 0.8125 | 0.4167 | 0.8006 | 0.099 / 0.107 | — |
| MiniLM | 1.0 | 0.5 | 0.875 | 41.803 / 52.159 | 41.718 / 52.071 |
| Weighted | 1.0 | 0.5 | 0.875 | 38.897 / 41.737 | 38.686 / 41.518 |
| RRF | 0.8125 | 0.4167 | 0.8229 | 38.743 / 40.526 | 38.517 / 40.269 |
| Weighted + MMR | 0.9375 | 0.4583 | 0.875 | 39.792 / 41.791 | 38.725 / 40.729 |

### Development

| Method | Recall@3 | Precision@3 | MRR | Total ms | Embedding ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 5 lexical | 0.875 | 0.4583 | 0.8006 | 0.047 / 0.059 | — |
| BM25 | 0.875 | 0.4583 | 0.8006 | 0.077 / 0.131 | — |
| MiniLM | 1.0 | 0.5 | 1.0 | 27.872 / 37.036 | 27.79 / 36.958 |
| Weighted | 1.0 | 0.5 | 0.8542 | 27.069 / 34.416 | 26.871 / 34.176 |
| RRF | 1.0 | 0.5 | 0.8542 | 26.945 / 33.046 | 26.749 / 32.804 |
| Weighted + MMR | 1.0 | 0.5 | 0.8542 | 28.012 / 34.639 | 27.358 / 33.909 |
