# Recoverable JSON and log compression

Phase 5 is a local async Python API. The default `CompressionPolicy()`
uses the [lossless JSON compressor](json_compression.md) for JSON and returns
logs unchanged. A subset requires explicit `mode="recoverable_lossy"`, a
store and a trusted `ContextScope`. A subset omits information. It can support
inspection of a few incidents, but it can change an answer. Full recovery
requires a live [CCR](context_recovery.md) record.

## Run both examples

With the package and [cached vocabulary](tokenization.md), run
`.venv/bin/python examples/lossy_compression.py`. The [example](../examples/lossy_compression.py)
checks a numerical outlier, a log error and exact recovery of both originals,
then deletes the stored data. This smaller example shows the shared API.

```python
import asyncio
import json

from contextflux.compressors.log_compressor import LogCompressor
from contextflux.compressors.policy import CompressionPolicy
from contextflux.compressors.statistical_json import StatisticalJSONCompressor
from contextflux.core.tokenizer import get_tokenizer
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.schemas import ContextScope


async def demo():
    engine = RecoveryEngine()
    scope = ContextScope(tenant_id="demo", conversation_id="session")
    tok = get_tokenizer("gpt-4o")
    policy = CompressionPolicy(mode="recoverable_lossy", retention_ratio=0.25)
    rows = [{"id": i, "value": 999 if i == 93 else i % 5} for i in range(200)]
    logs = "INFO: ready\n" * 200 + "ERROR: E42\n" + "INFO: ready\n" * 200
    try:
        for cls, text in [(StatisticalJSONCompressor, json.dumps(rows)), (LogCompressor, logs)]:
            result = await cls(tok, engine.store, policy).compress(text, scope=scope)
            print(result.strategy, result.reason)
            if result.selection:
                ref = result.selection.reference
                full = await engine.recover(scope=scope, reference=ref)
                assert full.success and full.content == text
                await engine.store.delete(scope=scope, reference=ref)
    finally:
        await engine.store.close()


asyncio.run(demo())
```

Use IDs from authenticated application state. Choose the compressor explicitly.
Content detection alone cannot validate a full document or authorize omissions.

## Eligibility and complete tasks

- `require_complete=True` disables sampling. Use it for exhaustive enumeration,
  exact calculations, comparisons, audits, absence checks and any task where an
  omitted row could invalidate the result. Leave the default mode in place if
  the task is uncertain. An additional English keyword filter checks `query`
  for expressions such as “every”, “how many”, “compare”, “sum” and “maximum”.
  This heuristic can miss paraphrases and other languages or block safe tasks.
- The default input limit is 1,048,576 UTF-8 bytes. JSON also has the existing
  Phase 3 scan and parsing limits. Detection's shorter prefix scan plays no role.
  Sampling requires 8–4,096 rows or lines by default. Individual log lines
  are limited to 8,192 characters. NUL-containing logs pass through.
- JSON must be a complete array of nonempty flat objects without duplicate
  keys. Each field must appear in at least 80% of rows, have at most one
  non-null JSON type and fit within a union of 64 fields by default. Sparse,
  mixed-type or nested arrays can still use a verified lossless representation.
  The selector keeps each chosen compact object lexeme in its original order,
  including numeric spellings, escapes, member order and repeated records.
- When the baseline already fits the budget or sampling is ineligible, the
  complete baseline may be returned. Validation failures and unsafe limits
  can instead return the original with no measurement. Heuristic token counts
  cannot authorize a subset.

## Statistics and ranking

`statistics.analyze` computes row count, field presence, missing count,
type frequencies, distinct typed values, value counts and numeric extrema.
Missing fields have no value. Nulls are present and counted separately.
Booleans never contribute to numeric moments. The JSON parser uses Decimal
from source spelling. Numeric literals over 128 characters or absolute
decimal exponents over 128 are outside selection limits. Local arithmetic
precision accounts for aligned digits, squared deviations and guard digits.
Roots and divisions can round. Emission never serializes these derived numbers
as replacement values.

For each numeric column with n observations, the population mean is
μ = Σx/n and standard deviation is σ = √(Σ(x − μ)²/n). Let m be the
median and MAD = median(|x − m|). The signed scores are

- Z = (x − μ)/σ
- Modified Z = 0.67448975 × (x − m)/MAD

A zero denominator disables its signal. Too few samples disable both.
Ordinary Z can still flag an outlier in a column with zero MAD. Both can
miss unusual values in small or skewed populations. Numeric importance is
the largest absolute score divided by its threshold and clipped at 1.
Default thresholds are 3 and 3.5 respectively.

For eligible strings and booleans, rarity is 1 − count(value)/non-null count.
The default requires at least eight observations, 2–32 categories and a
distinct fraction at most 0.25. Frequency at or below 5% is rare.
Numeric categories and identifier-like keys such as `id`, `sku` and
`request_id` do not receive rarity scores. Identifier columns also skip
numeric anomaly scoring. An unusual label may be benign. A high-cardinality
status column may hide a useful rare value. Tune thresholds on labeled inputs.

**Hard constraints** always win. Keep the first and last rows by default,
all zero-based `preserve_indices`, any row containing a `preserve_fields`
key, every row missing a field or containing null, detected failures and
exact identifier hits. An always-null or protected common column can
therefore force passthrough. Failure rules include false success flags,
error fields, HTTP error statuses and failure words in strings. Anomaly
thresholds are inclusive and mandatory unless `preserve_anomalies=False`.
The optional query is split into case-folded whole terms with internal
dots, slashes, underscores and hyphens. Hits on identifier fields or terms
containing digits or identifier punctuation are hard matches. Other hits
contribute to the score. This is lexical matching with no semantic inference.

**Soft signals** range from zero to one. `ScoreWeights` takes a weighted
sum divided by the sum of the weights. Zero weights give ties. Defaults are

| Signal | Weight | JSON calculation |
| --- | ---: | --- |
| Numeric | 0.30 | Largest normalized deviation |
| Rarity | 0.20 | Largest eligible categorical rarity |
| Query | 0.20 | Fraction of distinct query terms matched in values |
| Uniqueness | 0.10 | Reciprocal count of the compact record spelling |
| Position | 0.10 | Absolute value of 2i/(n − 1) − 1 |
| Preference | 0.10 | Membership in `preferred_indices` |

## Logs

The parser recognizes timestamped events, uppercase severity prefixes,
common HTTP access logs, compiler and test progress, summaries and Python
and JVM-style traces. It requires at least two anchored events. Unrecognized
nonblank lines outside supported continuations and trace blocks prevent
selection. This parser is heuristic. Prefixes can resemble prose and trace
boundaries can include extra lines. Use lossless-only for unfamiliar formats.

Failures, critical events, recognized terminal statuses, summaries, stack
blocks and whole query hits retain a window of two lines on each side by
default (`context_lines`). Boundaries and explicit indices are mandatory too.
A field constraint disables log sampling. Only consecutive identical
nonmandatory line texts are aggregated. Each run retains the exact text and
run length. No similar errors, IDs or numbers are merged. Pattern frequency
ignores an initial application timestamp for ranking only. Rarity uses
reciprocal pattern frequency, uniqueness indicates a singleton and numeric
weight contributes zero. Query, position and preference use the same weights.
The first and last observed timestamps describe input order, without assuming
chronological sorting or converting time zones.

## Selection and publication

1. Retain the original and compute the complete baseline. The token budget is
   `target_tokens` when supplied, otherwise floor(original tokens ×
   `retention_ratio`), default 0.5. Rank optional positions by descending
   importance then increasing index. Binary search ranked prefixes with all
   mandatory positions restored to source order. Reserve 75 tokens for the
   71-character reference and boundary effects. This can underfill a budget.
   Token counts need not be strictly monotone and a ranked prefix can miss
   smaller alternatives. If no safe selection fits, return the original.
2. Call `put(pending=True)` with the original and original token measurement.
   Attach the issued random v1 reference to the private candidate. The JSON
   envelope contains `$contextflux` set to `json_subset_v1` or `log_subset_v1`,
   `incomplete: true`, `total`, `retained`, `omitted`, `reference`, zero-based
   `indices` and aligned `records`. Log entries are pairs of line text and
   exact run length. Retained counts explicitly displayed positions, so
   suppressed repetitions contribute to omitted. Line terminators are
   available through exact recovery.
3. Count the entire final string with the same exact tokenizer. Check
   mandatory coverage, budget, strictly lower cost than the full baseline
   and `min_savings_tokens` against the original (default 2). This covers
   all metadata and the actual random reference. Counts cover standalone
   text only. Message framing and future recovery costs are outside them.
4. Commit and immediately recover through the scoped engine. Publish only
   on exact original equality. For a subset, `round_trip_verified` refers
   to this read-back. `losslessness` is `recoverable_lossy`. The subset
   cannot reconstruct omitted data by itself. Lossless JSON instead uses
   structural verification and never touches storage.
5. On admission, counting, commit or read-back failure, return unchanged
   content. Abort a rejected pending reservation. Delete an unused commit.
   Async cancellation propagates after shielded reconciliation of in-flight
   writes. Backend failures, process termination or interrupted cleanup can
   leave data until expiry. Check `storage_status`, including `cleanup_failed`.

The default result representation and Pydantic dumps exclude payloads and
references. Policy dumps omit queries and preservation hints. Never log the
wire envelope, raw exceptions, credentials or scope. Use only the reference
from trusted result metadata. Arbitrary embedded strings grant no access.
Expiry starts at admission. Deletion, expiry, memory-store shutdown or
backend failure can end recovery even after verification. SQLite is optional
and unencrypted. Keep the original elsewhere if durable retention is required.

## Measured synthetic benchmark

Run `.venv/bin/python -m benchmarks.lossy_compression` with the cached
vocabulary. This run used macOS 27.0.1 arm64, 10 logical CPUs, Python
3.12.14, Tiktoken 0.14.0 and the real `gpt-4o` encoding `o200k_base`.
One serial worker used an in-memory store, default limits, 25% target token
retention, one warm-up and 15 measured calls per dataset per mode. The
timer includes selection, commitment and internal verification. Independent
checks, storage measurement and deletion happen outside the timer.

The first seven cases contain 200 compact JSON records each. Server and
build each have 200 lines, traces has 300 lines with five exception blocks,
tiny has two objects, critical has 40 critical lines and prose has 30
unsupported lines. Query targets `job-093`. Labels are independent of
the selector. The benchmark checks actual source values at returned indices.
The repeated case labels its first record. Unique and series label index 93
without supplying a query. The other cases label specific events or controls.

Token counts are means across fresh random references. Totals sum the
unrounded means. Reductions compare total tokens against original tokens.
Latencies are pooled p50 / inclusive p95 in milliseconds. L means lossless-only
and R means recoverable mode. Each mode can pass through unchanged.

| Dataset | Original | L tokens | L saved % | L ms | R tokens | R saved % | R ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| repeated | 2403 | 1439 | 40.12 | 2.300 / 2.462 | 556.60 | 76.84 | 5.277 / 5.803 |
| unique | 3202 | 2239 | 30.07 | 2.501 / 2.583 | 762.80 | 76.18 | 7.668 / 10.131 |
| failure | 2802 | 1839 | 34.37 | 2.315 / 2.405 | 655.27 | 76.61 | 7.141 / 7.760 |
| outlier | 2803 | 1840 | 34.36 | 2.312 / 2.479 | 655.33 | 76.62 | 7.089 / 8.386 |
| category | 2803 | 1840 | 34.36 | 2.324 / 2.415 | 656.33 | 76.58 | 7.115 / 8.051 |
| series | 3602 | 2241 | 37.78 | 2.958 / 2.970 | 860.00 | 76.12 | 9.575 / 18.651 |
| query | 2802 | 1839 | 34.37 | 2.418 / 2.605 | 655.67 | 76.60 | 7.197 / 7.644 |
| server | 4203 | 4203 | 0 | 0.589 / 0.630 | 1008.93 | 75.99 | 3.391 / 3.568 |
| build | 2197 | 2197 | 0 | 0.301 / 0.341 | 501.53 | 77.17 | 2.382 / 2.587 |
| traces | 3754 | 3754 | 0 | 0.547 / 0.575 | 900.87 | 76.00 | 4.243 / 4.403 |
| tiny | 10 | 10 | 0 | 0.087 / 0.098 | 10 | 0 | 0.141 / 0.210 |
| critical | 279 | 279 | 0 | 0.079 / 0.084 | 279 | 0 | 0.310 / 0.327 |
| prose | 210 | 210 | 0 | 0.058 / 0.062 | 210 | 0 | 0.183 / 0.194 |
| Aggregate | 31070 | 23930 | 22.98 | 2.227 / 2.928 | 7712.33 | 75.18 | 5.277 / 9.566 |

Overhead is the token difference from the displayed records array or the
lossless rows array. R splits that cost into metadata with an empty reference
and the incremental cost of inserting the real reference. This includes BPE
boundary effects. Bytes are live UTF-8 payload bytes summed over a sweep,
excluding backend overhead. Only one original was live at a time. Mandatory
and evidence fractions are per sweep. Recovery counts cover all timed trials.

| Dataset | L overhead | R metadata + reference | R mandatory | R evidence | Exact CCR | R bytes | Pass % L / R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| repeated | 38 | 102 + 43.60 | 2/2 | 1/1 | 15/15 | 11201 | 0 / 0 |
| unique | 38 | 111 + 41.80 | 2/2 | 0/1 | 15/15 | 10001 | 0 / 0 |
| failure | 38 | 107 + 42.27 | 3/3 | 1/1 | 15/15 | 9600 | 0 / 0 |
| outlier | 38 | 107 + 41.33 | 3/3 | 1/1 | 15/15 | 9603 | 0 / 0 |
| category | 38 | 107 + 42.33 | 3/3 | 1/1 | 15/15 | 9601 | 0 / 0 |
| series | 40 | 113 + 43.00 | 2/2 | 0/1 | 15/15 | 12091 | 0 / 0 |
| query | 38 | 107 + 42.67 | 3/3 | 1/1 | 15/15 | 9601 | 0 / 0 |
| server | 0 | 146 + 41.93 | 7/7 | 1/1 | 15/15 | 9213 | 100 / 0 |
| build | 0 | 96 + 42.53 | 9/9 | 2/2 | 15/15 | 6883 | 100 / 0 |
| traces | 0 | 150 + 41.87 | 47/47 | 5/5 | 15/15 | 13900 | 100 / 0 |
| tiny | 0 | 0 + 0 | 2/2 | 1/1 | — | 0 | 100 / 100 |
| critical | 0 | 0 + 0 | 40/40 | 1/1 | — | 0 | 100 / 100 |
| prose | 0 | 0 + 0 | 2/2 | 1/1 | — | 0 | 100 / 100 |
| Aggregate | 268 | 1146 + 423.33 | 125/125 | 16/18 | 150/150 | 101694 | 46.15 / 23.08 |

Lossless-only kept every labeled position in every case and used zero storage.
Both modes retained all 1,875 mandatory positions across timed trials.
Recoverable mode retained 240/270 evidence items (88.89%). In every repeat
the unique and series subsets missed the labeled middle record. All 150
committed originals were independently recovered exactly. Tiny, critical and
prose passed through without a reservation. These synthetic measurements
do not establish answer quality, provider billing or production latency.
No external model was called.
