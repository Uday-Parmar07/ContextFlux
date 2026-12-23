# Lossless JSON compression

Phase 3 accepts explicit, complete JSON strings through a local Python API.
It never calls an LLM or relies on a recovery store. The default selector
keeps the original unless a verified candidate saves at least two standalone
tokens. Use it only where JSON structure is the contract. Keep the original
when exact bytes, indentation, signatures, source locations or formatting matter.

## Usage

```python
import json

from contextflux.compressors.base import CompressionStrategy
from contextflux.compressors.json_codec import JsonLimits, decode_factored_json, minify_json
from contextflux.compressors.json_compressor import JSONCompressor
from contextflux.core.tokenizer import get_tokenizer

text = json.dumps([{"station": "東京", "temperature": i} for i in range(30)], indent=2)
limits = JsonLimits(max_chars=1_000_000, max_depth=64)
compressor = JSONCompressor(get_tokenizer("gpt-4o"), limits=limits, min_savings_tokens=2)
result = compressor.compress(text)
restored = result.optimized_content
if result.strategy == CompressionStrategy.JSON_ROWS:
    restored = decode_factored_json(restored, limits)
assert minify_json(restored, limits) == minify_json(text, limits)
if result.accounting is not None:
    print(result.strategy, result.accounting.tokens_saved, result.accounting.percentage_reduction)
```

The immutable result exposes `optimized_content` directly and excludes it
from its representation and Pydantic dumps. Keep payloads out of logs.
`accounting.original` and `accounting.optimized` are Phase 1 `TokenCount`
objects with model, tokenizer, count and kind. Their enclosing
`TokenAccounting` computes signed savings, percentage reduction and retention.
Provider usage remains separate. `latency_ms` measures local processing with a
monotonic clock. It excludes tokenizer setup.

## Validation and minification

1. Bound the input before parsing and tokenization. A linear scan tracks
   quoted strings, escaped characters and structural punctuation. Copy
   original spans while skipping only JSON space, tab, carriage return and
   line feed outside quotes. Never normalize Unicode or reformat numbers.
2. Validate the **original** using `json.loads`. Removing whitespace first
   could turn invalid input such as `[1 2]` into a valid but different value.
   Reject trailing content, incomplete documents and nonstandard numeric
   constants, including `NaN` and both infinities.
3. Preserve objects as ordered tuples of pairs, arrays as lists and numbers
   as tagged original spellings. This distinguishes empty arrays from empty
   objects, repeated keys from a single key, true from 1, and 1.00 from 1.
   It avoids conversion through floating point or bounded integers.
4. Parse changed compact output independently and compare the two trees.
   Duplicate keys retain their occurrence order. Their presence at any
   depth disables factoring. Valid JSON scalars can also be minified.

For example, `{ "a" : " x  y ", "a": 1.00e+2 }` becomes
`{"a":" x  y ","a":1.00e+2}`. Structural losslessness preserves every JSON
value and its order. Removed whitespace cannot be reconstructed.

## Rows v1

Consider this array of objects.

```json
[{"id":1,"active":true},{"id":2,"active":null},{"id":2,"active":null}]
```

The codec can represent it as the following single JSON document.

```json
{"$contextflux":"json-rows/v1","decode":"Zip keys with each row in order to rebuild the array of objects.","keys":["id","active"],"rows":[[1,true],[2,null],[2,null]]}
```

This small example illustrates the format. The envelope overhead can exceed
the savings, so the selector may keep the original.

- Only top-level arrays of nonempty objects with identical ordered key
  spellings are eligible. Different ordering, omitted fields, extra fields,
  mixed record types and duplicate keys anywhere disable factoring. The
  compact candidate remains eligible. No null padding occurs.
- The first record supplies the column list. The standard JSON decoder locates
  value boundaries in validated compact text. The encoder copies raw slices
  into rows, preserving escaped strings, nested structures and numeric literals.
  Equal records occupy separate positions.
- The independent decoder validates the whole envelope, version, literal
  instruction, exact field set, unique string keys, nonempty rows and widths.
  It checks expansion size before repeating keys. It pairs each key with the
  corresponding raw value, joins the rebuilt objects in order, and returns
  compact JSON text. It takes no tokenizer or out-of-band schema.
- The compressor decodes **every** factored candidate before comparing its
  token cost. The reconstructed text must equal the verified compact text
  character for character. A decoding or equivalence failure returns the
  original even if minification alone would have saved tokens. A candidate
  exceeding its own resource budget is ineligible.
- Any root object containing `$contextflux` passes through unchanged. Keep
  the strategy from trusted application metadata. Never infer that an
  arbitrary user object should be decoded solely from its marker. A user
  can supply a document identical to a valid envelope. A field with that
  name inside a record is ordinary data.

The optimized representation can change the JSON root shape. Set
`enable_factoring=False` when downstream consumers require the original shape.
No automatic decoding, heterogeneous bucketing, or recursive table selection
is part of Phase 3.

## Selection and fallback

Count the original, changed compact candidate and eligible verified envelope
with the same model-aware tokenizer. Identical candidates reuse the original
measurement. All framing, keys, version and instructions are included in
the measured text. Prefer the original on ties, then compact JSON. A positive
integer `min_savings_tokens` controls the inclusive acceptance threshold.
Heuristic-only counts always keep the original. No local estimate is billed
usage, and exact text counts exclude provider message framing.

| Decision | Meaning |
| --- | --- |
| `lowest_verified_count` | A verified candidate met the threshold |
| `invalid_json` | Invalid JSON or raw text unsuitable for UTF-8 |
| `size_limit`, `depth_limit`, `structure_limit`, `run_limit` | Input exceeded a processing budget |
| `reserved_marker` | Root marker collision or previously encoded output |
| `exact_count_required` | Only a heuristic measurement was available |
| `duplicate_keys`, `already_compact`, `candidate_limit` | Compact input with no eligible alternative |
| `no_token_savings`, `below_threshold` | No positive improvement or insufficient savings |
| `verification_failed` | Failed reconstruction or equivalence check |

A passthrough returns the unmodified string and reports `unchanged`.
Applied results report `structural`. The round-trip flag is true for accepted
transformations, false for verification failure and null for other skips.
When input validation or a size guard stops work before tokenization,
accounting is absent. This avoids invented counts or processing rejected inputs.

## Resource limits

| JsonLimits field | Default | Purpose |
| --- | ---: | --- |
| `max_chars` | 1,000,000 | Maximum input, envelope and decoded character count |
| `max_depth` | 64 | Maximum open containers, configurable up to 256 |
| `max_punctuation` | 200,000 | Bound structural brackets, braces, colons and commas outside strings |
| `max_run_chars` | 16,384 | Bound characters between structural delimiters, including strings and whitespace |

The Phase 2 detector still scans at most 65,536 characters. Call the JSON
compressor explicitly on larger documents. A detection result never replaces
complete validation. Limits bound input work but do not impose a time deadline.
The codec holds validated trees and candidate strings in memory and does
not stream. Increase limits only with sufficient memory and latency headroom.
Direct codec helpers raise `ValueError` for invalid input or limits. The
compressor translates rejection into passthrough.

## Measured synthetic benchmark

Run `.venv/bin/python -m benchmarks.json_compression` from the project root.
Install the package and [prepare the vocabulary cache](tokenization.md)
for offline use. The benchmark requires real Tiktoken and rejects heuristic
fallback. It prints aggregate metadata and per-dataset measurements, never
the input text.

Measured on macOS-27.0.1-arm64-arm-64bit, Python 3.12.14, Tiktoken 0.14.0,
model `gpt-4o` with `o200k_base`. Each of the nine deterministic
datasets was run with minification alone and with both strategies enabled.
Each configuration had one warm-up and 21 timed calls. The timer covers the
entire configured compressor call. Dataset generation, independent result
checks, vocabulary initialization and reporting are excluded. The p95
uses inclusive quantiles.

### Selection with both strategies enabled

All count columns are tokens. A dash means factoring was ineligible.
Byte counts use UTF-8. Verification covers applied transformations. The
benchmark separately checks unchanged payloads against the original string.

| Fixture | Original | Minified | Factored | Selected | Output | Saved | Reduction | Bytes in → out | Verified |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| repeated | 2702 | 1502 | 642 | json_rows_v1 | 642 | 2060 | 76.24% | 8302 → 1669 | Pass |
| unique | 3202 | 1903 | 1142 | json_rows_v1 | 1142 | 2060 | 64.33% | 10082 → 2459 | Pass |
| nested | 4082 | 1922 | 1402 | json_rows_v1 | 1402 | 2680 | 65.65% | 12773 → 3819 | Pass |
| heterogeneous | 1402 | 642 | — | json_minify | 642 | 760 | 54.21% | 3642 → 2201 | Pass |
| compact_uniform | 1903 | 1903 | 1142 | json_rows_v1 | 1142 | 761 | 39.99% | 7681 → 2459 | Pass |
| compact_object | 12 | 12 | — | passthrough | 12 | 0 | 0.00% | 32 → 32 | Unchanged |
| tiny_array | 10 | 10 | 40 | passthrough | 10 | 0 | 0.00% | 17 → 17 | Unchanged |
| small_api | 29 | 15 | — | json_minify | 15 | 14 | 48.28% | 64 → 40 | Pass |
| large_api | 38416 | 22809 | — | json_minify | 22809 | 15607 | 40.63% | 132994 → 92182 | Pass |

### Minification baseline and full compression latency

Time columns are milliseconds. Both modes include exact token counting.
The full mode measures the cost of evaluating both strategies where eligible.

| Fixture | Min-only tokens | Min-only bytes | Min-only p50 | Min-only p95 | Both p50 | Both p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| repeated | 1502 | 5901 | 0.9065 | 0.9399 | 1.6004 | 1.6355 |
| unique | 1903 | 7681 | 1.0732 | 1.0876 | 1.9284 | 1.9643 |
| nested | 1922 | 7092 | 1.5589 | 1.5941 | 2.6074 | 2.6636 |
| heterogeneous | 642 | 2201 | 0.4726 | 0.4821 | 0.4667 | 0.4819 |
| compact_uniform | 1903 | 7681 | 0.5035 | 0.6103 | 1.3515 | 1.3703 |
| compact_object | 12 | 32 | 0.0089 | 0.01 | 0.0089 | 0.0095 |
| tiny_array | 10 | 17 | 0.0078 | 0.0083 | 0.0341 | 0.0362 |
| small_api | 15 | 40 | 0.018 | 0.0198 | 0.0183 | 0.019 |
| large_api | 22809 | 92182 | 13.894 | 15.9398 | 13.9764 | 16.5398 |

Across one copy of each fixture, minification alone removed 21,040 of
51,758 tokens (40.65%) with six verified changes and three passthroughs
(33.33%). With both strategies enabled the output totaled 27,816 tokens,
saving 23,942 (46.26%) with seven verified changes and two passthroughs
(22.22%). These totals are weighted by token count. The large API response
dominates the sample and its top-level object prevents row factoring.
The tiny array would have grown from 10 to 40 tokens if forced into rows.
Results describe these fixtures and this encoding only. No downstream
answer quality, provider cost or production latency was measured.
