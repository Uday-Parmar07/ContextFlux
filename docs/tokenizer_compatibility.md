# Tokenizer compatibility and cache-aware Responses optimization

## Quick start

`strict` is the default. With Tiktoken 0.14.0 it leaves `gpt-6.3-astra`
unchanged. To opt in to conservative JSON whitespace reduction, first
check the local cache. These checks make no inference requests.

```sh
source .venv/bin/activate
contextflux doctor --tokenizer-policy conservative-estimate
```

If either vocabulary is missing, prepare it explicitly on a connected
machine, or follow the [offline setup](tokenization.md#setup-and-offline-use).
The command below may download public vocabularies. It requires no API key.

```sh
python -c 'import tiktoken; tiktoken.get_encoding("o200k_base"); tiktoken.get_encoding("cl100k_base")'
contextflux doctor --tokenizer-policy conservative-estimate
```

Use the same environment for the doctor check and wrapper. Doctor checks
the installed version, sample model names, configured models by position,
and local SHA-256 hashes of both vocabulary files. A verified mapping and a
cached vocabulary are separate prerequisites for offline exact text counting.
The proxy pair is loaded lazily only after both local files pass inspection.

## What counts as verified

The registry reads exact names in OpenAI's [Tiktoken table](https://github.com/openai/tiktoken/blob/main/tiktoken/model.py).
It ignores prefix matching, which also matches nonexistent suffixes.
The reviewed snapshot `gpt-4o-2024-08-06` uses the
[Cookbook mapping](https://cookbook.openai.com/examples/how_to_count_tokens_with_tiktoken).
Examples from the tested installation follow.

| Model IDs | Encoding |
| --- | --- |
| `gpt-4o`, `gpt-4o-2024-08-06`, `gpt-4.1`, `gpt-5`, `o1`, `o3`, `o4-mini` | `o200k_base` |
| `gpt-4`, `gpt-3.5-turbo`, `gpt-3.5`, `gpt-35-turbo` | `cl100k_base` |
| `gpt-6.3-astra` | No verified mapping found |

The [Astra model guide](https://developers.openai.com/api/docs/guides/latest-model/gpt-6.3-astra)
and Tiktoken sources reviewed here did not establish the Astra vocabulary.
Do not extrapolate from the model family, available context window, reported
usage or the performance of an estimator. Rerun doctor after upgrades.
Tokenizer support alone says nothing about deployment access or protocol support.

Operator mappings live in `ModelMetadata` or the `CONTEXTFLUX_MODELS` catalog.
For example, an entry describing a private deployment could look like this.

```json
{
  "model_id": "example-deployment",
  "provider": "openai",
  "tokenizer_alias": "gpt-4o",
  "tokenizer_provenance": "Example deployment manifest revision 7",
  "tokenizer_version": "0.14.0"
}
```

A tokenizer alias references a distinct verified model directly and requires
provenance. Alternatively, specify `tokenizer_id` with an installed encoding
name. Legacy IDs without explicit provenance use the label `operator`.
An optional version pin must match the installed Tiktoken version exactly.
A conflict, invalid mapping, version mismatch or unsupported provider disables
optimization. A valid operator assertion on an unverified deployment remains
`configured`. It never changes the requested model or authorizes strict
gateway compression. Setting a nonempty gateway catalog also restricts which
model IDs can be requested. No catalog entry is needed for a default wrapper.

## Policy and decision rules

Choose the policy with `--tokenizer-policy` on `doctor` or `wrap codex`
before the native argument separator. The flag takes precedence over a
valid `CONTEXTFLUX_TOKENIZER_POLICY` setting. The standalone gateway reads
the environment. Neither policy changes model selection or enables lossy
compression. Diagnostic subscription passthrough bypasses optimization.

- **strict** requires a verified mapping and a usable vocabulary. Unsupported
  models pass through with an approximate local size measurement where possible.
- **conservative-estimate** leaves the verified path intact. For an unknown
  OpenAI Responses model it compares both BPE estimators and UTF-8 bytes.
  A missing or damaged proxy vocabulary stops the transformation. This
  exception does not apply to Chat Completions, CCR, RAG or standalone
  compression endpoints.

By default only matched [native output formats](native_tool_outputs.md) carrying complete
JSON objects or arrays can change. The [lossless codec](json_compression.md) verifies typed
values, order, numeric spellings and string content before removing whitespace.
The proxy path also rejects duplicate keys, reserved envelopes, outputs over
65,536 characters and expensive tokenization runs. File reads, mixed shell and code output,
obvious path or source fields and ambiguous call IDs remain protected.
The request is limited to 512 input items and 64 candidates. The proxy never
samples rows, factors schemas, generates summaries or adds references.

The separate [experimental terminal log opt-in](terminal_log_runs.md) also
uses these acceptance gates. Only verified direct shell progress logs with
exact local expansion qualify. Unsupported, truncated and formatting-sensitive
content stays unchanged.

Each fresh proxy candidate must pass the gates below both on its own and as
part of the final canonical JSON request. For token savings A and B, require
both positive and |A − B| / max(A, B) within the disagreement limit.

| Environment setting | Default | Meaning |
| --- | ---: | --- |
| `CONTEXTFLUX_PROXY_MIN_SAVINGS_TOKENS` | 32 | Minimum saved by each estimator |
| `CONTEXTFLUX_PROXY_MIN_SAVINGS_BYTES` | 128 | Minimum UTF-8 byte reduction |
| `CONTEXTFLUX_PROXY_MAX_DISAGREEMENT` | 0.20 | Maximum relative difference in savings |

Only selected output string spans are replaced in the original HTTP body.
The resulting bytes must be shorter and parse to the intended candidate.
If verification fails, the original body goes upstream. Both estimators can
be wrong for the same input. Agreement supplies a conservative filter,
without establishing actual provider savings or model comprehension.

## Prefix stability and privacy

[OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)
depends on matching prefixes. Reformatting an early item can make the
entire suffix ineligible for reuse, even if fewer tokens are submitted.

- Only first-seen outputs in the trailing group of function calls and results
  receive new optimization decisions. Previously unseen history stays unchanged.
  Repeated items reproduce prior choices when the request remains eligible
  and all final safety checks pass. Stateful references and identified
  subscription compaction requests take precedence and pass through unchanged.
- Instructions, reasoning, tool definitions, function arguments, call IDs,
  `prompt_cache_key`, `prompt_cache_retention` and other envelope bytes stay
  intact. Provider cache fields are never generated or changed.
- A per-process secret keys digests of the authenticated tenant, thread or
  conversation partition, model and output item. A private wrapper without
  a thread ID uses its own lifetime as the partition. Use a stable
  `x-conversation-id` for a standalone gateway. Partition keys grant no
  authorization. Only digests and decisions are retained, up to 8,192 per
  engine. At capacity, unseen outputs stay unchanged. Existing decisions
  are never evicted to make room.
- This bounded memory cannot coordinate workers or survive restarts.
  Changed identifiers, caller serialization, policy failures and provider
  processing can all change the effective prefix. A matching local prefix
  cannot establish a provider cache hit.

## Reading the results

An exact standalone count describes text under one encoding. Canonical request
counts remain estimates even with a verified vocabulary. Confidence labels
identify the evidence source and carry no probability. The byte heuristic
rounds UTF-8 length divided by four upward and cannot authorize optimization.

Per-request proxy diagnostics include both counts under `proxy_counts`.
The legacy scalar estimate uses the first proxy (`o200k_base`). Use
`by_method` in [session statistics](session_analytics.md) for separate series.
Never sum the proxy estimates. Session totals for mixed methods are null.
`bytes_saved` compares actual prepared HTTP body lengths, excluding headers.
`usage_samples` and `cache_samples` indicate how many attempts have provider
measurements. Missing usage on a failed attempt contributes no inferred usage.
No subscription quota or monetary savings are derived from these estimates.

## Offline measurements

Run `python -m benchmarks.tokenizer_compatibility` in the checkout with
both vocabularies cached. The in-process subscription transport uses synthetic
HTTP/SSE responses without usage. This run used macOS 27.0.1 arm64, Python
3.12.14 and Tiktoken 0.14.0. Each configuration used one warm-up per scenario
and five measured repetitions, totaling 50 requests. Mean optimization
time includes checks, skipped attempts, counting and wire preparation.

| Model and policy | Estimated input before → after | Reduction | HTTP body bytes before → after | Mean ms |
| --- | --- | ---: | --- | ---: |
| GPT-4o strict | 407,825 → 261,600 | 35.85% | 1,164,135 → 914,685 | 10.470 |
| Unmapped strict | 291,210 → 291,210 (byte heuristic) | 0% | 1,164,785 → 1,164,785 | 0.595 |
| Unmapped conservative, o200k proxy | 407,825 → 261,600 | 35.85% | 1,164,785 → 915,335 | 16.361 |
| Same conservative requests, cl100k proxy | 407,775 → 261,550 | 35.86% | same requests | same timing |

The unmapped ID was `fixture-unmapped-v1`. Both enabled paths changed 20 of
50 requests, saving 249,450 bytes each. JSON results and structured tests
changed five times each. Ten of 15 multi-turn requests changed. Compiler
errors, plain logs, search output, stateful requests and tiny JSON stayed
unchanged. Unknown strict changed zero requests. All 150 envelope, structure
and SSE checks and all 30 simulated prior-input prefix checks passed.
The additional rejection scenarios change the workload mix compared with
the earlier six-case benchmark. There were no live provider observations.

## Optional live comparison

These commands use your subscription quota. Run them manually in a trusted
project with a read-only tool that returns formatted JSON. Replace the
example tool name with one you have configured. Keep the workload, model
and repository constant. Plain shell text or file reads may yield zero changes.
Without an installed JSON tool, try the [native smoke test](native_tool_outputs.md#manual-subscription-check).

```sh
codex login status
export CONTEXTFLUX_SESSION_SUMMARY=1 CONTEXTFLUX_STATS=1
task='Use the read-only list_results tool once. Count failed checks. Do not modify files.'
contextflux wrap codex --auth subscription --tokenizer-policy strict -- exec --ephemeral --sandbox read-only -m gpt-6.3-astra "$task"
contextflux stats --last-session --json
contextflux wrap codex --auth subscription --tokenizer-policy conservative-estimate -- exec --ephemeral --sandbox read-only -m gpt-6.3-astra "$task"
contextflux stats --last-session --json
```

Compare eligible and optimized attempts, skip reasons, failure categories,
method-specific estimates and byte savings. Compare provider input, cached
and non-cached tokens only with their coverage. Live tool choices, responses
and cache state can vary across runs. Two sessions alone cannot isolate the
effect of compression on quota or establish answer quality.
