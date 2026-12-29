# Native CLI session analytics

## Use

The wrapper leaves the terminal under native CLI control. Both reporting
and persistence are off by default. Export either setting independently in
the shell that launches ContextFlux.

```sh
export CONTEXTFLUX_SESSION_SUMMARY=1
export CONTEXTFLUX_STATS=1
# Optional custom path for both writing and reading
export CONTEXTFLUX_STATS_DB="$HOME/.contextflux/stats.sqlite3"

contextflux wrap codex --auth subscription
contextflux stats
contextflux stats --last-session
contextflux stats --json
contextflux stats --session SESSION_ID --json
```

Replace `SESSION_ID` with the 32 lowercase hex characters in the summary or
JSON. The summary goes to stderr after the native process exits. The CLI
lists the latest 100 saved sessions, newest first. Both filters work with
JSON, always an array. An empty history returns `[]`. An unknown explicit
ID exits 1, an invalid ID exits 2. The standalone server does not save
wrapped-session history. API-key sessions support the same summary and
history settings. API calls can incur charges.

## Claude Code usage

Session `skip_counts` use the same fixed reasons as completed request diagnostics
for unmodified Messages calls. A request that only replays an accepted
representation records `historical_prefix_replay` and increments the replay
counter. Its outgoing body changed, so it is excluded from skips. Existing
sessions retain their original aggregates, including `not_evaluated` when the
earlier recorder discarded the reason.

The same settings apply to [Claude Code](cli-claude.md). The JSON report
identifies `integration` and `provider`. Older sessions default to Codex.
The `usage` object reports native Anthropic `input_tokens` as `base_input_tokens`,
cache reads as `cached_input_tokens` and creation as `cache_write_input_tokens`.
The shared `input_tokens` field totals base input and reported cache components.
Non-cached input includes writes. Cache breakdowns have their own coverage.
Output uses the last cumulative update. Missing counts stay unavailable.
A partial or errored SSE message contributes no provisional usage. No local
estimate, price, quota change or token savings are inferred. Model discovery
and `token_count_requests` are separate from inference. `stream_counts` tracks
terminal statuses. Native retries are separate HTTP attempts.

## Codex accounting

The gateway creates local random identifiers independent of Codex sessions,
provider requests and authentication. A middleware completion is one HTTP
attempt. Native retries count as additional attempts. A catalog lookup
increments only the discovery counter. Unauthenticated local probes are
excluded from wrapper totals. Each authenticated Responses attempt counts
as optimized or unchanged regardless of outcome. Failures include cancelled,
interrupted and incomplete requests. An HTTP 200 alone cannot complete a stream.

The Python `create_app(observe=...)` callback gets transient `GatewayMetrics`.
It includes request and session IDs, auth mode, provider, requested model,
the upstream model when supplied, strategies, eligibility, skip reason,
request and provider timing, streaming status, errors and usage.
`effective_model` falls back to the strict dispatch target when the provider
omits the model. Subscription `--diagnostics` exposes a sanitized subset
without model names and disables provider retries. It changes retry behavior,
so use the same flags for both sides of a comparison.

The [native Codex 0.168.0 usage schema](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/codex-api/src/sse/responses.rs)
supplies the following fields when available.

| Native response usage field | Session field inside `usage` |
| --- | --- |
| `input_tokens` | `input_tokens` |
| `input_tokens_details.cached_tokens` | `cached_input_tokens` |
| `input_tokens_details.cache_write_tokens` | `cache_write_input_tokens` |
| `output_tokens` | `output_tokens` |
| `output_tokens_details.reasoning_tokens` | `reasoning_tokens` |
| `total_tokens` | `total_tokens` |
| `codex_rollout_budget_units` | `codex_rollout_budget_units` |

One validated terminal event supplies usage per stream. Intermediate snapshots
and repeated terminal frames never add to the count. Terminal failure,
incomplete and cancellation events can still report consumption. An interruption
without a terminal event leaves usage unknown. The existing gateway sanitizes
provider errors and forwards successful event bytes unchanged.

Each total sums only reported values. `usage_samples` gives the number of
requests contributing to each field. Missing fields stay null, explicit zeros
are counted. Cached and cache-write counts are breakdowns of input, and
reasoning is a breakdown of output. Never add them to totals. Codex's terminal
display may follow different accounting rules. No conversion to subscription
quota, monetary savings or routing gains is inferred.

## Local estimates and overhead

For comparable request pairs, let O be the sum of original estimated inputs,
P the sum after optimization and R the sum of ContextFlux retrieval continuation
inputs. Estimated net savings equal O − P − R. The request compression ratio
is net savings divided by O. The session percentage multiplies this ratio
of sums by 100. Zero or unknown baselines give no percentage. Negative savings
are retained. Tool definitions and references are already counted in P.
Codex Responses currently permits only lossless minification, so recovery
costs are zero. Recovery overhead applies to supported Chat Completions flows.

Estimates count the canonical serialized request, including tools and metadata.
They cannot predict provider framing, cached billing or state retained upstream.
`estimated_requests` counts measured pairs including failed attempts, and
`heuristic_requests` counts byte-based estimates. `verified_requests` and
`proxy_requests` count verified vocabulary and dual-estimator measurements
respectively. `unknown_tokenizer_requests` includes approximate and configured
measurements without a verified mapping. These counters overlap.
`--passthrough` intentionally bypasses tokenization. Its estimates are unavailable.
The enabled path still reports zero measured savings for unchanged pairs.

`by_method` separates estimates by confidence and encoding. A proxy pair
describes the same requests twice. Mixed-method sessions leave aggregate
input estimates and savings null. Use the individual series and `bytes_saved`
with `byte_samples`. The [compatibility guide](tokenizer_compatibility.md)
explains the gates. Earlier stored sessions lack these breakdowns.

`usage_samples` gives per-field reporting coverage across attempts. Only
attempts with both input and a valid cached count contribute to
`cache_samples`, `paired_input_tokens`, `paired_cached_input_tokens`,
`non_cached_input_tokens` and `cached_input_ratio`. Missing details stay
unknown. For example, 947,019 cached out of 1,048,150 paired input tokens
leave 101,131 non-cached tokens, with 90.35% cached. These figures cannot
establish how many tokens an optimization saved. `failures` groups unsuccessful
attempts under fixed labels without retaining provider messages.

`tokenization_ms` measures tokenizer resolution and full-request measurement
within optimization time. Compressor-internal counts remain in optimization time.
The optimization mean includes skipped attempts. Upstream latency measures
wall time across dispatch and streaming, including downstream backpressure,
averaged over attempts that started provider work. Duration spans the ready
listener's wrapped process lifetime.

Eligibility is unknown when evaluation was disabled or unavailable. Skip counts
include `optimization_disabled`, `missing_tokenizer`, `protected_content`,
`no_eligible_content`, `unsupported_format`, `below_threshold`,
`safety_rejection`, `optimizer_unavailable`, `estimators_unavailable`,
`estimator_disagreement`, `cache_prefix` and `not_evaluated`.
`cache_protected_items` and `cache_replayed_items` count decisions on eligible
history, including requests where fresh items were also optimized.
The [native parser](native_tool_outputs.md) distinguishes `no_tool_outputs`,
`unpaired_output`, `ambiguous_call`, `unsupported_envelope`, `unfinished_or_failed`,
`non_json_output`, `mixed_text`, `truncated_output`, `invalid_json` and `output_limit`.
Only aggregate skip counts enter statistics. Detailed item counters stay transient.
Tiktoken 0.14.0 in the test environment did not map `gpt-6.3-astra` automatically.
Strict mode skips this model. Only explicit `conservative-estimate` allows
proxy-gated JSON minification. A byte heuristic alone cannot authorize it.

API-key reports can estimate input savings for successfully optimized requests
with a known tokenizer, an operator-supplied `input_usd_per_million_tokens` in `CONTEXTFLUX_MODELS`,
matching reported and requested IDs, consistent usage and no observed cache
reads or writes. The estimate uses net input tokens times the configured flat
input rate divided by one million. `priced_requests` indicates coverage.
Missing cache details or price tiers can limit the estimate. This is no invoice
prediction. Subscription reports omit USD fields.

## Shadow routing

The optional [shadow evaluation](shadow_routing.md) records tier histograms,
complexity, recommendation confidence, reasons, compatibility rejections and
abstentions in the `shadow` report. Its counterfactual counts are hypothetical
dispatches. They never contribute to token, cache, provider or price accounting.
Old sessions default to zero evaluations. Prompt text and model IDs are excluded
from these aggregates.

`shadow.pre_session` holds the independent task classification even when
no inference reaches the gateway. `shadow.first_gateway` records the first
evaluated Responses attempt if attempt 1 reached routing. Compare their
`category`, `confidence`, `stage`, `classification_stage`, `catalog_status`,
`gateway_guard`, `protections` and `reason`. The pre-session observation does
not increment inference, abstention or recommendation totals. The
`classification_stages` and `catalog_statuses` histograms count evaluated
gateway attempts. Multiple `protections` can apply per request.

`shadow.last_discovery` and `shadow.first_lookup` distinguish the last
completed discovery from the snapshot actually observed at the first
gateway evaluation. `shadow.first_gateway.readiness` records the
[compatibility checks](catalog.md#readiness). A successful response can
yield zero admissible records. Catalog rows and model names are excluded
from these statistics.

## Privacy and storage

The wrapper accumulates a fixed set of counters. It never writes individual
requests, prompts, code, tool outputs, models, response IDs, credentials,
reasoning, raw headers or caller-provided labels to the statistics database.
One aggregate row contains a random local ID, end time, fixed auth mode,
numeric totals, coverage and allowlisted skip counts. The database is local
and unencrypted. Protect it as activity metadata. New files use mode 0600
on POSIX. Use a dedicated path on trusted local storage. The path is independent
of the CCR store and never sent to the child as a ContextFlux environment setting.

A short SQLite immediate transaction initializes an empty database at schema
version 1 and serializes simultaneous writers. An application ID and schema
version guard against unrelated databases and unsupported versions.
Reads open the file read-only. Missing history creates no files. Corruption,
permissions and lock failures produce sanitized errors. A write failure
cannot change the child exit status. Forced termination before shutdown can
lose the latest session. Set `CONTEXTFLUX_STATS=0` to stop saving. Remove
the dedicated file with wrappers stopped to clear history. There is no
automatic expiration.

## Paired offline benchmark

From an editable checkout with [cached o200k_base](tokenization.md), run
`python -m benchmarks.codex_sessions`. The benchmark uses ASGI and HTTPX
MockTransport with synthetic authentication and a fixed terminal SSE event
without usage. No live provider or billing data is involved.

Measured with Python 3.12.14, Tiktoken 0.14.0, macOS 27.0.1 arm64,
`gpt-4o` tokenizer mapping, one warm-up per mode, five sequential repetitions
and alternating mode order. Counts are per workload for one repetition.
Times are means per request in milliseconds. Passthrough measurement runs
outside the timed path. Both modes receive identical bytes.

| Workload | Estimated before | Estimated after | Reduction | Passthrough ms | Enabled ms | Optimization ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 180 compiler errors | 3,130 | 3,130 | 0% | 0.509 | 1.331 | 0.841 |
| 250 log lines | 4,821 | 4,821 | 0% | 0.567 | 1.613 | 1.162 |
| 240 repeated JSON records | 7,274 | 3,193 | 56.10% | 0.509 | 7.649 | 7.063 |
| 200 repository matches | 2,871 | 2,871 | 0% | 0.493 | 1.212 | 0.750 |
| 500 JSON test results | 16,074 | 7,573 | 52.89% | 0.607 | 15.949 | 15.210 |
| Three full-history turns | 39,976 | 23,313 | 41.68% | 0.638 | 12.053 | 11.347 |
| **Total** | **74,146** | **44,901** | **39.44%** | | | |

All 40 pairs passed envelope, fixture-value and SSE preservation checks.
20 enabled requests changed. Recovery used zero tokens and zero milliseconds.
The workload deliberately includes pretty-printed JSON. Protected and plain
outputs saw no benefit. No answer quality or live subscription savings were measured.

## Optional manual live comparison

Only run these commands when you intend to consume subscription quota. Use
the same trusted checkout, model, permissions and native account for both
runs. This task returns plain file names. For a task that produces formatted
JSON, use the [native tool smoke test](native_tool_outputs.md#manual-subscription-check).

```sh
export CONTEXTFLUX_SESSION_SUMMARY=1 CONTEXTFLUX_STATS=1
task='Run git ls-files once. Count the Python files in src. Do not edit any files.'
contextflux wrap codex --auth subscription --passthrough -- \
  exec --ephemeral --sandbox read-only -m gpt-6.3-astra "$task"
contextflux stats --last-session --json
contextflux wrap codex --auth subscription -- \
  exec --ephemeral --sandbox read-only -m gpt-6.3-astra "$task"
contextflux stats --last-session --json
```

Check request counts, completed outcomes, coverage, skip reasons, optimized
requests and reported usage. Repeated prompts can produce different tool
calls, history, caching and reasoning. Differences between two live session
totals alone cannot establish the effect of compression.
