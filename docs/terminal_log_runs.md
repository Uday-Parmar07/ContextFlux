# Experimental native terminal log runs

ContextFlux has two log paths. The existing [recoverable log subset](lossy_compression.md)
uses `LogCompressor`, a trusted scope and local CCR storage. It can omit
nonselected lines. Native Codex Responses never use that subset policy.

The separate native run experiment folds consecutive byte-identical routine
progress lines into their first occurrence and an explicit repeat count.
It reuses the existing log line classifier. Every distinct line, timestamped
event, identifier spelling, warning, error, stack frame and summary stays
visible and in order. Lines near protected events also stay visible. A new
representation is published only after local expansion reproduces the entire
original payload exactly. Recovery needs no network, database or reference.

## Scope and controls

```sh
contextflux wrap codex --experimental-log-runs --tokenizer-policy conservative-estimate
```

This mode is off by default. The equivalent process setting is
`CONTEXTFLUX_RESPONSES_LOG_RUNS=true`. Responses optimization must be enabled,
and the wrapper flag is incompatible with `--passthrough`. Use
`contextflux prepare-tokenizers` to populate both public vocabularies before
using conservative estimation.

The optimizer works on a paired result from a successful,
recognized native `exec_command`, `shell` or `shell_command` envelope.
Only a narrow allowlist of compile progress and passing test lines can fold.
The run must contain at least four identical lines with the same terminator.
Unknown, mixed, truncated, signed, noncanonical and formatting-sensitive
output passes through. Code Mode results remain unchanged by this experiment.
Results already containing the reserved repeat-marker prefix pass through.
The exact tokenizer or both conservative proxy tokenizers must measure a
saving across the whole candidate request. Default JSON behavior and account
selection follow the existing wrapper policy.

The shared native prefix tracker keeps scoped decisions in memory. A verified
retry or continuation reapplies the same deterministic representation when
the original input prefix and request envelope match. A changed prefix,
another thread or an earlier unverified result cannot inherit that decision.
Request-level integrity and state safeguards still take precedence. Matching
local HTTP prefixes do not establish a provider cache hit.

For a trusted local result, call
`contextflux.compressors.terminal_log_runs.expand_terminal_log_runs` on the
folded log payload after separating the native metadata. The decoder bounds
line count and expanded bytes, preserves line endings and rejects invalid
counts. The gateway never expands model-generated text or arbitrary tool
content. A model sees the remaining lines and an explicit repeat count.
Exact recovery and visible evidence checks do not establish model answer
quality for every diagnostic task.

## Offline diagnostic workloads

```sh
python -m benchmarks.terminal_log_runs
```

The benchmark sends synthetic native-shaped requests through the real gateway
and mocked SSE. It checks the linker error code and stack location, and the
failed test identifier and error code, using deterministic oracles over the
visible output. It also verifies exact recovery, original envelope preservation
and identical retry bytes. Timestamped lines, alternating identifiers, warnings
and frames, a marker collision, truncation, verbatim requests and mixed content
stay unchanged.

| Workload | Fixture stdout bytes | Original → forwarded HTTP body bytes | Estimated input tokens saved, o200k / cl100k |
| --- | ---: | ---: | ---: |
| Linker failure | 5,387 | 6,579 → 1,564 | 1,825 / 1,823 |
| Test failure | 6,809 | 7,983 → 1,599 | 1,684 / 1,682 |
| Seven negative controls | Varies | Unchanged | 0 / 0 |

Both diagnostic oracles and all eight labeled evidence checks passed on the
two optimized outputs. Both originals were recovered byte-for-byte.
Each original request and explicit retry made one mock upstream dispatch and
zero retrieval calls. Body sizes are measured on the gateway wire. Token
counts are local estimates for that wire. The fixture oracles check visible
diagnostic evidence. Authenticated answer quality, provider usage and actual
cache hits remain unmeasured.

## Isolated Codex executable verification on macOS

Use Codex 0.168.0 on `PATH`, Python 3.12, the repository's development
environment and both cached vocabularies. Run the following from the checkout
on a host that permits loopback binding.

```sh
CONTEXTFLUX_TEST_NATIVE=1 .venv/bin/python -m pytest -q -rs -s \
  tests/integration/test_proxy.py -k native_codex_terminal_log_runs
```

The harness launches Codex with a temporary home, a read-only sandbox and a
loopback custom provider backed by HTTPX mock SSE. The positive cases replay a
build-failure and a test-failure log from synthetic files in one read-only
command. The replay command succeeds. Failed native commands remain outside
optimizer eligibility. The fixture outputs are below the pinned mock model's
10,000-byte fallback output budget with at least 3,191 bytes of margin. The
fallback policy does not establish a measured truncation boundary.

For each case, passthrough and opt-in optimization run in separate processes.
Both must finish in two inference requests and one native tool call, with zero
retrieval calls. The positive cases require complete, byte-identical native
stdout exposure, smaller forwarded bodies, exact expansion, visible diagnostic
answers and byte-for-byte preservation of the rest of the native request. The
truncation control uses a smaller per-call output budget, requires a native
truncation marker and expects identical ingress and forwarded request bytes.
Global native output limits stay in place. Unsupported Code Mode results,
format-sensitive instructions and cache replay are exercised in mocked
gateway tests.

The test prints sanitized sizes, envelope categories, byte deltas, local
token estimates, evidence checks and dispatch counts. It uses no provider
account, token-counting service or subscription quota.

## Native mock-provider results

The developer ran all three acceptance cases on macOS with Codex 0.168.0.

| Fixture | Original → forwarded HTTP body bytes | Original → forwarded tool-result bytes | Estimated input tokens saved, o200k / cl100k |
| --- | ---: | ---: | ---: |
| Linker failure | 45,845 → 40,830 | 5,492 → 644 | 1,825 / 1,823 |
| Test failure | 47,249 → 40,865 | 6,914 → 684 | 1,684 / 1,682 |
| Native truncation control | Unchanged | Unchanged | 0 / 0 |

Both positive cases passed complete stdout exposure, exact expansion,
diagnostic evidence preservation and original wire restoration. Each
passthrough and optimized trial used two mocked inference requests, one
native tool call and zero retrieval calls. The body and tool-result sizes
were measured through the installed Codex executable and local mock-provider
harness. Token deltas came from the two local vocabularies. Live answer
quality, provider token or cache savings, cost and subscription quota
savings remain unmeasured.
