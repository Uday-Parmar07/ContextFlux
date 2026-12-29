# Claude Code foreground transport and experimental optimization

ContextFlux 0.1.0a3 includes a foreground Claude Code wrapper. Native
subscription transport has been verified live by the developer. The
`--optimize` path remains experimental and has synthetic benchmark evidence
only; do not infer live compression compatibility from those tests.

## Setup

Install [Claude Code](https://code.claude.com/docs/en/quickstart) separately.
From a trusted checkout, run these commands with Python 3.12 or later.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
claude --version
contextflux doctor --provider claude
contextflux wrap claude --help
```

The wrapper accepts the 2.1 series starting at 2.1.268 as a conservative
compatibility floor for modern CLI status diagnostics. This version check
cannot certify each build. The doctor probes the executable, looks for
configuration conflicts and classifies native `claude auth status --json`
without printing account fields. A missing login is a warning because explicit
API mode is also possible. For a subscription, run `claude auth login` yourself
and select your claude.ai account. Check `claude auth status` privately.

## Launch

These commands start real native sessions. Prompts and native auxiliary calls
can consume subscription usage or incur API charges.

```sh
contextflux wrap claude
contextflux wrap claude --auth subscription
contextflux wrap claude --auth subscription -- --model sonnet
```

Requests pass through unchanged by default. The experimental optimizer is
explicitly enabled with `--optimize`:

```sh
contextflux wrap claude --auth subscription --optimize
```

For sanitized request diagnostics without writing them to Claude's interactive
terminal, use `--diagnostics-file PATH`. The file is appended as JSONL and
created with owner-only permissions. It contains request/session IDs, fixed
decision categories, byte counts, timings, statuses and provider usage. It
does not contain prompts, results, thinking, credentials, arbitrary field
values or account identifiers. The path must be a regular file, not a symlink.

```sh
mkdir -p "$HOME/.contextflux"
chmod 700 "$HOME/.contextflux"
contextflux wrap claude --auth subscription --optimize \
  --diagnostics-file "$HOME/.contextflux/claude-events.jsonl"
```

Claude Code documents these request hints:

| Header | Use in ContextFlux |
| --- | --- |
| `x-claude-code-request-class` | Isolate `main`, `subagent`, `workflow`, `auxiliary` and `compaction` lanes. Unknown values abstain. |
| `x-claude-code-agent-id` | Keep separately identified agent conversations in distinct lanes. |
| `x-claude-code-agent-type` | Further separate agent lineages. |
| `x-claude-code-parent-agent-id` | Bind an agent lane to its parent when both identities are present. |
| `x-claude-code-compaction`, `x-claude-code-context-compacted` | Treat compaction state as protected and abstain. |

These headers are advisory, not trusted authorization. Claude Code supplies
them when its gateway protocol emits them; users should not add synthetic
values. The wrapper sets `ANTHROPIC_CUSTOM_HEADERS` with only a random local
`x-contextflux-session` credential. It rejects pre-existing custom-header
settings rather than merging or replacing them. With optimization enabled,
auxiliary, compaction, unknown-class and first-post-compaction requests pass
through. Every inference request still requires local session authentication
and the selected native credential. Header availability on the reported
2.1.357 installation was not established.
[Claude Code gateway protocol](https://code.claude.com/docs/en/llm-gateway-protocol)

Each listener tracks up to 32 native sessions, with up to eight independent
histories per session. An unmatched conversation starts with a passthrough
observation. A continuation must match a unique history within its class and
agent scope. The complete message prefix includes explicit breakpoints and
signed content. A changed envelope can reproduce previously forwarded history,
but fresh compression requires an envelope match. A moved historical marker
prevents an exact prefix match. Fresh decisions stop when history identity is
ambiguous or capacity is exhausted. The tracker retains keyed digests and
decisions in memory. It also remembers up to 4,096 observed result IDs per
session so moving a marker or changing branches cannot make an old ID eligible.

In `optimization_diagnostics`, inspect `continuation`, `unverified_tool_results`,
`previously_seen_result_ids`, `fresh_eligible_json` and
`format_sensitive_instruction`. `changed_components` lists fixed component
names such as `system`, `tools`, or `other` for opaque extensions. The
`envelope_comparison` field distinguishes a comparison against a matched
prefix from one against an unrelated observed history. Top-level automatic
cache control and explicit block markers protect fresh content within their
scope. An exact numerical sum or count can use minified JSON. Requests for
verbatim output, whitespace or source locations retain their original input.

This mode only considers a complete standalone JSON text value inside a fresh
native `tool_result`. It minifies JSON whitespace using ContextFlux's verified
lossless codec when the byte reduction is at least 16 bytes. It preserves all
records, ordered and duplicate keys, numeric spellings, strings, tool IDs and
the rest of the Anthropic envelope. It does not perform lossy compression,
semantic summarization, CCR, tokenizer-based Claude estimates or model
switching. Do not enable it for tasks requiring literal output, exact
formatting, line numbers, exhaustive raw output or source text.

Optimization is session-local and in-memory. ContextFlux requires an
established message-prefix sequence before treating a tool result as fresh;
first-seen content passes through. A verified retry reproduces its prior upstream representation. A
`tool_result` with its own `cache_control`, error status, extra block fields,
mixed or multimodal content, invalid JSON or an unverifiable tool-use ID is
protected. System and attribution blocks, tools, thinking/signatures,
instructions, historical messages and provider cache metadata are not rewritten.
The local prefix check is not a guarantee of an Anthropic cache hit.

Diagnostics and session stats report bytes and provider usage separately.
Claude tokenizer counts are not estimated locally. No token-count endpoint is
called by the optimizer. Reduced HTTP body bytes are not a claim of reduced
provider tokens, subscription quota or monetary cost.

Default and `--auth auto` require a confirmed native claude.ai login. An
environment key alone never authorizes billing. A missing or ambiguous
login stops the launch. There is no fallback after a failed request.

For **paid API usage**, supply `ANTHROPIC_API_KEY` through a trusted environment
or secret manager. `CONTEXTFLUX_ANTHROPIC_API_KEY` takes precedence. Use the
following command only when you intend to bill that account.

```sh
contextflux wrap claude --auth api-key
```

Arguments after `--` reach the foreground CLI without shell evaluation.
Interactive and print mode inherit the terminal. Native exit codes are
preserved. SIGINT and SIGTERM are forwarded. The owned listener shuts down
on exit. Use print mode only in a trusted directory because native Claude
can skip the workspace trust dialog.

## Manual subscription acceptance

Use a fresh directory if your project already sets a gateway URL. Keep the
virtual environment activated. The first block makes no inference request.

```sh
work=$(mktemp -d)
cd "$work"
claude --version
claude auth status
contextflux doctor --provider claude
```

Only after confirming the expected account and authorizing subscription
usage, run this small foreground smoke test. Native Claude may issue more
than one request. Leave off `CONTEXTFLUX_STATS=1` if you want no saved totals.

```sh
CONTEXTFLUX_SESSION_SUMMARY=1 CONTEXTFLUX_STATS=1 \
  contextflux wrap claude --auth subscription --diagnostics -- \
  -p "Reply with OK only." --tools "" --no-session-persistence
contextflux stats --last-session --json
```

Check the native reply and stderr. Look for a `contextflux.claude.http`
event with `operation=messages`, `upstream_status=200`, `outcome=completed`,
`passthrough=true` and `optimized=false`. For a streamed reply also require
`first_sse_event=true` and `stream_status=completed`. A warmup, token count,
model listing or CLI exit alone cannot establish successful inference. In
interactive mode, check the Anthropic base URL in `/status` before prompting.
It should be an HTTP address on 127.0.0.1 with a temporary port. Stop if the
address, native login or billing mode differs from the expected one.

## Auth and settings boundaries

- ContextFlux binds an ephemeral IPv4 loopback socket and waits for readiness.
  It sets `ANTHROPIC_BASE_URL` to the listener origin in the child only.
  `ANTHROPIC_CUSTOM_HEADERS` carries a random `x-contextflux-session` header.
  The listener checks it in both modes and strips it on dispatch.
- Subscription mode supplies no gateway key or bearer override. Native Claude
  owns login, refresh, account selection and usage limits. The proxy handles
  native Authorization transiently and forwards it with the original
  `anthropic-beta` and `anthropic-version`. Missing native auth or a missing
  subscription beta header fails locally. Capability values are opaque.
- API mode supplies a local mode marker via `ANTHROPIC_AUTH_TOKEN` to select
  gateway authentication. The marker cannot authenticate a request. The
  proxy requires the session header too, rejects mixed credentials and sends
  only its configured upstream key as `x-api-key`.
- Settings-file environment values can take precedence over shell exports.
  The wrapper checks user and project settings before authentication and
  again before spawn. It rejects gateway credentials, helpers, custom
  headers, cloud providers, incompatible CLI flags and detected managed
  sources. It leaves all settings, permissions and login files in place.
  An existing `ANTHROPIC_BASE_URL` in a project file still wins over a
  shell unset. Use a separate trusted directory. Do not bypass managed policy.
- This milestone targets personal, unmanaged macOS and Linux environments.
  Static preflight cannot certify dynamically delivered policy, new settings
  sources, changes after launch or untrusted plugins. Known team and
  enterprise subscription types are excluded. Keep the native executable,
  project, local account, hooks and subprocesses trusted. They can see
  inherited environment variables. No sandbox or permission override is
  required. Native session history and native logs have their own policies.

## Wire contract and limits

| Route | Behavior |
| --- | --- |
| `HEAD /api/hello` | Local 204 warmup, no upstream or account access |
| `POST /v1/messages` | Original validated JSON bytes and query, JSON response or SSE |
| `POST /v1/messages/count_tokens` | Only on native request, counted separately |
| `GET /v1/models` | Optional authenticated discovery when the client supplies credentials |

The only upstream is `https://api.anthropic.com`. Discovery is never forced.
Native discovery may skip a saved subscription without a gateway credential.
The proxy performs no extra counts, inference, redirects or retries. Claude
Code may retry independently. This is an inference gateway. Some native
services such as login, fast-mode checks and WebFetch safety checks can use
direct connections. Gateway sessions have Anthropic's gateway limitations,
including HIPAA eligibility restrictions.

System attribution, tools, IDs, signed thinking, beta fields and cache controls
are left in place. Local token estimation, CCR, model recommendation and
dispatch substitution are not used. Request transformation stays disabled by
default; `--optimize` enables only the narrow JSON whitespace transformation
described above. The gateway checks JSON
boundaries and leaves provider-specific content validation to Anthropic.
It accepts up to 4,096 turns, a 1 MiB default request and 4 MiB default response.
`CONTEXTFLUX_MAX_REQUEST_BYTES` allows up to 4 MiB and
`CONTEXTFLUX_MAX_RESPONSE_BYTES` up to 16 MiB. The total request timeout
defaults to 60 seconds. Set `CONTEXTFLUX_TIMEOUT_SECONDS=300` for long turns
(maximum 600). The default concurrency limit is 16.

SSE frames pass through in order, including pings, tool deltas, thinking
signatures, native errors and unknown typed events. The per-frame limit is
1 MiB or the response limit if smaller. Identity, gzip and zlib deflate
responses are supported. A malformed or interrupted stream fails the request
and can end with a local error event. Provider HTTP errors return their
bounded bodies and relevant rate-limit and retry headers to the native client.
Responses reflecting credentials are rejected. Never share raw error bodies.

Only the summary and stats preferences apply. See [session analytics](session_analytics.md)
for usage fields. Local diagnostics omit prompts, headers, query parameters,
account identifiers and answers. Never infer spend or subscription quota
from token totals alone.

## Troubleshooting

| Observation | What to check |
| --- | --- |
| Conflict before startup | Run the provider doctor. Check trusted user and project settings, credential helpers, custom headers and provider variables. Ask your administrator about managed settings. |
| No `messages` events | Verify the native base URL and foreground process. Background sessions, remote control, cloud providers and competing gateways are unsupported. |
| Local 422 with messages_envelope | Check the fixed validation category. Only model, messages array, max token count and stream flag are checked locally. |
| Local 400 with credential_boundary | The local session header was reflected into the JSON body. The request is blocked before upstream dispatch. |
| 401 or 403 | Check native login, beta forwarding and account entitlement. No automatic credential change occurs. |
| 413 or timeout | Review the bounded size and timeout settings. Long thinking sessions or large tool results can exceed defaults. |
| 429 or upstream error | Respect provider limits and retry instructions. Keep private output out of bug reports. |

## Controlled offline benchmark and manual A/B

Run the deterministic synthetic benchmark (no CLI, network, credentials or
provider calls):

```sh
python -m benchmarks.claude_compression
python -m benchmarks.claude_lineages
```

It checks native-shaped request preservation, deterministic JSON evidence,
cache-prefix stability and local optimization latency. Its byte savings are
synthetic HTTP body reductions; it reports no Claude token, quota, cost or
answer-quality benefit. On Python 3.12.14 in this checkout, five runs across
ten fixtures exercised 50 requests: 15 requests were eligible and changed,
61,040 total HTTP-body bytes were removed, and mean local
optimization time was 0.37 ms per request. The historical-result fixture
confirmed that an accepted representation is replayed unchanged into the next
upstream prefix. All 50 envelopes and deterministic JSON evidence checks
passed; all 50 measured prefixes were stable. These are
synthetic local measurements, not live traffic results.

For an explicitly authorized manual comparison, use two fresh directories and
the same read-only task that returns structured JSON from a tool result. Run
once with passthrough and once with `--optimize`, keeping model, effort,
permissions and task identical. Native Claude sessions may consume subscription
usage or API credits. Inspect local diagnostics: compare `original_bytes` and
`optimized_bytes` and confirm the optimized request still has a completed
upstream response and stream where applicable. Compare provider-reported usage
and the actual answer yourself. Do not treat byte reduction as provider token
savings. Example (run only when you authorize two real requests):

```sh
contextflux wrap claude --auth subscription --diagnostics -- \
  -p 'Use the Search tool to return a JSON array with 100 numbered status records, then report the record count.'
contextflux wrap claude --auth subscription --optimize --diagnostics -- \
  -p 'Use the Search tool to return a JSON array with 100 numbered status records, then report the record count.'
```

## Official references

[Gateway authentication](https://code.claude.com/docs/en/llm-gateway) ·
[Protocol](https://code.claude.com/docs/en/llm-gateway-protocol) ·
[Connection and custom headers](https://code.claude.com/docs/en/llm-gateway-connect) ·
[CLI reference](https://code.claude.com/docs/en/cli-reference) ·
[Settings precedence](https://code.claude.com/docs/en/settings) ·
[Streaming](https://platform.claude.com/docs/en/build-with-claude/streaming) ·
[Token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting) ·
[Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)

The lineage benchmark sends six synthetic Messages requests to HTTPX MockTransport
at the six reported byte sizes. It runs a moving-marker case and an independently
appended JSON case, each with and without class hints. The oracle checks the
forwarded requests and recovers the sum 1750 from the JSON. Repeated systems and
JSON padding reproduce the wire sizes. Provider cache hits and live prompt wording
are outside this benchmark.
