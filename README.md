# ContextFlux

**Local context optimization for Codex and Python applications, plus experimental Claude Code transport.**

ContextFlux starts a private proxy for native Codex, looks for redundant
formatting in structured tool results and forwards the request to the model
you selected. It can also run as an authenticated HTTP gateway or as a Python
library. Session statistics and experimental routing advice are optional.

**0.1.0a3 · Alpha · MIT · Python 3.12+ · macOS and Linux targets**

[Installation](#installation) · [Quick start](#quick-start) · [Measurements](#measurements) ·
[Security](#security-and-privacy) · [Release checklist](docs/release.md)

## Installation

Install [native Codex](https://developers.openai.com/codex/cli/) or
[Claude Code](https://code.claude.com/docs/en/quickstart) separately if you
plan to use a wrapper. ChatGPT subscription mode requires **Codex 0.168.0**
with `--no-daemon`. The Python library and standalone HTTP gateway work without Codex.

**pipx** isolates the CLI and its dependencies. From the repository root run

```sh
pipx install --python python3.12 .
contextflux --version
```

**pip** installs both the CLI and the Python library in a virtual environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
contextflux --help
```

To install a locally built artifact, replace `.` with the path to
`contextflux-0.1.0a3-py3-none-any.whl`. Verify the origin of any artifact.

## Quick start

Check your environment first. These commands do not request inference.

```sh
codex --version
codex login status
contextflux doctor
contextflux config show
```

If signed out, run `codex login` and select ChatGPT. Then launch native
Codex in a trusted project. Normal Codex activity consumes account usage.

```sh
contextflux wrap codex
```

Automatic authentication follows a recognized native login. A ChatGPT
login needs no API key. A native API-key login needs a separately supplied
environment key and can incur charges. Missing or ambiguous login stops
startup. To require a subscription and pass arguments to Codex, use

```sh
contextflux wrap codex --auth subscription -- --sandbox read-only
```

For explicit API billing, provide `OPENAI_API_KEY` through your environment
and use `contextflux wrap codex --auth api-key`. Never put a key on the
command line. A failed subscription request never switches to API billing.

### Claude Code

Install [Claude Code](https://code.claude.com/docs/en/quickstart) separately.
From a trusted directory, check for conflicting settings with the provider
doctor. Claude passthrough is the default. The wrapper requires a native
claude.ai login by default.

```sh
contextflux doctor --provider claude
contextflux wrap claude
contextflux wrap claude --auth subscription
contextflux wrap claude --auth subscription -- --model sonnet
```

Use `claude auth login` if signed out. For explicit paid use, configure
`ANTHROPIC_API_KEY` in the environment and run `contextflux wrap claude --auth api-key`.
Append native arguments after `--`. Both modes preserve the original Messages
body and model. Session stats and summaries are optional. Claude request
optimization is disabled by default and model switching is disabled. Native
Claude subscription authentication and HTTP/SSE inference have been verified
by the developer. `--optimize` is experimental and has only synthetic offline
compression evidence; its live behavior has not been verified. See
[Claude Code setup, security and manual acceptance](docs/cli-claude.md).
Use `--diagnostics-file PATH` to write sanitized Claude request diagnostics to
private JSONL without sending them through the interactive terminal.

To opt into the experimental, lossless whitespace minifier for eligible fresh
JSON `tool_result` blocks, add `--optimize`. Keep passthrough for exact-output
tasks. ContextFlux uses Claude Code's documented request-class and agent hint
headers only to isolate observed conversation lineages; the hints do not
authorize requests. Cache breakpoints, historical context, unknown continuation
state and unsupported content cause abstention. Local byte reductions do not
establish provider cache reuse or token, cost or subscription quota savings.
Run the local synthetic benchmark with
`python -m benchmarks.claude_compression`.

## Tokenizers and preferences

Strict tokenization, lossless optimization and strict model selection are
the defaults. **Zero savings can be correct.** Unsupported models such as
`gpt-6.3-astra` in the reviewed Tiktoken release pass through in strict mode.

To try approximate accounting, prepare two public vocabularies once.
This can download files from OpenAI's public storage. No prompt is sent.

```sh
contextflux prepare-tokenizers
contextflux doctor --tokenizer-policy conservative-estimate
contextflux config set tokenizer-policy conservative-estimate
```

For an unverified tokenizer, both `o200k_base` and `cl100k_base` must predict
sufficient, consistent savings and the request must shrink. Only verified
JSON whitespace removal is eligible by default. The separate experimental
log-folding opt-in uses the same conservative estimates. Both policies report
local counts separately from provider counts.

Save preferences for future Codex launches or reset an individual setting.

```sh
contextflux config set auth subscription
contextflux config set session-summary on
contextflux config show
contextflux config reset tokenizer-policy
```

The wrapper reads `~/.contextflux/config.toml`. Command flags override
environment settings, saved preferences and defaults in that order. It does
not read project preferences or edit Codex files. See the
[preference reference](docs/cli-codex.md#wrapper-preferences) and
[tokenizer guide](docs/tokenizer_compatibility.md).

## Session statistics

The exit summary and persistent statistics are independently opt-in. Enable
local history before your next session, then inspect it after Codex exits.

```sh
contextflux config set stats on
contextflux stats --last-session
contextflux stats --json
```

Use `contextflux stats --session SESSION_ID` with an ID from the summary.
Run `contextflux config set stats off` to stop future writes. Existing history
remains in the unencrypted SQLite file at `~/.contextflux/stats.sqlite3`.
Reports distinguish local estimates, actual provider usage, coverage, cache
reads, failures and recovery overhead. Cached input is part of total input.
See [session analytics](docs/session_analytics.md).

## How it works

```text
Native Codex ── HTTP / SSE ──► Private loopback listener
                                      │
                            Authenticate and validate
                                      │
                         Inspect fresh tool outputs
                                      │
                     Verify candidate and measure savings
                                      │
                       Forward original or smaller body
                                      │
                   Selected provider ──► SSE back to Codex
```

The wrapper waits for readiness, launches Codex with temporary provider
overrides and shuts down the listener when the native process exits.
It preserves message order, tool identifiers, arguments, reasoning items,
instructions and provider-managed state. Verified retries and continuations
replay previously accepted representations when their original prefixes and
envelopes match. This check measures local wire stability. Provider cache hits
require reported usage.

| Integration | Supported alpha behavior |
| --- | --- |
| [Codex](docs/cli-codex.md) | Native Responses over HTTP/SSE, API key or pinned subscription transport. No WebSockets. |
| [OpenAI-compatible gateway](docs/providers.md) | Native Responses and a Chat Completions subset with function calls and streaming |
| [Claude Code](docs/cli-claude.md) | Foreground native Messages and SSE with verified subscription transport. Passthrough by default; experimental JSON tool-result minification is opt-in and synthetic-tested. |
| Standalone Anthropic and Gemini | Native text-only, non-streaming subsets with API keys |
| [Python library](docs/library_examples.md) | Token accounting, compression, relevance scoring and scoped recovery |

Run `contextflux proxy --port 8000` after configuring gateway keys and
deployments. The [gateway guide](docs/gateway.md) includes a mock server,
Docker setup and local compression without provider credentials.

### Compression and recovery

- The [Codex adapter](docs/native_tool_outputs.md) minifies whole JSON
  documents in verified native result envelopes, including an explicit
  whole-output JSON fence. Mixed terminal text, truncated JSON, source code
  and unsupported items pass through. Use subscription `--passthrough` for
  whitespace-sensitive tasks.
- The library supports [verified JSON minification and row factoring](docs/json_compression.md).
  Structural equality preserves values and ordering. Formatting can change.
- [Statistical JSON and log selection](docs/lossy_compression.md) and
  [RAG selection](docs/rag_optimization.md) require explicit recoverable
  lossy opt-in for omissions. BM25, hybrid relevance and MMR are available.
  Semantic scoring requires separately provisioned local weights.
- [Context recovery](docs/context_recovery.md) can restore the original within
  its scope and lifetime. Restoration cannot guarantee answer quality. The
  Codex wrapper does not enable lossy transformations.
- [Experimental terminal log runs](docs/terminal_log_runs.md) fold consecutive,
  identical progress lines with exact local expansion and no retrieval.
  Enable them explicitly with `--experimental-log-runs`. Only verified direct
  shell results are eligible. Code Mode logs and truncated results pass through.

### Experimental routing

**Automatic model switching is disabled.** Shadow mode evaluates a hypothetical
alternative while preserving dispatch. `contextflux catalog` can contact native
model discovery without inference. Inventory visibility alone cannot grant
routing eligibility. Conversation history, tool compatibility, reasoning effort,
account restrictions and initialization checks remain in force.

Preview a comparison offline with
`contextflux evaluate --candidate gpt-6.2-sol --tasks 1`. Only an explicit
`--run-subscription` authorizes evaluation inference. See
[shadow routing](docs/shadow_routing.md) and [evidence import](docs/empirical_routing.md).

Run the paired context benchmark offline (the default; no credentials or
provider requests):

```sh
contextflux evaluate --optimization-pair --tasks 8 --tokenizer-policy conservative-estimate
```

It exercises eight fixed synthetic Codex-style workloads through the real
gateway and mocked provider. Reports distinguish task outcome, optimizer
abstention and fixture exposure. Pair deltas require comparable optimization
opportunities. Sanitized diagnostics count result types, envelope categories,
sizes, JSON candidates and truncation markers without retaining tool text.
The mock answer and mock usage exercise grading and accounting. For an
explicitly authorized native subscription comparison, add `--run-subscription`
to consume bounded account usage. See the [paired benchmark guide](docs/context_benchmark.md).

## Measurements

**Developer-reported live observation.** A structured Codex subscription test
completed two requests and optimized one. Both proxy tokenizers estimated
1,633 fewer input tokens on the changed request (6.19%). Its HTTP body shrank
by 2,786 bytes. A separate nine-request session reported 257,581 actual provider input tokens, including
218,174 cached tokens, with no eligible transformations. This confirms
authenticated transport and usage accounting. Provider-measured token
savings from compression remain unverified.

**Native Codex acceptance with a mock provider.** On macOS with Codex 0.168.0,
both experimental log fixtures reached the proxy intact and passed exact
expansion, diagnostic evidence and wire restoration checks. The truncated
control passed through unchanged. Each mode made two mocked inference
requests, one tool call and zero retrieval calls.

| Native fixture | Forwarded HTTP body bytes | Tool-result bytes | Estimated input tokens saved, o200k / cl100k |
| --- | ---: | ---: | ---: |
| Linker failure | 45,845 → 40,830 | 5,492 → 644 | 1,825 / 1,823 |
| Test failure | 47,249 → 40,865 | 6,914 → 684 | 1,684 / 1,682 |

The byte counts were measured at the mock-provider boundary. The token
deltas are local estimates. Live answer quality, provider cache savings,
billing and quota savings remain unmeasured. [Native log acceptance](docs/terminal_log_runs.md#native-mock-provider-results)

**Claude Code measurements are separate.** The developer verified native
subscription authentication and HTTP/SSE transport live in passthrough mode.
In the synthetic local Claude benchmark, 15 of 50 requests were transformed
and 61,040 HTTP-body bytes were removed. This does not establish live Claude
token reduction, provider-cache reuse, answer quality, cost or subscription
quota savings.

**Paired Codex benchmark.** The eight-case offline run with
`--tokenizer-policy conservative-estimate` completed all 16 trials across
22 mocked requests. Actual forwarded HTTP bodies shrank from 62,324 to
43,718 bytes. The 64-record extraction workload saved 3,586 bytes and both proxy
tokenizers estimated 1,280 fewer input tokens. All fixture answer and wire
preservation checks passed. These are offline fixture results. See the
[per-workload measurements](docs/context_benchmark.md#offline-measurements).

**Reproducible offline fixtures.** One local macOS arm64 run used Python
3.12.14 and Tiktoken 0.14.0. No real provider was contacted.

| Workload | Observed result |
| --- | --- |
| Mock coding sessions | 74,146 → 44,901 estimated input tokens, 39.44% reduction |
| Native-style tool outputs | 70 of 135 requests changed, all 135 preservation checks passed, 1,765,155 → 1,301,505 bytes |
| Recoverable JSON and logs | 150/150 exact recoveries, 240/270 labelled evidence items visible |
| Mock gateway | 192/192 protocol checks passed, 48 verified retrievals |
| Synthetic empirical routing | 6 suggestions and 27 abstentions across 33 checks, zero switches |

Run from the checkout after installing the developer extras and preparing
the tokenizers. Measurements vary with fixtures, reference lengths and hardware.

```sh
contextflux prepare-tokenizers
python -m benchmarks.codex_sessions
python -m benchmarks.native_tool_outputs
python -m benchmarks.terminal_log_runs
python -m benchmarks.lossy_compression
python -m benchmarks.gateway
python -m benchmarks.empirical_routing
```

## Security and privacy

The wrapper binds IPv4 loopback with a random per-session secret. Codex manages
ChatGPT login and refresh. The proxy transiently handles native authorization
and forwards it only to fixed HTTPS endpoints on `chatgpt.com`. Subscription
support relies on an internal protocol that can change. It is unavailable
through the standalone gateway.

The Claude wrapper uses its own listener and sends credentials only to
`api.anthropic.com`. Local session headers stay out of upstream dispatch.
Provider keys remain in the proxy during API mode. Never share raw traffic,
native logs or private reports. ContextFlux statistics exclude prompt text,
tool outputs, answers, reasoning and credentials. Optional SQLite recovery
stores original content **unencrypted**. Trust the local user account,
native executable and configured tools. Review [security boundaries](docs/security.md)
before using sensitive data or deploying a gateway.

## Troubleshooting

| Symptom | Next check |
| --- | --- |
| CLI missing | Activate the virtual environment or check the pipx binary directory on PATH. |
| Claude settings conflict | Check `contextflux doctor --provider claude` in a trusted directory without a gateway override. |
| Codex subscription unavailable | Check `codex login status`, version 0.168.0 and `--no-daemon` support. |
| Missing tokenizer or no savings | Run `contextflux doctor`. Check the selected policy, cached vocabularies and summary skip reasons. |
| Reconnects, 429 or 502 | Follow the [sanitized diagnostics guide](docs/cli-codex.md#diagnosing-subscription-http-and-sse). Respect account limits and provider cooldowns. |
| No catalog or routing suggestion | Native discovery may be cached, inventory-only, incompatible or insufficiently measured. |
| Invalid preferences | Check ownership and permissions of `~/.contextflux/config.toml`. Move an invalid file aside to restore defaults. |

## Contributing

Start with [architecture](docs/architecture.md), the [roadmap](docs/roadmap.md)
and contributor instructions in the checkout's `AGENTS.md`. Keep changes focused, include
synthetic fixtures, and document safety behavior and measurement limits.
Use mock transports in tests. Never include real credentials or user content
in issues, fixtures or pull requests.

```sh
python -m pip install -e '.[dev,tokens]'
python -m pytest -q -rs
ruff check .
ruff format --check .
python -m pip check
```

The `tokens` extra remains for compatibility. Tiktoken is included by default.
The `embeddings` and `ml` extras are optional. Installing the `redis` or
`postgres` client extras does not enable a storage backend.

## License and acknowledgments

[MIT](LICENSE). ContextFlux is independent and was inspired by
[Headroom](https://github.com/headroomlabs-ai/headroom). No Headroom
source is included. See [references and attribution](docs/references.md).
