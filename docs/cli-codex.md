# CLI and Codex integration

## Local setup

Install native Codex separately. From this checkout with Python 3.12–3.14,
run the following commands.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,tokens]'
codex --version
codex login status
contextflux doctor
```

If signed out, use `codex login` and select ChatGPT in the native flow.
Run `codex login status` again. ContextFlux never opens login files, a browser
session or the OS keychain. It consumes only the result of the native status
command. It does not verify your plan, remaining quota or selected model online.

## Wrapper preferences

Use `contextflux config show` to see saved preferences and effective values.
The wrapper reads only `~/.contextflux/config.toml` for local preferences.
It never loads a project's configuration file. Changes apply on the next
wrapper launch. The CLI writes an owner-only file via atomic replacement.
Unknown keys, invalid values, symlinks and unsafe write permissions stop
startup without echoing file contents. Move an invalid file aside to recover.

| Preference | Default | Other choice | Environment override |
| --- | --- | --- | --- |
| `auth` | `auto` | `subscription` | Use `--auth` to override |
| `tokenizer-policy` | `strict` | `conservative-estimate` | `CONTEXTFLUX_TOKENIZER_POLICY` |
| `routing-mode` | `strict` | `shadow` | `CONTEXTFLUX_ROUTING_MODE` |
| `session-summary` | `off` | `on` | `CONTEXTFLUX_SESSION_SUMMARY=1` or `0` |
| `stats` | `off` | `on` | `CONTEXTFLUX_STATS=1` or `0` |

Command flags take precedence over environment variables, then saved values
and defaults. For example, use `contextflux config set auth subscription`
to require native ChatGPT login, then `contextflux config reset auth` to
restore auto detection. Explicit API mode is available per invocation only.
Never enter credentials in preferences. Settings for the standalone gateway,
catalog and evaluation harness remain independent. The evaluation harness
always requires an explicit subscription opt-in.

Use `contextflux prepare-tokenizers` to populate and verify the public
Tiktoken vocabularies. This works with pipx too. The command can require
network access and a writable cache. Use `contextflux doctor` for a local
readiness check without downloading vocabularies.

## Native tool outputs

By default, eligible complete JSON in verified native tool envelopes can be
minified with a usable tokenizer. ContextFlux supports standalone JSON and an
explicit whole-output JSON fence. It preserves call IDs, execution metadata,
instructions and provider-managed state. For tasks requiring exact text or
formatting, use subscription `--passthrough`.

Codex terminal log folding in 0.1.0a3 is experimental and off by default.
This command starts a normal Codex session using the selected authentication mode.

```sh
contextflux wrap codex --experimental-log-runs --tokenizer-policy conservative-estimate
```

The option requires Responses optimization and a usable tokenizer policy.
Only complete, eligible progress logs inside verified direct shell results
can fold. Code Mode logs, truncated outputs and nonzero command exits pass
through. Scoped retries and continuations replay accepted representations
when the original prefix and request envelope match. See the
[terminal log guide](terminal_log_runs.md) for exact expansion and the
credential-free native acceptance command.

Use the paired benchmark to verify behavior offline with synthetic fixtures:

```sh
contextflux evaluate --optimization-pair --tasks 8 --tokenizer-policy conservative-estimate
```

Benchmark reports compare observed fixture exposure before attributing pair
deltas. They distinguish filtering or truncation, optimizer abstention, and
operational failure. Sanitized `tool_output_diagnostics` covers inference
attempts in both modes, including requests with no tool result.
[Paired benchmark report fields](context_benchmark.md#report)

## Authentication

| Command | Decision |
| --- | --- |
| `contextflux wrap codex` or `contextflux wrap codex --auth auto` | Follow a recognized native login. ChatGPT takes precedence over keys in the environment. Native API-key login selects paid API mode with a warning and requires a separately supplied environment key. |
| `contextflux wrap codex --auth subscription` | Require native ChatGPT login, Codex 0.168.0 and `--no-daemon`. No API key required. |
| `contextflux wrap codex --auth api-key` | Use an explicit environment key regardless of native login. API billing can apply. |

Auto stops on a missing, ambiguous, timed-out or unsupported login. Use explicit
API mode if you have only an environment key. After startup the mode stays fixed.
A rejected subscription request never switches to the API. Codex owns account
selection and refresh. Usage limits, account entitlements, workspace policies
and any account-level credit settings still apply.

For API mode set `OPENAI_API_KEY` for the standard endpoint. The dedicated
`CONTEXTFLUX_OPENAI_API_KEY` takes precedence and is required for a custom
`CONTEXTFLUX_OPENAI_RESPONSES_URL`. ContextFlux keeps this key in the proxy.
Codex uses a random local bearer via `env_key` with `requires_openai_auth=false`.
No native credential is forwarded in API mode.

## Manual subscription smoke test

Run this **only when you want to use your subscription**. It makes a real
Codex request and consumes account quota. In a trusted project, after the
login checks above, run the following command.

```sh
CONTEXTFLUX_SESSION_SUMMARY=1 contextflux wrap codex --auth subscription -- \
  exec --ephemeral --sandbox read-only "Reply with OK only. Do not use tools."
```

Look for a successful Codex reply and a positive `ContextFlux subscription
streams forwarded` count on stderr when Codex exits. The optional count
includes completed Responses streams. It excludes model catalog requests,
failed streams and cancellations. The [session summary](session_analytics.md)
includes token counts, estimate coverage, skip categories and timing when
available. It omits prompts, model names, credentials and account details.
For interactive use, run `contextflux wrap codex --auth subscription`.

## Diagnosing subscription HTTP and SSE

After any provider cooldown, this optional smoke test sends a real prompt
using the current ChatGPT login. It consumes subscription quota. Run it from
the checkout with the editable installation active.

```sh
.venv/bin/contextflux wrap codex --auth subscription --diagnostics --passthrough -- \
  exec --ephemeral --sandbox read-only -m gpt-6.3-astra \
  -c 'model_reasoning_effort="high"' 'Reply OK only. Do not use tools.'
```

`--passthrough` skips the optimization engine, including token counting, and
forwards the validated request body byte for byte. Authentication, destination
and header restrictions, size and time limits, and SSE validation still apply.
To compare normal processing after a successful smoke test, omit only
`--passthrough`. Check `optimized` in both runs. A simple prompt without a
matching JSON tool result typically has nothing to optimize.

`--diagnostics` sets the temporary provider's request and stream retry counts
to zero and emits one JSON event on stderr per completed local route attempt.
It does not disable native account refresh. The `attempt` counter is per
operation per wrapper session. Catalog requests and Responses calls have
independent counters. Multiple turns can each generate several calls.
ContextFlux makes at most one upstream attempt per accepted request.

| Observation in a `contextflux.codex.http` event | Interpretation |
| --- | --- |
| `source=local`, `status=429`, `error=concurrency_limit` | All local slots were busy. No request went upstream. |
| `source=transport`, `upstream_status=null` | Dispatch began but no upstream status was received. Check the timeout or connection category. |
| `upstream_status=429`, `limit_signal=provider_error` | A recognized provider error was returned. Check the category and respect the provider's retry or quota window. |
| `upstream_status=429`, `limit_signal=edge_challenge` | The response explicitly reported an edge challenge. Stop and check provider support. |
| `upstream_status=429`, `limit_signal=html_response` or `unclassified` | The remote HTTP path returned 429. Its issuer and reason are unconfirmed. |
| `upstream_status=200`, `status=502`, `failure_stage=content_type` or `content_encoding` | The proxy rejected response headers before reading any body. Check the two normalized header fields. |
| `failure_stage=content_decoding` | HTTPX could not decompress the body. |
| `failure_stage=sse_preamble`, `sse_frame` or `sse_event` | The preamble exceeded its limit, framing was invalid or an event failed validation. |
| `failure_stage=decoded_size` | The decoded response exceeded the configured byte limit. |
| `failure_stage=sse_eof`, `stream_read` or `stream_lifecycle` | Check for missing terminal events, a transport failure or an already consumed or closed stream. |
| `failure_stage=provider_event` | The stream carried a provider error. HTTP 200 alone cannot establish inference success. |
| No Responses event | The wrapper has no completed Responses attempt to attribute. A zero stream summary alone cannot locate a failure. |

Events include the fixed destination without query data, `http_version`,
`stream_requested`, normalized `content_type` and `content_encoding`, and the
`exception_class` when applicable. Absent headers are labeled `missing`,
unknown values are `other`, and multiple content codings are `stacked`.
Null header fields mean no upstream headers were observed. `first_sse_event`
requires a validated typed data event. Heartbeats alone do not count.
`premature_close` flags an incomplete stream or a read or closure error before
the terminal event. Client cancellation and timeouts are tracked separately.
Events exclude header parameters, account data, model, prompt, response
content, exception messages and arbitrary upstream error text.
The optional `tool_outputs` object describes input types, result shapes,
freshness, formats, size buckets and rejections using local labels and counts.
See the [native tool diagnostics guide](native_tool_outputs.md) for interpretation.
Only share these JSON events for diagnosis. The rest of the terminal output
belongs to Codex and can contain private data.

The proxy requests identity encoding. It also accepts single gzip and deflate
codings for subscription streams. HTTPX decodes once, and the gateway applies
the byte limit to decoded data. The local SSE response carries neither the
upstream encoding nor its length. For `text/event-stream` (case-insensitive,
parameters allowed), forwarding starts immediately. Missing Content-Type,
`text/plain` and `application/octet-stream` require a typed Responses or Codex
event before the proxy commits local HTTP 200. The probe holds up to 16 KiB of
leading control frames plus one event within the response limit. It replays
the validated prefix once on the same stream. Explicit JSON, HTML, unknown
media types and unsupported codings fail closed. After HTTP headers have
been sent, a malformed or truncated stream produces a sanitized SSE error
where possible. The local HTTP status can then remain 200.

Codex 0.168.0 recognizes certain terminal quota errors by JSON type or code.
The proxy preserves known categories, bounded numeric reset and window fields,
the active limit and retry headers. Unknown errors remain sanitized. A generic
429 can trigger five native stream reconnects in normal mode. A provider
configured with WebSockets can use a different transport from this HTTP/SSE
wrapper even for the same prompt and model. A successful WebSocket run alone
does not identify the source of an HTTP 429.

## Process and transport

The wrapper binds an ephemeral IPv4 loopback socket and checks readiness.
It runs Codex as a foreground process with inherited stdin, stdout, stderr,
working directory and a filtered environment. Arguments after `--` go to
Codex directly without a shell. Interrupts and termination are forwarded.
The wrapper shuts down its listener and returns the child exit code.

A random provider ID and temporary `-c` options select `model_provider` and
`model_providers.<id>.base_url` at `http://127.0.0.1:<port>/v1`.
Subscription mode also points the built-in `openai_base_url` to that listener
for this process. This shadows saved proxy settings such as Headroom's.
The child environment omits `OPENAI_BASE_URL` and Headroom variables.
Requests missing the custom provider's separate session header fail locally.
Both modes use `wire_api="responses"`, `supports_websockets=false` and
`features.enable_request_compression=false`. The wrapper rejects competing
provider, remote and request-compression flags. It leaves `CODEX_HOME`,
configuration files, auth files, model, approvals and sandbox policies alone.
Codex itself can perform its usual session writes and token refresh.

In subscription mode, `requires_openai_auth=true` delegates identity to
Codex. `env_key` would take precedence over native auth, so `env_http_headers`
supplies a separate `X-ContextFlux-Session` from a per-launch environment
variable. Only its variable name appears in arguments. The proxy verifies it
before dispatch and requires one native bearer and one `ChatGPT-Account-Id`.
The bearer remains opaque. The proxy does not decode tokens, cache credentials,
infer the plan or select a replacement account.

The private subscription listener has two upstream operations.

| Local request | Fixed destination under `https://chatgpt.com/backend-api/codex` |
| --- | --- |
| `POST /v1/responses` with `stream=true` and no query | `/responses` with bounded typed SSE |
| `GET /v1/models?client_version=0.168.0` | `/models?client_version=0.168.0` for the native model catalog |

Codex 0.168.0 streams compaction through Responses. Identified compaction
requests bypass optimization. There is no arbitrary subpath relay or separate
`/responses/compact` route. The proxy keeps tool calls, reasoning items, model,
conversation and turn state intact. It allows selected native headers including
residency, native attestation when supplied, request IDs, rate windows, retry
timing and safety buffering. It
discards cookies and sanitizes errors. Native HTTP 401 responses let Codex
handle refresh. The proxy never retries with another identity. A 429 preserves
the status and supported retry headers. Subscription usage counts are separate
from API cost estimates.

## Optimization

Run `contextflux doctor --tokenizer-policy conservative-estimate` to check
model mappings and cached vocabularies without sending a prompt. Set
`--tokenizer-policy strict` (the default) or `--tokenizer-policy conservative-estimate`
on `contextflux wrap codex` before the native `--` separator. This overrides
`CONTEXTFLUX_TOKENIZER_POLICY` for that invocation. The second policy allows
dual-estimator checks for unmapped models including `gpt-6.3-astra`.
`--passthrough` disables optimization under either policy.
See [setup and measurement](tokenizer_compatibility.md) before comparing runs.

By default, Responses requests with `input` represented as a complete list of
typed items may receive lossless JSON whitespace reduction inside a function
or Code Mode result. A matching call must precede the output in the same request.
Recognized native command headers must indicate successful completion.
Only one complete JSON object or array can follow the header. Explicit file
readers, source snippets and obvious path or source fields are protected.
New decisions apply only in the trailing tool group. The local tracker
protects earlier history and reproduces previously accepted whitespace changes.

The proxy preserves other request keys, instructions, tool definitions,
function arguments, reasoning items, IDs and multimodal structures. Requests
using `previous_response_id`, `conversation`, item references, non-list input,
oversized arrays, ambiguous tools or unverifiable JSON pass through byte-for-byte.
Streaming requests use only lossless optimization. No CCR reference or subset
is inserted into the Responses protocol.

Lossless minification keeps JSON structure and values. It does not guarantee
the provider model's answer quality. The exact optimization strategy and
passthrough reasons are available through the Python observer on a directly
embedded server. The Codex wrapper can save session aggregates with
`CONTEXTFLUX_STATS=1`. Request records remain transient.

## Advisory routing

For a discovery-only command, use `contextflux catalog`. The dedicated local
listener permits model discovery and health checks only. A native cache hit
can leave the inventory empty. See [catalog validation](catalog.md) for
account scoping, evidence sources, optional `--show-catalog` and the manual
low-effort task.

Use `--routing-mode shadow` before the native separator to classify without
changing dispatch. Interactive sessions and follow-ups abstain. An explicit
`--independent-task` requires `-- exec --ephemeral` and an independent task.
The wrapper classifies the final positional prompt before launch. Pass model,
sandbox and other supported options before the prompt. Leave off the
independent flag for attachments, resumed sessions, stdin or other formats.
The optional `contextflux.codex.pre_session` event reports the task classification.
The first HTTP event separately reports catalog, instruction, context and
capability checks in `shadow`. See the
[shadow guide](shadow_routing.md) for a manual verification command.

## Security and compatibility limits

Use a trusted local account, trusted Codex binary and trusted native configuration.
The session secret authenticates possession within the session. It cannot
protect against a privileged process or compromised child that can inspect
process memory or environment. Loopback traffic is local HTTP. Upstream traffic
uses TLS verification, fixed destinations, disabled redirects and no ambient
HTTP proxy settings. The local header is never copied upstream. The proxy
process handles native headers transiently and does not log them. Avoid
debugging tools that record HTTP traffic or process environments.

The standalone gateway and other applications have no subscription mode.
Only the private wrapper enables this transport. The public Codex configuration
options are documented, but the ChatGPT backend protocol is internal and may
change. Subscription support is restricted to 0.168.0. Dedicated workspace
routing, FedRAMP, actor authentication, WebSockets and non-streaming subscription
requests are unsupported. Use native Codex directly where policy requires a
different endpoint. If a required header, route or protocol changes, the
wrapper fails without redirecting or using an API key. Native account services
such as login and refresh remain Codex's responsibility. No claim is made
that all Codex network activity goes through ContextFlux.

The installed binary was checked with local version, help, login status,
features and bundled-model commands. Automated coverage uses synthetic auth
and HTTPX mock responses. A developer verified live subscription inference
in passthrough and optimization-enabled modes. A later structured-output
test changed one of two requests. See the [measurement notes](../README.md#measurements).
To exercise the optional native transport tests on a host that permits local
TCP, run the following from the checkout. The subscription fixture supplies
synthetic headers in an isolated test environment. It does not test OAuth.

```sh
CONTEXTFLUX_TEST_NATIVE=1 python -m pytest -q -rs tests/integration/test_proxy.py
```

## Doctor and troubleshooting

`contextflux doctor` reports versions, local auth status, key availability,
transport limits, optional dependencies, SQLite and configuration health.
Missing login or keys are warnings. A missing binary or invalid gateway
configuration returns exit code one. Raw status output is suppressed because
it can contain account information.

- If Codex is missing, install the CLI and check `PATH`. For a version warning,
  check `codex --version` and `codex --help`. Subscription mode stops on unverified versions.
- For a missing login or repeated 401, check `codex login status` and sign in
  using `codex login`. An account without the native account header cannot be proxied.
- For 403 or 429, check workspace policy, model access and remaining quota.
  Do not switch to a paid key unless you intend to use API billing.
- If the proxy cannot bind, allow local TCP in the host environment. For a 404,
  check the optional `CONTEXTFLUX_MODELS` allowlist and selected model.
- For 413, 504 or an interrupted stream, check the gateway's
  [request, response and timeout limits](gateway.md). The default request
  limit is 1 MiB, the response limit is 4 MiB and the total deadline is 60 seconds.

## Package release

The package is built from `pyproject.toml` under the name `contextflux`.
See the [alpha release checklist](release.md) for the package index check,
license, installation verification and outstanding release gates.
