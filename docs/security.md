# Gateway security and deployment

Use the gateway as a trusted application service. The default launch binds
loopback. Put TLS, request and header limits, per-principal rate limits, quotas
and access control in front of it before allowing remote access. Disable proxy,
APM and ASGI request-body capture. The documented launch disables access logs.
The gateway has no public OpenAPI UI. Liveness and readiness are public.

## Identity and credential isolation

For Codex, install a trusted executable on PATH and review native plugins,
hooks and MCP servers. The wrapper binds IPv4 loopback, checks readiness
before launch and owns the listener for the lifetime of the native child.
Subscription forwarding is limited to the pinned HTTPS models and streaming
Responses routes. The child's random session header stays local. API mode
uses a separate local bearer. Neither mode changes native login files.
Native credentials are transiently visible to the proxy in subscription
mode. Local HTTP does not protect against privileged processes on the host.
The wrapper removes known gateway and provider keys from the child environment,
but other inherited variables can reach Codex and its tools. Avoid unrelated
secrets in that environment. Keep shell tracing off.

The [Claude Code wrapper](cli-claude.md) is limited to foreground sessions on
trusted unmanaged machines. A random custom header protects both modes.
Native subscription authorization is transient. Explicit API mode uses a
local marker and a proxy-held key. Only allowlisted paths at
`https://api.anthropic.com` receive requests. No redirects, caller-selected
hosts, pooled cookies or cross-mode retries are allowed. A local warmup
accepts no credentials for forwarding. Upstream errors can contain sensitive
data and reach the native client. Never record them in telemetry.

Settings can override shell values. Conflicting environment variables, helper
settings, managed configuration indicators and provider-changing arguments
stop launch. Static checks cannot detect every centrally delivered policy or
runtime settings change. Do not use this preview on managed devices. Local
tools and trusted extensions can inherit the temporary session header.
The wrapper is neither a network sandbox nor a proxy for all Claude services.

Claude request transformation is off by default. The experimental `--optimize`
mode processes only eligible fresh JSON tool results using local whitespace
minification. It does not persist content, call remote token counting, perform
lossy compression or claim quota savings. Protected prefixes, cache metadata,
signed blocks and ambiguous content pass unchanged.
`--diagnostics-file` is opt-in, writes fixed categories and numerical metadata
only, and creates a regular owner-only JSONL file without terminal output.

Do not store secrets in preferences or command arguments. Only wrapper
preferences are written to `~/.contextflux/config.toml`. Statistics default
to off. The optional SQLite file contains validated aggregates and fixed
categories. It is unencrypted. Keep the containing directory private.
Linked database files are refused. Use a separate OS account per trust
boundary. Same-user processes can modify local files. See also the
[release audit and limitations](release.md).

- Configure `CONTEXTFLUX_GATEWAY_KEYS` as a JSON object mapping trusted tenant IDs
  to unique random bearer keys. Generate at least 32 random bytes per credential.
  The parser accepts 16–256 printable, non-space ASCII characters. Comparisons
  use `hmac.compare_digest`. A client cannot select a tenant via a request field.
  All authenticated keys can use all configured deployments. Rotate keys by
  changing server configuration and restarting the worker.
- Supply `X-Conversation-ID` from trusted session state. It starts with an ASCII
  letter or digit followed by up to 127 letters, digits, underscores, dots or hyphens.
  The gateway requires it for standalone lossy requests, retrieval and chat with
  eligible lossy tools. Otherwise an absent header gives an ephemeral scope.
  Clients sharing one key can select the same conversation. A trusted application
  must check conversation membership and set or replace this header before
  forwarding end-user traffic. A conversation ID alone proves no authority.
- Configure each provider endpoint and key separately. Gateway and upstream
  credentials cannot coincide. Keep all tokens in a secret manager or protected
  environment. An environment variable may be visible to process administrators
  and container inspectors. Never print resolved Compose configuration with secrets.
- Only the operator controls outbound destinations. The gateway accepts HTTPS
  and loopback HTTP, rejects URL credentials, query strings and fragments,
  ignores environment proxies and refuses redirects. Requests use new headers
  without incoming cookies, authorization, host or conversation IDs. Gemini
  paths require an exact registered model ID. Review operator endpoints, DNS and
  certificates, restrict egress and trust the configured hosts with their keys
  and all submitted content. This validation does not isolate a malicious operator.
  Tiktoken may separately fetch public vocabulary files. Prepopulate its cache.

## Limits and recovery

| Environment variable | Default | Scope |
| --- | ---: | --- |
| `CONTEXTFLUX_MAX_REQUEST_BYTES` | 1048576 | Inbound JSON and each serialized upstream request including continuations |
| `CONTEXTFLUX_EVALUATION_MAX_REQUEST_BYTES` | 4194304 unless a global limit is exported | [Private evaluation only](model_profiles.md#request-size-and-startup-overhead). CLI override takes precedence. Hard ceiling 4 MiB |
| `CONTEXTFLUX_MAX_RESPONSE_BYTES` | 4194304 | Each provider response or full SSE stream, local compression and retrieval responses |
| `CONTEXTFLUX_MAX_CONCURRENCY` | 16 | Protected requests per worker. Excess requests receive 429 |
| `CONTEXTFLUX_TIMEOUT_SECONDS` | 60 | Overall protected request, including body consumption and streaming |
| `CONTEXTFLUX_MAX_RETRIEVAL_ROUNDS` | 2 | Internal calls per chat, zero disables injection |
| `CONTEXTFLUX_MAX_RETRIEVAL_TOKENS` | 32768 | Sum of continuation input estimates |
| `CONTEXTFLUX_RETRIEVAL_SECONDS` | 15 | First automatic recovery until final upstream response |

The body reader also checks chunked uploads and rejects duplicate JSON keys,
nonfinite numbers and invalid text. SSE events have a separate 64 KiB bound.
Deadlines cancel async work. Running worker-thread functions can finish later
and an upstream provider may still process or charge for a cancelled request.
Configure edge limits on idle connections, headers and body uploads.

Treat prompts, model answers and tool results as untrusted. The only built-in
action is exact CCR recovery. An automatic request must pass the current issued
reference set, tenant, conversation, TTL, size and integrity checks. Text resembling
a reference grants nothing. Manual retrieval validates the reference and same
authenticated scope. Unavailable and cross-scope records have the same 404.
Only client code can execute client functions. Validate those calls separately.
Opting into lossy chat authorizes sending complete recovered tool outputs to the
same provider. Prompt injection could influence that choice within those bounds.
Forbid retrieval where this disclosure or extra usage is unacceptable.

The default memory store is process-local with a 900-second TTL, 1,024 entries,
1 MiB per payload and 64 MiB of payload bytes shared across scopes. It can reject
admissions. Restarting a process loses records. Use one worker for local recovery.
Expired data becomes inaccessible and cleanup is lazy. Successful publications
can remain until expiry. Failed publication or inference attempts cleanup. On
backend failure, residual data may remain until expiration and cleanup. Injected
stores have operator-managed lifetimes. SQLite is opt-in, unencrypted and subject
to local file permissions and locking. See [storage policies](context_recovery.md).

Never persist raw requests, responses, errors, keys, queries or references in
telemetry. Treat model IDs as non-sensitive operator metadata. Keep the observer
restricted to authorized staff. Successful responses may contain private
content and references. Protect them at the client. No external redaction,
tenant-level cost enforcement, provider data retention controls, answer validation
or defense against a compromised host is included.
