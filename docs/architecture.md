# ContextFlux architecture

## Package and CLI

The installable `contextflux` package includes Python APIs, the gateway,
providers and console entry point. `contextflux wrap codex` launches the native
Codex CLI with temporary custom provider settings for the OpenAI Responses
protocol. A lifespan managed Uvicorn server binds to loopback. In API mode a
random bearer authenticates the child. In [subscription mode](cli-codex.md)
a separate session header protects the private listener. A request-scoped
adapter sends native authentication only to fixed Codex routes. Mode selection
is final before startup. The selected model and Codex arguments
remain in control of Codex. Process-level `-c` settings select the proxy and
leave existing model, approval and sandbox settings in effect.

The [Claude Code adapter](cli-claude.md) selects the Messages wire protocol
before launch. It shares the loopback socket, supervisor, lifespan HTTPX
client, request controls and statistics sink. Its dedicated route set returns
before registration of Codex and standalone gateway routes. It never constructs
an optimization engine or catalog by default. An explicit `--optimize` option
attaches a bounded in-memory prefix tracker that uses the strict JSON codec on
eligible fresh standalone JSON tool results only. A per-request Anthropic transport forwards
the original JSON bytes, inspects complete bounded SSE frames and records
the last cumulative usage fields once at message completion. Warmup,
counting and discovery stay separate from inference.

The gateway exposes `/v1/responses` alongside Chat Completions. The Responses
adapter keeps the original request envelope and forwards bytes unchanged when
optimization is not selected. It does not translate Responses items to Chat
Completions. `core.tool_outputs` pairs native calls with results and
recognizes [Codex output envelopes](native_tool_outputs.md). The default
optimizer minifies complete, validated JSON, including within whole-output JSON
fences. The opt-in [terminal log path](terminal_log_runs.md) folds consecutive,
byte-identical progress lines in verified direct shell results after checking
exact local expansion. Code Mode logs, truncated output and failed shell
results remain in passthrough. Multimodal, reasoning, instruction,
function-call, unknown and stateful protocol structures remain intact.
Streaming forwards typed SSE frames and ends on a Responses terminal event.
The configured protocol is HTTP and SSE. WebSockets are disabled.

The [tokenizer registry](tokenizer_compatibility.md) separates installed model
evidence from operator assertions. In Responses only, an opt-in policy can
gate eligible JSON and log candidates on two independent vocabulary counts and
byte savings.
`Engine.responses_wire` serializes local decisions per scope, checks the
candidate and replaces only the chosen output string spans before dispatch.
`cache.prefix_tracking` stores bounded keyed digests and decisions in process
memory. A verified retry or continuation can reproduce the accepted
representation when the original input prefix and request envelope match in
the same scope. Unverified history stays protected. Only reported usage can
establish observed cached input.

The [paired Codex benchmark](context_benchmark.md) observes ingress before
optimization and compares fixture exposure in memory. It reports a savings
delta only for completed pairs with comparable optimization opportunities.
Bounded benchmark diagnostics carry allowlisted representation, envelope,
size, completeness, truncation and decision fields through gateway metrics to
the paired report. Raw result text and keyed digests stay out of reports and
statistics. Scripted mock usage, estimates and provider usage have distinct
provenance.

Phase 1 also exposes [local Python APIs](tokenization.md). Callers pass a
model ID and optionally a registry to `get_tokenizer`. Its local measurements
flow into `TokenAccounting`. The independent `ProviderUsage` schema represents
reported usage. The gateway also uses these contracts for local optimization
and cumulative usage across provider calls.

The wrapper folds completed middleware observations into one bounded
`SessionStats` object per child. Native Responses usage comes from the
first terminal event. The optional summary and [statistics database](session_analytics.md)
use the same totals. Only the aggregate reaches SQLite, once at shutdown.
The statistics database is separate from the CCR payload store.

Phase 2 adds [content detection](content_detection.md) as a separate local
operation. `core.detector.detect_content` accepts a string and optional trusted
hints. It returns the immutable `DetectionResult` defined alongside
`ContentType` in `core.content_detection`. The detector neither calls the
tokenizer nor imports compressors, model registries, storage or providers.
Evidence contains structural markers and counts. No input excerpts are retained.
The result describes the input. The engine checks policy and compressor validation
separately before transforming it.

Phase 3 exposes [JSON compression](json_compression.md) through explicit
Python calls. The caller supplies a Phase 1 tokenizer to `JSONCompressor`.
The compressor validates the entire document using its own limits. A
Phase 2 classification is neither required nor accepted as proof of validity.
The codec can also decode the versioned rows format without a tokenizer,
provider or external store. Compression is independent of HTTP and routing.

The compressor measures verified representations, including any decoding
instructions, using the same tokenizer. Its `CompressionResult` contains
`TokenAccounting` when measured and excludes payload text from ordinary
serialization. Callers must keep the returned strategy alongside the content.
Only a trusted `JSON_ROWS` strategy calls for decoding. A user-provided
marker alone cannot establish provenance.

Phase 4 implements [Compress-Cache-Retrieve (CCR)](context_recovery.md) as
an explicit, async Python API. `RecoveryEngine` defaults to a private
`InMemoryContextStore`. An operator can supply a `SQLiteContextStore` for
local persistence. Both satisfy the `ContextStore` protocol. The caller
authenticates the tenant and conversation. The store checks that scope on
every record operation. Recovery requires an exact random reference, a live
committed record, an allowed byte count and a matching SHA-256 digest.
The lossless compressor never stores context. Only explicit scoped HTTP retrieval
or a validated gateway-owned tool call can retrieve stored context over HTTP.

Phase 5 adds [recoverable JSON and log subsets](lossy_compression.md).
The async `StatisticalJSONCompressor` and `LogCompressor` share a policy and
a publication path. They first evaluate full content. Only an explicit
`recoverable_lossy` request with trusted scope can reach selection.
The JSON analyzer scores flat records and reuses exact codec slices. The log
parser identifies events and consecutive runs. Each builds an ordered plan
with mandatory positions and separate soft scores. The shared path budgets
the envelope, reserves the original, measures the issued reference in place,
commits and verifies exact recovery. Failed publication returns the original.
Only explicit attribute access exposes the output or reference in normal use.

Phase 6 adds [local relevance](relevance.md) through the synchronous
`RelevanceScorer` contract. Its request-local scores and optional normalized
vectors feed statistical JSON ranking or [RAG selection](rag_optimization.md).
The latter validates complete typed passages, protects literal evidence,
groups equivalent text with source attribution, and chooses whole passages
using MMR. Both paths use the Phase 5 async publication checks, including
the actual scoped reference and recovery verification. Only an explicit
local backend loads pretrained weights. The gateway has no model startup work.

## Boundaries

| Package | Responsibility and dependency boundary |
| --- | --- |
| `core` | Own shared schemas, policy defaults, local tokenization and independent content detection. Orchestrate eligible content through `Engine`. |
| `compressors` | Own the result contract, lossless JSON codec, subset policies, statistical scoring, log and RAG selection, deduplication and scoped CCR publication. |
| `relevance` | Score passages using BM25, optional embeddings, weighted fusion or RRF. Allocate candidates with MMR. Keep ML imports isolated to the methods that use them. |
| `retrieval` | Admit complete originals under global budgets, enforce scoped access and TTL, and recover exact UTF-8 text locally. |
| `cache` | Separate local reuse of compressed results from tracking provider prompt prefixes and reported cache hits. |
| `routing` | Reuse model metadata for bounded task classification and advisory selection. No escalation or dispatch authority. |
| `providers` | Implement `Provider` for OpenAI, Anthropic and Gemini. Handle credentials, wire formats and transport within each adapter. |
| `gateway` | Own HTTP validation, middleware, request normalization and output checks. Keep selection and compression logic outside handlers. |
| `metrics` | Separate measured usage, estimates, configured price estimates and latency. Answer quality remains unevaluated. |

Shared schemas depend on Pydantic and the standard library. Configuration may
import these schemas. Other packages can import the shared contracts without
importing the application. The FastAPI lifespan assembles the registry-backed engine,
scoped store, recovery engine and providers sharing one HTTPX client. Keep package initializers free of registration or startup
side effects. Tests and benchmarks sit outside the distributed package.

## Phase 7 inference flow

1. [Middleware](security.md) authenticates the bearer key, derives scope,
   bounds concurrency and JSON intake, and watches for disconnects. Typed
   protocols reject unsupported features before dispatch.
2. [The gateway](gateway.md) checks the requested ID against the operator's
   catalog. Each [provider](providers.md) has an explicit endpoint. Native
   Anthropic and Gemini text stay in their own schemas with heuristic estimates.
3. For Chat Completions, `core.engine.Engine` measures the original request,
   detects complete eligible tool results and invokes the lossless or authorized
   subset compressor. It preserves the rest of the conversation and measures
   the serialized candidate with any gateway tool definition and references.
   Standalone compression uses the same engine without upstream credentials.
4. The provider adapter sends a bounded request with operator credentials.
   Streaming forwards framed events with cancellation and lossless-only
   optimization. For non-streaming calls the gateway can consume one internal
   retrieval call per turn for a reference it just issued. It checks the
   scoped original, continuation history and budgets before dispatching again.
5. Return the final native response, or a sanitized error. Preserve client tool
   calls. Report usage across calls separately from local estimates. Access
   to original content remains subject to scope, integrity and expiration.

## Routing contracts

The [shadow evaluation](shadow_routing.md) observes the original user intent and
request size separately from optimization. For subscriptions it intersects
the authenticated catalog with any operator allowlist. The decision goes to
metrics only. Inference and recovery continue using the selected model.

For a fresh, explicitly independent Codex task, the supervisor runs the same
classifier on the positional prompt before launch. A wrapper-local keyed
digest checks that the first request carries the same prompt. A hypothetical
fresh launch uses the full startup estimate for capacity and preserves the
active request's protection result in diagnostics. Neither the digest nor
the prompt enters routing telemetry.

The [catalog validator](catalog.md) receives the decoded subscription
response from the existing transport. It publishes only sanitized metadata
from the most recent generation in the current wrapper. The local
discovery-only CLI disables inference endpoints. Inventory output requires
an explicit command or flag. Session statistics store fixed labels and
counts from the guard and candidate checks.

The registry stores separate projections for advertised capabilities,
operator policy and [experiments](model_profiles.md). Only an explicit
operator tier can rank a model. The manual comparison command creates
fresh strict-mode listeners with a trial guard. Its private report uses
the existing provider usage metrics and a separate registry of results.
The [opt-in evidence policy](empirical_routing.md) validates one numerical
snapshot offline. At the first eligible native request it attaches scoped
experiments to a separate view of authenticated profiles. It can rank or
reject already compatible candidates. It has no path to dispatch or access grants.

The [paired context benchmark](context_benchmark.md) runs baseline passthrough
and optimized requests through the same Responses gateway. Its synthetic
workload module supplies fixed native-shaped request histories and temporary
repository snapshots. Offline mode uses a mocked provider and explicitly
synthetic usage. Live mode is an explicitly authorized, globally bounded
subscription trial using the existing native Codex executor. Both modes reuse
gateway metrics; no benchmark-only compressor or provider accounting path is
introduced. Correctness from the offline oracle is a harness check, not model
quality evidence, and local prefix stability is not a provider cache-hit claim.

| Mode | Behavior |
| --- | --- |
| `strict` (default) | Keep the exact user-selected model for the initial request, retries and recovery. Fail explicitly if it cannot serve the request. |
| `shadow` | Evaluate compatible alternatives, record a recommendation or abstention and keep dispatch pinned. |
| `balanced`, `economy` | Reserved configuration values. Both retain strict dispatch. |

The provider-neutral `InferenceRequest` remains available to library callers.
HTTP adapters preserve their own protocol shapes. Phase 7 always dispatches
the registered model unchanged.

## Privacy and measurement

The CLI loads a fixed set of non-secret preferences from the user's home
directory for Codex wrapping. It resolves environment and flag overrides
before creating the private listener. The standalone HTTP service, native
discovery command and comparison harness do not inherit saved preferences.
See [CLI setup](cli-codex.md#wrapper-preferences) and [release checks](release.md).

The service emits no application request logs. The documented Uvicorn commands
disable access logs. `SecretStr` masks configured credentials. It provides no
encryption. Wire objects can include sensitive content. Never record request bodies, raw validation
errors, provider response bodies, API keys or credentials in telemetry.

Require authorization, retention limits and deletion for stored context and
cached results. Keep provider cache observations separate from predicted
prefix matches. Compare original and submitted counts with the same tokenizer
and record its version. Evaluate answer quality against a fixed baseline and
report missing measurements explicitly.
