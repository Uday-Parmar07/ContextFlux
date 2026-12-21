# ContextFlux architecture

## Running today

The installed package lives under `src/contextflux`. Uvicorn serves
`contextflux.gateway.app:app`. FastAPI dispatches `GET /health` to an async
handler that returns a Pydantic `HealthResponse` with HTTP 200 and
`{"status":"ok"}`. OpenAPI and its documentation routes are disabled.
The handler performs no network, disk, inference or storage checks.
A successful response establishes process liveness only.

Phase 1 also exposes [local Python APIs](tokenization.md). Callers pass a
model ID and optionally a registry to `get_tokenizer`. Its local measurements
flow into `TokenAccounting`. The independent `ProviderUsage` schema represents
reported usage. These APIs run outside the HTTP path. There is no inference
endpoint, provider integration or optimization pipeline execution.

## Boundaries

| Package | Responsibility and dependency boundary |
| --- | --- |
| `core` | Own shared schemas, policy defaults and local tokenization. Pipeline orchestration and content detection remain planned. |
| `compressors` | Implement the `Compressor` contract for JSON, logs, code, text and RAG passages. Semantic deduplication can span passages. |
| `relevance` | Score passages against a query using BM25, embeddings or a hybrid. Keep ML imports isolated to the methods that use them. |
| `retrieval` | Use `ContextStore` to associate originals with opaque, caller-scoped references. Recover omitted content locally. |
| `cache` | Separate local reuse of compressed results from tracking provider prompt prefixes and reported cache hits. |
| `routing` | Store caller-supplied model metadata. Complexity estimation, policy, selection and escalation remain planned. |
| `providers` | Implement `Provider` for OpenAI, Anthropic and Gemini. Handle credentials, wire formats and transport within each adapter. |
| `gateway` | Own HTTP validation, middleware, request normalization and output checks. Keep selection and compression logic outside handlers. |
| `metrics` | Compare token counts without retaining content. Cost, latency and quality metrics remain planned. |

Shared schemas depend on Pydantic and the standard library. Configuration may
import these schemas. Other packages can import the shared contracts without
importing the application. The future gateway will assemble concrete components
for the pipeline. Keep package initializers free of registration or startup
side effects. Tests and benchmarks sit outside the distributed package.

## Planned inference flow

1. The gateway validates a request, resolves the caller's allowed scope and
   captures the requested model and policy. An explicit request mode takes
   precedence over a configured default. The current schemas default to strict.
2. The pipeline detects content types and measures the original input.
   Routing filters by policy and capabilities, including required tools,
   context size and output format. A candidate determines the token budget.
3. Identify reusable provider prefixes before changing context. Preserve
   stable instructions. Rank relevant passages and compress eligible sections.
   Isolate cached results by caller, content, model, policy and compressor version.
4. For reversible operations, save originals locally before discarding detail.
   If storage fails, keep the original or return a clear error. Recheck the
   assembled prompt against the selected model's budget.
5. The adapter submits the authorized request. Validation checks the answer.
   If information is missing, recover context within the caller's scope.
   Bound retries by time and cost, and recheck policy on every attempt.
6. Return the validated answer or an explicit failure. Record actual usage
   separately from estimates. Count every attempt, including escalation.

## Routing contracts

| Mode | Required behavior once routing is implemented |
| --- | --- |
| `strict` (default) | Keep the exact user-selected model for the initial request, retries and recovery. Fail explicitly if it cannot serve the request. |
| `balanced` | Weigh quality, latency and cost among capable models. Permit policy-approved escalation after validation. |
| `economy` | Prefer the lowest expected cost among capable models while retaining validation and budget limits. |

`InferenceRequest` is frozen so the original model remains available for
comparison. The schema alone cannot enforce future provider behavior.
Add tests for actual model selection, retries and failure paths when those
components arrive.

## Privacy and measurement

The service emits no application request logs. The documented Uvicorn commands
disable access logs. `SecretStr` masks prompt and output values in standard
representations. It provides no encryption. Future adapters should unwrap text
only at authorized boundaries. Never record request bodies, raw validation
errors, provider response bodies, API keys or credentials in telemetry.

Require authorization, retention limits and deletion for stored context and
cached results. Keep provider cache observations separate from predicted
prefix matches. Compare original and submitted counts with the same tokenizer
and record its version. Evaluate answer quality against a fixed baseline and
report missing measurements explicitly.
