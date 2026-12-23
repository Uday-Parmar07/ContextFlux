# ContextFlux gateway

The gateway accepts authenticated JSON requests and keeps the caller's model fixed.
A local optimizer can transform eligible context before a provider receives it.
See [provider contracts](providers.md), [deployment security](security.md) and
[architecture](architecture.md). No provider credential is needed to compress or retrieve.

## Start locally

From the repository root, create the environment once. Tiktoken is a core dependency.
The first Tiktoken lookup may fetch a public vocabulary. [Prepare the cache](tokenization.md)
before working offline. Run the following in a single shell for a mock-only demo.
The server uses a synthetic deployment, an HTTPX mock transport and no external inference.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,tokens]'
export GATEWAY_TOKEN="$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))')"
.venv/bin/python -m uvicorn examples.mock_gateway:create_mock_app --factory --host 127.0.0.1 --port 8000 --no-access-log &
gateway_pid=$!
```

Once startup completes, use the included OpenAI-compatible HTTPX client.

```sh
curl -fsS --retry 10 --retry-connrefused --retry-delay 1 http://127.0.0.1:8000/ready
.venv/bin/python examples/gateway_client.py
```

The client sends a single `POST /v1/chat/completions` request with a synthetic prompt
and prints only status and the number of upstream calls. The mock supports one
non-streaming response. An equivalent request body and the mock response follow.

```json
{"model":"mock-chat","messages":[{"role":"user","content":"Reply with OK."}],"max_completion_tokens":32}
```

```json
{"id":"chatcmpl-local","object":"chat.completion","created":1,"model":"mock-chat","choices":[{"index":0,"message":{"role":"assistant","content":"Local mock response."},"finish_reason":"stop"}]}
```

Stop the demo with `kill "$gateway_pid"`. For the regular server export a tenant map
and a deployment catalog. The values below use the same generated client token.
See [provider setup](providers.md) to enable inference. Leaving provider credentials
unset still enables local compression. Uvicorn reads the exported environment.

```sh
export CONTEXTFLUX_GATEWAY_KEYS="{\"demo\":\"$GATEWAY_TOKEN\"}"
export CONTEXTFLUX_MODELS='[{"model_id":"gpt-4o","provider":"openai","capabilities":["tools"]}]'
.venv/bin/python -m uvicorn contextflux.gateway.app:app --host 127.0.0.1 --port 8000 --no-access-log
```

For Docker use the same environment or a protected, untracked `.env` based on
[.env.example](../.env.example). Run `docker compose config --quiet`,
`docker compose up --build` and `docker compose down`. The non-root image includes
Tiktoken. Compose publishes `127.0.0.1:8000` and uses the regular server.
The container has its own vocabulary cache. For offline use mount a prepopulated
directory readable by UID 10001 and set `TIKTOKEN_CACHE_DIR` inside the container.
The image health check calls `/health`. It does not check provider connectivity.

## HTTP contracts

For OpenAI Responses and Chat Completions, `contextflux proxy --routing-mode shadow`
adds advisory `x-contextflux-shadow-*` headers. An authenticated, tenant-scoped
provider snapshot is required for alternative recommendations. The configured
gateway catalog alone cannot establish upstream access. See [shadow routing](shadow_routing.md).

Only health and readiness are public. Send `Authorization: Bearer <gateway token>`
on other routes and `Content-Type: application/json` on POST. Use an authenticated
application's stable `X-Conversation-ID` for scoped operations.

| Route | Behavior |
| --- | --- |
| `GET /health` | `{"status":"ok"}` for process liveness |
| `GET /ready` | `{"status":"ready"}` after initialization with gateway credentials, otherwise 503. No upstream probe |
| `GET /v1/models` | `{"object":"list","data":[…]}` with registered `id`, `object` and `owned_by` for configured providers |
| `POST /v1/compress` | String `model` and `content`, optional `content_type`, `query` and `contextflux`. Returns the compression result with `optimized_content` |
| `POST /v1/retrieve` | Exactly `{"reference":"<issued reference>"}` and matching conversation. Returns `content` and `size_bytes` |
| `POST /v1/chat/completions` | Supported Chat Completions fields plus optional `contextflux`. Returns the final upstream JSON object or SSE |
| `POST /v1/responses` | Native OpenAI Responses envelope and typed SSE. Used by the Codex wrapper |
| `POST /v1/messages` | Native Anthropic text Messages |
| `POST /v1beta/models/{model}:generateContent` | Native Gemini text generation |

Standalone `content_type` accepts `auto`, `json`, `logs` or `rag`. A model can be
used for local measurement even without a catalog entry. Unknown encodings give
heuristic counts and unchanged content. The result includes strategy, losslessness,
verification, reason, latency, accounting when available, and storage status.
A committed subset includes a sensitive `selection.reference` and `expires_at`.
Pass the reference to retrieval in the body. Never copy it into a URL or log.

The following example runs against the regular server in a shell with the same
`GATEWAY_TOKEN`. It exercises only local endpoints.

```sh
.venv/bin/python - <<'PY'
import json, os, httpx
headers = {"authorization": "Bearer " + os.environ["GATEWAY_TOKEN"], "x-conversation-id": "demo-1"}
text = json.dumps([{"station": i, "description": "normal reading", "value": i % 5} for i in range(200)])
with httpx.Client(base_url="http://127.0.0.1:8000", headers=headers, trust_env=False) as client:
    data = client.post("/v1/compress", json={
        "model": "gpt-4o", "content": text, "content_type": "json",
        "contextflux": {"mode":"recoverable_lossy", "retention_ratio":0.2}
    }).raise_for_status().json()
    print(data["strategy"], data["reason"])
    if data["selection"]:
        ref = data["selection"]["reference"]
        restored = client.post("/v1/retrieve", json={"reference":ref}).raise_for_status().json()
        assert restored["content"] == text
PY
```

## Optimization and retrieval

- `contextflux.mode` defaults to `lossless_only`. Choose `off` for unchanged input
  or explicitly set `recoverable_lossy`. Set `require_complete: true` for exhaustive
  tasks. The completeness keyword guard is heuristic. Use `off` for byte-sensitive data.
- `target_tokens`, when set, overrides `retention_ratio` (default 0.5) for each
  eligible context. `min_savings_tokens` defaults to 2. The target is a subset
  objective per payload. It does not enforce a whole-conversation context window.
- Responses considers complete typed input lists only. It preserves unknown and stateful items. Lossless minification is restricted to JSON output strings from a matched function call, excluding obvious file and code tool names. The CLI guide documents the exact scope.
- Chat considers only string tool outputs. It uses the most recent user text for
  relevance. Use `contextflux.rag_tool_call_ids` to mark tool results containing
  [RAG document arrays](rag_optimization.md). Active code and unsupported formats
  pass through. A truncated detector scan cannot authorize a transformation.
  Explicit standalone JSON still requires complete validation. Runs longer than
  8,192 word, whitespace or punctuation characters can trigger a tokenizer work limit.
- Chat subsets require a conversation, a nonempty query, a registered `tools`
  capability, spare tool and message capacity, no name collision, non-streaming
  mode and compatible tool choice (absent or auto). Incompatible requests use
  lossless-only behavior. The gateway checks storage admission, commit and exact
  recovery before it sends a subset. The envelope marks incomplete context.
- The optimizer compares compact serialized requests including all actual
  references, tool schema and instructions. A subset must beat the complete
  alternative and meet the original savings threshold. Rejection releases the
  records and keeps the original. Only an accepted subset adds `contextflux_retrieve_v1`.
- A single internal function call with finish reason `tool_calls` may supply
  exactly one string `reference` issued in this request. Scoped recovery checks
  integrity and expiration. The continuation appends the assistant call and a tool
  result with the matching ID and exact original. No command or client function
  runs. Ordinary client calls return intact. A mixture of internal and client calls,
  multiple internal calls in one turn, repeats or invalid arguments fail with 502.
  Partial tool histories never continue. Each continuation uses the original model.
- The defaults allow two internal rounds, 32,768 cumulative estimated continuation
  input tokens and 15 seconds from the first retrieval through final inference.
  The continuation estimate includes the repeated conversation. Upstream response
  limits and the overall deadline also apply. Set `CONTEXTFLUX_MAX_RETRIEVAL_ROUNDS=0`
  to disable chat subsets. Retrieval can increase total usage. The model may also
  decline to retrieve evidence that it needs.

## Accounting, streaming and errors

`create_app(observe=callback)` sends a request-local `GatewayMetrics` to a synchronous
observer. Keep it fast. It records requested and returned model IDs, timing including
end-to-end elapsed time, strategies, safe reasons, provider calls and reported usage.
Estimates use compact UTF-8 JSON with the selected tokenizer or a labeled byte heuristic.
Standalone exact text counts exclude provider templates. No estimate proves billing savings.

Read `X-ContextFlux-` response headers on inference responses. Suffixes include
`Original-Estimate`, `Optimized-Estimate`, `Estimate-Basis`, `Tool-Overhead`,
`Continuation-Estimate`, `Input-Tokens`, `Output-Tokens`, `Total-Tokens`, `Calls`,
`Retrievals`, `Strategies`, `Reasons`, `Compression-Ms`, `Retrieval-Ms` and `Provider-Ms`.
Reported totals sum each category only when every call supplies it. The final
response body's usage covers the final call. `Estimated-USD` is an optional flat-rate
estimate with operator prices, matching model IDs and sufficient usage data.
Cache discounts and provider-specific billing rules require separate reconciliation.

For OpenAI SSE, request `stream: true` and optionally `stream_options: {"include_usage":true}`.
Headers precede inference completion. Read usage events or the observer for final
measurements. The proxy preserves LF/CRLF frames, comments, deltas, usage and
`[DONE]` in order. It limits individual events to 65,536 bytes and bounds the
whole stream. Streaming has no automatic recovery or lossy optimization.
After headers, malformed or interrupted streams can end with `event: error` and
`{"error":{"code":"stream_interrupted"}}`. Treat missing `[DONE]` as incomplete.
Disconnects cancel upstream work where possible.

Before headers, failures use a sanitized JSON envelope such as
`{"error":{"message":"unknown_model","type":"gateway_error","code":"unknown_model"}}`.
Expect 400 for malformed JSON or conversation scope, 401 for authentication,
404 for unknown deployment or unavailable reference, 413 for request bounds,
415 for unsupported encoding, 422 for schema errors and 429 for capacity.
Upstream 4xx/5xx retain their status with `upstream_error`. Redirects, protocol
failures and unsafe retrieval map to 502, unconfigured providers to 503 and
deadlines to 504. Inspect the error code to distinguish local and upstream failures.

## Measured mock benchmark

Run `.venv/bin/python -m benchmarks.gateway`. This run used Python 3.12.14 on
macOS 27.0.1 arm64, Tiktoken 0.14.0 with cached `o200k_base`, ASGITransport,
HTTPX MockTransport and the memory store. Each case used one warm-up and 24
measured requests, 120 synthetic station records per tool result, a 25% subset
target and one or four concurrent clients in one process. Latencies are p50 / p95
milliseconds. Optimization includes local measurement even in off mode.

| Mode | Clients | Requests/s | End-to-end | Optimization | Recovery | Mock provider |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 1 | 413.74 | 2.361 / 2.751 | 0.901 / 0.993 | 0.000 / 0.000 | 1.063 / 1.148 |
| lossless_only | 1 | 211.89 | 4.671 / 5.054 | 3.916 / 4.309 | 0.000 / 0.000 | 0.345 / 0.420 |
| recoverable_lossy | 1 | 82.75 | 12.029 / 12.533 | 11.219 / 11.716 | 0.000 / 0.000 | 0.323 / 0.358 |
| retrieve | 1 | 67.09 | 14.726 / 16.367 | 11.378 / 12.946 | 1.130 / 1.297 | 1.688 / 1.898 |
| off | 4 | 523.64 | 7.544 / 8.223 | 3.933 / 5.504 | 0.000 / 0.000 | 1.077 / 1.142 |
| lossless_only | 4 | 305.73 | 13.070 / 14.111 | 11.296 / 12.393 | 0.000 / 0.000 | 0.345 / 0.593 |
| recoverable_lossy | 4 | 110.71 | 35.860 / 37.742 | 34.334 / 36.352 | 0.000 / 0.000 | 0.315 / 0.546 |
| retrieve | 4 | 90.97 | 43.897 / 47.078 | 34.572 / 40.816 | 3.649 / 6.265 | 1.788 / 2.637 |

The original request measured 3,560 tokens. The mock counts compact request JSON
and generated message JSON with the real tokenizer. Counts below are means per
request. Random opaque references account for small variations. Tool overhead is
already in the first call. The retrieval case forces one full-context continuation.

| Mode | Clients | First input | Tool overhead | Continuation | Mock input total | Mock output total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 1 | 3560 | 0 | 0 | 3560 | 9 |
| lossless_only | 1 | 1567 | 0 | 0 | 1567 | 9 |
| recoverable_lossy | 1 | 993.54 | 73 | 0 | 993.54 | 9 |
| retrieve | 1 | 993.25 | 73 | 4569.5 | 5562.75 | 92.25 |
| off | 4 | 3560 | 0 | 0 | 3560 | 9 |
| lossless_only | 4 | 1567 | 0 | 0 | 1567 | 9 |
| recoverable_lossy | 4 | 994.08 | 73 | 0 | 994.08 | 9 |
| retrieve | 4 | 994.12 | 73 | 4571.25 | 5565.38 | 93.12 |

Protocol assertions passed for 192/192 measured requests. Both retrieval runs
reproduced 24/24 original tool outputs exactly. With one client, full recovery
raised cumulative mock input from 3,560 to 5,562.75 despite the smaller first call.
These measurements exclude real provider networking, generation, billing and
answer quality. The small synthetic run cannot predict production throughput.
