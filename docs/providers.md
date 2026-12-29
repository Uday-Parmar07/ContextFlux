# Provider contracts

The gateway supports the following subsets. Tests use HTTPX mock transports.
No live credential, SDK or model behavior is certified. The
[official API references](references.md#provider-protocols) define the wider
provider APIs. A particular model may reject otherwise supported parameters.

| Route | Input | Tools | Streaming | Context optimization |
| --- | --- | --- | --- | --- |
| OpenAI `/v1/chat/completions` | Text turns, one choice | Function tools, paired calls and results | Bounded SSE | Eligible tool results, opt-in CCR only for non-streaming |
| OpenAI `/v1/responses` | Native Responses items and envelope | Function and custom tool IDs preserved | Typed event stream forwarded | Lossless JSON minification of [supported outputs](native_tool_outputs.md) |
| Anthropic `/v1/messages` | Text turns and optional system string | No caller tools | No | Unchanged, heuristic measurement |
| Gemini `/v1beta/models/{model}:generateContent` | Text parts and optional system instruction | No caller tools | No | Unchanged, heuristic measurement |

## Claude Code integration

The [Claude Code wrapper](cli-claude.md) runs a separate listener. Its native
Messages endpoint accepts structured turns, tool and thinking blocks,
system attribution and unknown beta fields. It relays JSON or SSE, including
unknown typed events, and supports native token-count requests and optional
model discovery. Only the fixed Anthropic origin is allowed. Native subscription
HTTP/SSE transport has been verified by the developer; transformation has not
been live-verified. Its experimental opt-in optimizer minifies only complete
standalone JSON inside a fresh tool result, with cache-prefix and integrity
guards. It never uses an OpenAI tokenizer for Claude and does not count tokens
remotely. The standalone Anthropic row above is unchanged.

## Operator configuration

Use [the startup instructions](gateway.md#start-locally) and set
`CONTEXTFLUX_MODELS` to a JSON array of distinct `model_id` and `provider` pairs.
Use the exact deployed names. The example below uses illustrative deployment
names only. Replace them before making any live request.

```json
[
  {"model_id":"chat-alias","provider":"openai","tokenizer_id":"o200k_base","capabilities":["tools"]},
  {"model_id":"claude-deployment","provider":"anthropic"},
  {"model_id":"gemini-deployment","provider":"gemini"}
]
```

Set a tokenizer ID only if the encoding is verified for that deployment.
An operator mapping for a custom alias is classified as `configured`.
It does not enable strict gateway compression. See the
[compatibility policy](tokenizer_compatibility.md) for provenance and version checks.
The optional `context_window` is descriptive. Operators may configure verified
`input_usd_per_million_tokens` and `output_usd_per_million_tokens`. No prices
are bundled. The gateway uses strict model selection. An ID registered on a
different protocol returns 404. A registered provider without a key returns 503.

| Provider | Credential environment variable | URL environment variable and default | Upstream auth |
| --- | --- | --- | --- |
| openai | `CONTEXTFLUX_OPENAI_API_KEY` | `CONTEXTFLUX_OPENAI_URL` → `https://api.openai.com/v1/chat/completions` | Bearer |
| anthropic | `CONTEXTFLUX_ANTHROPIC_API_KEY` | `CONTEXTFLUX_ANTHROPIC_URL` → `https://api.anthropic.com/v1/messages` | `x-api-key` and `anthropic-version: 2023-06-01` |
| gemini | `CONTEXTFLUX_GEMINI_API_KEY` | `CONTEXTFLUX_GEMINI_URL` → `https://generativelanguage.googleapis.com/v1beta/models` | `x-goog-api-key` |

The first two URLs are complete endpoints. Gemini appends a validated single
model segment and `:generateContent`. Clients always authenticate with the
gateway bearer token. The gateway never forwards their credentials. The server
creates one HTTPX AsyncClient for the lifespan of the FastAPI application.
`create_app(transport=...)` permits offline integration tests. These API-key
adapters require identity content encoding and validate the upstream media type.
The private [Codex subscription transport](cli-codex.md#diagnosing-subscription-http-and-sse)
also handles gzip and deflate SSE responses.

## Chat Completions

The request requires `model` and 1–512 `messages`. Roles are `system`, `developer`,
`user`, `assistant` and `tool`. Content must be a string except that assistant
calls may omit it or send null. Optional `name` is supported for non-tool turns.
Use `tools` with type `function`, a unique name and optional `description`,
`parameters` object and `strict`. Assistant `tool_calls` require distinct IDs,
type `function`, name and arguments string. Reply to every pending ID exactly
once with `role: tool` and `tool_call_id` before continuing. Multiple pending
client results can arrive in either order. Arguments remain opaque strings.

Supported options include `temperature`, `top_p`, `max_tokens` or
`max_completion_tokens`, `stop`, `presence_penalty`, `frequency_penalty`, `n: 1`,
`tool_choice` (auto, none or required), `parallel_tool_calls`, `stream` and
`stream_options.include_usage`. The optional [contextflux controls](gateway.md)
are consumed locally. Named forced tool objects, old `functions`, response formats,
multimodal parts, reasoning blocks, extra metadata and additional choices are
outside this contract. Unknown body fields are rejected. The gateway preserves
the final upstream `chat.completion`, including model snapshot, finish reason,
client functions and usage. Accounting reads `prompt_tokens`, `completion_tokens`
and `total_tokens` independently. See [stream handling](gateway.md#accounting-streaming-and-errors).

## Native text APIs

Anthropic requires `model`, positive `max_tokens` and up to 512 user/assistant
string messages. Optional fields are `system`, `stop_sequences` and `stream: false`.
The native message response keeps its content blocks, stop reason and usage.
Input accounting adds reported base input, cache creation and cache read tokens.
Output comes from `output_tokens`.

```json
{"model":"claude-deployment","max_tokens":32,"system":"Be concise.","messages":[{"role":"user","content":"Reply with OK."}]}
```

Gemini uses the route model ID. Send `contents` with optional user/model roles,
text-only `parts`, optional `systemInstruction.parts` and optional `generationConfig`
containing `temperature`, `topP`, `maxOutputTokens` or `stopSequences`. The response
retains native candidates, finish reasons, feedback and `usageMetadata`. The
gateway records `promptTokenCount`, `candidatesTokenCount` and `totalTokenCount`
separately. Thought tokens can make the total differ from input plus candidate tokens.

```json
{"contents":[{"role":"user","parts":[{"text":"Reply with OK."}]}],"generationConfig":{"maxOutputTokens":32}}
```

Native adapters can recognize tool blocks in responses, but provide no tool
or continuation interface. They reject request tools, files, streaming and
`contextflux` controls. Native model versions and response objects are preserved.

## Optional live smoke checks

These commands **can incur charges**. Use them only with explicit authorization,
a running regular gateway, a configured upstream key, a registered deployment and a
client `GATEWAY_TOKEN`. Run only the desired line, setting the model variable to
a compatible ID. The client sends a short synthetic prompt to localhost and checks
response shape. Network access and acceptance depend on your operator configuration.

```sh
.venv/bin/python examples/gateway_client.py --live openai --model "$OPENAI_MODEL"
.venv/bin/python examples/gateway_client.py --live anthropic --model "$ANTHROPIC_MODEL"
.venv/bin/python examples/gateway_client.py --live gemini --model "$GEMINI_MODEL"
```

Use the [mock demo](gateway.md#start-locally) for a local check without a provider key.
