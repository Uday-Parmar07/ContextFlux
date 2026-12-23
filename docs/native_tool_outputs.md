# Native Codex tool outputs

## Why a request can have zero eligible items

The previous matcher looked for a `function_call_output` string beginning
with an object or array. It excluded shell names, skipped custom calls and
could not interpret structured output blocks. A real Codex request can
contain a large amount of context without a single matching result.

In particular, Codex Code Mode can send `custom_tool_call_output` items.
The old matcher ignored those entirely. A matched `exec_command` would
usually have been classified as protected and a structured function result
as unsupported. Nine `no_eligible_content` observations alone cannot tell
whether those requests had custom tools, non-JSON text, instructions only
or another representation. Existing session statistics contain no raw items.

## Codex 0.168.0 evidence and supported shapes

The [Responses item definitions](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/protocol/src/models.rs)
serialize output as a string or an array of content items. Internal success
metadata is not a universal wire field. ContextFlux requires the corresponding
call earlier in the same request, of the same kind, with an unambiguous
matching `call_id`. It checks optional name, namespace and completion status.

| Diagnostic format | Accepted result |
| --- | --- |
| `bare` | Existing eligible function returning a string containing one JSON object or array |
| `unified_exec` | `exec_command` with optional six-hex-digit chunk ID, four-decimal wall time, exit code 0, optional original token count, and an Output line |
| `shell` | `shell` or `shell_command` with exit code 0, wall time and an Output line |
| `mcp_text` | An eligible function with a four-decimal wall time and Output header followed by JSON |
| `mcp_items` | Exactly two `input_text` blocks, the MCP timing header and the JSON body |
| `code_mode` | A custom `exec` result or function `wait` result with two `input_text` blocks, a completed script header and the JSON body |

For example, the decoded string inside a successful unified execution result
can look like this.

```text
Chunk ID: abc123
Wall time: 0.0132 seconds
Process exited with code 0
Original token count: 16
Output:
[
  { "index": 0, "result": "ok" }
]
```

Only the array's internal whitespace can change. The original token count is
native execution metadata. It is never recalculated or used as an estimate
of the whole model request.

The [execution and MCP formatters](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/tools/context.rs),
[formatter tests](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/tools/context_tests.rs)
and [shell formatter](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/tools/mod.rs)
establish the header shapes. MCP structured data can already be compact
because Codex serializes it as JSON. Text results may keep pretty printing.
The [Code Mode formatter](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/tools/code_mode/output.rs)
adds a separate script status and timing block. Both ordinary timing and the
optional overhead variant are recognized. See the [public tool names](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/code-mode-protocol/src/lib.rs)
and [Code Mode response handling](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/tools/code_mode/mod.rs).

## Safety and history

The parser anchors each recognized header to the beginning of the result
and validates the **entire** remaining JSON document. It never searches
through source code, terminal banners, Markdown or embedded string values for
braces. It rejects ambiguous blocks, duplicate keys in native envelopes,
reserved markers, invalid JSON, truncation indicators, unfinished processes,
nonzero exits and opaque continuations such as `write_stdin`. The existing
verified bare JSON path can still preserve ordered duplicate keys.
Single unmarked text blocks, media and encrypted output are left alone.

File and repository searches and test runs often use the ordinary shell
transport. There is no general rule that a test command emits JSON. Text
logs, patches, compiler errors, mixed text and search lines pass through.
Common explicit file readers and protected keys are excluded. Command-name
checks are conservative heuristics and cannot identify every possible data
source. Use subscription `--passthrough` for tasks requiring exact whitespace
or byte-level comparison. No command or model-provided code is run by the parser.

The [JSON codec](json_compression.md) checks value types, ordered fields and
numeric lexemes. The proxy splices only the affected string, preserving
surrounding whitespace, header fields, outer escape spellings and unrelated
wire bytes. The new request must parse to the intended candidate and shrink.
The [tokenizer policy](tokenizer_compatibility.md) still applies at the payload
and request levels. No output sampling or schema conversion is used.

Codex [history](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/context_manager/history.rs)
can repeat results and apply [truncation](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/utils/output-truncation/src/lib.rs).
For both call families, only first-seen results in the trailing tool group
can receive new decisions. Earlier unseen results are protected. A repeated
accepted output reproduces the prior transformation while the request still
passes safety checks. Stateful references and compaction remain protected.
Local decisions are scoped, bounded and process-local. Provider cache hits
must be measured separately through reported usage.

## Manual subscription check

The following opt-in test consumes subscription quota. In a trusted checkout
with native Codex 0.168.0, use [noninteractive mode](https://developers.openai.com/codex/noninteractive/).
First confirm that both proxy vocabularies are cached. See
[setup](tokenizer_compatibility.md#quick-start) if either is missing.

```sh
source .venv/bin/activate
codex login status
contextflux doctor --tokenizer-policy conservative-estimate
export CONTEXTFLUX_SESSION_SUMMARY=1 CONTEXTFLUX_STATS=1
contextflux wrap codex --auth subscription --diagnostics --tokenizer-policy conservative-estimate -- \
  exec --ephemeral --sandbox read-only -m gpt-6.3-astra \
  'Use the JavaScript exec tool exactly once. Run exactly this code: text(JSON.stringify(Array.from({length:96},(_,index)=>({index,result:"ok",warnings:0})),null,2)) . Do not read or write files or use other tools. From the tool result reply only with the last index.'
contextflux stats --last-session --json
```

The last index should be 95. The first inference normally has no tool result.
Look for a **later** diagnostic event with `tool_outputs.formats.code_mode`,
`optimized=true`, `json_minify`, fewer bytes and lower counts from both
estimators. The answer alone cannot prove that the tool ran. A model may
choose a different tool, compact its output, skip execution or return a
different envelope. If only the shell tool is available, use the following
alternative in the same environment.

```sh
contextflux wrap codex --auth subscription --diagnostics --tokenizer-policy conservative-estimate -- \
  exec --ephemeral --sandbox read-only -m gpt-6.3-astra \
  "Use exec_command once to run exactly: python3 -B -c 'import json; print(json.dumps([dict(index=i,result=\"ok\",warnings=0) for i in range(96)],indent=2))' . No other tools or file changes. From stdout reply only with the last index."
```

The wrapper's diagnostic flag disables provider retries for the run.
Avoid `--passthrough` when testing optimization. ContextFlux emits fixed
labels and numeric counts under `tool_outputs` only when diagnostics are enabled.
Native Codex terminal output can contain sensitive data. Share only sanitized
ContextFlux events. The new detailed counters are excluded from session SQLite.

| Diagnostic key | Interpretation |
| --- | --- |
| `items` | Counts by recognized input type, including both output types. Unknown labels become `other`. |
| `representations` | Strings, supported text arrays, other arrays or other values |
| `sizes` | UTF-8 size buckets for recognized representations before parsing |
| `formats` | Recognized or rejected envelope families |
| `decisions` | JSON candidates, fresh and historical outputs, protected items and protected outputs |
| `rejected` | Reasons such as `mixed_text`, `invalid_json`, `truncated_output`, `unpaired_output` or `cache_prefix` |
| `thresholds` | Passed, replayed, already compact, below threshold, disagreement or request-level rejection |

Absent counters can mean a stage was skipped. For example, passthrough and
missing tokenizers can stop evaluation after counting item types. One
request can have multiple rejected items and still optimize another result.

## Measured offline benchmark

Run `python -m benchmarks.native_tool_outputs` with both cached vocabularies.
The benchmark uses synthetic source-based fixtures, HTTPX mock SSE, one warm-up
per case and five measured repetitions on macOS 27.0.1 arm64, Python 3.12.14
and Tiktoken 0.14.0. The model ID is deliberately unmapped. Original and
forwarded bytes are counted independently with both vocabularies.

| Workload | Requests | Eligible | Changed | Bytes removed |
| --- | ---: | ---: | ---: | ---: |
| Unified execution | 5 | 5 | 5 | 13,930 |
| Code Mode | 5 | 5 | 5 | 13,930 |
| MCP text blocks | 5 | 5 | 5 | 13,930 |
| Shell | 5 | 5 | 5 | 13,930 |
| Four-turn sequences | 20 | 20 | 20 | 139,300 |
| Large repeated results | 5 | 5 | 5 | 69,610 |
| Compact MCP and tiny JSON | 10 | 10 | 0 | 0 |
| Mixed, malformed, truncated, source, search, failed, protected and stateful | 40 | 0 | 0 | 0 |
| **Total** | **95** | **55** | **45** | **264,630** |

Mean local optimization time was 4.238 ms, including skipped requests.
HTTP bodies fell from 1,093,630 to 829,000 bytes (24.20%).
The o200k proxy measured 409,490 → 254,400 (37.87%) and the cl100k proxy
measured 409,035 → 253,945 (37.92%). These are two estimates of the same
requests. All 95 expected-wire and SSE checks and 15 simulated prefix checks
passed. Replayed history contributes to repeated-request savings. This fixture
mix cannot predict live eligibility, provider usage, cache savings or quota.
