# Native Codex tool outputs

## Why a request can have zero eligible items

In the live paired run, `no_tool_outputs` on the first inference was
consistent with Codex asking for a tool call. The following `mixed_text`
decision says the inspected body began with text but also contained a JSON-like
bracket. The earlier aggregate report did not record the envelope or payload
size. A correct answer and a native tool call leave the completeness of the
tool result unverified. Locally, the legacy `python3 -m json.tool` command
emitted all 256 records as 28,932 bytes with empty stderr, both directly and
through RTK. Under the verified exec header, ContextFlux accepted both local
outputs as JSON candidates. That isolates the comparison to the output and
envelope actually carried by the live request, which remains unknown.

The later v3 live run reported `non_json_output` instead. That label means the
inspected text did not contain an opening brace or bracket after the parser's
recognized envelope, if any. Its empty diagnostic array came from the paired
runner enabling adapter retry controls without enabling gateway capture.
The listener now enables capture explicitly. The report covers both inference
turns even when the optimizer abstains.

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

A tool can explicitly delimit a complete JSON document inside one of these
native result envelopes. ContextFlux recognizes a whole-output `json`
fence, as used by the paired extraction fixture. The fence comes from
the tool's stdout or text block. Codex supplies the outer execution
envelope. Both boundary lines, any surrounding whitespace and the outer
metadata stay byte-identical. The opening label is lowercase `json` and the
closing fence must occupy its own line with only whitespace after it.
An arbitrary preamble, a second fenced block, trailing prose or a partial
document leaves the output unchanged.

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
and validates the **entire** JSON document, either as a standalone payload or
inside the explicit whole-output frame. It never searches source code,
terminal banners or arbitrary Markdown for JSON fragments. It rejects
ambiguous blocks, duplicate keys in native envelopes,
reserved markers, invalid JSON, truncation indicators, unfinished processes,
nonzero exits and opaque continuations such as `write_stdin`. The existing
verified bare JSON path can still preserve ordered duplicate keys.
Single unmarked text blocks, media, encrypted output and tool results with
unrecognized metadata stay unchanged. Recognized integrity fields, request
digest or signature headers, and formatting-sensitive instructions also
block rewriting. Instruction checks are conservative heuristics.

File and repository searches and test runs often use the ordinary shell
transport. There is no general rule that a test command emits JSON. Text
logs, patches, compiler errors, mixed text and search lines pass through by
default. The separate [experimental terminal log mode](terminal_log_runs.md)
can fold allowlisted progress lines in complete direct shell results.
Code Mode log content remains in passthrough.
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
The [exec formatter](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/tools/context.rs#L526-L595)
uses the more restrictive of the requested output budget and the tool's
truncation policy, with a separate serialization allowance. A requested
`max_output_tokens` is therefore insufficient evidence of completeness.
For both call families, only first-seen results in the trailing tool group
can receive new decisions. Earlier unseen results are protected. A repeated
accepted output reproduces the prior transformation when the request envelope
and the input prefix through that result match. The prefix covers the original
call, output and earlier input items. A changed prefix containing a previously
transformed call ID blocks further optimization of that request. Stateful
references and compaction remain protected. Local decisions are scoped,
bounded and process-local. Provider cache hits must be measured separately
through reported usage.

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
| `representations`, `block_types` | Counts of strings and arrays, plus allowlisted block kinds inside inspected arrays |
| `sizes` | UTF-8 size buckets for text output before parsing, with `unmeasured` for opaque or partially inspected representations |
| `received_tool_text_bytes`, `measured_tool_results` | Aggregate UTF-8 text bytes and the number of measured results in the received request, including any native headers and historical items |
| `envelope_headers`, `formats` | Visible header shape and the parser's result after pairing and protection checks |
| `detection_performed`, `analysis_stage` | Whether the gateway scanned the input item list and whether the parser ran for optimization or as a structural probe |
| `payload_shapes` | Fixed labels for recognized JSON starts, explicit frames, text around JSON-like content, omissions and size limits |
| `payload_sizes`, `candidate_sizes` | UTF-8 size buckets after removing the native header and for accepted JSON candidates |
| `payload_completeness`, `truncation` | Syntactically complete JSON, incomplete or opaque content, and specific native marker families when present |
| `json_candidate_count`, `decisions` | Validated candidate count when analysis ran, plus fresh, historical and protected item counts |
| `rejected` | Fixed reasons such as `mixed_text`, `ambiguous_json_frame`, `truncated_output`, `integrity_protected` or `changed_prefix` |
| `thresholds` | Passed, replayed, already compact, below threshold, disagreement or request-level rejection |

In a paired report, `tool_output_diagnostics` contains one record per evaluated
inference, including startup and abstentions. A request rejected before item
decoding can have capture enabled and detection absent. A structural probe on
passthrough or tokenizer abstention reports the shape without creating a cache
decision. The separate `eligible`, `skip_reason` and `request_error` fields
describe the request decision. `complete_json` refers to syntax in the
captured text. A truncated producer can emit valid JSON, and the absence of a
recognized marker cannot establish that the whole original file arrived.

## Isolated native comparison

The installed Codex 0.168.0 `debug prompt-input` inspection, using an empty
test home and a synthetic fixture, emitted seven startup items. They included
an `additional_tools` developer item advertising namespace
`functions` and custom tool `exec`. The hand-built paired fixture has two
startup messages and advertises a direct `exec_command` tool. The inspection
renders prompt input and does not run a tool turn.

The developer ran the original passthrough smoke test on macOS with
Codex 0.168.0. The 256-record result arrived as a unified exec string with
a truncation marker and zero JSON candidates. It differed from the full
command stdout even after newline normalization. This establishes one
native truncation point. That run did not exercise optimization.

```sh
CONTEXTFLUX_TEST_NATIVE=1 python -m pytest -q -rs -s \
  'tests/integration/test_proxy.py::test_native_codex_mock_provider[native-tool-result]'
```

## Native fixture size sweep

The paired sweep runs each size through a fresh native process in passthrough
and optimized modes. It uses Codex 0.168.0, a read-only sandbox, temporary
synthetic files, and a loopback custom provider backed by mocked SSE. It
uses both cached Tiktoken vocabularies under conservative estimation. The
mock selects an advertised direct shell or Code Mode route. Each run is
limited to startup and one tool-result inference.

```sh
CONTEXTFLUX_TEST_NATIVE=1 python -m pytest -q -rs -s \
  tests/integration/test_proxy.py -k native_codex_fixture_size_sweep
```

| Records | Exact fixture command stdout bytes | Control |
| ---: | ---: | --- |
| 32 | 3,628 | Sweep sample |
| 64 | 7,241 | Positive control and paired benchmark default |
| 96 | 10,861 | Sweep sample |
| 128 | 14,475 | Sweep sample |
| 256 | 28,944 | Negative control and original stress fixture |

Each JSON line reports local command stdout separately from received stdout,
tool text and whole request bodies. It includes completeness, truncation,
the recognized envelope, eligibility and both token estimates. The positive
control requires the complete stdout byte-for-byte, a verified minification,
and an exact upstream wire match to an independent expected result. That
comparison covers native metadata, fences, call identifiers and input order.
The negative control requires a marked truncation and an unchanged forwarded
body, with `truncated_output` in optimized mode.

The 64-record case leaves 2,759 bytes below the
[10,000-byte unknown-model fallback policy](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/models-manager/src/model_info.rs#L97-L128).
Real models and tool paths can use different policies. Read the largest intact
and smallest truncated samples together to bracket the boundary for a run.
The development sandbox blocked all five executable cases at listener
startup. The prior native observation at 256 records is the only measured
truncation point available here. The 64-record positive control passed with
mocked native-shaped ingress.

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
| Framed unified execution | 5 | 5 | 5 | 13,930 |
| Framed Code Mode | 5 | 5 | 5 | 13,930 |
| Six-turn sequences | 30 | 30 | 30 | 292,530 |
| Large repeated results | 5 | 5 | 5 | 69,610 |
| Complete 64-record extraction | 5 | 5 | 5 | 17,930 |
| Marked 256-record extraction stress | 5 | 0 | 0 | 0 |
| Compact MCP and tiny JSON | 10 | 10 | 0 | 0 |
| Mixed, malformed, truncated, source, search, failed, protected and stateful | 50 | 0 | 0 | 0 |
| **Total** | **135** | **80** | **70** | **463,650** |

Mean local optimization time was 4.777 ms including skipped requests.
HTTP bodies fell from 1,765,155 to 1,301,505 bytes (26.27%). Each proxy
estimated 267,600 fewer input tokens over the same requests. All 135
expected-wire and SSE checks and 25 simulated prefix checks
passed. Replayed history contributes to repeated-request savings. This fixture
mix cannot predict live eligibility, provider usage, cache savings or quota.
