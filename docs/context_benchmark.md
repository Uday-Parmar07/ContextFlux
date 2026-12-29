# Paired Codex context benchmark

`contextflux evaluate --optimization-pair` measures ContextFlux passthrough and
optimization on the same versioned synthetic repository tasks. It uses the
existing Responses gateway, optimization pipeline, request metrics, provider
usage parser and Codex native executor. It does not add a second compression or
metrics implementation.

## Offline by default

The offline runner is deterministic in workload, task order, request bodies,
fake answer and usage fixtures. It uses HTTPX `MockTransport`, requires no
credentials and contacts no provider:

```sh
contextflux evaluate --optimization-pair --tasks 8
contextflux evaluate --optimization-pair --tasks 8 \
  --model gpt-6.3-astra --effort medium \
  --tokenizer-policy conservative-estimate --seed 713
```

The eight `codex-context-v4` cases cover JSON extraction, terminal logs,
repository exploration, bug fixing, code explanation, repeated tool outputs,
refactoring and multi-turn debugging. Tool results use native Responses
`function_call` / `function_call_output` items. The repository snapshots are
synthetic, fixed in source and written to temporary directories only for live
trials. No host repository is read. Use `--tasks 1` through `--tasks 8` to
select the leading cases in the fixed versioned workload.

The default extraction fixture has 64 deterministic records. The native task asks
Codex to run one read-only Python command in the fixture directory and return
the ID whose count is 17. That command emits all records within one explicit
JSON fence. An offline test executes the
specified command, checks its stdout against the mock result and derives the
answer from the full dataset. The offline trial has a startup request and
a second request with the command's stdout inside the source-verified
`exec_command` envelope. A small JSON result in multi-turn debugging
exercises the minimum savings threshold.

The previous 256-record fixture remains a separate truncation stress case.
On the developer's Mac, Codex truncated that result before dispatching the
Responses request to ContextFlux. The 64-record fixture emits 7,241 bytes of
stdout, about 28% below the Codex 0.168.0 unknown-model fallback's 10,000-byte
tool output policy. This is a sizing reference. The effective boundary
depends on the native model and tool path. Use the
[isolated executable sweep](native_tool_outputs.md#native-fixture-size-sweep)
to confirm intake and optimization before a subscription run.

The offline mock returns each case's deterministic answer oracle after a
successful gateway request. Its `correct` field checks harness plumbing and
fixture grading only; it says nothing about model answer quality. Synthetic
usage values are labeled `mock_provider`, based on the captured request body,
and are not provider measurements. Local timing measures in-process mock and
gateway overhead and is not model latency. Actual request byte counts and
preservation checks do exercise the real middleware and optimizer. The check
compares each captured upstream request with its original, independently of
the mock answer. It permits only JSON whitespace removal inside a supported
tool result and checks key order, duplicate occurrences, numeric spellings,
string escapes, call IDs and metadata. Multi-turn checks compare the previous
forwarded input with the next forwarded prefix.

Strict tokenization remains the default. If the tokenizer vocabulary is not
available, optimization safely abstains and reports the skip reason. Prepare
the configured vocabularies separately with `contextflux prepare-tokenizers`
before evaluating conservative estimates. No offline token reduction should
be inferred from a mock usage fixture.

## Explicit live subscription evaluation

Live mode launches a fresh native Codex process in a temporary fixture
directory with the read-only sandbox for each paired trial. Both modes use the same
requested model, reasoning effort, task text, snapshot, native arguments and
gateway size limit. Mode order is seed-balanced and included in the report.
ContextFlux keeps the requested model pinned and validates the authenticated
catalog before dispatch. API-key fallback is not available in this path.

The explicit flag authorizes subscription usage:

```sh
contextflux evaluate --optimization-pair \
  --model gpt-6.3-astra --effort medium --tasks 1 \
  --max-trial-requests 5 --max-inference-requests 10 \
  --tokenizer-policy conservative-estimate --run-subscription
```

The defaults are three inference requests per trial and six per task pair
across the run. `--max-trial-requests` accepts 1 through 12. The shared
`--max-inference-requests` must be between twice the number of tasks and
that number multiplied by the per-trial cap. Raising the per-trial cap
alone preserves the default shared budget. Example with a smaller shared cap:

```sh
contextflux evaluate --optimization-pair --tasks 2 \
  --max-inference-requests 4 --run-subscription
```

The shared budget counts admissions before dispatch and covers both modes.
Reports distinguish admissions, upstream attempts, and identical request
repeats. On `trial_limit` or `benchmark_request_limit`, the gateway blocks
the extra request locally and the harness stops scheduling. Both are reported
with `failure_source: local_limit`, separately from provider failures. A low
budget can leave a pair incomplete. The CLI reports both limits before launch.

Do not run this command as part of routine tests or CI. Native subscription
cache state cannot be reset or isolated by ContextFlux. Pair order is
counterbalanced, but account, service and cache state can still affect
provider usage and latency. Read `cache_prefix_stable` as a local request
prefix check only, never as proof of a provider cache hit. Cached input is
already included in provider-reported input totals. No token reduction is
converted to subscription quota or monetary savings.

## Report

The JSON report goes to stdout; a prompt-free terminal summary goes to stderr.
It records the workload version and seed, model and effort, pair order,
completion and failure categories, exact local HTTP payload bytes, request and
retry counts, provider usage coverage, cache fields, correctness, latency,
optimization and retrieval overhead, transformations, abstentions and prefix
stability. Local token estimates and provider-reported usage are separate.
The bounded `tool_output_diagnostics` list covers inference attempts in both
modes. It adds fixed representation and envelope labels, payload size buckets,
JSON candidate counts, completeness, truncation and eligibility. Early
rejections include the request error and whether decoding reached tool
detection. The structural probe records its time separately as
`structural_probe_ms`. Full trial latency includes that work. See
[native tool output diagnostics and the isolated CLI smoke test](native_tool_outputs.md).

For the extraction case, `expected_fixture_stdout_bytes` is the deterministic
size of a full command result. `received_tool_text_bytes` counts measured
result text in each request, including native headers and any historical
results. `request_bytes` measures whole request bodies. Comparing those sizes
alone cannot establish intact stdout. The isolated sweep checks the actual
stdout and complete forwarded wire separately.
Missing usage remains missing. `provider_usage` includes observed amounts from
failed or incomplete trials, which carry `provider_usage_scope: partial` when
samples exist. `provider_total_task_tokens` requires a completed trial and
full input/output coverage. Pair deltas require two completed trials. Usage
deltas also require full coverage for the field being compared. Offline request
bytes come from captured mock wires. Live request bytes cover requests attempted
upstream and exclude locally blocked requests.

Reports contain fixed case keys, categories and numerical measurements.
They omit prompts, snapshots, tool outputs, answers, reasoning, credentials
and account identifiers. Selected model identifiers and provider usage are
operational data. Keep live reports private.

### Fixture exposure and comparable opportunities

The v4 live extraction returned the correct answer in both modes. The gateway
received 110 and 57 tool-text bytes against 7,241 bytes of expected fixture
stdout. Both results lacked a truncation marker. These observations do not
measure compression of the full fixture. The benchmark can now inspect the
decoded input before optimization and classify the exposure independently
of transport outcome, answer grading and the optimizer decision.

| Exposure | Evidence |
| --- | --- |
| `complete` | Exact synthetic result or the full known extraction JSON document. Different whitespace can still make the optimization opportunities different. |
| `partial_or_filtered` | Some expected results arrived, a known record or answer was selected, or a fixture-associated command returned less text than the complete compact document. |
| `missing` | No usable native result text arrived for the fixture. |
| `truncated` | A native truncation marker was observed and complete fixture exposure was unverified. |
| `unknown` | The observed structure or its relationship to the fixture could not be established. |

The check compares against synthetic fixture data in memory. Reports expose
fixed labels and counts. Process-local keyed comparison digests cover the
observed matching payloads, envelope family and request sequence. They stay
out of reports and statistics. A pair exposes `opportunity` and
`comparable_optimization_opportunities`. Token and byte deltas require both
execution completion and comparable opportunities. Each trial still reports
its actual observations and `optimizer_outcome`, so an abstention, an
operational failure and incomplete exposure remain distinct. This comparison
describes observed fixture inputs. Provider cache state, internal model
behavior and live answer quality require separate evidence.

Use the [isolated native positive control](native_tool_outputs.md#native-fixture-size-sweep)
for deterministic compression verification. A live model can answer from a
small selection, which is a legitimate coding outcome.

## Offline measurements

One full `codex-context-v4` run with conservative estimates, both cached
vocabularies and seed 713 completed eight pairs across 22 mocked inference
requests. Optimized mode removed 18,606 of 62,324 HTTP body bytes (29.9%).
All 22 wire checks and all 16 mock answer checks passed. All six multi-request
trials preserved their observed upstream prefix. The repeated result fixture
replayed its previously optimized representation. The optimization path took
195 ms in total on this offline run.

| Workload | Original → forwarded bytes | Estimated savings `o200k_base` / `cl100k_base` | Optimization or abstention |
| --- | ---: | ---: | --- |
| JSON extraction | 10,936 → 7,350 | 1,280 / 1,280 | `no_tool_outputs` at startup, `json_minify` on tool result |
| Terminal logs | 5,907 → 5,907 | 0 / 0 | `non_json_output` |
| Repository exploration | 970 → 970 | 0 / 0 | `protected_content` |
| Bug fixing | 1,274 → 1,274 | 0 / 0 | `mixed_text` |
| Code explanation | 882 → 882 | 0 / 0 | `mixed_text` |
| Repeated tool outputs | 29,235 → 17,970 | 4,632 / 4,629 | `json_minify` on both requests |
| Refactoring | 10,319 → 6,564 | 1,544 / 1,543 | `json_minify` |
| Multi-turn debugging | 2,801 → 2,801 | 0 / 0 | `non_json_output`, `below_threshold` |

Bytes are summed over each workload's requests. Passthrough sent the original
bodies unchanged. The two local token estimates are reported independently.
Live results depend on Codex following the task, its chosen native tool and
output shape, and the provider completing the session within both caps.

Offline regression coverage is in `tests/integration/test_context_benchmark.py`.
The existing `contextflux evaluate --candidate ...` model profiling command
retains its behavior and schema; optimization pairs are a separate mode of
that command. Automatic model switching remains disabled.
