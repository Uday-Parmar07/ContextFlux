# Independent Codex model comparisons

A comparison asks whether specific models can solve the same small tasks under
one fixed reasoning setting. ContextFlux still dispatches every request to
the model explicitly selected for that independent native process. No profile
or score can change a running session.

## Preview and inspect

Run from an editable checkout with the existing virtual environment.

```sh
source .venv/bin/activate
contextflux evaluate --help
contextflux evaluate --candidate gpt-6.2-sol --tasks 1 --effort medium --max-request-bytes 4194304
python -m benchmarks.model_profiles
```

Preview validates the plan without launching Codex or probing login.
The benchmark uses simulated discovery, HTTPX mock responses and native-style
JSONL events. It cannot call a provider.

For a separate authenticated inventory check without inference, run

```sh
codex --version
codex login status
contextflux catalog
```

Check the [catalog diagnostics](catalog.md#access-programs-and-visible-models)
and the intersection of advertised reasoning efforts. Inventory-only models
remain excluded from shadow recommendations. You can explicitly name a visible
model in an independent trial. Native Codex and the provider still enforce
account access, program selection, permissions and limits.

## Optional live run

**This command sends real tasks using the current ChatGPT subscription.**
One task and one candidate launch two ephemeral Codex processes. Each trial
allows up to three upstream inference requests, including tool continuations.
An inference request can include substantial native initialization context.
Review your local tool, MCP and hook configuration first. A read-only filesystem
sandbox cannot guarantee that configured integrations have no external effects.

```sh
contextflux evaluate --baseline gpt-6.3-astra --candidate gpt-6.2-sol \
  --tasks 1 --effort medium --max-request-bytes 4194304 --run-subscription
```

Use a shared advertised effort from `low`, `medium` or `high`. The harness
never silently substitutes a different effort. Repeat `--candidate` for
up to three distinct alternatives. `--tasks` accepts 1 through 24 per model
and defaults to two. Six tasks cover all six categories. With one candidate
that would launch twelve sessions with a ceiling of 36 inference requests.
The ceiling excludes discovery calls and is unrelated to the provider's
quota units.

Live runs require a confirmed native ChatGPT login and Codex 0.168.0.
Each process uses a fresh private listener, a random local credential, a
temporary empty working directory, `exec --ephemeral --sandbox read-only
--skip-git-repo-check --json`, explicit `-m` and `model_reasoning_effort`.
Operator policy and authentication remain in effect. No user configuration
files are changed by ContextFlux. The synthetic prompt asks for no tools.
Provider retries are set to zero. ContextFlux disables optimization and shadow
routing for the comparison so compression cannot confound it.

The listener checks authenticated discovery before forwarding inference.
Every selected ID and the exact effort must appear in that listener's current
catalog. A keyed in-memory comparison binds the account and checks consistency
of native service and program selections. Selected catalog profiles must stay
stable. Discovery evidence never authorizes another listener. Each request
must carry the expected model, effort and final user task. Fresh trials reject
history and continuation references. Nothing injects a special access program.

The first operational failure stops live scheduling. A wrong answer still
allows comparison. A trial has a 180-second process deadline plus the normal
gateway request limits. Exit 0 means the schedule ran without operational
failures. Exit 1 indicates a failure and exit 2 indicates invalid arguments.
If `fresh_catalog_required` occurs, native discovery may have used cached
metadata. A separate catalog command cannot prime this process. If
`effort_mismatch` occurs, the effort was missing or inconsistent on the wire.
Use the trial failure and coverage fields before interpreting a partial report.

## Diagnosing native execution

Inspect `trials[].native` in the JSON report. This is separate from upstream
usage and model confirmation. Even a completed provider stream can be
followed by an unsuccessful native process.

| Diagnostic | Interpretation |
| --- | --- |
| `exit_code` | Native return code, negative for a POSIX signal and null if unavailable |
| `terminated_by_harness` | Cleanup requested termination, for example after a parse error or timeout |
| `event_counts`, `item_counts` | Counts of recognized event and item types only. Item counts include lifecycle updates |
| `warning_items` | Nonfatal completed error items, excluding model reroutes and dropped-event notices |
| `terminal_event` | First `turn.completed`, `turn.failed` or null if neither was observed |
| `answer_status` | Last completed agent message was `extracted`, `empty`, `missing` or `invalid` |
| `failure_stage` | Native failure location, or null when no native failure was detected |

Codex 0.168.0 [emits warnings and deprecations as completed error items](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/exec/src/event_processor_with_jsonl_output.rs#L412-L512).
Earlier evaluation runs treated each of these as fatal. Configuration
warnings can arrive before the start of a turn. A reroute notice uses the
same shape with a fixed prefix. It invalidates the pinned comparison.
A native notice that the app server dropped events stops evaluation at
`events_dropped` because the event history is incomplete.
The evaluator never prints or stores notification messages.

The existing `native_failure` category now distinguishes `native_error`
(top-level error), `turn_failed`, `subprocess_exit` and `subprocess_signal`.
A top-level error stays fatal even if a later event indicates completion.
When both a failure event and nonzero exit occur, inspect both the stage
and the recorded exit code. Malformed JSONL, unsupported event or item
shapes, conflicting terminal events and output limits have distinct stages.
No terminal event with exit zero produces `incomplete`. A completed turn
with no usable final answer produces `missing_answer`.

Grading requires a clean native exit, one successful terminal event, a
nonempty completed agent message and verified successful gateway calls.
An incorrect answer produces `correct: false` and allows the next trial.
Operational failures produce `correct: null` and stop scheduling. The
trial-level `failure` retains any specific gateway error. Local mock
benchmarks without a subprocess leave `native` null.

## Request size and startup overhead

The comparison uses one HTTP body limit for the whole plan, including
baseline, candidates and permitted tool continuations. The private listener
and upstream transport enforce the same limit. The preview prints
`max_request_bytes`. The first configured value wins in this order.

1. `contextflux evaluate --max-request-bytes N`
2. `CONTEXTFLUX_EVALUATION_MAX_REQUEST_BYTES`
3. An explicitly exported `CONTEXTFLUX_MAX_REQUEST_BYTES`
4. The evaluation default of 4,194,304 bytes (4 MiB)

Limits must be integers between 256 and 4,194,304 bytes. The normal gateway
and wrapper still default to 1,048,576 bytes. No run increases its own
limit, strips instructions or retries a rejected body.

The inbound reader checks the JSON body in bytes before parsing it. HTTP
headers, token estimates, provider context limits and the separate Codex
stdout reader limits are outside this count. An oversized body triggers
local HTTP 413 `request_size_limit` before trial admission. The outbound
transport uses the separate code `upstream_request_limit`.

Each trial records bounded `request_sizes` for inference requests. For a
complete read, `received_bytes` is the exact body size including JSON
escaping and UTF-8 encoding. A `content_length` rejection uses the
declared length and reads zero body bytes. A `body_read` rejection
includes the chunk that crossed the cap. With `complete: false` that
count is a lower bound. The reader never drains the rest to measure it.
The first operational failure stops the schedule.

The synthetic Responses Lite integration fixture combines global instructions,
170 skill listings, environment metadata, a reasoning update and a short
extraction prompt. For the synthetic baseline ID it measured 37,755 bytes
with an empty tool namespace, 130,442 with eight tool schemas and 1,154,396
with 96 detailed schemas. The last case reproduced the original 1 MiB
failure and passed unchanged under 4 MiB. These sizes are offline examples.
The old failure report does not contain the original live body length.

An empty temporary working directory already limits repository-specific
context. Codex 0.168.0 supports [skills.max_context_tokens](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/config.schema.json#L4897-L4907)
for the skill listing. This token setting cannot bound the serialized tool
schemas. For a separately controlled experiment, review optional unused MCP
servers and skill listings before the run and keep the configuration identical
for all models. The harness applies no such changes automatically. It keeps
permission instructions, global rules, user configuration and read-only
sandboxing intact. If the cap is exceeded, inspect the size diagnostics and
review optional integrations before authorizing another comparison.

## Workload and grading

`independent-v1` uses seed 713 and four blocks of six cases. Generators and
answer keys are in `src/contextflux/evaluation/workload.py`. Every model
receives the identical task string. The first model rotates for each case to
reduce order effects. Provider caching, native startup prompts, available
tools, network and service load can still differ.

| Category | Test and grading |
| --- | --- |
| Extraction | Select one named integer among distractors |
| Formatting | Sort three integers as an exact compact JSON array |
| Explanation | Choose the correct explanation of Python behavior from four shuffled choices |
| Debugging | Choose the correct repair for a specified defect |
| Algorithms | Longest strictly increasing subsequence length checked by enumeration |
| Reasoning | Minimum weighted completion time with precedence constraints checked over feasible permutations |

Compare the final completed agent message after trimming outer whitespace.
Only exact answers pass. This tests closed-form correctness and format
compliance. Free-form explanation quality, repository repair, multi-turn tool
use and safety require separate evaluation.

## Evidence and interpretation

JSON goes to stdout. Warnings and progress go to stderr. Reports contain
the selected model identifiers, sanitized profile projections, task IDs
and measurements. Keep them private. No answer, prompt, reasoning text,
tool payload or account ID is included. Normal SQLite statistics are disabled
for trials. Redirect stdout to a private file if you want to retain a report.

- The existing registry separates advertised capabilities, operator assertions
  and per-category experiments. Tiers remain unknown without operator input.
  Results live in a separate comparison registry. A user can explicitly
  [import a numerical snapshot](empirical_routing.md) to further constrain
  shadow recommendations. Results cannot grant access, change tiers or
  modify the active catalog.
- `correct_per_attempt` includes failures in its denominator.
  `accuracy_completed` excludes failures. Pair counts identify disagreements
  on the same task. Mean differences use candidate minus baseline only on
  jointly completed tasks with both measurements.
- The gateway reads terminal Responses usage once per call. Native JSONL
  usage is ignored. Totals require full coverage. `observed_usage` gives
  partial sums and counts of fully measured trials. The cached ratio uses
  summed cached input divided by summed input on valid pairs. Cached input
  is already included. Reported rollout budget units stay separate and
  remain null when missing. No price or quota conversion is performed.
- `model_confirmed` requires the provider to echo the matching model on
  every call. A conflicting provider ID fails the trial. A missing echo
  leaves only strict outbound model verification.
- Tool counts deduplicate native JSONL item IDs for commands, file changes,
  MCP, collaboration and web searches. Unknown item shapes fail closed.
  Live latency includes native startup, discovery and execution through
  process exit. It excludes listener startup and teardown.

## Offline verification

One local Python 3.12.14 run exercised all 48 scripted trials. The mock
benchmark deliberately completes its schedule even with an injected 429.
It measures local mock handling and supplies synthetic usage fields.

| Scripted role | Correct / attempted | Failures | Usage samples | Input / cached / output | Tool items | Mean local ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 23/24 | 0 | 24 | 4800 / 1920 / 192 | 0 | 1.360 |
| Comparison | 22/24 | 1 | 23 | 4600 / 1840 / 184 | 1 | 1.233 |

Of 23 completed pairs, 21 were correct on both sides and each side alone
passed one. The cached fraction was 40% on both measured subsets. Paired
input and output differences were zero. The difference in observed totals
came from the missing sample. No real model performance, price, quota or
subscription ranking follows from this test.

Before any future routing feature, require representative held-out tasks,
repeat measurements, reviewed capability and entitlement compatibility,
failure and quality thresholds, and a separately authorized rollback policy.
