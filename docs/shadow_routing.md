# Shadow routing evaluation

## Dispatch contract

`strict` is the default. Set `CONTEXTFLUX_ROUTING_MODE=shadow` or pass
`--routing-mode shadow` to `wrap codex` or `proxy`. The CLI flag overrides a
valid environment setting. `contextflux doctor` reports the configured mode.
The routing and tokenizer policies are independent.

Shadow mode records what a policy would recommend. **Every request still
uses the selected model**, including retries, streaming calls and CCR
continuations. No extra inference or provider catalog requests are generated.
The evaluator cannot return a provider request, change the optimizer's
candidate or choose a dispatch target. Exceptions produce an
`evaluation_error` abstention. Reserved balanced and economy values remain
inactive. The evaluated protocols are OpenAI Responses and Chat Completions.

## Task assessment

`routing.complexity.extract_task` separates user intent from instructions,
tool results and reasoning. The classifier receives an ephemeral, bounded
`Task` whose text is excluded from its representation. Only user text enters
the lexical rules. Context size includes the original envelope. The gateway
uses its original request estimate, taking the larger estimate when two
proxies are available. If estimates are bypassed it uses request bytes as a
conservative size guard. Size guards do not enter provider accounting.

The current English rules distinguish five categories.

| Category | Example | Policy |
| --- | --- | --- |
| simple | Extract a field or sort supplied values | Light or standard may qualify |
| routine | Explain a short function or fix a local typo | At least standard |
| complex | Multi-file debugging, algorithm design, architecture, high reasoning effort | Abstain |
| clarify | Missing details, unclear or unrecognized intent | Abstain |
| protected | Prior state, model pin or high-risk intent | Abstain |

The classifier assigns rule scores from 0 to 1. For example, a direct
formatting match scores 0.96, a routine explanation 0.92 and a narrow local
repair 0.90. These uncalibrated scores describe rule evidence. They cannot
predict answer quality. A future lightweight classifier can implement
`Classifier.classify(task) -> Assessment` and be injected through
`create_app(classifier=...)`. Use only trusted, bounded local implementations.
Treat the task as confidential and discard it after scoring.

`routing.policies.guard` enforces independent restrictions. Recommendations
require a score of at least 0.90, a positive input estimate no larger than
8,192, an output reserve up to 4,096 (default 2,048), and at most 8,192 user
characters. The parser limits item, content block and tool counts to 512,
32 and 128 respectively. It protects explicit model pins, high-risk terms,
high effort, state, instructions, opaque inputs and unrecognized tools.

`routing.selection.recommend` uses the existing `ModelRegistry`. The
candidate must have the same provider, a known lower tier, all required
capabilities and an advertised usable context window of at least twice the
original input estimate plus the output reserve. This margin is a local
policy choice. It cannot establish actual tokenization or hidden provider
overhead. Selection prefers the closest qualifying lower tier and breaks
ties by model ID. No names, cost ordering or quality scores are inferred
from substrings in model IDs.

For independent subscription tasks, [empirical shadow routing](empirical_routing.md)
can replace the closest-tier preference with a measured objective, after
the same vetoes and candidate filters. There is no tier-only fallback if the
selected evidence cannot justify a recommendation.

## Catalog and native Codex safety

The wrapper uses only the [authenticated 0.168.0 catalog](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/codex-api/src/endpoint/models.rs)
observed through its private listener. A local [model manager](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/models-manager/src/manager.rs)
cache may mean that Codex never sends a catalog request. ContextFlux does
not read that cache or native login files. It abstains without a fresh
snapshot. It stores a single in-memory snapshot, bound to the wrapper and a
keyed digest of the authenticated account header. Refresh invalidates the
old snapshot, including on failure. Snapshots expire after 300 seconds.
Duplicate slugs and oversized catalogs (more than 256 rows) disable selection.

Only visible list entries for the supported client version are considered.
Explicitly unavailable, disabled and hidden entries are excluded.
Optional access programs describe explicit choices. Specialized-only,
unknown-only and extended program metadata can appear in inventory while
remaining excluded from recommendations. The API availability flag is
distinct from ChatGPT access.
See [catalog validation](catalog.md) for the typed availability filters,
observed readiness and manual inspection commands.
A configured catalog can further restrict available entries. The provider
remains responsible for entitlements and actual availability.

The [native metadata](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/protocol/src/openai_models.rs)
has no general-purpose quality or pricing tier. `ModelMetadata.tier` may
provide an operator assessment. Without an explicit operator tier, a
model stays unranked. [Independent measurements](model_profiles.md) live
in separate comparison reports. Order in the picker, priority and model
names play no role. Native context limits, effort support, input modalities,
verbosity, reasoning summaries, shell, patch and Code Mode declarations
constrain compatibility. Explicit operator metadata is required for broader
capabilities such as coding, generic tools, custom tools, tool namespaces
and structured output. Parallel calls require positive catalog evidence or
an operator assertion without a conflicting advertisement.
Generic tool support alone cannot establish native
execution-tool compatibility.

The standalone gateway and API-key wrapper do not observe the ChatGPT
catalog. API embedders can supply `create_app(authenticated_model_ids=...)`
with a trusted mapping of gateway tenant IDs to frozen sets of model IDs
from their own authenticated upstream discovery. Keep this evidence current.
It is intersected with registered OpenAI deployments and their tiers and
capabilities. No request-supplied catalog, header or tool result grants
eligibility. Without this evidence API requests still receive assessments
and abstain from recommending alternatives.

## Pre-session evaluation

Codex can choose instructions, tool schemas and reasoning configuration
before its first request. A different model could need a new session with
different initialization. Interactive sessions always abstain. To evaluate
a first-attempt recommendation, explicitly supply `--independent-task` with
a fresh `exec --ephemeral` invocation and one final positional task. This flag
accepts only model, sandbox, working directory, color, JSON, strict config
and skip-Git-check options, plus a single quoted
`-c 'model_reasoning_effort="low"'` style override before the task.
Omit the flag for other native
options. Duplicate flags, attachments, stdin-only tasks, resume, review,
fork and ambiguous command lines are ineligible. The original argument
vector and prompt are passed to the native launcher without edits.

### Why a new request can look stateful

In [Codex 0.168.0](references.md#provider-protocols), the default cache
policy is `SessionDerived`. The client can include a `prompt_cache_key`
on the very first request. It can also prepend base instructions as a
developer message with an ID and send project instructions and environment
context as user messages. Each of a non-null key, a message ID or more
than one user message independently sets the gateway's stateful flag.
That flag previously forced the protected class before any intent rules ran.
The 23,238-token input would separately exceed the ordinary gateway size
guard. An old aggregate `stateful` result cannot establish which fields
were present on a particular request.

### Two observations, one inference attempt

1. The supervisor runs `classify_exec` on the exact positional prompt
   before starting the proxy or native execution. It uses UTF-8 byte length
   as a conservative local size bound for the ordinary 8,192-unit guard.
   There is no authenticated catalog yet. A qualifying task gets a
   `catalog_unavailable` pre-session abstention. No model is selected.
2. The first independent Responses attempt can evaluate a hypothetical
   **fresh launch** after authenticated discovery. It compares the model
   against the explicit CLI model when supplied and checks the final
   single-block user text against a session-keyed digest. A verified
   [native startup shape](catalog.md#startup-controls) can also include a
   leading tools declaration and a final effort control. Appended stdin,
   extra blocks, a different task or a different model prevent selection.
   The wrapper keeps the key and digest in memory only. No model or prompt
   is sent for a second evaluation.
3. The original gateway guard stays visible as `gateway_guard`. Only the
   fresh-launch simulation separates leading developer text, recognized
   AGENTS.md and environment fragments, their startup message IDs and a
   cache key matching a single session header value from user intent.
   These shapes alone cannot authorize an evaluation. The entire envelope
   stays intact. The gateway never transfers a cached prefix to another model.
4. A candidate must fit twice the larger of the full startup input estimate
   and the CLI byte bound, plus the output reserve. Native catalog windows
   use the advertised effective percentage (Codex defaults to 95%). All
   observed tool, schema and reasoning requirements still apply. For
   developer or project instructions the operator must additionally attest
   to compatible fresh session initialization via the local
   `codex_initialization` capability in the candidate's model registration.
   This local label cannot grant provider access. Leave it unset without
   evidence. High effort still vetoes recommendations independently of
   the CLI classification.

Prior response or conversation references, assistant history, reasoning
items, tool state, unrecognized prefixes, unbound cache keys, task message
IDs outside the native admitted-input format and pinned instructions prevent
recommendations. Follow-ups, retries,
subagents and requests carrying turn state or routing hints do not use
the pre-session assessment. No attempt can change dispatch.

Codex's app-server `model/list` can use cached results. The native model
manager also supports offline and bundled model information. Neither
proves current access through this wrapper. ContextFlux does not start
a second Codex server, inspect native files or issue authenticated probes.
If the current wrapper has no verified account-bound catalog at the first
attempt, it abstains. A late catalog cannot reopen the decision.

## Observability

Subscribe to the optional gateway observer to inspect
`metrics.shadow.recommended_model` in memory. The ID is excluded from the
decision representation and serialization. Shadow HTTP headers use the
`x-contextflux-shadow-` prefix with category, confidence, reason, requested
tier and recommended tier. Subscription `--diagnostics` also includes
candidate counts, capability and context rejections and local routing time.
The pre-launch diagnostic is `contextflux.codex.pre_session`. The first
inference event includes `classification_stage`, `catalog_status`,
`gateway_guard` and `protections`. For example, `prompt_cache_key` marks
the original guard and `session_cache_key` marks a matching session header.
The separate `reason` can be `cache_binding_unverified`, `prior_history`,
`conversation_reference`, `task_mismatch`, `catalog_expired`,
`reasoning_required`, `capability_mismatch` or `context_limit`.
Only fixed categories and numerical totals enter session statistics. No raw
prompt, query, model ID, catalog description, credentials or account ID is
written by the routing evaluator.

`contextflux stats --last-session --json` includes a `shadow` object. Count
one evaluation per observed inference attempt that reaches the evaluator,
excluding discovery. Calls stopped before evaluation have no routing sample.
`counterfactual_tiers` uses the suggested tier when available and retains the
requested tier (or unknown) for abstentions. `counterfactual_lower_tier_share`
is recommendations divided by evaluated attempts. Mean recommendation
confidence covers suggestions only. Rejection counts count candidate models,
so may exceed the number of requests. A lower tier implies no particular
change to token counts, prices, cache behavior or subscription quota. All
actual usage and compression measurements remain separate.

## Offline evaluation

From the repository root with an editable installation, run
`python -m benchmarks.shadow_routing`. The synthetic catalog and 48 English
tasks are in `benchmarks/shadow_routing.py`. Each case explicitly labels
task class, acceptable tiers and required capabilities. A foreign-provider
entry tests isolation. The suite uses local byte-based context estimates,
without credentials, inference or pretrained models.

On macOS 27.0.1 arm64 with Python 3.12.14, 42/48 classifications were correct
(87.50%). The confusion matrix has expected classes on rows.

| Expected / predicted | Simple | Routine | Complex | Clarify | Protected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simple | 13 | 0 | 0 | 2 | 0 |
| Routine | 0 | 6 | 0 | 2 | 0 |
| Complex | 0 | 0 | 12 | 2 | 0 |
| Clarify | 0 | 0 | 0 | 4 | 0 |
| Protected | 0 | 0 | 0 | 0 | 7 |

The evaluator suggested a lower tier on 14/48 tasks and abstained on
34/48 (70.83%). All 14 suggestions were compatible with the labelled
provider, capability and context constraints. An incorrect downgrade means
an incompatible suggestion or a tier outside the case's allowed set.
There were 0/14 incorrect suggestions. Each of the six classification misses
became a clarification abstention. They included indirect extraction and
formatting requests, a code explanation, a small fix, a timeout investigation
and a complexity bound. The classifier alone took 4.333 microseconds p50
and 7.417 microseconds p95 across 4,800 timed classifications. The timed
loop excludes parsing, token counting, selection and HTTP.

### Native startup benchmark

Run `python -m benchmarks.pre_session` for a separate 30-case English
suite including the reported extraction prompt. It uses synthetic
developer instructions, world-state messages, tool schemas, a session key,
and a two-model mock catalog. Padding targets 23,238 estimated input units
or 40,000 for the large case using UTF-8 bytes divided by four. This
reproduces the size guard without reproducing private inputs or measuring
provider tokens. The synthetic standard candidate has 60,800 usable tokens
and explicitly supplied capability evidence.

| Expected / predicted | Simple | Routine | Complex | Clarify | Protected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simple | 18 | 0 | 0 | 1 | 0 |
| Routine | 0 | 2 | 0 | 1 | 0 |
| Complex | 0 | 0 | 3 | 0 | 0 |
| Clarify | 0 | 0 | 0 | 3 | 0 |
| Protected | 0 | 0 | 0 | 0 | 2 |

The ordinary wire-only path labelled every envelope protected, matching
2/30 user-intent labels. The pre-session path matched 28/30 (93.33%),
recommended the standard tier on 7 of 9 permitted tasks and abstained
on 23/30 (76.67%). Both misses went to clarification. All 21 veto cases
abstained, including history, missing or expired catalogs, incompatible
tools and insufficient capacity. There were 0/7 false downgrade suggestions.
On the same machine 3,000 local assessments including binding and report
construction took 8.125 microseconds p50 and 13.083 microseconds p95.
Timing excludes CLI parsing, proxy startup and gateway evaluation.

This small synthetic evaluation cannot establish production safety or
model answer quality. Before enabling actual switching, require a larger
independent multilingual and adversarial evaluation, measured task outcomes
for each candidate with user authorization, capability and entitlement
refresh tests, cache and latency comparisons, reviewed downgrade limits,
explicit consent, pinned-session behavior, fallback and rollback controls.
Confidence calibration and model-specific instruction rebuilding remain open.

## Manual subscription check

These optional commands use native subscription quota. In a trusted checkout
with Codex 0.168.0, use the following read-only task.

```sh
source .venv/bin/activate
codex login status
contextflux doctor --tokenizer-policy conservative-estimate
export CONTEXTFLUX_SESSION_SUMMARY=1 CONTEXTFLUX_STATS=1
contextflux wrap codex --auth subscription --routing-mode shadow --independent-task \
  --tokenizer-policy conservative-estimate --diagnostics -- \
  exec --ephemeral --sandbox read-only -m gpt-6.3-astra \
  'Extract the number only: count=17'
contextflux stats --last-session --json
```

The expected answer is 17. Check `shadow.pre_session` for `simple` with
confidence 0.96 and `shadow.first_gateway` for the full set of protection
labels, catalog status and advisory result. Verify that Codex keeps the
selected model. An abstention is valid even for a simple task. The task
cannot guarantee catalog discovery or a lower-tier
suggestion. The diagnostics flag disables provider retries for this run.
Omit `--independent-task` for normal interactive use. Remove the routing flag
and unset `CONTEXTFLUX_ROUTING_MODE` to return to strict mode.
