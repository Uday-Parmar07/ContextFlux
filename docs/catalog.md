# Authenticated model catalogs and routing readiness

ContextFlux keeps the requested model and reasoning configuration in every
mode. A recommendation describes a hypothetical fresh launch only.

## Inspect discovery without inference

From an editable checkout with Codex 0.168.0 and a native ChatGPT login, run

```sh
source .venv/bin/activate
codex --version
codex login status
contextflux catalog
```

This command can make an authenticated model-discovery request. It runs
native `codex debug models` through the private loopback proxy, with no
prompt, no inference endpoint and no API-key fallback. The native process
manages authentication. Its stdout and stderr go to the null device.
ContextFlux prints JSON with the discovery report and filtered inventory.
Exit code 1 with zero models means there is no usable verified inventory.
A nonzero native exit is also propagated. When a live response is filtered
out, inspect `catalog.publication`, `catalog.rejected` and
`catalog.access_program_shapes`. The cache hint is reserved for runs with
no observed discovery.

The [native debug command](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/cli/src/main.rs#L2176-L2212)
uses `OnlineIfUncached`. A local cache hit may produce zero network requests.
The [model manager](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/models-manager/src/manager.rs#L874-L907)
also supports bundled fallback. Neither native stdout nor app-server
`model/list` by itself proves a fresh provider response. The wrapper never
reads auth files or imports the native cache. No snapshot is transferred
between processes. The pre-session observation in a subsequent wrapper
therefore still shows `catalog_unavailable`.

For a normal authorized session, request inventory explicitly at exit.

```sh
contextflux wrap codex --auth subscription --routing-mode shadow --show-catalog
```

This launches interactive Codex. Submitting a task can consume subscription
usage. Only an unexpired, published snapshot can produce model names.
If the session lasts longer than five minutes after the last discovery,
the inventory can be empty. Inventory is printed to stderr in wrapper mode.
Keep this output private. Ordinary diagnostics and SQLite omit model names.

### Evidence sources

- `advertised` lists a validated subset of capabilities, including context
  window and known reasoning levels, from this account's native catalog.
  A row indicates advertised availability at discovery time. The provider
  still enforces entitlement and usage limits at inference time.
- `operator_assertions` lists additional local capabilities assigned through
  `CONTEXTFLUX_MODELS`. The operator registry restricts the observed set.
  It cannot add an absent model or grant an explicit reasoning level.
- `experimentally_validated` is empty. No candidate answer-quality or
  compatibility experiments have been performed.
- `inventory_only` marks a visible entry excluded from shadow evaluation.
  A false value still requires all task, context and compatibility checks.
  Automatic switching remains disabled for every entry.
- `effective_context_limit` uses the provider window percentage, defaulting
  to 95% per Codex, capped by any lower operator limit. A missing window
  cannot pass a capacity check. `tier_source` distinguishes an operator
  tier from unknown evidence. Older reports may use `effort_band`, which
  is no longer generated. Tiers are
  unrelated to verified quality, prices or subscription budgets.

## Why HTTP 200 could yield no snapshot

The subscription adapter authenticates the local session separately from
the native account. It only accepts the pinned GET route
`/v1/models?client_version=0.168.0` and forwards to the fixed Codex
backend. The upstream response must pass the status, JSON content type,
identity encoding, bounded read, credential-reflection and strict JSON
checks. A `models` array is required. The same decoded object feeds the
local validator. Original response bytes go back to Codex.

The old row filter accepted only a three-integer minimum version. The
[pinned public model data](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/models-manager/models.json)
contains dotted strings such as `"0.153.0"`. Replaying the routing fields
of these 12 records offline admitted zero rows with the old filter.
Converting only those strings to integer arrays admitted nine. With the
updated parser both representations admit nine and exclude three hidden
rows. The installed CLI's offline `codex debug models --bundled` output
omitted these version fields after native serialization. It also yielded
nine visible and three hidden records in an isolated parser check.
These counts describe public fixtures only. No account inventory was
obtained by that check.

This reproduces a specific failure independent of authentication. Older
diagnostics cannot prove the version representation in a particular
private response. Use `dotted_versions` and `rejected` to confirm locally.

ContextFlux validates the routing subset of the
[model definitions](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/protocol/src/openai_models.rs#L428-L531).
It rejects malformed or unsupported rows individually and rejects the
entire snapshot on duplicate slugs or more than 256 entries. It checks
visibility, version, availability, known effort values and capability
types. Hidden, disabled, explicitly unavailable and operator-excluded rows
stay out of both inventory and recommendations.
`supported_in_api` does not establish subscription entitlement.

Each refresh invalidates older evidence immediately. Only the latest
generation can publish. An in-memory keyed account binding and a private
wrapper instance scope the snapshot. Failed refresh, different account,
expiration and shutdown prevent reuse. The provider's raw catalog,
account identifier and credentials never enter the statistics database.

### Access programs and visible models

Codex 0.168.0 uses [visibility for the picker](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/protocol/src/openai_models.rs#L1086-L1115).
Its [optional program metadata](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/protocol/src/openai_models/access_programs.rs)
lists accepted **explicit selections**. An unset or unsupported saved preference
can produce no selection. Only the provider can authorize inference.
ContextFlux previously required every nonempty list to contain `standard`
and rejected additional object fields. This conflated selection support
with visibility. The legacy `access_program` counter also included malformed
metadata, so historical counts cannot identify the exact representation.

The `access_program_shapes` histogram counts unique, validly named rows
before visibility filtering. It follows the [native decoding tests](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/protocol/src/openai_models.rs#L2199-L2233).

| Shape | Meaning |
| --- | --- |
| `absent`, `null` | Both decode to no metadata. |
| `empty` | The object supplies an empty `cyber` list. |
| `standard`, `specialized`, `standard_and_specialized` | The recognized list contains standard, specialized choices, or both. |
| `unknown_only` | All strings were unrecognized. Native decoding ignores those strings. |
| `invalid_object`, `missing_cyber`, `invalid_list`, `invalid_item` | The supplied object does not contain the required list of strings in the expected shape. |
| `oversized` | The list exceeds the local 16-item safety limit. |

`with_unknown_programs` includes mixed known and unknown strings.
`with_extra_program_fields` counts objects containing additional keys
alongside `cyber`. The [newer protocol definition](https://github.com/openai/codex/blob/faa74c652e1f67c8d920ffacc210bb44e06a40dc/codex-rs/protocol/src/openai_models/access_programs.rs)
adds `daybreak_availability` for the caller and model. Its states cover availability,
required enrollment, model exclusion and the default or unknown case.
`has_unknown_cyber_programs` is computed internally and skipped on the wire.
Codex 0.168.0 only defines `cyber`. ContextFlux retains the routing exclusion
for **all** extra fields, including recognized extensions.

`with_program_availability` counts rows containing `daybreak_availability`.
`unrecognized_program_availability` counts values outside the known enum.
`with_unknown_program_fields` counts rows with further keys. These counts
can overlap. They do not reveal raw keys, program choices or enrollment
states. Existing counts alone cannot establish which extension was present.
Malformed or oversized metadata on otherwise visible rows yields
`rejected.invalid_access_program`.

`accepted` counts published inventory. As a local precaution, specialized-only
and unknown-only lists and objects with extra fields count toward
`inventory_only`. Operator configuration can further restrict models.
An inventory-only requested model remains identifiable and blocks a
recommendation with `requested_inventory_only`. Such alternatives are
excluded from readiness counts. Any explicit `access_programs` selection
blocks a recommendation and is forwarded unchanged.

The offline 13-row regression uses three examples of each newly visible
shape and four hidden rows. All nine visible rows publish as inventory-only.
This synthetic result cannot establish an account's actual inventory.

## Startup controls

The historical `other_item` category lost the native item type. In
Codex 0.168.0 two verified structures reproduce that result.

- The [request builder](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/client.rs#L1042-L1078)
  prepends `additional_tools` for Responses Lite. ContextFlux accepts only
  a single leading developer item with an `at_` UUIDv5, bounded native
  [tool declarations](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/tools/src/tool_spec.rs#L95-L145)
  and no competing top-level tools. Nested namespaced function and custom
  tools contribute to candidate requirements. A generic tools assertion
  does not grant Responses Lite or model-specific protocol support.
- The [sampling loop](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/session/turn.rs#L636-L646)
  can record a [reasoning override](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/session/reasoning_effort.rs#L32-L94).
  Only one final `configuration_update` containing a known reasoning
  effort can qualify. Conflicts with the request or explicit CLI effort
  block recommendations. Unknown controls and misplaced or repeated
  updates remain protected.

The final task can carry a canonical
[admitted user input ID](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/protocol/src/response_item_id.rs)
with the `msg_input_` prefix and a UUIDv4 or UUIDv7. The ID cannot
authorize a recommendation. The explicit ephemeral task, exact prompt
binding, session controls, instruction compatibility, observed protocol
support and prior-history checks still apply. All original items, IDs
and reasoning parameters are forwarded unchanged. Check `protections`
for the actual recognized controls. A residual `other_item` means that
an unsupported type remains. Its raw name is deliberately omitted.

## Readiness

Enable `--diagnostics` to inspect the discovery and inference events.
The `catalog` object records receipt, schema recognition, record counts,
rejection categories, publication, binding and snapshot age in seconds.
A malformed envelope can produce an upstream 200 and local 502. A recognized
envelope with zero valid rows can still be forwarded with status 200.

With optional statistics enabled, inspect `shadow.last_discovery`,
`shadow.first_lookup` and `shadow.first_gateway`. The latter carries
the category, confidence, protections, original gateway guard and primary
abstention reason. Its `readiness` object reports

- `catalog_valid`, `requested_identified` and counts of same-provider
  alternatives and eligible lower tiers.
- `required_context` and counts passing capacity, initialization, tool
  and reasoning checks. Counts for individual checks can refer to
  different candidates. They are local metadata comparisons.
- `joint_matches` for alternatives passing the combined capacity and
  capability checks. `compatible` on the decision additionally restricts
  candidates by tier. Session and task vetoes remain independent.
- `cli_effort` when explicitly supplied, observed `reasoning_effort`,
  `blockers` and `switching_enabled`, which is always false.

High effort remains a veto even when the user task is simple. Never infer
a compatible model from a zero rejection count when no alternatives exist.

## Optional live task

The following commands send a real task and may consume subscription quota.
Use the original effort first by omitting the entire `-c` option below.
Only repeat with the override if the requested model advertises `low` and
you explicitly want to evaluate that setting for this one task. Codex
documents the option in the [configuration schema](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/config.schema.json#L8679-L8681).

```sh
export CONTEXTFLUX_STATS=1 CONTEXTFLUX_SESSION_SUMMARY=1
contextflux wrap codex --auth subscription --routing-mode shadow --independent-task \
  --tokenizer-policy conservative-estimate --diagnostics --show-catalog -- \
  exec --ephemeral --sandbox read-only -m gpt-6.3-astra \
  -c 'model_reasoning_effort="low"' 'Extract the number only: count=17'
contextflux stats --last-session --json
```

Expect the CLI task to classify as simple. A recommendation is optional.
No override is generated by ContextFlux. The original model remains selected.
Enabling actual switching would require separate authorization, fresh
account evidence at launch, compatible initialization and tool tests,
verified reasoning behavior, candidate outcome evaluations and rollback
controls.
