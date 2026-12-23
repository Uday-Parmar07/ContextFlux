# Empirical shadow routing

Strict dispatch remains the default. The optional policy asks whether a
compatible alternative demonstrated a repeatable advantage on independent
tasks of the same kind. It only produces advice. Every attempt still goes
to the requested model, including after an abstention or policy error.

## Offline use

Use the full JSON stdout of a [native comparison](model_profiles.md).
No Codex login, provider discovery or inference is needed for the following
commands. The benchmark runs from a source checkout.

```sh
source .venv/bin/activate
python -m benchmarks.empirical_routing
contextflux profiles import comparison.json --out evidence.json
contextflux profiles inspect evidence.json
```

New native reports include `measured_at` in Unix seconds. For a report
created before this field existed, supply its original UTC date. The
importer uses midnight UTC, which conservatively ages the run. It rejects
future timestamps and attempts to override an embedded timestamp.

```sh
printf 'Original evaluation date (UTC, YYYY-MM-DD): '
read -r measured_on
contextflux profiles import comparison.json --measured-on "$measured_on" --out evidence.json
```

The import requires the original trial rows, native completion diagnostics
and numerical summaries. An aggregate pasted into a table cannot establish
pairings. Preview and mock reports are ineligible. Inputs must be regular
files up to 2 MiB. The importer validates the independent-v1 schedule, task
IDs, model IDs, effort, outcomes, usage bounds, cache inclusion, completion
and early termination rules. It recalculates overall summaries and paired
statistics. A failed run can be inspected but cannot support a suggestion.

The importer writes a new owner-only JSON file, refusing to overwrite an
existing path. It retains model and workload identifiers, date, effort,
task keys, outcomes and numerical measurements. It discards native event
payloads, error text, profiles, capability assertions and extra fields.
Keep these unencrypted files private, outside version control. Only use
reports you trust from the same account and environment. Local validation
can check consistency but cannot authenticate a report's origin or detect
deliberate fabrication. There is no persisted account identifier.

Use one snapshot per session. Runs are never pooled. Reusing a report or
repeating a fixed workload cannot increase the number of independent cases.
Delete the snapshot to remove the stored measurements. There is no automatic
scan, background update or persistence of future comparisons.

## Optional manual observation

**This command runs a real native task and consumes subscription usage.**
It runs no model comparison and adds no extra provider calls. Substitute
`latency` or `quality-preservation` for `token-efficiency` as needed.

```sh
CONTEXTFLUX_SESSION_SUMMARY=1 contextflux wrap codex \
  --auth subscription --routing-mode shadow --independent-task \
  --evidence evidence.json --objective token-efficiency --diagnostics \
  -- exec --ephemeral --sandbox read-only -m gpt-6.3-astra \
  -c 'model_reasoning_effort="medium"' 'Extract the number only: count=17'
```

Pre-session classification has no authenticated model catalog. The first
eligible gateway request binds the prompt, account and fresh native catalog.
The existing [shadow safeguards](shadow_routing.md) remain authoritative.
Inventory-only entries, unknown operator tiers, incompatible initialization,
tool requirements, reasoning state, conversation references, protected
prefixes and insufficient capacity can each stop evaluation before scoring.
Interactive sessions, later turns and API-key sessions cannot use these
subscription measurements. The policy never adds a model to the catalog.

## Evidence rules

The policy applies to the original set of compatible lower-tier candidates.
It joins the snapshot to existing OpenAI model IDs in an isolated
`ModelRegistry` and records category-specific `Experiment` aggregates.
The registered tier, effective capabilities and catalog are unchanged.
It ranks candidates with qualifying evidence by greatest observed benefit
and breaks ties by model ID. There is no fallback to guessing by tier.

The following thresholds are conservative **exploratory policy choices**.
They have not been calibrated for production model selection.

- Use the exact workload version and wire reasoning effort. Reject evidence
  older than 30 days. No cross-effort interpolation is attempted.
- Match only narrow numeric extraction, numeric formatting, routine Python
  explanation or local Python repair intents. Algorithms and complex
  reasoning retain the existing complex-task veto.
- Require four distinct paired tasks in that category. Each trial must
  have a confirmed model, no tool use and the relevant measurements.
  Both models must have zero operational failures across the report.
  A single incorrect candidate answer in the matched category vetoes it.
- Require a strict win on every pair. A favorable mean with a tie or
  reversal is insufficient. Four unanimous wins have probability 1/16
  under an independent fair-sign null for one prespecified comparison.
  The fixed tasks can be correlated and several candidates may be checked.
  This rule does not establish statistical significance or future accuracy.

| Objective | Required improvement |
| --- | --- |
| `token-efficiency` | At least 5% lower total provider input plus output tokens and fewer tokens on every pair. Cached input is already included. |
| `latency` | At least 5% lower mean end-to-end trial latency and faster on every pair. Latency includes native startup. |
| `quality-preservation` | A strict correctness improvement on each pair. A tie keeps the selected model. |

For tokens and latency, relative reduction is (requested − candidate) /
requested. Accuracy gain is candidate accuracy minus requested accuracy.
Usage coverage is objective-specific. Missing output usage blocks a token
comparison even if input is available. Neither cached tokens nor rollout
budget units are reconciled into hypothetical monetary or subscription
savings. Compression metrics remain separate.

Inspect `shadow.reason` and, when scoring ran, `shadow.evidence` for the
matched category, objective, age, pair count, measured pairs, wins and
effect sizes. Classifier confidence is separate from measurement uncertainty.
`insufficient_evidence` covers missing profiles or too few samples.
`incomplete_coverage` indicates unusable pairs. `quality_risk`,
`evidence_failure`, `evidence_expired`, `evidence_effort_mismatch` and
`evidence_task_mismatch` explain other vetoes. `no_demonstrated_benefit`
indicates a tie, loss or subthreshold improvement. `uncertain_benefit`
indicates conflicting pairs. Only `empirical_advantage` is a suggestion.

## Reproducible offline results

The developer supplied aggregate results for six tasks per model at medium
effort. Both models scored 6/6 with zero failures. Astra used 116,394 input
and 93 output tokens, against Sol's 157,800 input and 190 output. Astra used
26.24% fewer input tokens and 26.27% fewer combined tokens. Sol's 12.02 s
mean was 6.82% below Astra's 12.90 s using the rounded means. No budget
units were reported. Neither price nor quota efficiency can be inferred.

The benchmark reproduces that arithmetic and the `requested_inventory_only`
guard without inventing individual measurements. Even if inventory cleared,
six independent-v1 tasks give one pair per category. The separate synthetic
matrix exercised 11 scenarios across three objectives. Six of 33 decisions
suggested an alternative. The remaining 27 abstained, including all
undersampled, failed, incompatible, inventory-only and stateful cases.
No inference occurred. These scenarios test policy behavior only.

Before considering real switching, require explicit authorization, resolved
catalog restrictions, broader held-out quality evidence, repeated latency
measurements, environment and account controls, and a rollback plan.
