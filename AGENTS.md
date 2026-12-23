# Working on ContextFlux

Read [the architecture](docs/architecture.md) and [the roadmap](docs/roadmap.md)
before changing a subsystem. Follow the phase explicitly requested by the user.
Phase 7 adds the authenticated [gateway](docs/gateway.md) and native provider
contracts. Preserve strict model selection. For Codex Responses follow the
[tokenizer compatibility policy](docs/tokenizer_compatibility.md). Keep strict
as the default and preserve historical prefixes. Never infer an encoding
from a model prefix or combine proxy savings across accounting methods.

## Repository conventions

- Use Python 3.12 and the repository's `.venv`. Keep application code under
  `src/contextflux`. Document every Python module, including package initializers.
- Keep imports free of network, model and storage side effects. Keep optional
  dependencies out of the health path. Prefer direct functions and small typed
  contracts to wrappers. Keep web and vendor details out of shared schemas.
- Preserve the requested model in strict mode, including failures, retries and
  escalation. Never silently fall back to a different model.
- [Shadow routing](docs/shadow_routing.md) writes only observations. Keep it
  independent of dispatch, verify candidates against the authenticated catalog
  and abstain on state or capability uncertainty. Never count a tier suggestion
  as token, monetary or quota savings.
- Classify independent CLI intent before Codex startup. Preserve the active
  gateway guard, verify prompt binding and size hypothetical candidates against
  the whole request. Keep raw prompts, fingerprints and account IDs out of stats.
- For [catalog readiness](docs/catalog.md), accept only observed authenticated
  discovery in the active wrapper. Never use native debug stdout, local files,
  bundled metadata or operator assertions to establish subscription availability.
  Keep inventory opt-in and separate from telemetry. Preserve effort controls.
- Keep [profiling](docs/model_profiles.md) offline by default. Never infer
  tiers from effort or identifiers. Keep experiment results out of dispatch.
  Use the scripted benchmark for automation and tests.
- Keep [empirical evidence](docs/empirical_routing.md) opt-in. Import only
  validated measurements. Never turn a report into a catalog, pricing source
  or dispatch permission. Preserve every existing shadow veto.
- Never log API keys, prompts, model output, authorization headers or stored
  context. Use synthetic fixtures and keep local secrets out of Git and Docker.
- Implement algorithms independently. Credit research in `docs/references.md`.
  Distinguish plans from shipped behavior. Report only measured results.
- Keep detection deterministic and independent of tokenization and compression.
  Bound scans and parsing, keep evidence free of input excerpts and label
  confidence as heuristic. Add false-positive regressions for rule changes.
- Validate whole JSON inputs independently of detection. In lossless mode preserve ordered
  fields, duplicate keys, numeric spellings and rows. Verify candidates and
  count the full encoded text with the same tokenizer. Retain the original
  on verification failure or insufficient savings. Structural recovery
  does not restore whitespace. Never auto-decode based on user content.
- Require trusted tenant and conversation IDs on every record operation.
  Never resolve references from arbitrary model or prompt text. Keep original
  payloads, references, hashes and scope IDs out of telemetry. SQLite is
  opt-in and unencrypted. Use synthetic fixtures and temporary databases.
- Default to lossless-only. Never infer sampling consent from payloads or
  queries. Preserve mandatory positions and all selected values. Keep complete
  data for exhaustive tasks. Evidence retention cannot establish answer quality.
- Keep Phase 3 independent of storage. Opt-in subsets must reserve the
  original, count the complete candidate including reference overhead, then
  commit only if accepted. Abort rejected reservations and return the original
  unchanged on storage failure. Verify exact recovery before publication.
  Test cancellation and cleanup. Keep queries out of telemetry. See
  [Phase 5](docs/lossy_compression.md) and [CCR](docs/context_recovery.md).

- Keep embedding backends optional, lazy and local-only. Never cache queries
  or document vectors across scopes. Separate synthetic vector tests from
  pretrained evaluation. Freeze settings before evaluating held-out cases.
- Keep source and citation IDs for equivalent passages. Semantic similarity
  alone cannot authorize omission. Protect hard evidence before MMR and
  measure the full wire representation. See [RAG](docs/rag_optimization.md).

- Use the lifespan client and operator-controlled destinations only. Preserve
  user and developer instructions, tool definitions and call IDs. Optimize
  only eligible tool results or explicitly supplied context. Keep SSE lossless.
  Require issued references and authenticated scope on internal retrieval.
  Never execute client tools. Keep actual usage separate from estimates.
- Preserve the Responses API envelope and unknown fields. Do not translate it to Chat Completions. Keep Codex configuration process-scoped and leave the user's CODEX_HOME intact. Use native login status. Keep the local header separate from native credentials and never fall back from a subscription to paid API use.
- Review [provider contracts](docs/providers.md) and [security](docs/security.md).
  Test with HTTPX mock transports. Never run live inference without explicit
  authorization. Report mock measurements as such.
- Check [native Codex envelopes](docs/native_tool_outputs.md) against the pinned
  source. Never extract arbitrary JSON fragments. Keep diagnostic categories
  independent of untrusted input values and preserve prior output decisions.

## Commands

Prefix shell commands with `rtk`, including each part of a chain.
Use `rtk proxy <command>` for unfiltered output. The README lists portable
commands for human contributors.

```sh
rtk .venv/bin/python -m pip install -e '.[dev,tokens]'
rtk .venv/bin/python -m pytest -q
rtk .venv/bin/python -m benchmarks.content_detection
rtk .venv/bin/python -m benchmarks.json_compression
rtk .venv/bin/python -m benchmarks.context_recovery
rtk .venv/bin/python -m benchmarks.lossy_compression
rtk .venv/bin/python -m benchmarks.relevance
rtk .venv/bin/python -m benchmarks.rag_compression
rtk .venv/bin/python -m benchmarks.gateway
rtk .venv/bin/python -m benchmarks.codex_sessions
rtk .venv/bin/python -m benchmarks.tokenizer_compatibility
rtk .venv/bin/python -m benchmarks.native_tool_outputs
rtk .venv/bin/python -m benchmarks.shadow_routing
rtk .venv/bin/python -m benchmarks.pre_session
rtk .venv/bin/python -m benchmarks.model_profiles
rtk .venv/bin/python -m benchmarks.empirical_routing
rtk .venv/bin/python -m build
rtk .venv/bin/python scripts/check_dist.py
rtk .venv/bin/python -m twine check --strict dist/*
rtk .venv/bin/ruff check .
rtk .venv/bin/ruff format --check .
rtk .venv/bin/python -m pip check
rtk docker compose config --quiet
```

The JSON, lossy, RAG, gateway and Codex benchmarks require the real cached
`o200k_base` vocabulary. Tokenizer compatibility and native tool outputs also require
`cl100k_base`. See
[tokenization](docs/tokenization.md) for offline setup.
Add focused tests for changed behavior. Keep tests offline by default. Run
relevant checks and state which passed, failed or could not run. Update docs
when contracts, setup or phase status change. Do not commit generated environments,
private data or build artifacts.

Follow the [alpha release checklist](docs/release.md). Never publish, push
a release tag or run an authenticated evaluation as part of verification.
Keep wrapper defaults strict, preferences non-secret and analytics opt-in.
