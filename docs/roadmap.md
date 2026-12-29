# Implementation roadmap

Phase 7 provides the [authenticated gateway](gateway.md), strict-model inference,
OpenAI streaming and scoped retrieval, plus native text-only Messages and
generateContent. Phase 8 packages the CLI and adds the isolated
[Codex Responses integration](cli-codex.md). Lossless-only stays the default.
Code and plain text compression remain deferred.

The [0.1.0a3 release checklist](release.md) tracks the frozen alpha scope and
acceptance evidence. Actual model switching, WebSockets and the dashboard
remain deferred.

| Phase | Scope | Evidence needed to finish |
| --- | --- | --- |
| 0 · Scaffold | Installable Python package, contracts, documentation, health route and container definition | Health smoke test, lint, formatting and package checks |
| 1 · Tokenization | Model metadata, token counting, message estimates and signed savings | Offline round trips, labeled fallback, separate provider usage and zero-baseline tests |
| 2 · Content detection | Deterministic structure recognition, hints, ambiguity and bounded scanning | Per-type regression tests and offline accuracy, confusion and latency measurements |
| 3 · Lossless JSON compression | Whitespace minification and versioned rows for uniform object arrays | Structural round trips, conservative passthrough and measured token comparisons including envelope overhead |
| 4 · Reversible context recovery | Bounded memory and SQLite storage, scoped references, integrity checks and commit or abort | Exact round trips, TTL, concurrency, isolation, restart, capacity and rollback tests plus offline measurements |
| 5 · Recoverable lossy compression | Statistical JSON subsets and log selection with transactional CCR | Verify hard constraints, budgets, rollback, isolation, exact recovery and labeled evidence retention |
| 6 · Relevance and RAG | BM25, offline embeddings, hybrid fusion, deduplication and MMR passage selection | Measure ranking, evidence, citation retention, token budgets and exact CCR recovery |
| 7 · Gateway and providers | Inference endpoint, privacy controls, usage accounting and adapters in strict mode | Mock provider contracts, timeouts, sanitized failures and an unchanged requested model on every attempt |
| 8 · CLI and Codex integration | Installable console commands, a native Responses API proxy and isolated Codex provider setup | Help/version/doctor, argument fidelity, subprocess lifecycle, packaging and controlled mock inference |
| 8a · [Session analytics](session_analytics.md) | Wrapper totals, optional local SQLite history and paired mock workloads | Terminal usage, retry and failure accounting, privacy, concurrent saves and structural preservation |
| 8b · [Tokenizer compatibility](tokenizer_compatibility.md) | Verified mappings, opt-in proxy estimates and stable Responses prefixes | Offline policy comparisons, rejection tests, multi-turn prefix checks and separate provider coverage |
| 8c · [Native Codex outputs](native_tool_outputs.md) | Whole-document JSON minification in verified tool envelopes, sanitized diagnostics and scoped prefix replay | 0.1.0a3 includes source-based fixtures, wire preservation checks, and labeled proxy estimates. Provider-measured compression savings remain open. |
| 8d · [Claude Code integration](cli-claude.md) | Foreground native login or explicit key, private Messages HTTP/SSE and cache usage accounting | Included in 0.1.0a2. Passthrough remains the default. Experimental fresh tool-result JSON minification is opt-in and synthetic-tested; cache and answer behavior still need authorized live A/B validation. |
| 9a · [Shadow routing](shadow_routing.md) | Local complexity classification, catalog filters, advisory tiers and abstention statistics | Labelled offline evaluation, privacy, session protection and unchanged dispatch |
| 9b · [Pre-session evaluation](shadow_routing.md#pre-session-evaluation) | Independent CLI intent classification and first-request compatibility checks | Synthetic native initialization, authenticated catalog isolation, explicit safety vetoes and pinned dispatch |
| 9c · [Authenticated catalogs and readiness](catalog.md) | Native discovery, per-account evidence, startup controls and compatibility counts | Pinned schema checks, synthetic HTTP discovery and unchanged dispatch |
| 9d · [Empirical model profiling](model_profiles.md) | Offline tasks and explicitly authorized paired native comparisons | Provenance, deterministic grading, usage coverage and unchanged dispatch |
| 9e · [Empirical shadow policy](empirical_routing.md) | Opt-in comparison snapshots and objective-specific evidence checks | Paired trial validation, protected abstentions, coverage and unchanged dispatch |
| 9f · Effective routing and quality (deferred) | Evaluate quality, model costs, balanced and economy modes, validation and bounded escalation | Separate authorization, held-out comparisons and rollback controls before any switching |
| 10 · Caching and observability | Scoped compression cache, prefix tracking, optional Redis and PostgreSQL, latency and cost records | Verify invalidation, isolation, provider-reported hits and aggregate accounting across retries |
| 11a · [Paired Codex context benchmark](context_benchmark.md) | Fixed native-shaped workloads, offline pairs, bounded opt-in subscription trials, sanitized structural diagnostics and fixture-exposure validation | 0.1.0a3 reports comparable optimization opportunities separately from task completion and optimizer abstention. |
| 11b · Dashboard (deferred) | Future presentation of validated local measurements | Separate product scope, privacy review and report parity before implementation |
| 11c · [Native terminal log runs](terminal_log_runs.md) | Experimental, opt-in folding in verified direct shell results with exact local expansion | All three isolated Codex 0.168.0 macOS mock-provider cases passed. Code Mode logs and truncated results pass through. Authenticated impact remains unmeasured. |

## Experiment discipline

Use synthetic or explicitly authorized inputs. Record the dataset version,
seed, model identifiers, tokenizer, policy, prices, hardware, cache state and
software revision. Compare identical tasks with and without optimization.
Report distribution of latency, token counts, total cost including retries,
quality rubric, failures and sample size. Keep benchmark runs separate from
the default test suite. The Phase 2 benchmark measures local detection.
The [Phase 3 benchmark](json_compression.md) compares two local JSON compression
configurations using standalone Tiktoken counts.
The [Phase 4 benchmark](context_recovery.md) measures complete payload
storage and recovery with synthetic inputs at three concurrency levels.
The [Phase 5 benchmark](lossy_compression.md) compares both policies against
original text. Phase 6 measures [ranking](relevance.md) and [RAG selection](rag_optimization.md)
on separate development and held-out questions. Phase 7 measures [mock inference](gateway.md#measured-mock-benchmark),
including continuation overhead and exact recovery. Live provider checks and
downstream answer-quality evaluation remain open.
