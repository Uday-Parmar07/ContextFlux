# Implementation roadmap

Phase 1 covers local tokenization, metadata and accounting. Later phases are
proposals. Wait for an explicit request before beginning Phase 2.

| Phase | Scope | Evidence needed to finish |
| --- | --- | --- |
| 0 · Scaffold | Installable Python package, contracts, documentation, health route and container definition | Health smoke test, lint, formatting and package checks |
| 1 · Tokenization | Model metadata, token counting, message estimates and signed savings | Offline round trips, labeled fallback, separate provider usage and zero-baseline tests |
| 2 · Local recovery | Scoped storage, expiry and lossless reconstruction | Round-trip tests, expired references, denied cross-scope reads and storage failure handling |
| 3 · Compression | Content detection, JSON, logs, code and plain text, followed by RAG context | Compare with unchanged inputs. Check preserved instructions, valid structure and recovery before measuring savings |
| 4 · Relevance | BM25, optional embeddings, hybrid ranking and semantic deduplication | Evaluate labeled passages and confirm the lexical path runs without ML packages |
| 5 · Gateway and providers | Inference endpoint, privacy controls, usage accounting and adapters in strict mode | Mock provider contracts, timeouts, sanitized failures and an unchanged requested model on every attempt |
| 6 · Routing and quality | Use registered capabilities, complexity, model costs, balanced and economy modes, validation and bounded escalation | Compare cost and quality against strict baselines. Test invalid outputs, exhausted budgets and strict-mode failure without substitution |
| 7 · Caching and observability | Scoped compression cache, prefix tracking, optional Redis and PostgreSQL, latency and cost records | Verify invalidation, isolation, provider-reported hits and aggregate accounting across retries |
| 8 · Evaluation and dashboard | Reproducible end-to-end experiments and a future Next.js dashboard | Publish measured comparisons with provenance and verify displays against the underlying metrics |

## Experiment discipline

Use synthetic or explicitly authorized inputs. Record the dataset version,
seed, model identifiers, tokenizer, policy, prices, hardware, cache state and
software revision. Compare identical tasks with and without optimization.
Report distribution of latency, token counts, total cost including retries,
quality rubric, failures and sample size. Keep benchmark runs separate from
the default test suite. Phase 0 contains no measurements or performance claims.
