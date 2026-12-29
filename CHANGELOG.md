# Changelog

## 0.1.0a3

- Added a paired Codex context benchmark with eight deterministic workloads,
  offline execution by default and bounded, explicitly authorized subscription
  execution. Fixture-exposure checks distinguish comparable opportunities
  from filtered, missing, truncated and unknown results.
- Added format-aware minification of complete JSON in verified native Codex
  outputs, including whole-output JSON fences. Historical prefixes, native
  execution metadata and provider-managed state are protected. Verified
  retries and continuations can reproduce an accepted transformation.
- Added sanitized diagnostics for native result representations, payload
  sizes, JSON completeness, truncation, eligibility and abstention. Benchmark
  reports separate these observations from transport and grading outcomes.
- Added experimental, opt-in folding of consecutive, byte-identical
  progress lines in verified direct Codex shell results. Recovery is exact
  and local. Truncated output and unsupported Code Mode results pass through.
- Verified the isolated Codex 0.168.0 log acceptance cases on macOS. The
  mock-provider run removed 5,015 HTTP body bytes for the linker fixture and
  6,384 for the test fixture. Exact expansion, diagnostic evidence and
  original wire restoration passed. The native truncation control forwarded
  unchanged.

Native log verification used an isolated mock provider. Token deltas are
local estimates. Authenticated Codex and Claude transport verification is
separate. This release makes no provider-measured token savings, general
model-quality, cache-hit, cost or subscription quota claims.

## 0.1.0a2

This alpha adds a native Claude Code foreground integration while preserving
the Codex wrapper and existing gateway APIs.

- Added Claude Code subscription passthrough using the native authenticated
  session and an explicitly selected Anthropic API-key mode.
- Added a private loopback Messages HTTP/SSE transport with a process-scoped
  base URL and random local session header. Claude configuration and login
  files remain unchanged.
- Added Claude-specific doctor output, sanitized diagnostics, and session
  attribution and Anthropic cache-usage accounting.
- Added an opt-in experimental, lossless JSON whitespace minifier for narrowly
  eligible fresh Claude `tool_result` content. Passthrough remains the default;
  unknown continuation, protected prefixes, cache breakpoints and unsupported
  content cause abstention.
- Added synthetic transport, lineage, cache-prefix and compression fixtures
  and benchmarks.

Native Claude subscription transport has been verified live by the developer.
The optimizer has synthetic offline test results only. No live Claude token
reduction, cost savings, subscription quota savings, provider cache hit or
general answer-quality result is claimed.

## 0.1.0a1

- Initial public alpha of the Python library, CLI, Codex wrapper and LLM
  gateway.
- Lossless and statistical compression, retrieval, session statistics,
  tokenizer policies and shadow-routing evaluation.
