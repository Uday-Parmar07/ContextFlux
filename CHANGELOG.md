# Changelog

## 0.1.0a2 — unreleased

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
