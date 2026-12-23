# Research and attribution

[Headroom AI](https://github.com/headroomlabs-ai/headroom) is the architectural
inspiration for ContextFlux, particularly content-aware context optimization
and recovery. This project is independent. No Headroom source code is bundled
or copied. Implement future algorithms from documented requirements and
independent tests.

## Alpha distribution

ContextFlux uses the [MIT license](../LICENSE). The distribution contains
ContextFlux Python source and documentation. Dependencies are installed
separately. The native Codex binary, tokenizer vocabulary files, pretrained
models and other projects' source are not included. Review the
[license and dependency notes](release.md#dependency-and-license-review)
before distributing an environment or container with third-party software.

## Algorithms, models and further reading

- Carbonell and Goldstein, [The use of MMR](https://doi.org/10.1145/290941.291025),
  describes relevance and novelty in reranking.
- Cormack, Clarke and Buettcher, [Reciprocal rank fusion](https://doi.org/10.1145/1571941.1572114),
  describes rank-based aggregation.
- The [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
  documents the pretrained encoder and pooling used for the local evaluation.

- [Tiktoken](https://github.com/openai/tiktoken) documents encodings for
  model-specific token accounting.
- OpenAI's [exact mapping table](https://github.com/openai/tiktoken/blob/main/tiktoken/model.py)
  and [Cookbook examples](https://cookbook.openai.com/examples/how_to_count_tokens_with_tiktoken)
  inform the registry and the reviewed GPT-4o snapshot. The
  [Astra guide](https://developers.openai.com/api/docs/guides/latest-model/gpt-6.3-astra)
  did not establish a specific Tiktoken encoding in this review.
- Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019)
  provides a lexical ranking baseline.
- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
  describes retrieval and generation with external context.
- [OpenAI prompt caching](https://platform.openai.com/docs/guides/prompt-caching),
  [Anthropic prompt caching](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching)
  and [Gemini context caching](https://ai.google.dev/gemini-api/docs/caching)
  describe provider-specific cache semantics. Check the current provider
  rules and prices before implementing adapters or estimating costs.

## Codex configuration

- The [0.168.0 catalog endpoint](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/codex-api/src/endpoint/models.rs),
  [model metadata and visibility](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/protocol/src/openai_models.rs)
  and [model manager](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/models-manager/src/manager.rs)
  establish the provider snapshot format and its distinction from cached
  or bundled models. The tier bands are local evaluation choices.

- The [native tool output guide](native_tool_outputs.md) links the Codex
  0.168.0 protocol definitions, output formatters, history and truncation code
  used to construct the synthetic wire fixtures.

- [Codex authentication](https://developers.openai.com/codex/auth/) covers native
  login status and the precedence of provider keys over ChatGPT sign-in.
- Codex 0.168.0 source defines the [provider and backend](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/model-provider-info/src/lib.rs),
  [native headers](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/model-provider/src/bearer_auth_provider.rs),
  [model catalog](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/codex-api/src/endpoint/models.rs),
  [SSE metadata](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/codex-api/src/sse/responses.rs)
  and [compaction transport](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/compact_remote_v2.rs).
  These internal routes can change independently of public API compatibility.
- Codex 0.168.0 defines [HTTP error classification](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/codex-api/src/api_bridge.rs),
  [stream retry decisions](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/responses_retry.rs)
  and [HTTP and WebSocket headers](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/client.rs).
  The Headroom 0.27.0 [provider handling](https://github.com/headroomlabs-ai/headroom/blob/v0.27.0/headroom/proxy/handlers/openai.py)
  and [streaming path](https://github.com/headroomlabs-ai/headroom/blob/v0.27.0/headroom/proxy/handlers/streaming.py)
  provide comparison points for the subscription transport investigation.
- Headroom's [Codex provider](https://github.com/headroomlabs-ai/headroom/tree/main/headroom/providers/codex)
  informed the separation of API and ChatGPT destinations. ContextFlux selects the
  transport before launch using native login status and requires native account headers.

- Codex [Configuration Reference](https://developers.openai.com/codex/config-reference/)
  and [Advanced Configuration](https://developers.openai.com/codex/config-advanced/)
  document custom provider fields, `env_key`, `wire_api`,
  `requires_openai_auth` and WebSocket support.

## Provider protocols

The [catalog validation guide](catalog.md) links the exact 0.168.0 discovery,
Responses Lite, native input ID and reasoning-control definitions used by
the wrapper. Model inventory and eligibility are derived from the current
authenticated provider response only.

The profiling harness follows [Codex 0.168.0 exec JSONL events](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/exec/src/exec_events.rs)
and the [native notification mapper](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/exec/src/event_processor_with_jsonl_output.rs#L412-L565).
See also [exit handling](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/exec/src/lib.rs#L1321-L1429)
and the [pinned explicit choice schema](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/protocol/src/openai_models/access_programs.rs).
The [later availability schema](https://github.com/openai/codex/blob/faa74c652e1f67c8d920ffacc210bb44e06a40dc/codex-rs/protocol/src/openai_models/access_programs.rs)
informs diagnostic categories only.

Codex 0.168.0 pre-session evaluation follows the native
[cache key default](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/thread_manager.rs#L282-L292),
[request builder](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/client.rs#L1064-L1165),
[user instruction fragments](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/context/user_instructions.rs),
[environment fragments](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/core/src/context/world_state/environment.rs#L214-L265),
[stdin behavior](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/exec/src/lib.rs#L2458-L2492)
and [catalog refresh strategies](https://github.com/openai/codex/blob/rust-v0.168.0/codex-rs/models-manager/src/manager.rs#L724-L751).

Phase 7 adapters implement the [documented subsets](providers.md) of these
official contracts. Offline tests exercise synthetic responses.

- OpenAI [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
  [function calling](https://developers.openai.com/api/docs/guides/function-calling)
  and [streaming events](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events).
- Anthropic [Messages](https://platform.claude.com/docs/en/api/messages/create),
  [authentication](https://platform.claude.com/docs/en/api/overview)
  and [API versioning](https://platform.claude.com/docs/en/api/versioning).
- Google [Gemini generateContent](https://ai.google.dev/api/generate-content)
  and [authentication](https://ai.google.dev/api).

- Codex [Configuration Reference](https://developers.openai.com/codex/config-reference/)
  and [Advanced Configuration](https://developers.openai.com/codex/config-advanced/)
  describe custom provider fields, `env_key`, `wire_api`,
  `requires_openai_auth` and WebSocket support flags.
