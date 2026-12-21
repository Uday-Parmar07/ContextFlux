# Research and attribution

[Headroom AI](https://github.com/headroomlabs-ai/headroom) is the architectural
inspiration for ContextFlux, particularly content-aware context optimization
and recovery. This project is independent. No Headroom source code is bundled
or copied. Implement future algorithms from documented requirements and
independent tests.

## Reading for future work

- [Tiktoken](https://github.com/openai/tiktoken) documents encodings for
  model-specific token accounting.
- Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019)
  provides a lexical ranking baseline.
- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
  describes retrieval and generation with external context.
- [OpenAI prompt caching](https://platform.openai.com/docs/guides/prompt-caching),
  [Anthropic prompt caching](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching)
  and [Gemini context caching](https://ai.google.dev/gemini-api/docs/caching)
  describe provider-specific cache semantics. Check the current provider
  rules and prices before implementing adapters or estimating costs.
