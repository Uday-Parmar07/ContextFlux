# Model-aware tokenization and accounting

## What a count measures

A token is a vocabulary entry identified by an integer. Tiktoken splits
ordinary text into pieces using the encoding's pattern, converts the pieces
to bytes and applies byte-pair encoding (BPE). Ranked merges combine adjacent
byte sequences into larger vocabulary entries. Spaces, punctuation, case and
normalization all matter. A token can cover part of a Unicode character.
Decode the entire sequence together.

Two vocabularies can assign different IDs or different lengths to the same
input. For example, the ordinary text `hello world` encodes as
`[15339, 1917]` with `cl100k_base` and `[24912, 2375]` with `o200k_base`.
Both have two tokens. These IDs are specific to their vocabularies.

## Setup and offline use

Tiktoken is part of the core install. The historical empty `tokens` extra remains for compatibility.
The first use of a known encoding may download public vocabulary files.
Tiktoken receives the vocabulary name for loading. The text stays local.
No API key is required.

For offline operation, prepare the desired vocabularies on a connected machine
with the same Tiktoken version. Set `TIKTOKEN_CACHE_DIR` before loading.

```sh
export TIKTOKEN_CACHE_DIR="$HOME/.cache/contextflux-tiktoken"
.venv/bin/python -c 'import tiktoken; tiktoken.get_encoding("cl100k_base"); tiktoken.get_encoding("o200k_base")'
```

Copy that cache directory to the offline host and set the same variable to
its local path. A cache miss can still trigger a download attempt. A known
vocabulary that fails to load raises an error. Offline unit tests supply
synthetic byte ranks directly to the Tiktoken engine.

## Resolution and precision

`core.tokenizer.get_tokenizer(model_id, registry=...)` returns a reusable
`Tokenizer`. The resolver caches up to 128 instances by model ID, resolved
encoding and confidence category. Prompts, generated token lists and measurements
are never cache keys. Different registries can use the same alias safely
when their provider or encoding differs.

1. Explicit provider metadata takes precedence. Only OpenAI uses Tiktoken
   in this implementation. Anthropic, Gemini and other registered providers
   always use the heuristic, even if an OpenAI encoding is configured.
2. For OpenAI, the [compatibility registry](tokenizer_compatibility.md) checks
   exact Tiktoken model entries and individually reviewed snapshots. It
   ignores model-name prefix guesses. A configured `tokenizer_id` or
   `tokenizer_alias` cannot override a conflicting verified mapping. Unverified
   assignments can measure text but cannot authorize strict gateway optimization.
3. An unknown model, unsupported encoding or missing Tiktoken installation
   returns a `HeuristicTokenizer` with a `reason`. Its estimate is the UTF-8
   byte length divided by four and rounded up. Empty text counts as zero.
   This rule can be inaccurate for multilingual content, code and short strings.
   Calling `encode` or `decode` on it raises `NotImplementedError`.

Every local `TokenCount` has a model ID, tokenizer ID, nonnegative token
count and a `kind` describing the measurement.

| Kind | Meaning |
| --- | --- |
| `exact_text` | Length of the ordinary token sequence for the resolved vocabulary |
| `heuristic_text` | Byte-based estimate of a standalone string |
| `estimated_messages` | Estimate of text fields and approximate message framing |

Exactness applies only to the supplied string under that encoding. Model
aliases, updated vocabularies and provider chat templates may affect usage.
Record the dependency version and resolved encoding when comparing runs.

## Examples

Run `.venv/bin/python examples/token_accounting.py` from the project root.
It compares two manually supplied strings. No compression is performed.

For a reversible encoding, check which tokenizer was resolved first.

```python
from contextflux.core.tokenizer import TiktokenTokenizer, get_tokenizer

tokenizer = get_tokenizer("gpt-4o")
text = 'print("你好 🌍")'
print(tokenizer.count_text(text))
if isinstance(tokenizer, TiktokenTokenizer):
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
print(tokenizer.estimate_messages([{"role": "user", "content": text}]))
```

Special-token spellings in ordinary text remain literal. Decoding invalid
IDs or an incomplete UTF-8 sequence raises `ValueError`.

### Message framing

Supply a sequence of mappings with string `role`, `content` and optionally
`name`. The estimator sums the standalone counts of all field values, adds
three tokens per message, one per name, and three once for the reply prefix.
An empty sequence returns zero. These constants are local approximations.
The method rejects unsupported fields and non-text parts to avoid silently
omitting tools, attachments or images. It cannot account for hidden prompts,
provider templates, generated replies or billing adjustments.

### Deployment metadata

```python
from contextflux.core.tokenizer import get_tokenizer
from contextflux.routing.registry import ModelMetadata, ModelRegistry

registry = ModelRegistry()
registry.register(ModelMetadata(
    model_id="example-deployment",
    provider="openai",
    tokenizer_id="cl100k_base",
    tokenizer_provenance="Example operator deployment manifest",
    capabilities={"text"},
))
tokenizer = get_tokenizer("example-deployment", registry=registry)
print(tokenizer.count_text("hello world"))
```

Registries are instance-local and reject duplicate model IDs. Pass validated
models to the constructor or call `register`. `context_window` is a positive
token limit. Optional input and output rates are nonnegative decimal USD
amounts per million tokens. Unknown limits and rates remain `None`.
There are no predefined prices, context windows or model selection rules.

### Compare counts and record provider totals

```python
from contextflux.core.tokenizer import get_tokenizer
from contextflux.metrics.tokens import ProviderUsage, TokenAccounting

tokenizer = get_tokenizer("unknown-fixture")
report = TokenAccounting(
    original=tokenizer.count_text("abcdefgh"),
    optimized=tokenizer.count_text("abcd"),
)
assert report.tokens_saved == 1
assert report.percentage_reduction == 50.0
assert report.retention_ratio == 0.5
assert report.original.kind == "heuristic_text"
usage = ProviderUsage()  # No provider has reported any usage.
assert usage.input_tokens is None
```

For original count B and optimized count A, savings are B − A, percentage
reduction is 100 × (B − A) / B and retention is A / B. Growth produces
negative savings and a retention ratio above one for positive B. When B is
zero both relative metrics are undefined and serialize as `null`. The signed
difference remains available even when A is positive.

`TokenAccounting` requires the same model, tokenizer and measurement kind
on both sides. `ProviderUsage` holds separately reported input and output
totals. Never populate it with local counts. The [gateway](gateway.md) aggregates reported usage across calls, preserving missing values.
