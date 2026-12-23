"""Select the cheapest verified JSON representation using local token counts."""

from dataclasses import dataclass
from time import perf_counter_ns

from contextflux.compressors.base import CompressionResult, CompressionStrategy
from contextflux.compressors.json_codec import (
    DEFAULT_LIMITS,
    JsonLimitError,
    JsonLimits,
    VerificationError,
    decode_factored_json,
    factor_rows,
    validate_json,
)
from contextflux.core.tokenizer import TokenCount, Tokenizer
from contextflux.metrics.tokens import TokenAccounting


@dataclass(frozen=True)
class JSONCompressor:
    """Optimize complete documents. Heuristic measurements always pass through."""

    tokenizer: Tokenizer
    min_savings_tokens: int = 2
    limits: JsonLimits = DEFAULT_LIMITS
    enable_factoring: bool = True

    def __post_init__(self) -> None:
        if type(self.min_savings_tokens) is not int or self.min_savings_tokens < 1:
            raise ValueError("min_savings_tokens must be a positive integer")

    def compress(self, content: str) -> CompressionResult:
        """Fail closed on invalid documents, unsafe budgets or verification failures."""
        if not isinstance(content, str):
            raise TypeError("Expected JSON text")
        start = perf_counter_ns()
        original: TokenCount | None = None

        def finish(
            reason: str,
            *,
            strategy: CompressionStrategy = CompressionStrategy.PASSTHROUGH,
            output: str = content,
            measured: TokenCount | None = None,
            verified: bool | None = None,
        ) -> CompressionResult:
            counts = (
                TokenAccounting(original=original, optimized=measured or original)
                if original is not None
                else None
            )
            return CompressionResult(
                optimized_content=output,
                accounting=counts,
                strategy=strategy,
                round_trip_verified=verified,
                reason=reason,
                latency_ms=(perf_counter_ns() - start) / 1_000_000,
            )

        try:
            document = validate_json(content, self.limits)
        except JsonLimitError as error:
            return finish(str(error))
        except VerificationError:
            return finish("verification_failed", verified=False)
        except ValueError:
            return finish("invalid_json")

        original = self.tokenizer.count_text(content)
        if document.reserved:
            return finish("reserved_marker")
        if original.kind != "exact_text":
            return finish("exact_count_required")

        # Stable tie order favors the original, then ordinary compact JSON.
        best = original
        output = content
        strategy = CompressionStrategy.PASSTHROUGH
        if document.compact != content:
            compact_count = self.tokenizer.count_text(document.compact)
            if compact_count.tokens < best.tokens:
                best, output = compact_count, document.compact
                strategy = CompressionStrategy.JSON_MINIFY

        skip_reason = "duplicate_keys" if document.duplicates else "already_compact"
        factored = factor_rows(document) if self.enable_factoring else None
        if factored is not None:
            try:
                restored = decode_factored_json(factored, self.limits)
            except JsonLimitError:
                # The marker and instructions can push a candidate over budget.
                skip_reason = "candidate_limit"
            except ValueError:
                return finish("verification_failed", verified=False)
            else:
                skip_reason = "no_token_savings"
                if restored != document.compact:
                    return finish("verification_failed", verified=False)
                factored_count = self.tokenizer.count_text(factored)
                if factored_count.tokens < best.tokens:
                    best, output = factored_count, factored
                    strategy = CompressionStrategy.JSON_ROWS

        if best.tokens == original.tokens:
            return finish(skip_reason if document.compact == content else "no_token_savings")
        if original.tokens - best.tokens < self.min_savings_tokens:
            return finish("below_threshold")
        return finish(
            "lowest_verified_count", strategy=strategy, output=output, measured=best, verified=True
        )
