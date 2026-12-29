"""Compare like-for-like local token counts separately from provider usage."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from contextflux.core.tokenizer import TokenCount


class TokenAccounting(BaseModel):
    """Compare two local measurements, retaining their provenance and signed changes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original: TokenCount
    optimized: TokenCount

    @model_validator(mode="after")
    def check_comparable(self) -> TokenAccounting:
        """Reject changes in model, encoding or measurement method."""
        if (
            self.original.model_id != self.optimized.model_id
            or self.original.tokenizer_id != self.optimized.tokenizer_id
            or self.original.kind != self.optimized.kind
        ):
            raise ValueError("Counts must use the same model, tokenizer and measurement kind")
        return self

    @computed_field
    @property
    def tokens_saved(self) -> int:
        """Negative savings indicate growth."""
        return self.original.tokens - self.optimized.tokens

    @computed_field
    @property
    def percentage_reduction(self) -> float | None:
        """Return signed percentage savings or None for an empty baseline."""
        if self.original.tokens == 0:
            return None
        return 100 * self.tokens_saved / self.original.tokens

    @computed_field
    @property
    def retention_ratio(self) -> float | None:
        """Return the retained fraction, which may exceed one."""
        if self.original.tokens == 0:
            return None
        return self.optimized.tokens / self.original.tokens


class ProviderUsage(BaseModel):
    """Hold actual provider-reported totals only. Missing values stay unknown."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_tokens: int | None = Field(default=None, ge=0, strict=True)
    base_input_tokens: int | None = Field(default=None, ge=0, strict=True)
    output_tokens: int | None = Field(default=None, ge=0, strict=True)
    total_tokens: int | None = Field(default=None, ge=0, strict=True)
    cached_input_tokens: int | None = Field(default=None, ge=0, strict=True)
    cache_write_input_tokens: int | None = Field(default=None, ge=0, strict=True)
    reasoning_tokens: int | None = Field(default=None, ge=0, strict=True)
    codex_rollout_budget_units: float | None = Field(
        default=None, ge=0, strict=True, allow_inf_nan=False
    )
