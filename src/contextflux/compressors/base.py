"""Shared contracts for local, measured compression decisions."""

from enum import StrEnum
from typing import Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from contextflux.metrics.tokens import TokenAccounting
from contextflux.retrieval.references import Reference


class CompressionStrategy(StrEnum):
    """The representation actually returned to the caller."""

    PASSTHROUGH = "passthrough"
    JSON_MINIFY = "json_minify"
    JSON_ROWS = "json_rows_v1"
    JSON_SUBSET = "json_subset_v1"
    LOG_SUBSET = "log_subset_v1"
    RAG_SUBSET = "rag_subset_v1"


class Losslessness(StrEnum):
    """What can be reconstructed from the returned text."""

    UNCHANGED = "unchanged"
    STRUCTURAL = "structural"
    RECOVERABLE_LOSSY = "recoverable_lossy"


class SelectionMetadata(BaseModel):
    """Counts refer to records or physical log lines explicitly shown."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    total: int = Field(gt=0)
    retained: int = Field(gt=0)
    mandatory: int = Field(ge=0)
    reference: Reference = Field(repr=False, exclude=True)
    expires_at: float = Field(allow_inf_nan=False)

    @computed_field
    @property
    def omitted(self) -> int:
        return self.total - self.retained


class CompressionResult(BaseModel):
    """Immutable result. Payload text is excluded from repr and telemetry dumps."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    optimized_content: str = Field(repr=False, exclude=True)
    accounting: TokenAccounting | None
    strategy: CompressionStrategy
    round_trip_verified: bool | None
    reason: str
    latency_ms: float = Field(ge=0)
    selection: SelectionMetadata | None = None
    storage_status: Literal["unused", "committed", "rejected", "aborted", "cleanup_failed"] = (
        "unused"
    )

    @model_validator(mode="after")
    def check_decision(self) -> Self:
        """Never report an unverified transformation or savings on a passthrough."""
        subset = self.strategy in (
            CompressionStrategy.JSON_SUBSET,
            CompressionStrategy.LOG_SUBSET,
            CompressionStrategy.RAG_SUBSET,
        )
        if subset != (self.selection is not None) or subset != (self.storage_status == "committed"):
            raise ValueError("Subsets require committed recovery metadata")
        if self.selection and (
            self.selection.omitted <= 0 or self.selection.mandatory > self.selection.retained
        ):
            raise ValueError("Inconsistent selection counts")
        if self.applied:
            if (
                self.round_trip_verified is not True
                or self.accounting is None
                or self.accounting.tokens_saved <= 0
            ):
                raise ValueError("Applied compression requires verification and positive savings")
        elif self.accounting is not None and self.accounting.tokens_saved != 0:
            raise ValueError("Passthrough counts must agree")
        return self

    @computed_field
    @property
    def applied(self) -> bool:
        """Whether a verified candidate replaced the input."""
        return self.strategy != CompressionStrategy.PASSTHROUGH

    @computed_field
    @property
    def losslessness(self) -> Losslessness:
        """Only unchanged content retains all original formatting."""
        if self.selection:
            return Losslessness.RECOVERABLE_LOSSY
        return Losslessness.STRUCTURAL if self.applied else Losslessness.UNCHANGED


class Compressor(Protocol):
    """A configured compressor owns the tokenizer and admission policy."""

    def compress(self, content: str) -> CompressionResult: ...
