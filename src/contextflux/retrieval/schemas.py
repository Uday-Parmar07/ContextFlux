"""Immutable contracts for scoped storage, admission and exact recovery."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, computed_field, model_validator

from contextflux.core.tokenizer import TokenCount
from contextflux.retrieval.references import PayloadHash, Reference


class _Schema(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True, strict=True)


ScopeId = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[^\s\x00-\x1f\x7f]+$")]


class ContextScope(_Schema):
    """Exact identifiers supplied by a trusted caller after authentication."""

    tenant_id: ScopeId = Field(repr=False, exclude=True)
    conversation_id: ScopeId = Field(repr=False, exclude=True)


class StoreLimits(_Schema):
    """Global live payload budgets, including pending reservations."""

    ttl_seconds: FiniteFloat = Field(default=900.0, gt=0)
    max_entries: int = Field(default=1024, gt=0)
    max_payload_bytes: int = Field(default=1_048_576, gt=0, le=2**31 - 1)
    max_total_bytes: int = Field(default=67_108_864, gt=0)


class ContextRecord(_Schema):
    """Private stored record. Timestamps are UTC seconds since the Unix epoch."""

    scope: ContextScope = Field(repr=False, exclude=True)
    reference: Reference = Field(repr=False, exclude=True)
    content: str = Field(repr=False, exclude=True)
    digest: PayloadHash = Field(repr=False, exclude=True)
    created_at: FiniteFloat
    expires_at: FiniteFloat
    size_bytes: int = Field(ge=0)
    token_count: TokenCount | None = Field(default=None, repr=False, exclude=True)
    pending: bool = False

    @model_validator(mode="after")
    def check_lifetime(self) -> Self:
        if self.expires_at <= self.created_at:
            raise ValueError("Record lifetime must be positive")
        return self


class AdmissionResult(_Schema):
    """A reference is issued only after the original was admitted."""

    status: Literal["stored", "pending", "too_large", "capacity", "invalid", "storage_error"]
    reference: Reference | None = Field(default=None, repr=False, exclude=True)
    expires_at: FiniteFloat | None = None

    @model_validator(mode="after")
    def check_receipt(self) -> Self:
        accepted = self.status in ("stored", "pending")
        if accepted != (self.reference is not None) or accepted != (self.expires_at is not None):
            raise ValueError("Only admitted records have a reference and expiration")
        return self

    @computed_field
    @property
    def admitted(self) -> bool:
        return self.status in ("stored", "pending")


class RecoveryResult(_Schema):
    """Only successful recovery exposes content through explicit attribute access."""

    status: Literal["recovered", "unavailable", "integrity_failed", "storage_error"]
    content: str | None = Field(default=None, repr=False, exclude=True)
    size_bytes: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_content(self) -> Self:
        if self.success != (self.content is not None) or self.success != (
            self.size_bytes is not None
        ):
            raise ValueError("Only a successful recovery may contain a payload and size")
        return self

    @computed_field
    @property
    def success(self) -> bool:
        return self.status == "recovered"


class StorageStats(_Schema):
    """Live counts for one scope. Byte totals exclude backend overhead."""

    entries: int = Field(ge=0)
    payload_bytes: int = Field(ge=0)
    pending_entries: int = Field(ge=0)
