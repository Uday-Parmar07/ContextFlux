"""Register model metadata without selecting models or supplying unverified defaults."""

from collections.abc import Iterable, Iterator
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Price = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
Tier = Literal["light", "standard", "advanced"]


class ModelMetadata(BaseModel):
    """Describe a model. Unknown limits and USD rates remain unset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: Identifier
    provider: Identifier
    tier: Tier | None = None
    tokenizer_id: Identifier | None = None
    tokenizer_alias: Identifier | None = None
    tokenizer_provenance: Identifier | None = Field(default=None, max_length=256, repr=False)
    tokenizer_version: str | None = Field(default=None, pattern=r"^\d+\.\d+\.\d+$")
    context_window: int | None = Field(default=None, gt=0, strict=True)
    capabilities: frozenset[Identifier] = frozenset()
    inventory_only: bool = Field(default=False, strict=True)
    input_usd_per_million_tokens: Price | None = None
    output_usd_per_million_tokens: Price | None = None

    @model_validator(mode="after")
    def mapping(self):
        if self.tokenizer_alias and (
            self.tokenizer_id
            or self.tokenizer_alias == self.model_id
            or not self.tokenizer_provenance
        ):
            raise ValueError("A tokenizer alias requires a distinct target and provenance only")
        if self.tokenizer_provenance and not (self.tokenizer_alias or self.tokenizer_id):
            raise ValueError("Tokenizer provenance requires a mapping")
        return self


class Experiment(BaseModel):
    """One scoped aggregate. Never used to derive a tier, price or permission."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
    source: Literal["mock", "subscription"]
    workload: Identifier
    category: Identifier
    effort: Identifier
    trials: int = Field(gt=0)
    correct: int = Field(ge=0)
    failures: int = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    codex_rollout_budget_units: float | None = Field(default=None, ge=0)
    tool_calls: int | None = Field(default=None, ge=0)
    mean_latency_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def consistent(self):
        if self.correct + self.failures > self.trials:
            raise ValueError("Inconsistent trial counts")
        if self.cached_input_tokens is not None and (
            self.input_tokens is None or self.cached_input_tokens > self.input_tokens
        ):
            raise ValueError("Inconsistent cached usage")
        return self


class Advertised(BaseModel):
    """Only the validated catalog projection, before operator constraints."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    context_window: int | None = None
    default_effort: str | None = None
    reasoning_efforts: tuple[str, ...] = ()
    shell_type: str | None = None
    tool_mode: str | None = None
    capabilities: tuple[str, ...] = ()


class ModelProfile(BaseModel):
    """Separate provider observations, operator policy and experimental evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    model: ModelMetadata
    advertised: Advertised | None = None
    operator_assertions: tuple[str, ...] = ()
    experiments: tuple[Experiment, ...] = ()

    def inventory(self) -> dict:
        return {
            "model": self.model.model_id,
            "inventory_only": self.model.inventory_only,
            "advertised": self.advertised.model_dump(mode="json") if self.advertised else None,
            "operator_assertions": list(self.operator_assertions),
            "experimentally_validated": [],  # A quiz cannot certify capabilities.
            "experiments": [item.model_dump() for item in self.experiments],
            "effective_context_limit": self.model.context_window,
            "tier": self.model.tier,
            "tier_source": "operator" if self.model.tier else "unknown",
        }


class ModelRegistry:
    """An explicit, instance-local catalog keyed by unique deployment or model ID."""

    def __init__(self, models: Iterable[ModelMetadata] = ()) -> None:
        self._profiles: dict[str, ModelProfile] = {}
        for model in models:
            self.register(model)

    def register(self, model: ModelMetadata) -> None:
        self.register_profile(
            ModelProfile(model=model, operator_assertions=sorted(model.capabilities))
        )

    def register_profile(self, profile: ModelProfile) -> None:
        """Reject accidental overrides, including cross-provider ID collisions."""
        key = profile.model.model_id
        if key in self._profiles:
            raise ValueError("Model ID already registered")
        self._profiles[key] = profile

    def profile(self, model_id: str) -> ModelProfile | None:
        return self._profiles.get(model_id)

    def record(self, model_id: str, result: Experiment) -> None:
        """Append evidence locally without modifying selection metadata."""
        profile = self._profiles[model_id]
        self._profiles[model_id] = profile.model_copy(
            update={"experiments": (*profile.experiments, result)}
        )

    def get(self, model_id: str) -> ModelMetadata | None:
        """Return the registered metadata, if any."""
        profile = self.profile(model_id)
        return profile.model if profile else None

    def __iter__(self) -> Iterator[ModelMetadata]:
        return (p.model for p in self._profiles.values())

    def __len__(self) -> int:
        return len(self._profiles)
