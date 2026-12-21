"""Register model metadata without selecting models or supplying unverified defaults."""

from collections.abc import Iterable
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Price = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]


class ModelMetadata(BaseModel):
    """Describe a model. Unknown limits and USD rates remain unset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: Identifier
    provider: Identifier
    tokenizer_id: Identifier | None = None
    context_window: int | None = Field(default=None, gt=0, strict=True)
    capabilities: frozenset[Identifier] = frozenset()
    input_usd_per_million_tokens: Price | None = None
    output_usd_per_million_tokens: Price | None = None


class ModelRegistry:
    """An explicit, instance-local catalog keyed by unique deployment or model ID."""

    def __init__(self, models: Iterable[ModelMetadata] = ()) -> None:
        self._models: dict[str, ModelMetadata] = {}
        for model in models:
            self.register(model)

    def register(self, model: ModelMetadata) -> None:
        """Reject accidental overrides, including cross-provider ID collisions."""
        if model.model_id in self._models:
            raise ValueError("Model ID already registered")
        self._models[model.model_id] = model

    def get(self, model_id: str) -> ModelMetadata | None:
        """Return the registered metadata, if any."""
        return self._models.get(model_id)
