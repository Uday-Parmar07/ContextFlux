"""Shared routing vocabulary and provider-neutral inference data."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class RoutingMode(StrEnum):
    """Strict pins the requested model for every attempt, including retries."""

    STRICT = "strict"
    SHADOW = "shadow"
    BALANCED = "balanced"
    ECONOMY = "economy"


class InferenceRequest(BaseModel):
    """Keep the original model immutable and mask the prompt in representations."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    model: str = Field(min_length=1, pattern=r"\S")
    prompt: SecretStr
    routing_mode: RoutingMode = RoutingMode.STRICT


class InferenceResponse(BaseModel):
    """Record the actual model and protect output that may echo the input."""

    model_config = ConfigDict(hide_input_in_errors=True)

    model: str = Field(min_length=1, pattern=r"\S")
    output: SecretStr
