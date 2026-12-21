"""Check instance-local model registration and metadata validation."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from contextflux.routing.registry import ModelMetadata, ModelRegistry


def test_metadata_defaults_and_registration() -> None:
    model = ModelMetadata(model_id="fixture", provider="synthetic")
    assert model.context_window is model.tokenizer_id is None
    assert model.input_usd_per_million_tokens is model.output_usd_per_million_tokens is None
    assert not model.capabilities
    registry = ModelRegistry()
    registry.register(model)
    assert registry.get("fixture") == model
    assert ModelRegistry().get("fixture") is None
    with pytest.raises(ValueError, match="already registered"):
        registry.register(model)


def test_synthetic_config() -> None:
    model = ModelMetadata.model_validate(
        {
            "model_id": "synthetic",
            "provider": "fixture-provider",
            "tokenizer_id": "fixture-vocab",
            "capabilities": ["tools", "text"],
            "context_window": 128,
            "input_usd_per_million_tokens": "0.001",
            "output_usd_per_million_tokens": 0,
        }
    )
    assert ModelRegistry([model]).get("synthetic") == model
    assert model.capabilities == {"tools", "text"}
    assert model.input_usd_per_million_tokens == Decimal("0.001")
    assert model.output_usd_per_million_tokens == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_id", " "),
        ("provider", ""),
        ("tokenizer_id", ""),
        ("context_window", 0),
        ("context_window", True),
        ("capabilities", [" "]),
        ("input_usd_per_million_tokens", "-1"),
        ("output_usd_per_million_tokens", "NaN"),
    ],
)
def test_invalid_metadata(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        ModelMetadata.model_validate({"model_id": "fixture", "provider": "test", field: value})
