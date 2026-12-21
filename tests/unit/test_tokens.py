"""Verify signed local savings, undefined ratios and usage provenance."""

import pytest
from pydantic import ValidationError

from contextflux.core.tokenizer import TokenCount, get_tokenizer
from contextflux.metrics.tokens import ProviderUsage, TokenAccounting


def count(tokens: int) -> TokenCount:
    """Build a synthetic local text measurement."""
    return TokenCount(
        model_id="fixture", tokenizer_id="fixture-bpe", tokens=tokens, kind="exact_text"
    )


@pytest.mark.parametrize(
    ("before", "after", "saved", "reduction", "retained"),
    [
        (100, 40, 60, 60.0, 0.4),
        (10, 10, 0, 0.0, 1.0),
        (10, 0, 10, 100.0, 0.0),
        (10, 15, -5, -50.0, 1.5),
        (0, 0, 0, None, None),
        (0, 7, -7, None, None),
    ],
)
def test_accounting(
    before: int, after: int, saved: int, reduction: float | None, retained: float | None
) -> None:
    report = TokenAccounting(original=count(before), optimized=count(after))
    assert report.original.tokens == before
    assert report.optimized.tokens == after
    assert report.tokens_saved == saved
    assert report.percentage_reduction == reduction
    assert report.retention_ratio == retained
    assert report.model_dump()["tokens_saved"] == saved


@pytest.mark.parametrize(
    "change",
    [{"model_id": "other"}, {"tokenizer_id": "other"}, {"kind": "estimated_messages"}],
)
def test_incompatible_counts(change: dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="same model"):
        TokenAccounting(original=count(10), optimized=count(5).model_copy(update=change))


@pytest.mark.parametrize("invalid", [-1, 1.5, True, "2"])
def test_reject_invalid_counts(invalid: object) -> None:
    with pytest.raises(ValidationError):
        TokenCount.model_validate({**count(1).model_dump(), "tokens": invalid})
    with pytest.raises(ValidationError):
        ProviderUsage.model_validate({"input_tokens": invalid})


def test_provider_usage_is_separate() -> None:
    local = get_tokenizer("unknown-fixture").estimate_messages([{"role": "user", "content": "x"}])
    usage = ProviderUsage(input_tokens=11)
    assert usage.output_tokens is None
    with pytest.raises(ValidationError):
        ProviderUsage.model_validate(local.model_dump())
    with pytest.raises(ValidationError):
        TokenAccounting.model_validate({"original": local, "optimized": usage})
    assert TokenAccounting(original=local, optimized=local).original.kind == "estimated_messages"
