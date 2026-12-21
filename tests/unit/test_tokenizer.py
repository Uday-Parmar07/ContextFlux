"""Exercise tokenizer resolution, text round trips and message estimates offline."""

import sys
from collections.abc import Iterator

import pytest

from contextflux.core.tokenizer import (
    HeuristicTokenizer,
    TiktokenTokenizer,
    _resolve,
    get_tokenizer,
)
from contextflux.routing.registry import ModelMetadata, ModelRegistry


@pytest.fixture(autouse=True)
def fresh_cache() -> Iterator[None]:
    """Keep test encodings out of other tests."""
    _resolve.cache_clear()
    yield
    _resolve.cache_clear()


@pytest.fixture
def local_encodings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Use real Tiktoken BPE with synthetic byte ranks and no vocabulary downloads."""
    tiktoken = pytest.importorskip("tiktoken")
    loads: list[str] = []

    def load(name: str) -> object:
        loads.append(name)
        return tiktoken.Encoding(
            name=name,
            pat_str=r"(?s).+",
            mergeable_ranks={**{bytes([i]): i for i in range(256)}, b"hi": 256},
            special_tokens={"<|endoftext|>": 257},
        )

    monkeypatch.setattr(tiktoken, "get_encoding", load)
    return loads


@pytest.mark.parametrize(
    ("model", "encoding"),
    [("gpt-4", "cl100k_base"), ("gpt-4o", "o200k_base"), ("gpt-4o-2024-08-06", "o200k_base")],
)
def test_known_model_and_cache(model: str, encoding: str, local_encodings: list[str]) -> None:
    tokenizer = get_tokenizer(model)
    assert isinstance(tokenizer, TiktokenTokenizer)
    assert tokenizer.tokenizer_id == encoding
    assert get_tokenizer(model) is tokenizer
    assert local_encodings == [encoding]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hi",
        "naïve café 🇮🇳 e\u0301",
        "你好 नमस्ते مرحبا こんにちは",
        '{"name":"사과","count":42}',
        "def add(x: int) -> int:\n    return x + 1\n",
        "<|endoftext|>",
    ],
)
def test_round_trip_and_counts(text: str, local_encodings: list[str]) -> None:
    tokenizer = get_tokenizer("gpt-4")
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids) == text
    result = tokenizer.count_text(text)
    assert result.tokens == len(ids)
    assert result.kind == "exact_text"
    if not text:
        assert ids == []
    if text == "hi":
        assert ids == [256]
    assert 257 not in ids


def test_invalid_tokens(local_encodings: list[str]) -> None:
    tokenizer = get_tokenizer("gpt-4")
    for ids in ([999], [-1], [0xC3]):
        with pytest.raises(ValueError, match="Invalid token"):
            tokenizer.decode(ids)


def test_registered_encoding_and_cache_isolation(local_encodings: list[str]) -> None:
    registry = ModelRegistry()
    assert isinstance(get_tokenizer("alias", registry=registry), HeuristicTokenizer)
    registry.register(
        ModelMetadata(model_id="alias", provider="OpenAI", tokenizer_id="cl100k_base")
    )
    assert get_tokenizer("alias", registry=registry).tokenizer_id == "cl100k_base"
    other = ModelRegistry(
        [ModelMetadata(model_id="alias", provider="openai", tokenizer_id="o200k_base")]
    )
    assert get_tokenizer("alias", registry=other).tokenizer_id == "o200k_base"
    assert local_encodings == ["cl100k_base", "o200k_base"]


def test_unsupported_encoding() -> None:
    registry = ModelRegistry(
        [ModelMetadata(model_id="gpt-4", provider="openai", tokenizer_id="no-such-vocab")]
    )
    assert get_tokenizer("gpt-4", registry=registry).count_text("x").kind == "heuristic_text"


def test_load_error_does_not_change_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    tiktoken = pytest.importorskip("tiktoken")

    def unavailable(name: str) -> None:
        raise OSError("offline")

    monkeypatch.setattr(tiktoken, "get_encoding", unavailable)
    with pytest.raises(RuntimeError, match="TIKTOKEN_CACHE_DIR"):
        get_tokenizer("gpt-4")


@pytest.mark.parametrize("provider", ["anthropic", "google", "gemini", "other"])
def test_provider_overrides_openai_model_name(provider: str) -> None:
    registry = ModelRegistry(
        [ModelMetadata(model_id="gpt-4", provider=provider, tokenizer_id="cl100k_base")]
    )
    tokenizer = get_tokenizer("gpt-4", registry=registry)
    assert isinstance(tokenizer, HeuristicTokenizer)
    assert tokenizer.count_text("hi").kind == "heuristic_text"


@pytest.mark.parametrize("model", ["unknown-fixture", "claude-fixture", "gemini-fixture"])
def test_heuristic(model: str) -> None:
    tokenizer = get_tokenizer(model)
    assert isinstance(tokenizer, HeuristicTokenizer)
    assert tokenizer.reason
    assert tokenizer.count_text("").tokens == 0
    assert tokenizer.count_text("hello").tokens == 2
    assert tokenizer.count_text("你好").tokens == 2
    assert tokenizer.count_text("hi").kind == "heuristic_text"
    with pytest.raises(NotImplementedError):
        tokenizer.encode("hi")
    with pytest.raises(NotImplementedError):
        tokenizer.decode([1])


def test_missing_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    tokenizer = get_tokenizer("gpt-4")
    assert isinstance(tokenizer, HeuristicTokenizer)
    assert "contextflux[tokens]" in tokenizer.reason


def test_blank_model_id() -> None:
    with pytest.raises(ValueError, match="blank"):
        get_tokenizer(" ")


def test_message_estimation() -> None:
    tokenizer = get_tokenizer("unknown-fixture")
    assert tokenizer.estimate_messages([]).tokens == 0
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "", "name": "bot"},
    ]
    result = tokenizer.estimate_messages(messages)
    assert result.kind == "estimated_messages"
    assert result.tokens == 3 + (3 + 1 + 2) + (3 + 3 + 0 + 1 + 1)
    assert result.tokenizer_id == tokenizer.tokenizer_id


def test_exact_text_still_estimates_message_framing(local_encodings: list[str]) -> None:
    result = get_tokenizer("gpt-4").estimate_messages([{"role": "user", "content": "hi"}])
    assert result.kind == "estimated_messages"
    assert result.tokens == 3 + 3 + 4 + 1


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user"}],
        [{"role": "user", "content": "hi", "tools": []}],
        [{"role": "user", "content": [{"type": "image"}]}],
        ["invalid"],
        "invalid",
    ],
)
def test_reject_unsupported_messages(messages: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        get_tokenizer("unknown-fixture").estimate_messages(messages)
