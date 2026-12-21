"""Resolve model-aware local tokenizers and label the precision of each count."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from tiktoken import Encoding

    from contextflux.routing.registry import ModelRegistry


class TokenCount(BaseModel):
    """A local measurement. Never represents usage reported by a provider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str = Field(min_length=1)
    tokenizer_id: str = Field(min_length=1)
    tokens: int = Field(ge=0, strict=True)
    kind: Literal["exact_text", "heuristic_text", "estimated_messages"]


@dataclass(frozen=True)
class Tokenizer(ABC):
    """Count text and estimate plain-text chat inputs for a single model."""

    model_id: str

    @property
    @abstractmethod
    def tokenizer_id(self) -> str:
        """Identify the encoding or heuristic used for comparisons."""

    @abstractmethod
    def count_text(self, text: str) -> TokenCount:
        """Measure a standalone string without request framing."""

    def encode(self, text: str) -> list[int]:
        """Return real token IDs only when an encoding is available."""
        raise NotImplementedError("A heuristic cannot produce model token IDs")

    def decode(self, tokens: Sequence[int]) -> str:
        """Decode a complete sequence of model token IDs."""
        raise NotImplementedError("A heuristic cannot decode model token IDs")

    def estimate_messages(self, messages: Sequence[Mapping[str, str]]) -> TokenCount:
        """Estimate text fields plus a fixed allowance for chat framing."""
        if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
            raise TypeError("Expected a sequence of message mappings")
        total = 3 if messages else 0  # Approximate assistant reply prefix.
        for message in messages:
            if not isinstance(message, Mapping):
                raise TypeError("Expected a message mapping")
            if not {"role", "content"} <= message.keys() <= {"role", "content", "name"}:
                raise ValueError("Messages require role and content, with optional name")
            if not all(isinstance(value, str) for value in message.values()):
                raise TypeError("Only text message fields are supported")
            total += 3 + int("name" in message)
            total += sum(self.count_text(value).tokens for value in message.values())
        return TokenCount(
            model_id=self.model_id,
            tokenizer_id=self.tokenizer_id,
            tokens=total,
            kind="estimated_messages",
        )


@dataclass(frozen=True)
class TiktokenTokenizer(Tokenizer):
    """Use a resolved Tiktoken vocabulary for exact, standalone text counts."""

    encoding: Encoding

    @property
    def tokenizer_id(self) -> str:
        return self.encoding.name

    def encode(self, text: str) -> list[int]:
        """Treat special-token spellings in user text as ordinary characters."""
        return self.encoding.encode_ordinary(text)

    def decode(self, tokens: Sequence[int]) -> str:
        """Reject invalid IDs and incomplete UTF-8 sequences."""
        try:
            return self.encoding.decode(tokens, errors="strict")
        except (KeyError, OverflowError, UnicodeDecodeError):
            raise ValueError("Invalid token IDs or incomplete UTF-8 sequence") from None

    def count_text(self, text: str) -> TokenCount:
        """Count IDs for this encoding without including chat overhead."""
        return TokenCount(
            model_id=self.model_id,
            tokenizer_id=self.tokenizer_id,
            tokens=len(self.encode(text)),
            kind="exact_text",
        )


@dataclass(frozen=True)
class HeuristicTokenizer(Tokenizer):
    """Estimate one token per four UTF-8 bytes, rounded up."""

    reason: str
    tokenizer_id = "heuristic:utf8-bytes/4"

    def count_text(self, text: str) -> TokenCount:
        """Return an explicitly approximate count, including zero for empty text."""
        return TokenCount(
            model_id=self.model_id,
            tokenizer_id=self.tokenizer_id,
            tokens=(len(text.encode("utf-8")) + 3) // 4,
            kind="heuristic_text",
        )


def get_tokenizer(model_id: str, *, registry: ModelRegistry | None = None) -> Tokenizer:
    """Resolve registered metadata first, then Tiktoken's model-name mapping."""
    if not model_id.strip():
        raise ValueError("Model ID must not be blank")
    metadata = registry.get(model_id) if registry is not None else None
    return _resolve(
        model_id,
        metadata.provider.casefold() if metadata else None,
        metadata.tokenizer_id if metadata else None,
    )


@lru_cache(maxsize=128)
def _resolve(model_id: str, provider: str | None, tokenizer_id: str | None) -> Tokenizer:
    """Cache by effective configuration, never by prompt or mutable registry."""
    if provider is not None and provider != "openai":
        return HeuristicTokenizer(model_id, "No native tokenizer for this provider")

    try:
        import tiktoken
        from tiktoken.model import encoding_name_for_model
    except ModuleNotFoundError as exc:
        if exc.name != "tiktoken":
            raise
        return HeuristicTokenizer(model_id, "Tiktoken unavailable. Install contextflux[tokens]")

    if tokenizer_id is None:
        try:
            tokenizer_id = encoding_name_for_model(model_id)
        except KeyError:
            return HeuristicTokenizer(model_id, "Unknown model")
    if tokenizer_id not in tiktoken.list_encoding_names():
        return HeuristicTokenizer(model_id, "Unsupported encoding")

    # A failed vocabulary load must not silently downgrade a known encoding.
    try:
        encoding = tiktoken.get_encoding(tokenizer_id)
    except (OSError, ValueError) as exc:
        raise RuntimeError("Could not load Tiktoken vocabulary. Check TIKTOKEN_CACHE_DIR") from exc
    return TiktokenTokenizer(model_id, encoding)
