"""Inspect local tokenizer capabilities and measure conservative Responses candidates."""

import hashlib
import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Literal

from contextflux.routing.registry import ModelRegistry

# Public vocabulary hashes from tiktoken_ext.openai_public. Never fetch on doctor or proxy probes.
VOCABULARIES = {
    "o200k_base": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    "cl100k_base": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
}


def locally_available(name: str) -> bool:
    root = os.environ.get(
        "TIKTOKEN_CACHE_DIR",
        os.environ.get("DATA_GYM_CACHE_DIR", os.path.join(tempfile.gettempdir(), "data-gym-cache")),
    )
    if not root or name not in VOCABULARIES:
        return False
    url = f"https://openaipublic.blob.core.windows.net/encodings/{name}.tiktoken"
    path = Path(root) / hashlib.sha1(url.encode(), usedforsecurity=False).hexdigest()
    try:
        with path.open("rb") as data:
            return hashlib.file_digest(data, "sha256").hexdigest() == VOCABULARIES[name]
    except OSError:
        return False


@dataclass(frozen=True)
class Capability:
    encoding: str | None
    confidence: Literal["verified", "configured", "unsupported"]
    provenance: str
    installed_version: str


def verified_encoding(model_id: str) -> str | None:
    """Trust exact upstream entries and reviewed snapshots only, never prefix guesses."""
    from tiktoken.model import MODEL_TO_ENCODING

    if model_id == "gpt-4o-2024-08-06":
        return MODEL_TO_ENCODING.get(model_id, "o200k_base")
    return MODEL_TO_ENCODING.get(model_id)


class TokenizerRegistry:
    """Model registry view. Explicit operator assertions never certify a new model."""

    def __init__(self, models: ModelRegistry | None):
        self.models = models

    def inspect(self, model_id: str) -> Capability:
        import tiktoken

        installed = version("tiktoken")
        meta = self.models.get(model_id) if self.models else None
        verified = verified_encoding(model_id)
        name = verified
        source = "openai/tiktoken"
        if meta:
            if meta.provider.casefold() != "openai":
                return Capability(None, "unsupported", "provider", installed)
            if meta.tokenizer_version and meta.tokenizer_version != installed:
                return Capability(None, "unsupported", "version_mismatch", installed)
            if meta.tokenizer_id or meta.tokenizer_alias:
                name = meta.tokenizer_id or verified_encoding(meta.tokenizer_alias)
                source = meta.tokenizer_provenance or "operator"
        if not name or name not in tiktoken.list_encoding_names():
            configured = meta and (meta.tokenizer_id or meta.tokenizer_alias)
            return Capability(
                None,
                "unsupported",
                "invalid_mapping" if configured else "unknown_mapping",
                installed,
            )
        if verified and verified != name:
            return Capability(None, "unsupported", "conflicting_mapping", installed)
        return Capability(name, "verified" if name == verified else "configured", source, installed)

    @staticmethod
    @lru_cache(maxsize=1)
    def proxies():
        import tiktoken

        if not all(locally_available(name) for name in VOCABULARIES):
            raise RuntimeError("Both cached proxy vocabularies are required")
        return tuple(tiktoken.get_encoding(name) for name in VOCABULARIES)


@dataclass(frozen=True)
class ProxyPolicy:
    min_tokens: int = 32
    min_bytes: int = 128
    max_disagreement: float = 0.2

    def __post_init__(self):
        if self.min_tokens < 2 or self.min_bytes < 1 or not 0 <= self.max_disagreement <= 0.5:
            raise ValueError("Unsafe proxy thresholds")

    def rejection(
        self, before: tuple[int, int], after: tuple[int, int], removed: int
    ) -> str | None:
        """Both BPEs must save tokens. Compare deltas, never unrelated baseline sizes."""
        savings = [a - b for a, b in zip(before, after, strict=True)]
        if min(savings) <= 0 < max(savings):
            return "estimator_disagreement"
        if removed < self.min_bytes or min(savings) < self.min_tokens:
            return "below_threshold"
        if max(savings) - min(savings) > self.max_disagreement * max(savings):
            return "estimator_disagreement"
        return None
