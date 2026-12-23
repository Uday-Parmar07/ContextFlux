"""Optional offline CPU embeddings with request-local normalized vectors."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import perf_counter_ns
from typing import Literal, Protocol

from contextflux.relevance.bm25 import validate_inputs

Vector = tuple[float, ...]
Status = Literal["disabled", "available", "unavailable"]


class EmbeddingBackend(Protocol):
    model_id: str

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


def normalize(vector: Sequence[float]) -> Vector:
    if not 1 <= len(vector) <= 4096:
        raise ValueError("Invalid vector dimension")
    values = tuple(map(float, vector))
    norm = math.hypot(*values)
    if not math.isfinite(norm):
        raise ValueError("Invalid vector")
    return tuple(x / norm for x in values) if norm else values


def dot(a: Vector, b: Vector) -> float:
    """Cosine for already normalized vectors. A zero vector contributes zero."""
    return max(-1.0, min(1.0, math.sumprod(a, b)))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return dot(normalize(a), normalize(b))


@dataclass(frozen=True)
class SemanticScores:
    status: Status
    scores: tuple[float, ...] = ()
    vectors: tuple[Vector, ...] = field(default=(), repr=False)
    elapsed_ms: float = 0.0


def semantic_scores(
    query: str, documents: Sequence[str], backend: EmbeddingBackend | None, batch_size: int = 16
) -> SemanticScores:
    """Return an explicit fallback signal on unavailable or malformed inference."""
    validate_inputs(query, documents)
    if not 1 <= batch_size <= 64:
        raise ValueError("Batch size must be between 1 and 64")
    if backend is None or not query.strip() or not documents:
        return SemanticScores("disabled")
    if len(documents) > 256:
        return SemanticScores("unavailable")
    start = perf_counter_ns()
    try:
        texts = [query, *documents]
        vectors = []
        for offset in range(0, len(texts), batch_size):
            batch = texts[offset : offset + batch_size]
            output = backend.encode(batch)
            if len(output) != len(batch):
                raise ValueError("Invalid embedding count")
            vectors.extend(normalize(v) for v in output)
        scores = tuple(
            dot(vectors[0], v) if doc.strip() else 0.0
            for v, doc in zip(vectors[1:], documents, strict=True)
        )
        if any(len(v) != len(vectors[0]) for v in vectors):
            raise ValueError("Inconsistent embedding dimensions")
        return SemanticScores(
            "available", scores, tuple(vectors[1:]), (perf_counter_ns() - start) / 1e6
        )
    except Exception:
        return SemanticScores("unavailable", elapsed_ms=(perf_counter_ns() - start) / 1e6)


class SentenceTransformerBackend:
    """Load trusted local files lazily. The model identifier is informational only."""

    def __init__(self, path: Path, model_id: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_id = model_id
        self._path = Path(path)
        self._model = None
        self._lock = Lock()

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        if not 1 <= len(texts) <= 64 or any(len(t) > 65536 for t in texts):
            raise ValueError("Invalid embedding batch")
        with self._lock:
            if self._model is None:
                if not self._path.is_dir():
                    raise RuntimeError("Local embedding model unavailable")
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(
                    str(self._path.resolve()),
                    device="cpu",
                    local_files_only=True,
                    trust_remote_code=False,
                )
            return self._model.encode(
                list(texts),
                batch_size=len(texts),
                normalize_embeddings=True,
                show_progress_bar=False,
            )
