"""Typed classifications shared by the detector and future pipeline stages."""

from enum import StrEnum, auto

from pydantic import BaseModel, ConfigDict, Field


class ContentType(StrEnum):
    """Structural categories, independent of any compression policy."""

    JSON_OBJECT = auto()
    JSON_ARRAY = auto()
    LOGS = auto()
    SOURCE_CODE = auto()
    CSV = auto()
    TSV = auto()
    HTML = auto()
    MARKDOWN = auto()
    GIT_DIFF = auto()
    SEARCH_RESULTS = auto()
    PLAIN_TEXT = auto()
    MIXED = auto()
    UNKNOWN = auto()
    EMPTY = auto()


class DetectionResult(BaseModel):
    """Content-free evidence and an uncalibrated heuristic score."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content_type: ContentType
    confidence: float = Field(ge=0, le=1)
    language: str | None = None
    method: str
    evidence: tuple[str, ...]
    alternatives: tuple[ContentType, ...] = ()
    truncated: bool = False
