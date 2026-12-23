"""Opaque random references and a separate digest of exact UTF-8 payload bytes."""

import re
import secrets
from hashlib import sha256
from typing import Annotated

from pydantic import Field

_PREFIX = "ccr:v1:"
_PATTERN = r"^ccr:v1:[0-9a-f]{64}$"
Reference = Annotated[str, Field(strict=True, pattern=_PATTERN, min_length=71, max_length=71)]
PayloadHash = Annotated[str, Field(strict=True, pattern=r"^[0-9a-f]{64}$", max_length=64)]


def new_reference() -> Reference:
    """Generate a fresh 256-bit identifier without encoding content or identity."""
    return _PREFIX + secrets.token_hex(32)


def valid_reference(value: object) -> bool:
    """Accept exactly one v1 identifier. Never extract references from prose."""
    return type(value) is str and len(value) == 71 and re.fullmatch(_PATTERN, value) is not None


def payload_hash(data: bytes) -> PayloadHash:
    """Detect corruption independently of reference generation or authorization."""
    return sha256(data).hexdigest()
