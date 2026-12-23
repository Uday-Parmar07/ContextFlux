"""Operator boundary checks for provider endpoints and authentication secrets."""

import secrets

import httpx
import pytest
from pydantic import ValidationError

from contextflux.core.config import Settings


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/hosts",
        "http://remote.example",
        "https://user@example.com/",
        str(httpx.URL("https://example.com").copy_with(username="user", password="pass")),
        "https://example.com/?api_key=private",
        "https://example.com/#fragment",
        "//example.com",
        "http://127.0.0.1.example.com",
    ],
)
def test_reject_unsafe_urls(url):
    with pytest.raises(ValidationError):
        Settings(openai_url=url)


def test_credential_separation():
    key = secrets.token_hex(24)
    with pytest.raises(ValidationError):
        Settings(gateway_keys={"a": key, "b": key})
    with pytest.raises(ValidationError):
        Settings(gateway_keys={"a": key}, openai_api_key=key)
    c = Settings(gateway_keys={"a": key}, openai_url="http://127.0.0.1:9000/v1/chat/completions")
    assert key not in c.model_dump_json() + repr(c)
