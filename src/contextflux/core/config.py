"""Operator-only credentials, deployment catalog and request limits."""

import re
from typing import Literal, Self

import httpx
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from contextflux.core.schemas import RoutingMode
from contextflux.routing.registry import ModelMetadata, ModelRegistry

CHAT_URL = "https://api.openai.com/v1/chat/completions"
RESPONSES_URL = "https://api.openai.com/v1/responses"
MODEL_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}$"
MIN_REQUEST_BYTES = 256
MAX_REQUEST_BYTES = 4 * 1024 * 1024


class Settings(BaseSettings):
    """No provider or authenticated API is enabled by default."""

    model_config = SettingsConfigDict(
        env_prefix="CONTEXTFLUX_",
        env_ignore_empty=True,
        hide_input_in_errors=True,
        allow_inf_nan=False,
    )
    routing_mode: RoutingMode = RoutingMode.STRICT
    gateway_keys: dict[str, SecretStr] = Field(default_factory=dict, repr=False, exclude=True)
    models: list[ModelMetadata] = Field(default_factory=list)
    openai_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    anthropic_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    gemini_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    anthropic_url: str = "https://api.anthropic.com/v1/messages"
    gemini_url: str = "https://generativelanguage.googleapis.com/v1beta/models"
    openai_url: str = CHAT_URL
    openai_responses_url: str = RESPONSES_URL
    responses_optimize: bool = True
    responses_log_runs: bool = False
    tokenizer_policy: Literal["strict", "conservative-estimate"] = "strict"
    proxy_min_savings_tokens: int = Field(default=32, ge=2, le=1000000)
    proxy_min_savings_bytes: int = Field(default=128, ge=1, le=4194304)
    proxy_max_disagreement: float = Field(default=0.2, ge=0, le=0.5)
    max_request_bytes: int = Field(default=1048576, ge=MIN_REQUEST_BYTES, le=MAX_REQUEST_BYTES)
    max_response_bytes: int = Field(default=4194304, ge=256, le=16777216)
    max_concurrency: int = Field(default=16, ge=1, le=512)
    timeout_seconds: float = Field(default=60, gt=0, le=600)
    max_retrieval_rounds: int = Field(default=2, ge=0, le=5)
    max_retrieval_tokens: int = Field(default=32768, gt=0)
    retrieval_seconds: float = Field(default=15, gt=0, le=120)

    @field_validator("openai_url", "openai_responses_url", "anthropic_url", "gemini_url")
    @classmethod
    def trusted_endpoint(cls, value: str) -> str:
        try:
            url = httpx.URL(value)
        except httpx.InvalidURL:
            raise ValueError("Invalid provider URL") from None
        if (
            not url.host
            or url.userinfo
            or "?" in value
            or "#" in value
            or "\\" in value
            or not (
                url.scheme == "https"
                or (url.scheme == "http" and url.host in {"localhost", "127.0.0.1", "::1"})
            )
        ):
            raise ValueError("Provider URL requires HTTPS or loopback HTTP, no credentials")
        return str(url)

    @property
    def responses_enabled(self) -> bool:
        """A key for a custom chat service must not silently go to the OpenAI default."""
        return self.openai_url == CHAT_URL or "openai_responses_url" in self.model_fields_set

    @property
    def chat_enabled(self) -> bool:
        return self.openai_responses_url == RESPONSES_URL or "openai_url" in self.model_fields_set

    @model_validator(mode="after")
    def check_configuration(self) -> Self:
        ModelRegistry(self.models)
        for m in self.models:
            if (
                not re.fullmatch(MODEL_PATTERN, m.model_id)
                or m.provider not in {"openai", "anthropic", "gemini"}
                or (m.provider == "gemini" and ":" in m.model_id)
            ):
                raise ValueError("Invalid model registration")
        secrets = set()
        for tenant, key in self.gateway_keys.items():
            value = key.get_secret_value()
            if (
                not re.fullmatch(r"[\w.-]{1,128}", tenant)
                or not re.fullmatch(r"[!-~]{16,256}", value)
                or value in secrets
            ):
                raise ValueError("Invalid or repeated gateway credential")
            secrets.add(value)
        for credential in [self.openai_api_key, self.anthropic_api_key, self.gemini_api_key]:
            if credential is not None and (
                credential.get_secret_value() in secrets
                or not re.fullmatch(r"[!-~]+", credential.get_secret_value())
            ):
                raise ValueError("Invalid or shared upstream credential")
        return self
