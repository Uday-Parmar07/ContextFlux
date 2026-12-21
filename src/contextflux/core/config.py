"""Declare environment-backed defaults for the future optimization pipeline."""

from pydantic_settings import BaseSettings, SettingsConfigDict

from contextflux.core.schemas import RoutingMode


class Settings(BaseSettings):
    """Load policy defaults on demand without requiring credentials."""

    model_config = SettingsConfigDict(env_prefix="CONTEXTFLUX_", hide_input_in_errors=True)

    routing_mode: RoutingMode = RoutingMode.STRICT
