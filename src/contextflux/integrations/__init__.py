"""Native CLI adapters and their process-scoped launch contract."""

import os
from typing import Protocol

SESSION_HEADER = "x-contextflux-session"


class Integration(Protocol):
    """Build a native argument vector and private child environment."""

    @property
    def wire_api(self) -> str: ...

    @property
    def subscription(self) -> bool: ...

    @property
    def diagnostics(self) -> bool: ...

    def launch(
        self, base_url: str, token: str, arguments: list[str]
    ) -> tuple[list[str], dict[str, str]]: ...


def child_environment() -> dict[str, str]:
    """Keep the operator's credentials on the upstream side of the proxy."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(
            ("CONTEXTFLUX_", "OPENAI_", "ANTHROPIC_", "GEMINI_", "HEADROOM_")
        )
        and key.upper()
        not in {"CODEX_API_KEY", "GOOGLE_API_KEY", "CHATGPT_ACCESS_TOKEN", "GATEWAY_TOKEN"}
    }
    for key in ("NO_PROXY", "no_proxy"):
        env[key] = ",".join(filter(None, [env.get(key), "127.0.0.1", "localhost"]))
    return env
