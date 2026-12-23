"""Native CLI adapters and their process-scoped launch contract."""

from typing import Protocol


class Integration(Protocol):
    """Build a native argument vector and private child environment."""

    @property
    def subscription(self) -> bool: ...

    @property
    def diagnostics(self) -> bool: ...

    def launch(
        self, base_url: str, token: str, arguments: list[str]
    ) -> tuple[list[str], dict[str, str]]: ...
