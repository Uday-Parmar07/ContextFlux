"""Process-only Codex custom provider configuration. Never read Codex auth files."""

import os
import re
import secrets
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Literal

SESSION = "CONTEXTFLUX_SESSION_TOKEN"
SESSION_HEADER = "x-contextflux-session"
SUBSCRIPTION_VERSION = "0.168.0"
Login = Literal["subscription", "api-key", "logged out", "unknown"]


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


@dataclass(frozen=True)
class Codex:
    executable: str
    version: str
    no_daemon: bool
    subscription: bool = False
    diagnostics: bool = False

    @classmethod
    def discover(cls) -> "Codex":
        path = shutil.which("codex")
        if path is None:
            raise FileNotFoundError("Codex CLI is missing from PATH")

        def probe(option: str) -> str:
            result = subprocess.run(
                [path, option],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=child_environment(),
                timeout=5,
                check=True,
            )
            return result.stdout.decode(errors="replace")

        version = re.search(r"\b\d{1,5}\.\d{1,5}\.\d{1,5}(?:[-+][\w.-]+)?", probe("--version"))
        help_text = probe("--help")
        if not version or "--config" not in help_text:
            raise ValueError("Codex does not advertise custom configuration support")
        return cls(path, version[0], "--no-daemon" in help_text)

    @property
    def compatible(self) -> bool:
        return self.no_daemon and self.version == SUBSCRIPTION_VERSION

    def login_status(self) -> Login:
        """Classify native status locally. The output can include a masked key."""
        try:
            result = subprocess.run(
                [self.executable, "login", "status"],
                env=child_environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return "unknown"
        lines = [line.strip() for line in result.stdout.splitlines()]
        chat = b"Logged in using ChatGPT" in lines
        key = any(
            line.startswith((b"API key configured - ", b"Logged in using an API key"))
            for line in lines
        )
        if b"Not logged in" in lines:
            return "logged out" if result.returncode == 1 and not (chat or key) else "unknown"
        if result.returncode or chat == key:
            return "unknown"
        return "subscription" if chat else "api-key"

    def launch(
        self, base_url: str, token: str, arguments: list[str]
    ) -> tuple[list[str], dict[str, str]]:
        if not re.fullmatch(r"http://127\.0\.0\.1:\d{1,5}/v1", base_url):
            raise ValueError("Expected a loopback provider")
        validate_arguments(arguments)
        if self.subscription and not self.compatible:
            raise ValueError("Unsupported Codex subscription transport")
        # A fresh ID prevents merging with an existing provider definition.
        name = "contextflux_" + secrets.token_hex(8)
        auth = (
            f'requires_openai_auth=true,env_http_headers={{"{SESSION_HEADER}"="{SESSION}"}},'
            f'http_headers={{version="{SUBSCRIPTION_VERSION}"}}'
            if self.subscription
            else f'requires_openai_auth=false,env_key="{SESSION}"'
        )
        if self.diagnostics:
            auth += ",request_max_retries=0,stream_max_retries=0"
        provider = (
            f'model_providers.{name}={{name="ContextFlux",base_url="{base_url}",'
            f'wire_api="responses",{auth},supports_websockets=false}}'
        )
        argv = [self.executable]
        flags = arguments[: arguments.index("--")] if "--" in arguments else arguments
        if self.no_daemon and "--no-daemon" not in flags:
            argv.append("--no-daemon")
        for override in (
            provider,
            f'model_provider="{name}"',
            "features.enable_request_compression=false",
        ):
            argv.extend(["-c", override])
        if self.subscription:
            # Shadow a persisted built-in destination too. A client that skips
            # the custom provider's session header must fail locally.
            argv.extend(["-c", f'openai_base_url="{base_url}"'])
        return [*argv, *arguments], child_environment() | {SESSION: token}


@dataclass(frozen=True, slots=True)
class IndependentExec:
    prompt: str = field(repr=False)
    model: str | None = field(repr=False)
    effort: str | None = None


def independent_exec(arguments: list[str]) -> IndependentExec | None:
    """Recognize a narrow, unambiguous subset of fresh Codex exec invocations."""
    if arguments[:1] != ["exec"]:
        return None
    ephemeral = False
    flags = {"--json", "--skip-git-repo-check", "--strict-config"}
    aliases = {"-m": "--model", "-s": "--sandbox", "-C": "--cd", "-c": "--config"}
    values = {}
    i = 1
    while i < len(arguments) - 1:
        arg, sep, value = arguments[i].partition("=")
        arg = aliases.get(arg, arg)
        if arg in values:
            return None
        values[arg] = None
        if arg == "--":
            if sep:
                return None
            i += 1
            break
        if arg == "--ephemeral" and not sep:
            ephemeral = True
        elif arg in ("--model", "--sandbox", "--cd", "--color", "--config"):
            if not sep:
                i += 1
                value = arguments[i]
            if not value.strip() or value.startswith("-"):
                return None
            if arg == "--sandbox" and value not in (
                "read-only",
                "workspace-write",
                "danger-full-access",
            ):
                return None
            if arg == "--color" and value not in ("auto", "always", "never"):
                return None
            if arg == "--config":
                from contextflux.routing.complexity import EFFORTS

                match = re.fullmatch(r'model_reasoning_effort="([a-z]+)"', value)
                if not match or match[1] not in EFFORTS:
                    return None
                value = match[1]
            values[arg] = value
        elif arg not in flags or sep:
            return None
        i += 1
    prompt = arguments[-1]
    if (
        ephemeral
        and i == len(arguments) - 1
        and bool(prompt.strip())
        and not prompt.startswith("-")
        and prompt not in {"resume", "fork", "review", "help"}
    ):
        return IndependentExec(prompt, values.get("--model"), values.get("--config"))
    return None


def validate_arguments(arguments: list[str]) -> None:
    """Reject explicit competing destinations instead of starting an unproxied session."""
    for index, arg in enumerate(arguments):
        if arg == "--":
            break
        if arg.split("=", 1)[0] in {
            "--remote",
            "--local-provider",
            "--oss",
            "--remote-auth-token-env",
        }:
            raise ValueError("Conflicting Codex provider or remote option")
        if arg == "--enable=enable_request_compression" or (
            arg == "--enable" and arguments[index + 1 : index + 2] == ["enable_request_compression"]
        ):
            raise ValueError("Unsupported request encoding")
        if arg in ("--config", "-c"):
            setting = arguments[index + 1] if index + 1 < len(arguments) else ""
        elif arg.startswith("--config="):
            setting = arg.removeprefix("--config=")
        elif arg.startswith("-c"):
            setting = arg[2:].lstrip("=")
        else:
            continue
        key = re.sub(r"""[\s'"]""", "", setting.split("=", 1)[0])
        if key.split(".")[0] in {
            "model_provider",
            "model_providers",
            "openai_base_url",
            "chatgpt_base_url",
            "forced_login_method",
            "cli_auth_credentials_store",
            "forced_chatgpt_workspace_id",
        } or key in {"features", "features.enable_request_compression"}:
            raise ValueError("Conflicting Codex configuration override")
