"""Foreground Claude Code integration. Native login material stays with Claude Code."""

import json
import os
import re
import shutil
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from contextflux.integrations import SESSION_HEADER, child_environment

# This is a mode marker, not a credential. Both modes require the random session header.
API_MARKER = "contextflux-local-api"
API_ORIGIN = "https://api.anthropic.com"
MESSAGES_URL = API_ORIGIN + "/v1/messages"
_MANAGED = (
    Path("/Library/Application Support/ClaudeCode")
    if sys.platform == "darwin"
    else Path("/etc/claude-code")
)
_CONFLICTS = {
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_CUSTOM_HEADERS",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_PROFILE",
    "ANTHROPIC_CONFIG_DIR",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST",
    "CLAUDE_GATEWAY_KEY_EXCHANGES",
    "CLAUDE_CODE_REMOTE",
    "CLAUDE_CODE_REMOTE_SESSION_ID",
    "CLAUDE_CODE_BARE",
    "CLAUDE_CODE_SIMPLE",
    "CLAUDE_CODE_SESSION_ACCESS_TOKEN",
    "CLAUDE_CODE_SESSION_ACCESS_TOKEN_FILE",
    "CLAUDE_CODE_API_KEY_HELPER",
    "CLAUDE_CODE_API_KEY",
    "CLAUDE_CODE_AUTH_TOKEN",
}
_FORBIDDEN_SETTINGS = {
    "apiKeyHelper",
    "customHeadersHelper",
    "forceLoginGatewayUrl",
    "forceLoginMethod",
    "inferenceIdpOidc",
    "policyHelper",
    "fallbackModel",
}
_UNSUPPORTED = {
    "--settings",
    "--setting-sources",
    "--bare",
    "--bg",
    "--background",
    "-b",
    "--remote",
    "--cloud",
    "--provider",
    "--profile",
    "--base-url",
    "--remote-control",
    "--rc",
    "--teleport",
    "--environment",
    "--tmux",
    "--worktree",
    "-w",
    "--fallback-model",
    "--debug",
    "--debug-file",
    "-d",
    "--sdk-url",
    "--print-system-prompt",
    "--init",
    "--init-only",
    "--maintenance",
}
_COMMANDS = {
    "agents",
    "attach",
    "auth",
    "auto-mode",
    "doctor",
    "gateway",
    "import",
    "install",
    "logs",
    "mcp",
    "plugin",
    "plugins",
    "purge",
    "respawn",
    "rm",
    "setup-token",
    "stop",
    "kill",
    "ultrareview",
    "update",
    "upgrade",
    "remote-control",
    "daemon",
    "accept-program",
}


class ClaudeError(ValueError):
    """A fixed message safe for terminal diagnostics."""


def _conflicts(name: str) -> bool:
    key = name.upper()
    if key.startswith("CLAUDE_CODE_USE_"):
        return key != "CLAUDE_CODE_USE_POWERSHELL_TOOL"
    if key.startswith("ANTHROPIC_") and key != "ANTHROPIC_API_KEY":
        return key in _CONFLICTS or key.endswith(("_BASE_URL", "_API_KEY", "_AUTH_TOKEN"))
    return (
        key in _CONFLICTS
        or key.startswith("CLAUDE_CODE_OAUTH_")
        or (key.startswith("CLAUDE_CODE_SKIP_") and key.endswith("_AUTH"))
    )


def _environment() -> dict[str, str]:
    # Keep user model choices and capability flags. No upstream key goes to the child.
    env = {k: v for k, v in child_environment().items() if not _conflicts(k)}
    for key, value in os.environ.items():
        if key.startswith(("ANTHROPIC_DEFAULT_", "ANTHROPIC_CUSTOM_MODEL_OPTION")) or key in {
            "ANTHROPIC_MODEL",
            "ANTHROPIC_SMALL_FAST_MODEL",
            "ANTHROPIC_BETAS",
        }:
            env[key] = value
    return env


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _exists(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _check_settings(path: Path, scope: str) -> None:
    if not _exists(path):
        return
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError
    with path.open("rb") as source:
        raw = source.read(1048577)
    if len(raw) > 1048576:
        raise ValueError
    data = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(data, dict) or not isinstance(env := data.get("env", {}), dict):
        raise ValueError
    if "ANTHROPIC_BASE_URL" in env:
        raise ClaudeError(
            f"Claude {scope} settings override ANTHROPIC_BASE_URL. "
            "Use a trusted directory without gateway overrides."
        )
    if _FORBIDDEN_SETTINGS.intersection(data) or any(
        _conflicts(k)
        or k.upper()
        in {
            "ANTHROPIC_API_KEY",
            "CLAUDE_CONFIG_DIR",
            "NO_PROXY",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
        }
        for k in env
    ):
        raise ClaudeError("Conflicting Claude settings. Check provider, auth and proxy overrides.")


def check_configuration() -> None:
    """Settings env outranks shell exports. Never suppress or override managed settings."""
    if any(_conflicts(k) and v for k, v in os.environ.items()):
        raise ClaudeError("Conflicting Claude environment. Check gateway, auth and cloud settings.")
    try:
        home = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude").expanduser()
        managed = [
            _MANAGED / "managed-settings.json",
            _MANAGED / "managed-settings.d",
            home / "remote-settings.json",
        ]
        if sys.platform == "darwin":
            from pwd import getpwuid

            prefs = Path("/Library/Managed Preferences")
            for folder in (prefs, prefs / getpwuid(os.getuid()).pw_name):
                managed.append(folder / "com.anthropic.claudecode.plist")
        if not home.is_absolute() or any(_exists(path) for path in managed):
            raise ClaudeError("Cannot verify unmanaged Claude settings. Check with your admin.")
        _check_settings(home / "settings.json", "user")
        cwd = Path.cwd()
        for root in (cwd, *cwd.parents):
            for name in ("settings.json", "settings.local.json"):
                _check_settings(root / ".claude" / name, "project")
            if _exists(root / ".git"):
                break
    except ClaudeError:
        raise
    except (OSError, ValueError, RuntimeError, KeyError):
        raise ClaudeError(
            "Cannot safely verify Claude settings. Check permissions and JSON."
        ) from None


def validate_arguments(arguments: list[str]) -> None:
    for arg in arguments:
        if arg == "--":
            break
        option = arg.split("=", 1)[0]
        if (
            option in _UNSUPPORTED
            or arg in _COMMANDS
            or option.startswith(("--remote-", "--debug-"))
            or re.match(r"^-[^-]*[bdw]", option)
        ):
            raise ClaudeError("Use foreground Claude only, without settings or routing overrides.")


@dataclass(frozen=True)
class Claude:
    executable: str
    version: str
    subscription: bool = True
    diagnostics: bool = False
    wire_api = "messages"

    @classmethod
    def discover(cls) -> "Claude":
        path = shutil.which("claude")
        if not path:
            raise FileNotFoundError
        result = subprocess.run(
            [path, "--version"],
            env=_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=True,
        )
        match = re.fullmatch(rb"(2\.1\.(\d{1,5}))(?: \(Claude Code\))?", result.stdout.strip())
        if not match or int(match[2]) < 268:
            raise ClaudeError("Expected Claude Code 2.1.268 or later in the 2.1 series.")
        return cls(path, match[1].decode())

    def login_status(self) -> str:
        try:
            result = subprocess.run(
                [self.executable, "auth", "status", "--json"],
                env=_environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
            if len(result.stdout) > 65536:
                return "unknown"
            status = json.loads(result.stdout, object_pairs_hook=_unique)
            if isinstance(status, dict):
                if status.get("loggedIn") is False and result.returncode == 1:
                    return "logged out"
                if result.returncode == 0 and status.get("loggedIn") is True:
                    if status.get("apiProvider", "firstParty") != "firstParty":
                        return "unsupported"
                    if status.get("subscriptionType") in ("team", "enterprise"):
                        return "unsupported"
                    if status.get("authMethod") == "claude.ai":
                        return "subscription"
                    if status.get("authMethod") == "api_key":
                        return "api-key"
                    return "unsupported"
        except (ValueError, RecursionError, OSError, subprocess.SubprocessError):
            pass
        return "unknown"

    def launch(
        self, base_url: str, token: str, arguments: list[str]
    ) -> tuple[list[str], dict[str, str]]:
        validate_arguments(arguments)
        check_configuration()
        if not re.fullmatch(r"http://127\.0\.0\.1:\d{1,5}/v1", base_url) or not re.fullmatch(
            r"[A-Za-z0-9_-]{16,256}", token
        ):
            raise ClaudeError("Invalid Claude loopback configuration.")
        env = _environment()
        env["ANTHROPIC_BASE_URL"] = base_url.removesuffix("/v1")
        env["ANTHROPIC_CUSTOM_HEADERS"] = f"{SESSION_HEADER}: {token}"
        if not self.subscription:
            env["ANTHROPIC_AUTH_TOKEN"] = API_MARKER
        return [self.executable, *arguments], env
