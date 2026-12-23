"""User-only Codex wrapper preferences. Never load project files or store credentials."""

import json
import os
import stat
import tempfile
import tomllib
from pathlib import Path

CHOICES = {
    "auth": ("auto", "subscription"),
    "routing-mode": ("strict", "shadow"),
    "tokenizer-policy": ("strict", "conservative-estimate"),
    "session-summary": ("off", "on"),
    "stats": ("off", "on"),
}
DEFAULTS = {name: values[0] for name, values in CHOICES.items()}


class PreferenceError(Exception):
    """Only fixed, content-free messages may reach the terminal."""


def location() -> Path:
    return Path.home() / ".contextflux" / "config.toml"


def load() -> dict[str, str]:
    path = location()
    try:
        if path.parent.is_symlink() or (
            path.parent.exists()
            and os.name == "posix"
            and (path.parent.stat().st_uid != os.getuid() or path.parent.stat().st_mode & 0o022)
        ):
            raise ValueError
        try:
            meta = path.lstat()
        except FileNotFoundError:
            return {}
        if (
            not stat.S_ISREG(meta.st_mode)
            or meta.st_size > 4096
            or (os.name == "posix" and (meta.st_uid != os.getuid() or meta.st_mode & 0o022))
        ):
            raise ValueError
        with path.open("rb") as stream:
            data = tomllib.loads(stream.read(4097).decode())
        if any(value not in CHOICES.get(key, ()) for key, value in data.items()):
            raise ValueError
        return data
    except (OSError, ValueError, RecursionError):
        raise PreferenceError(
            "Invalid or unsafe ~/.contextflux/config.toml. Check allowed settings, "
            "ownership and permissions, or move the file aside."
        ) from None


def update(key: str, value: str | None) -> None:
    if key not in CHOICES or (value is not None and value not in CHOICES[key]):
        allowed = ", ".join(CHOICES.get(key, ()))
        raise PreferenceError(f"Invalid preference. Allowed values include {allowed}.")
    data = load()
    if value is None:
        data.pop(key, None)
    else:
        data[key] = value
    path = location()
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete_on_close=False) as tmp:
            for name in sorted(data):
                tmp.write(f"{name} = {json.dumps(data[name])}\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
    except OSError:
        raise PreferenceError("Could not save preferences in ~/.contextflux.") from None


def effective() -> dict[str, str]:
    result = DEFAULTS | load()
    for key in ("routing-mode", "tokenizer-policy", "stats", "session-summary"):
        value = os.getenv("CONTEXTFLUX_" + key.replace("-", "_").upper())
        if not value:
            continue
        if key in ("session-summary", "stats"):
            result[key] = "on" if value == "1" else "off"
        else:
            if value not in CHOICES[key] and not (
                key == "routing-mode" and value in ("balanced", "economy")
            ):
                raise PreferenceError(f"Invalid environment setting for {key}.")
            result[key] = value
    return result
