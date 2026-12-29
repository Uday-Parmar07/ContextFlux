"""Check local release archive contents and metadata without importing the package."""

import re
import sys
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
VERSION = PROJECT["version"]
DIST = f"contextflux-{VERSION}"
PRIVATE = re.compile(
    rb"/(?:Users|home)/[^/\s]+/|/private/var/folders/[a-z0-9]+/|[A-Za-z]:\\Users\\"
    rb"|-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:sk-|ghp_|github_pat_)[a-zA-Z0-9_-]{20,}"
    rb"|AKIA[A-Z0-9]{16}|eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
    rb"|https?://[^/\s:@]+:[^/\s@]+@"
)


def check(name: str, data: bytes, seen: set[str]) -> None:
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or ".." in path.parts
        or str(path) != name
        or name in seen
        or "\\" in name
        or any(part.startswith(".") for part in path.parts)
        or b"\x00" in data
        or PRIVATE.search(data)
    ):
        raise ValueError("Unsafe archive entry or possible private data. Inspect locally.")
    seen.add(name)


def verify(directory: Path) -> None:
    (wheel,) = directory.glob("*.whl")
    (source,) = directory.glob("*.tar.gz")
    if source.name != DIST + ".tar.gz" or wheel.name != DIST + "-py3-none-any.whl":
        raise ValueError("Unexpected artifacts or version")
    runtime = {
        p.relative_to(ROOT / "src").as_posix() for p in (ROOT / "src/contextflux").rglob("*.py")
    }
    info = DIST + ".dist-info/"
    allowed = runtime | {
        info + name
        for name in (
            "METADATA",
            "WHEEL",
            "RECORD",
            "entry_points.txt",
            "top_level.txt",
            "licenses/LICENSE",
        )
    }
    seen = set()
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.infolist():
            if member.external_attr >> 28 == 10:
                raise ValueError("Unexpected symlink")
            check(member.filename, archive.read(member), seen)
        if seen - allowed or not runtime <= seen:
            raise ValueError("Unexpected wheel contents")
        if archive.read(info + "licenses/LICENSE") != (ROOT / "LICENSE").read_bytes():
            raise ValueError("License mismatch")
        if b"contextflux = contextflux.cli:main" not in archive.read(info + "entry_points.txt"):
            raise ValueError("Missing entry point")
        meta = BytesParser().parsebytes(archive.read(info + "METADATA"))
        if (meta["Name"], meta["Version"], meta["License-Expression"]) != (
            "contextflux",
            VERSION,
            "MIT",
        ):
            raise ValueError("Metadata mismatch")
        for name in runtime:
            if archive.read(name) != (ROOT / "src" / name).read_bytes():
                raise ValueError("Wheel differs from source")
    source_files = {"src/" + name for name in runtime}
    allowed = source_files | {
        "README.md",
        "CHANGELOG.md",
        "LICENSE",
        "MANIFEST.in",
        "pyproject.toml",
        "setup.cfg",
        "PKG-INFO",
        "scripts/check_dist.py",
    }
    allowed |= {
        "src/contextflux.egg-info/" + name
        for name in (
            "PKG-INFO",
            "SOURCES.txt",
            "dependency_links.txt",
            "requires.txt",
            "entry_points.txt",
            "top_level.txt",
        )
    }
    for folder, suffix in (
        ("docs", "md"),
        ("tests", "py"),
        ("examples", "py"),
        ("benchmarks", "py"),
    ):
        allowed.update(
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / folder).rglob("*." + suffix)
            if "results" not in p.relative_to(ROOT).parts
        )
    seen.clear()
    with tarfile.open(source) as archive:
        for member in archive:
            if member.isdir():
                continue
            if not member.isfile() or not member.name.startswith(DIST + "/"):
                raise ValueError("Unsafe source archive entry")
            check(member.name.removeprefix(DIST + "/"), archive.extractfile(member).read(), seen)
    if seen - allowed or not source_files | {"LICENSE", "README.md", "pyproject.toml"} <= seen:
        raise ValueError("Unexpected source archive contents")
    print(f"Checked {DIST} with {len(runtime)} runtime modules and {len(seen)} source files")


if __name__ == "__main__":
    verify(Path(sys.argv[1] if len(sys.argv) > 1 else "dist"))
