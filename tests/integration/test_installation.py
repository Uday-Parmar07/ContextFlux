"""Build from clean sources and exercise the generated console script in a new venv."""

import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

import pytest


def test_clean_wheel_installation(tmp_path):
    pytest.importorskip("setuptools", minversion="77")
    root = Path(__file__).resolve().parents[2]
    for name in ("README.md", "pyproject.toml", "LICENSE"):
        shutil.copy(root / name, tmp_path)
    shutil.copytree(
        root / "src" / "contextflux",
        tmp_path / "src" / "contextflux",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "PIP_", "CONTEXTFLUX_"))
    }
    env.update(PIP_NO_INDEX="1", PIP_NO_CACHE_DIR="1", PIP_DISABLE_PIP_VERSION_CHECK="1")

    def run(*cmd):
        return subprocess.run(
            cmd, cwd=tmp_path, env=env, capture_output=True, check=True, timeout=60, text=True
        ).stdout

    run(sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", ".")
    wheel = next(tmp_path.glob("contextflux-*.whl"))
    destination = tmp_path / "fresh"
    venv.create(destination, with_pip=True)
    binary = destination / ("Scripts" if os.name == "nt" else "bin")
    python = binary / "python"
    executable = binary / "contextflux"
    # With a local dependency wheelhouse, also verify runtime imports without network access.
    deps = os.getenv("CONTEXTFLUX_TEST_WHEELHOUSE")
    args = ["--find-links", deps] if deps else ["--no-deps"]
    run(python, "-m", "pip", "install", *args, wheel)
    assert run(executable, "--version").startswith("contextflux ")
    assert "wrap" in run(executable, "--help")
    assert "--run-subscription" in run(executable, "evaluate", "--help")
    if deps:
        run(python, "-m", "pip", "check")
        run(
            python,
            "-I",
            "-c",
            "import contextflux.proxy, contextflux.providers.responses, tiktoken",
        )
