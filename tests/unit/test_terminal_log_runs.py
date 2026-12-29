"""Exact terminal recovery and safe abstention without provider access."""

import pytest
from benchmarks.terminal_log_runs import BUILD, BUILD_EVIDENCE, TEST_EVIDENCE, TESTS

from contextflux.compressors.terminal_log_runs import (
    MARKER,
    expand_terminal_log_runs,
    fold_terminal_log_runs,
)


@pytest.mark.parametrize("original, evidence", [(BUILD, BUILD_EVIDENCE), (TESTS, TEST_EVIDENCE)])
def test_exact_recovery_and_visible_diagnostic_evidence(original, evidence):
    for text in (original, original.rstrip("\n").replace("\n", "\r\n")):
        folded = fold_terminal_log_runs(text)
        assert folded is not None and MARKER in folded
        assert expand_terminal_log_runs(folded).encode() == text.encode()
        positions = [folded.index(fragment) for fragment in evidence]
        assert positions == sorted(positions)
        assert len(folded.encode()) < len(text.encode()) / 2


@pytest.mark.parametrize(
    "text",
    [
        "2026-03-01T12:00:04Z INFO: artifact=job-551\n" * 30,
        "WARNING: Compiling build.main v1.2.3\n" * 30,
        'Traceback (most recent call last):\n    File "build.py", line 4\n' * 30,
        "Compiling build.main v1.2.3\nBuilding separator.o\n" * 30,
        "Compiling build.main v1.2.3\nCompiling build.main v2.0.0\n" * 30,
        "unknown banner\n" + BUILD,
        BUILD.replace("Compiling", "\x1b[31mCompiling"),
        BUILD + MARKER,
    ],
)
def test_no_safe_exact_runs(text):
    assert fold_terminal_log_runs(text) is None


@pytest.mark.parametrize(
    "packed",
    [
        MARKER + " previous line repeated 3 more times]\n",
        "Compiling target\n" + MARKER + " previous line repeated 9999 more times]\n",
        "Compiling target\n" + (MARKER + " previous line repeated 3 more times]\n") * 2,
        ("Compiling " + "x" * 100 + "\n") + MARKER + " previous line repeated 800 more times]\n",
        "Compiling target\n" * 4097,
        "Compiling " + "x" * 8193 + "\n",
    ],
)
def test_invalid_run_expansion_is_bounded(packed):
    with pytest.raises(ValueError):
        expand_terminal_log_runs(packed)


def test_recovery_at_the_line_and_byte_limits():
    original = "Compiling lar.g\n" * 4096
    assert len(original.encode()) == 65_536
    folded = fold_terminal_log_runs(original)
    assert folded is not None and expand_terminal_log_runs(folded) == original
    assert fold_terminal_log_runs(original + "\n") is None
