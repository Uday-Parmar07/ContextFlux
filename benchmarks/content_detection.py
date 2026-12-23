"""Offline content detection benchmark with manually labeled synthetic examples."""

import json
import platform
from collections import Counter
from statistics import median, quantiles
from time import perf_counter_ns

from contextflux.core.detector import ContentType, detect_content

# Labels describe the intended source, including terse examples without hints.
# Keep the benchmark separate from the regression suite and preserve misses.
FIXTURES = {
    ContentType.JSON_OBJECT: [
        '{"status":"WARNING","id":5}',
        '{"snippet":"class A: pass","values":[{},{}]}',
        '{\n  "items": []\n}',
    ],
    ContentType.JSON_ARRAY: ['[{"a":"b"}]', "[1,true,null]", '["<p>text</p>","🔥"]'],
    ContentType.LOGS: [
        "2026-01-04T10:05:07.100Z WARN cache miss",
        "09:41:00 ready\n09:42:00 listening",
        "DEBUG: setup\nINFO: ready",
        'Traceback (most recent call last):\n  File "job.py", line 8\nRuntimeError: offline',
        "TypeError: bad value\n    at parse (parser.js:41:3)",
    ],
    ContentType.SOURCE_CODE: [
        "class Queue:\n    def pop(self):\n        return 3",
        "# parse payload\nimport json\nx = json.loads('{}')",
        "export function twice(v) { return 2 * v; }",
        "const id: number = 99;",
        "fn load() -> bool { true }",
        "package demo\nfunc count() int { return 3 }",
    ],
    ContentType.CSV: [
        'station,temp\n"Oslo, NO",2\nRiga,5',
        "item,qty\npens,4",
        "a,b,c\n1,2,3\n4,5,6",
    ],
    ContentType.TSV: ["a\tb\tc\n1\t2\t3\nx\ty\tz", "city\tcountry\nParis\tFR\nLima\tPE"],
    ContentType.HTML: [
        "<!doctype html><html><body><h2>Report</h2></body></html>",
        "<article><p>Update</p></article>",
        "<div>Plain words</div>",
    ],
    ContentType.MARKDOWN: [
        "# Notes\n\nA short paragraph.",
        "* left\n* right",
        "key | value\n--- | ---\nx | y",
        '~~~json\n[{"x":1}]\n~~~',
        "Release notes\n=============",
    ],
    ContentType.GIT_DIFF: [
        "diff --git a/doc b/doc\n@@ -5,2 +5,2 @@\n-old\n+new",
        "--- a/demo\n+++ b/demo\n@@ -0,0 +1 @@\n+hello",
    ],
    ContentType.SEARCH_RESULTS: [
        "pkg/lib.py:14:class Mode:\npkg/app.py:3:import lib",
        "report.md:3:7:summary",
        "app/test.js:31:ERROR unexpected input",
    ],
    ContentType.PLAIN_TEXT: [
        "Empty braces {} belong in the documentation.",
        "The word ERROR in this message is intentional.",
        "Nice day, isn't it?\nYes, we can walk.\nLater, we can read.",
        "red and blue",
        "The volume must be < 10 and > 1.",
        "एक छोटी सी कहानी।",
        "For more, see https://example.org:8080/index.",
        "Alice, Bob\nCharlie, Dana\nEve, Frank",
    ],
    ContentType.MIXED: [
        '{"n": 5}\n\nERROR: task failed\nINFO: retry',
        "id\tqty\nA\t3\nB\t2\n\nsrc/main.go:4:ok\nsrc/app.go:8:ok",
        "<div>results</div>\n\n[false, true]",
    ],
    ContentType.UNKNOWN: ['{"date":', "[1,,2]", "\x00\x01", "@@@+++???"],
    ContentType.EMPTY: ["", " \n\t", "\u2002"],
}


def classification() -> dict[str, object]:
    """Count every example once. Matrix rows are actual and columns are predicted."""
    matrix: dict[ContentType, Counter[ContentType]] = {}
    for label, texts in FIXTURES.items():
        matrix[label] = Counter(detect_content(text).content_type for text in texts)
    total = sum(row.total() for row in matrix.values())
    correct = sum(matrix[label][label] for label in ContentType)
    return {
        "fixtures": total,
        "correct": correct,
        "accuracy": correct / total,
        "false_positives": {
            predicted: sum(row[predicted] for label, row in matrix.items() if label != predicted)
            for predicted in ContentType
        },
        "confusion_matrix": matrix,  # Sparse. Absent cells have count zero.
    }


def latency(size: int, repeats: int) -> dict[str, object]:
    """Measure warm single-call latency in microseconds for exact-size ASCII inputs."""
    line = "2026-03-10 08:12:01 INFO worker ready\n"
    samples = {
        "json": '{"x":"' + "a" * (size - 8) + '"}',
        "logs": (line * (size // len(line) + 1))[:size],
        "prose": ("A quiet afternoon by the river. " * (size // 16 + 1))[:size],
    }
    rows = {}
    for name, text in samples.items():
        assert len(text.encode()) == size
        result = detect_content(text)
        durations = []
        for _ in range(repeats):
            start = perf_counter_ns()
            detect_content(text)
            durations.append((perf_counter_ns() - start) / 1000)
        rows[name] = {
            "median_us": round(median(durations), 2),
            "p95_us": round(quantiles(durations, n=100, method="inclusive")[94], 2),
            "detected": result.content_type,
            "truncated": result.truncated,
        }
    return rows


if __name__ == "__main__":
    repeats = 51
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "classification": classification(),
        "repeats_per_payload": repeats,
        "latency_by_bytes": {n: latency(n, repeats) for n in (256, 4096, 65536, 1048576)},
    }
    print(json.dumps(report, indent=2))
