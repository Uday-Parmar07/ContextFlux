"""Offline regression fixtures. Each case names its intended structural category."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from contextflux.core.detector import MAX_SCAN_CHARS, ContentType, DetectionResult, detect_content

PATCH = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-a = 1\n+a = 2"
TRACE = (
    'Traceback (most recent call last):\n  File "demo.py", line 4, in run\n'
    "    print(missing)\nNameError: name 'missing' is not defined"
)
LOGS = "2025-01-01T12:34:00Z INFO start\n2025-01-01T12:35:00Z ERROR stop"
TABLE = 'name,age\n"Yun, Min",12\nAri,13'
HITS = "src/one.py:42:print(x)\nsrc/二.py:9:4:pass"
FENCE = '```json\n{"hello": "世界"}\n```'


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", ContentType.EMPTY),
        ("\r\n \t\u2003", ContentType.EMPTY),
        (' {"items":[1, {"x":null}]} ', ContentType.JSON_OBJECT),
        ('["ERROR", {"a":true}]', ContentType.JSON_ARRAY),
        ("[]", ContentType.JSON_ARRAY),
        ("{}", ContentType.JSON_OBJECT),
        (TRACE, ContentType.LOGS),
        ("Exception: boom\n    at my.demo.run(Test.java:3)", ContentType.LOGS),
        (LOGS, ContentType.LOGS),
        ("[INFO] Started\n[WARN] Retrying\n[ERROR] Failed", ContentType.LOGS),
        ("12:02:01 worker opened\n12:03:04 worker closed", ContentType.LOGS),
        ("2026-04-03 11:17:57,000 ERROR worker lost", ContentType.LOGS),
        ("# library\nfrom math import sqrt\nprint(sqrt(9))", ContentType.SOURCE_CODE),
        (TABLE, ContentType.CSV),
        ("x\ty\nα\t1\nβ\t2", ContentType.TSV),
        ("<!DOCTYPE html><HTML><body><p>नमस्ते</p></body></HTML>", ContentType.HTML),
        ('<div id="sample"><p>Hi</p></div>', ContentType.HTML),
        ("# Title\n\nText", ContentType.MARKDOWN),
        ("Guide\n=====", ContentType.MARKDOWN),
        ("Notes\n-----", ContentType.MARKDOWN),
        ("- apples\n- oranges", ContentType.MARKDOWN),
        ("1. apples\n2. oranges", ContentType.MARKDOWN),
        ("| A | B |\n| :--- | ---: |\n| a | 1 |", ContentType.MARKDOWN),
        ("# Example\n\n" + FENCE, ContentType.MARKDOWN),
        ("# Example\n\n" + '{"x":1}', ContentType.MARKDOWN),
        ("~~~python\ndef f():\n    pass\n~~~", ContentType.MARKDOWN),
        (PATCH, ContentType.GIT_DIFF),
        ("--- old\n+++ new\n@@ -1,1 +1,1 @@\n- one\n+ two", ContentType.GIT_DIFF),
        (HITS, ContentType.SEARCH_RESULTS),
        (r"C:\work\a.py:12:hello", ContentType.SEARCH_RESULTS),
        ("こんにちは、元気ですか？ 🌱", ContentType.PLAIN_TEXT),
        ("a is b", ContentType.PLAIN_TEXT),
        ("Details: {insert your name} here.", ContentType.PLAIN_TEXT),
        ("??? ### @@@", ContentType.UNKNOWN),
        ("binary\x00text", ContentType.UNKNOWN),
        ("[1, 2,]", ContentType.UNKNOWN),
        ('{"a":1}\n\n' + LOGS, ContentType.MIXED),
    ],
)
def test_labels(text: str, expected: ContentType) -> None:
    result = detect_content(text)
    assert result.content_type == expected
    assert 0 <= result.confidence <= 1
    assert result.method and result.evidence
    assert detect_content(text) == result
    assert DetectionResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("def add(a, b):\n    return a + b", "python"),
        ("class Test:\n    pass", "python"),
        ("print('🦉')", "python"),
        ("const add = (a, b) => a + b;", "javascript"),
        ("function greet(x) { return x; }", "javascript"),
        ("interface Service { start(): void; }", "typescript"),
        ('fn main() { println!("Hi"); }', "rust"),
        ("package main\nfunc main() {}", "go"),
        ("public class Example {}", "java"),
        ("#include <stdio.h>\nint main(void) { return 0; }", "c"),
        ("#include <iostream>\nint main() { return 0; }", "cpp"),
    ],
)
def test_code(text: str, language: str) -> None:
    result = detect_content(text)
    assert result.content_type == ContentType.SOURCE_CODE
    assert result.language == language


@pytest.mark.parametrize(
    "text",
    [
        '{"a":1} trailing',
        '{"x":}',
        '{"x":NaN}',
        "[Infinity]",
        "{'foo':3}",
        "[1,]",
        '{"a":1}{"b":2}',
        '{"a":1}\u00a0',
        pytest.param("[" * 4000 + "]" * 3999, id="unclosed-deep-array"),
    ],
)
def test_malformed_json_is_never_validated_by_hint(text: str) -> None:
    result = detect_content(text, hint=ContentType.JSON_OBJECT)
    assert result.content_type == ContentType.UNKNOWN


@pytest.mark.parametrize(
    ("text", "forbidden"),
    [
        ("This is an ERROR and a WARNING about writing.", ContentType.LOGS),
        ("WARNING signs are just printed on paper.", ContentType.LOGS),
        ("ERROR means failure.\nWARNING means caution.", ContentType.LOGS),
        ("The call was at 12:34:56 in Paris.", ContentType.SEARCH_RESULTS),
        ("https://example.org:443/path", ContentType.SEARCH_RESULTS),
        ("12:15:20 UTC", ContentType.SEARCH_RESULTS),
        ("Release:42: soon", ContentType.SEARCH_RESULTS),
        ("I like apples, pears and oranges.", ContentType.CSV),
        ("Today, we met.\nThen, it rained.\nFinally, we left.", ContentType.CSV),
        ("Ada, Grace\nLin, Sam\nAri, Alex", ContentType.CSV),
        ("a,b\n1,2,3\n4,5", ContentType.CSV),
        ("x\ty\n1\t2\t3\nx\ty", ContentType.TSV),
        ("a,b\n1,2", ContentType.CSV),
        ("<div>unfinished", ContentType.HTML),
        ("<value>placeholder</value>", ContentType.HTML),
        ("A < B and B > C.", ContentType.HTML),
        ("--- before\n+++ after\nSome prose.", ContentType.GIT_DIFF),
        ("- remove\n+ add", ContentType.GIT_DIFF),
        ("#hashtag", ContentType.MARKDOWN),
        ("a | b\none | two", ContentType.MARKDOWN),
        ("Hello", ContentType.SOURCE_CODE),
        ("True and False", ContentType.SOURCE_CODE),
        ("call(me)", ContentType.SOURCE_CODE),
        ("x == y", ContentType.SOURCE_CODE),
        ("if we try again, it may work", ContentType.SOURCE_CODE),
        ("def broken(:\n    return 1", ContentType.SOURCE_CODE),
        ("Use function test() { ... } in your code.", ContentType.SOURCE_CODE),
    ],
)
def test_false_positives(text: str, forbidden: ContentType) -> None:
    assert detect_content(text).content_type != forbidden


@pytest.mark.parametrize(
    ("text", "sections"),
    [
        ('{"ok":true}\n' + LOGS, (ContentType.JSON_OBJECT, ContentType.LOGS)),
        (TABLE + "\n\n" + TRACE, (ContentType.CSV, ContentType.LOGS)),
        (TABLE + "\n" + LOGS, (ContentType.CSV, ContentType.LOGS)),
        (LOGS + "\n" + HITS, (ContentType.LOGS, ContentType.SEARCH_RESULTS)),
        (HITS + "\n\n" + TABLE, (ContentType.SEARCH_RESULTS, ContentType.CSV)),
        ("def f():\n    pass\n\n" + LOGS, (ContentType.SOURCE_CODE, ContentType.LOGS)),
        (FENCE + "\n\n" + LOGS, (ContentType.MARKDOWN, ContentType.LOGS)),
    ],
)
def test_mixed(text: str, sections: tuple[ContentType, ...]) -> None:
    result = detect_content(text)
    assert result.content_type == ContentType.MIXED
    assert result.alternatives == sections


def test_embedded_content_and_precedence() -> None:
    assert detect_content(json.dumps({"text": PATCH})).content_type == ContentType.JSON_OBJECT
    assert detect_content("~~~diff\n" + PATCH + "\n~~~").content_type == ContentType.MARKDOWN
    assert detect_content("<pre>" + LOGS + "</pre>").content_type == ContentType.HTML
    assert (
        detect_content("~~~\n" + TABLE + "\n\n" + LOGS + "\n~~~").content_type
        == ContentType.MARKDOWN
    )
    assert detect_content(LOGS + "\n\n" + LOGS).content_type == ContentType.LOGS
    assert detect_content("[1,2]\n[3,4]\n[5,6]").content_type == ContentType.UNKNOWN


def test_hints_require_support() -> None:
    assert detect_content("[]", hint=ContentType.LOGS).content_type == ContentType.JSON_ARRAY
    assert detect_content("quiet day", source="logger").content_type == ContentType.PLAIN_TEXT
    assert detect_content("INFO: ready", source="logger").content_type == ContentType.LOGS
    assert detect_content("a,b\n1,2", hint=ContentType.CSV).content_type == ContentType.CSV
    assert detect_content("a,b\n1,2,3", source="csv").content_type != ContentType.CSV
    assert (
        detect_content("a.py:42:x", source="grep").confidence
        > detect_content("a.py:42:x").confidence
    )


def test_large_input_and_unseen_suffix() -> None:
    prefix = '{"a":1}'.ljust(MAX_SCAN_CHARS)
    assert detect_content(prefix).content_type == ContentType.JSON_OBJECT
    assert detect_content(prefix + "x").content_type == ContentType.UNKNOWN
    assert detect_content(" " * MAX_SCAN_CHARS + "x").content_type == ContentType.UNKNOWN
    assert detect_content("世界" * 1_000_000).truncated
    assert detect_content(LOGS * 20_000).confidence <= 0.75
    assert detect_content("a\n" * 513).truncated


@pytest.mark.parametrize(
    "payload",
    [
        "<" * MAX_SCAN_CHARS,
        "x = " + "+1" * 5000,
        "at " + "a" * 30_000 + "(\n" + ":" * 100_000,
        "<![broken]>",
        "\udfff",
        "def test():\n    return " + "(" * 2000,
    ],
    ids=["tags", "operators", "frames", "declaration", "surrogate", "nesting"],
)
def test_hostile_input_is_safe(payload: str) -> None:
    assert isinstance(detect_content(payload), DetectionResult)


def test_valid_document_parsed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    original = json.loads
    calls = 0

    def tracked(text: str, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        assert len(text) <= MAX_SCAN_CHARS
        return original(text, **kwargs)

    monkeypatch.setattr(json, "loads", tracked)
    data = json.dumps([{"n": i} for i in range(1000)], indent=2)
    assert detect_content(data).content_type == ContentType.JSON_ARRAY
    assert calls == 1
    detect_content(data * 50)
    assert calls <= 9


def test_privacy_and_no_execution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    marker = tmp_path / "secret_fixture"
    text = f"import pathlib\npathlib.Path({str(marker)!r}).touch()"
    result = detect_content(text, source="secret_fixture")
    assert result.content_type == ContentType.SOURCE_CODE
    assert not marker.exists()
    assert "secret_fixture" not in result.model_dump_json()
    assert not caplog.records
    assert capsys.readouterr() == ("", "")


def test_validation() -> None:
    with pytest.raises(TypeError):
        detect_content(None)
    with pytest.raises(ValidationError):
        DetectionResult(content_type=ContentType.UNKNOWN, confidence=1.1, method="x", evidence=())
