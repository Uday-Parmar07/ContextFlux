# Content detection

Call `contextflux.core.detector.detect_content` with a string. It classifies
the supplied text without executing it, fetching models, calling a provider,
counting tokens, logging content or choosing a compressor. The only runtime
dependency beyond the standard library is the project's existing Pydantic.

## Examples

```python
from contextflux.core.detector import ContentType, detect_content

data = detect_content('{"region": "東京", "enabled": true}')
assert data.content_type == ContentType.JSON_OBJECT
assert data.method == "json.loads"

short_table = "item,qty\npens,4"
assert detect_content(short_table).content_type == ContentType.PLAIN_TEXT
assert detect_content(short_table, hint=ContentType.CSV).content_type == ContentType.CSV

error = detect_content("ERROR: timeout", source="logger")
assert error.content_type == ContentType.LOGS

example = detect_content('~~~json\n{"example": true}\n~~~')
assert example.content_type == ContentType.MARKDOWN

mixed = detect_content('{"ok": true}\n\nINFO: ready\nERROR: stopped')
assert mixed.content_type == ContentType.MIXED
assert mixed.alternatives == (ContentType.JSON_OBJECT, ContentType.LOGS)
```

The immutable result includes `content_type`, `confidence`, optional `language`,
`method`, `evidence`, `alternatives` and `truncated`. Evidence consists of
fixed descriptions and aggregate counts. It contains no matched lines, paths,
JSON keys, source names or code excerpts. Enum values serialize in lowercase.
Invalid input types raise `TypeError`.

## Precedence and evidence

The first applicable rule wins. Scores indicate heuristic strength within a
rule. **They are not statistically calibrated probabilities.** A score of
0.9 does not imply 90% accuracy. Treat ambiguous and truncated results as
reasons to preserve input in future processing.

1. **Empty and JSON.** Whitespace-only text is `EMPTY`. A complete object or
   array must pass `json.loads` with no trailing data. The parser rejects
   nonstandard numeric constants and checks number syntax without converting
   arbitrarily long integers. Scalars have no JSON category. These successful
   checks score 1.0. A clipped prefix cannot establish a complete JSON document.
2. **HTML.** `HTMLParser` must find matching recognized tags in a tag-bounded
   sample with no visible text outside them. This scores 0.94. The detector
   checks common elements, without validating HTML conformance or sanitizing it.
3. **Mixed sections.** Blank lines, transitions into or out of log and search
   records, and self-contained JSON-like lines provide boundaries. Paired
   Markdown fences keep examples together. Inspect up to eight sections once
   without recursive splitting or hint promotion. Two distinct types scoring
   at least 0.85 produce `MIXED` at 0.90. Alternatives list their types in
   encounter order. A heading plus a JSON example remains Markdown. Repeated
   records of one type alone never imply a mixture.
4. **Markdown fences and Git patches.** Paired backtick or tilde fences of at
   least three characters score 0.97. Fenced patches remain Markdown. A file
   header, unified hunk range and added or removed lines identify `GIT_DIFF`
   at 0.98. A pair of lines beginning with plus and minus alone is insufficient.
5. **Search results and logs.** Search hits require a path-like prefix, a
   positive line number and matching text, optionally with a column. At least
   three quarters of nonblank sampled lines must match. A single hit scores
   0.78, rising to 0.94 with repetition or a trusted hint. Stack frames with
   trace or exception markers, or multiple frames, score 0.96. Timestamp
   and severity combinations or repeated prefixes covering enough lines
   score 0.91. A severity word within ordinary prose is insufficient.
6. **Source code.** Syntax cues gate Python AST parsing. A successful parse
   must contain a qualifying statement, such as an import, definition, control
   flow statement, nontrivial assignment or print call. A bare name, comparison
   or arbitrary call alone is insufficient. This scores 0.95. Conservative
   declaration patterns identify TypeScript, JavaScript, Rust, Go, Java, C++
   and C in that order at 0.87. No compilation to executable code or execution
   takes place. Language identifies programming syntax only.
7. **Other Markdown and tables.** Pipe tables with a separator row score
   0.91. Hash or underlined headings score 0.84 and repeated list markers
   score 0.83. Tab-separated rows precede comma-separated rows. Strict
   `csv.reader` parsing requires at least two consistent columns and normally
   three nonempty rows for 0.90. Repeated comma-space prose without numeric
   or quoted fields is deliberately conservative. Multiline CSV fields,
   unusual dialects and irregular tables may be missed.
8. **Fallback.** Unstructured alphanumeric text becomes `PLAIN_TEXT` at 0.55.
   Ambiguous leading delimiters or symbol-only strings yield `UNKNOWN` at
   0.20. A NUL-containing or unusable scan yields `UNKNOWN` at 0.0.

## Trusted hints

Supply an enum through `hint`, or use `source` with `grep`, `ripgrep`,
`logger`, `csv` or `tsv`. The explicit hint takes precedence. Unknown sources
are ignored. Only pass hints derived from trusted metadata. A hint can
strengthen a supported search hit, allow a single prefixed log line (0.68),
or permit matching tables with two rows (0.72). It cannot validate malformed
JSON, override a complete document or turn arbitrary prose into code.

## Bounds and limitations

- The character budget is 65,536 Unicode code points. Complete JSON is checked
  before applying the line limits. Other rules examine the first 512 lines
  with line patterns limited to 2,048 characters. Exceeding a character, line
  or line-pattern bound sets `truncated` and caps confidence at 0.75. An
  all-blank prefix with an unseen suffix yields `UNKNOWN`.
- HTML parsing skips samples with more than 512 opening angle brackets.
  Python parsing skips samples over 12,288 characters or with 512 or more
  selected bracket and operator characters. These parser guards and the
  eight-section limit can omit evidence even when `truncated` is false.
- The detector favors structurally clear input. Large code files, log
  continuations, alternate search formats and adjacent sections without
  separators can be ambiguous. Section alternatives are summary labels,
  not offsets or a reconstruction mechanism. Preserve the original input.
- Fixed limits bound the work per call, without promising a latency deadline.
  Patterns operate on bounded lines. The standard parsers can still reject
  deeply nested or malformed content. The result is unsuitable for security
  validation or for deciding whether user-supplied code is safe to execute.

## Reproduce the offline benchmark

Run `.venv/bin/python -m benchmarks.content_detection` from the repository
root. The JSON report includes Python and platform details, accuracy over
the manually labeled synthetic fixtures, false positives for every predicted
type and a sparse confusion matrix. Rows are intended labels, columns are
predictions and omitted cells are zero. No hints are supplied.

Latency is measured separately on fixed-size ASCII JSON, repeated logs and
single-line prose. Each combination gets one warm-up and 51 timed calls using
`perf_counter_ns`. Output includes median and inclusive p95 in microseconds,
the observed label and the truncation flag. Payload construction and reporting
are outside the timed region. Large payload timings can reflect prefix work
only. These fixtures informed rule refinement, so their accuracy is a
regression measure and cannot estimate production accuracy.
