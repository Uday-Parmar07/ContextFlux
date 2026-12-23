"""Offline synthetic JSON comparison using real standalone Tiktoken counts."""

import json
import platform
from statistics import median, quantiles
from time import perf_counter_ns

import tiktoken

from contextflux.compressors.base import CompressionStrategy
from contextflux.compressors.json_codec import decode_factored_json, factor_rows, validate_json
from contextflux.compressors.json_compressor import JSONCompressor
from contextflux.core.tokenizer import TiktokenTokenizer, get_tokenizer


def datasets() -> dict[str, str]:
    """Deterministic inputs. Compact cases include overhead-sensitive payloads."""
    repeated = [{"product_name": "pen", "available_units": 4, "in_stock": True}] * 100
    unique = [
        {"customer_identifier": i, "display_name": f"User {i}", "reference_code": f"R{i:04}"}
        for i in range(100)
    ]
    nested = [
        {
            "station_identifier": i,
            "readings": [i, i + 1, None],
            "metadata": {"city": "東京", "ok": True},
        }
        for i in range(80)
    ]
    heterogeneous = [{"event": "open", "n": 2}, {"event": "close", "reason": None}] * 40
    return {
        "repeated": json.dumps(repeated, indent=2),
        "unique": json.dumps(unique, indent=2),
        "nested": json.dumps(nested, ensure_ascii=False, indent=2),
        "heterogeneous": json.dumps(heterogeneous, indent=2),
        "compact_uniform": json.dumps(unique, separators=(",", ":")),
        "compact_object": '{"ok":true,"count":0,"items":[]}',
        "tiny_array": '[{"x":1},{"x":2}]',
        "small_api": json.dumps({"ok": True, "result": {"id": 7, "name": "A"}}, indent=2),
        "large_api": json.dumps({"page": 1, "results": unique * 12}, indent=2),
    }


def benchmark(repeats: int = 21) -> dict[str, object]:
    """Time warm compressor calls including validation, tokenization and verification."""
    tokenizer = get_tokenizer("gpt-4o")
    if not isinstance(tokenizer, TiktokenTokenizer):
        raise RuntimeError("Benchmark requires Tiktoken with the real gpt-4o vocabulary")
    inputs = datasets()
    modes = {
        "minification_only": JSONCompressor(tokenizer, enable_factoring=False),
        "both": JSONCompressor(tokenizer),
    }
    rows = []
    passes = dict.fromkeys(modes, 0)
    for name, text in inputs.items():
        document = validate_json(text)
        factored = factor_rows(document)
        if factored is not None and decode_factored_json(factored) != document.compact:
            raise RuntimeError("Invalid factored candidate")
        candidates = {
            "original": tokenizer.count_text(text).tokens,
            "minified": tokenizer.count_text(document.compact).tokens,
            "factored": tokenizer.count_text(factored).tokens if factored is not None else None,
        }
        for mode, compressor in modes.items():
            result = compressor.compress(text)
            times = []
            for _ in range(repeats):
                start = perf_counter_ns()
                result = compressor.compress(text)
                times.append((perf_counter_ns() - start) / 1_000_000)
            output = result.optimized_content
            restored = (
                decode_factored_json(output)
                if (result.strategy == CompressionStrategy.JSON_ROWS)
                else output
            )
            accounting = result.accounting
            if (
                accounting is None
                or accounting.original.kind != "exact_text"
                or accounting.original.tokens != candidates["original"]
                or accounting.optimized.tokens != tokenizer.count_text(output).tokens
                or accounting.tokens_saved < 0
                or validate_json(restored).compact != document.compact
                or (result.applied and result.round_trip_verified is not True)
                or (not result.applied and output != text)
            ):
                raise RuntimeError("Invalid benchmark result")
            passes[mode] += int(not result.applied)
            rows.append(
                {
                    "dataset": name,
                    "mode": mode,
                    "candidate_tokens": candidates,
                    "optimized": accounting.optimized.tokens,
                    "removed": accounting.tokens_saved,
                    "reduction_pct": round(accounting.percentage_reduction, 2),
                    "strategy": result.strategy,
                    "reason": result.reason,
                    "original_bytes": len(text.encode()),
                    "optimized_bytes": len(output.encode()),
                    "p50_ms": round(median(times), 4),
                    "p95_ms": round(quantiles(times, n=100, method="inclusive")[94], 4),
                    "verified": result.round_trip_verified,
                }
            )
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "tiktoken": tiktoken.__version__,
        "model": tokenizer.model_id,
        "encoding": tokenizer.tokenizer_id,
        "repeats": repeats,
        "passthrough_rate": {mode: n / len(inputs) for mode, n in passes.items()},
        "results": rows,
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
