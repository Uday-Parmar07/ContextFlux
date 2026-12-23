"""Measure scoped admission and exact recovery of synthetic text on both local stores."""

import asyncio
import json
import os
import platform
import sqlite3
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.schemas import ContextScope, StoreLimits
from contextflux.retrieval.sqlite import SQLiteContextStore

PAIRS = 128
SIZES = (256, 4096, 65536)
WORKERS = (1, 4, 16)
SCOPE = ContextScope(tenant_id="benchmark", conversation_id="synthetic")


def _latencies(samples: list[float]) -> dict[str, float]:
    return {
        "p50_ms": round(median(samples), 4),
        "p95_ms": round(quantiles(samples, n=100, method="inclusive")[94], 4),
    }


async def _case(path: Path | None, size: int, concurrency: int) -> dict[str, object]:
    """Use an empty store per case. Time paired put and recover operations."""
    limits = StoreLimits(
        ttl_seconds=600, max_entries=PAIRS, max_total_bytes=PAIRS * size, max_payload_bytes=size
    )
    store = (
        InMemoryContextStore(limits=limits)
        if path is None
        else SQLiteContextStore(path, limits=limits)
    )
    engine = RecoveryEngine(store)
    payloads = [f"fixture-{i:04d}".ljust(size, "x") for i in range(PAIRS)]
    writes: list[float] = []
    reads: list[float] = []
    success = equal = 0
    refs: dict[int, str] = {}

    async def worker(offset: int) -> None:
        nonlocal success, equal
        for i in range(offset, PAIRS, concurrency):
            start = perf_counter_ns()
            admission = await store.put(scope=SCOPE, content=payloads[i])
            stored = perf_counter_ns()
            if not admission.admitted:
                raise RuntimeError("Unexpected storage rejection")
            result = await engine.recover(scope=SCOPE, reference=admission.reference)
            end = perf_counter_ns()
            writes.append((stored - start) / 1_000_000)
            reads.append((end - stored) / 1_000_000)
            refs[i] = admission.reference
            success += result.success
            equal += result.content == payloads[i]

    try:
        warm = await store.put(scope=SCOPE, content=payloads[0])
        if not (await engine.recover(scope=SCOPE, reference=warm.reference)).success:
            raise RuntimeError("Warm-up failed")
        await store.delete(scope=SCOPE, reference=warm.reference)
        start = perf_counter_ns()
        await asyncio.gather(*(worker(i) for i in range(concurrency)))
        elapsed = (perf_counter_ns() - start) / 1_000_000_000
        usage = await store.stats(scope=SCOPE)
        extra = await store.put(scope=SCOPE, content="x")
        first = await engine.recover(scope=SCOPE, reference=refs[0])
        if (
            usage.entries != PAIRS
            or usage.payload_bytes != PAIRS * size
            or extra.status != "capacity"
            or first.content != payloads[0]
        ):
            raise RuntimeError("Capacity or retention check failed")
        return {
            "backend": "memory" if path is None else "sqlite",
            "size_bytes": size,
            "concurrency": concurrency,
            "put": _latencies(writes),
            "recover": _latencies(reads),
            "operations_per_second": round(2 * PAIRS / elapsed, 1),
            "usage": usage.model_dump(),
            "sqlite_file_bytes": path.stat().st_size if path else None,
            "recovery_success_rate": success / PAIRS,
            "exact_matches": equal,
            "overflow_status": extra.status,
            "first_preserved": True,
        }
    finally:
        await store.close()


async def benchmark() -> dict[str, object]:
    """Report aggregate timings and counters without references or original payloads."""
    rows = []
    with TemporaryDirectory(prefix="contextflux-ccr-") as directory:
        for persistent in (False, True):
            for size in SIZES:
                for workers in WORKERS:
                    path = Path(directory) / f"{size}-{workers}.sqlite" if persistent else None
                    rows.append(await _case(path, size, workers))
    return {
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "pairs_per_case": PAIRS,
        "results": rows,
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(benchmark()), indent=2))
