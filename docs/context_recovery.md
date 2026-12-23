# Reversible context storage and recovery

Phase 4 implements the storage and recovery parts of Compress-Cache-Retrieve
(CCR). Explicit callers can retain a complete original text and recover
exactly the same UTF-8 bytes, including formatting, embedded NULs, Unicode
and empty strings. The [gateway](gateway.md) also exposes scoped HTTP retrieval.
The Phase 3 JSON compressor remains independent and never calls the store.
[Phase 5](lossy_compression.md) uses these transactions for opt-in subsets.
The gateway supports bounded automatic full recovery for eligible Chat Completions.
Partial retrieval and ranking stored records remain deferred.

## Trust boundary

The application authenticates the caller and obtains tenant and conversation
IDs from its own trusted session state. A `ContextScope` validates the shape
of these IDs only. Do not trust IDs supplied in prompts, URLs, model outputs
or other user-controlled metadata. Each identifier is an exact, case-sensitive
string of 1–128 characters without whitespace or ASCII controls.

A v1 reference consists of `ccr:v1:` and 64 lowercase hexadecimal characters
from `secrets.token_hex(32)`. Every admission gets fresh randomness, including
repeated content. No content, digest or tenant identifier is embedded. Use
the complete reference from trusted application metadata. Validation checks
the 71-character length before matching. Never scan arbitrary text for
references or treat possession of one as authorization. Scope and reference
must both match. Recovery accepts no filename or database path.

The separate SHA-256 digest covers the original UTF-8 bytes. The stores verify
byte length and digest on read and pending commit. The recovery engine checks
the returned scope, reference, publication state, size, digest and deadline
again before releasing text. A matching digest detects accidental corruption.
It cannot authenticate data against someone able to replace both the payload
and its digest. Protect the backend and the host.

## API and records

`retrieval.storage.ContextStore` is an async protocol. All data and statistics
operations require a trusted scope. `close()` applies to the entire backend and
belongs to application shutdown. Local operations use worker threads and a
per-instance mutex. Callers should await shutdown after draining work.

| Type | Meaning |
| --- | --- |
| `ContextScope` | Trusted tenant and conversation pair |
| `Reference`, `PayloadHash` | Separate validated reference and SHA-256 hex string types |
| `StoreLimits` | TTL and capacity configuration |
| `ContextRecord` | Scope, reference, exact text, digest, byte size, UTC creation and expiry seconds, optional Phase 1 `TokenCount` and pending flag |
| `AdmissionResult` | Status, admission flag and, on acceptance, reference and expiry |
| `RecoveryResult` | Status and success flag. Only successful results carry original text and byte size |
| `StorageStats` | Live entries, payload bytes and pending entries for exactly one scope |

A trusted caller may include a Phase 1 token measurement in `put`. Supply
only non-sensitive model and encoding identifiers. It is informational and
never grants access or replaces byte accounting. Default Pydantic
representations and dumps exclude original text, scope IDs, references,
digests and token metadata. This reduces accidental disclosure. Explicit
attribute access, debuggers and arbitrary object inspection can still expose
them. Never log objects' internal dictionaries or validation inputs.

| Operation | Behavior |
| --- | --- |
| `put(scope=..., content=...)` | Admit immediately and issue a live reference, or reject without a reference |
| `put(..., pending=True)` | Reserve storage and issue an unreadable pending reference |
| `commit(scope=..., reference=...)` | Verify and publish a live pending record exactly once, retaining its expiry |
| `abort(scope=..., reference=...)` | Delete only a live pending reservation, leaving published records untouched |
| `get(scope=..., reference=..., max_bytes=...)` | Read a committed record or return `None` on a miss |
| `exists(scope=..., reference=...)` | Check that the record is readable within this scope |
| `delete(scope=..., reference=...)` | Revoke a live record, including a pending one |
| `purge_expired(scope=...)` | Remove expired rows within the given scope and return the count |
| `stats(scope=...)` | Return bounded, live aggregate counts, including reservations |
| `close()` | Release local resources. Closing twice is safe |

### Example

```python
import asyncio

from contextflux.retrieval.memory import InMemoryContextStore
from contextflux.retrieval.recovery import RecoveryEngine
from contextflux.retrieval.schemas import ContextScope, StoreLimits


async def example() -> None:
    scope = ContextScope(tenant_id="example", conversation_id="session-7")
    store = InMemoryContextStore(limits=StoreLimits(ttl_seconds=60, max_entries=8))
    engine = RecoveryEngine(store, max_bytes=4096)
    original = "  Unicode 🌱\r\n"
    try:
        receipt = await store.put(scope=scope, content=original, pending=True)
        assert receipt.admitted
        ref = receipt.reference
        assert not await store.exists(scope=scope, reference=ref)
        assert await store.commit(scope=scope, reference=ref)
        restored = await engine.recover(scope=scope, reference=ref)
        assert restored.success and restored.content == original
        assert await store.delete(scope=scope, reference=ref)
    finally:
        await store.close()


asyncio.run(example())
```

## Admission, expiration and failure

| Limit | Default |
| --- | ---: |
| TTL from initial admission | 900 seconds |
| Maximum entries | 1,024 |
| Maximum single payload | 1,048,576 UTF-8 bytes |
| Maximum total live payload | 67,108,864 UTF-8 bytes |
| Recovery engine byte limit | 1,048,576 bytes |

The engine and store both enforce retrieval limits. Raising the store limit
alone does not raise the engine limit. A zero recovery budget admits only an
empty payload. Invalid UTF-8 source strings are rejected. Sizes measure
payload bytes, excluding Python objects, indexes, database pages, journal
files and other metadata. Bound application request concurrency separately.

Budgets are global to one memory store or dedicated database. Pending
reservations also count. Empty texts consume an entry. Every admission
purges expired entries across scopes, checks both budgets and inserts in
one critical section. No live record is silently evicted. Different scopes
share capacity and can compete for it. Scoped stats never enumerate other
tenants. Use the same limits and clock basis for all database instances.

The injectable clock defaults to UTC epoch seconds from `time.time`.
A record is unavailable at or after `expires_at`. Reads and commits never
extend it. Explicit cleanup, a later admission or closing volatile memory
removes retained expired records. There is no background sweeper. Persistent
deadlines require a reliable system clock. Clock rollback can affect expiry.

- Admission statuses are `stored`, `pending`, `invalid`, `too_large`,
  `capacity` and `storage_error`. Only the first two include a reference.
- Malformed, missing, expired, unpublished, wrong-scope and over-budget
  recoveries all return the same `unavailable` result without size or content.
  No constant-time execution guarantee is made.
- Recovery can also report `integrity_failed` for corrupt scoped records or
  `storage_error` for backend failures. Only `recovered` includes text.
  Lower-level operations may raise sanitized `StorageError` or its
  `IntegrityError` subtype. Do not send internal errors to model output.
- TTL, deletion, lost storage, corruption and process failure can all end
  availability. This is bounded retention, not an archival guarantee.

## Backend choices

**Memory** is the default for `RecoveryEngine()`. It uses an instance-local
dictionary under a mutex. Expiration and admission accounting scan a bounded
collection. Process exit or close discards records. Separate workers do not
share them.

**SQLite** is opt-in. Select a dedicated path in an existing private directory
at application startup, for example `SQLiteContextStore(private_dir / "ccr.sqlite")`
from `contextflux.retrieval.sqlite`. Pass the store to `RecoveryEngine(store)`.
Treat this path and directory as trusted operator configuration. On POSIX
use a directory with mode 0700. The store creates a file with mode 0600
subject to umask, rejects existing group- or world-accessible files, rejects
hard links and uses no-follow opening where supported. Restrict permissions
using host ACLs on other systems. Protect the directory from concurrent file
replacement. Use a local filesystem and SQLite 3.37 or later for STRICT tables.

Payloads are plaintext UTF-8 BLOBs. **There is no encryption at rest.**
Scope IDs, references, digests, optional token metadata and deadlines are
also stored locally. Protect the main file, temporary files, transaction
journals and backups. Deletion and expiry do not guarantee secure erasure
or a smaller database file. Closing SQLite preserves committed and pending
records until deletion or cleanup.

One serialized connection per store runs parameterized queries with explicit
transactions. A primary reference index, scoped expiry index and global
expiry index support lookups and cleanup. `BEGIN IMMEDIATE` serializes
writers across connections before capacity checks. Reads use `BEGIN`.
A failed transaction rolls back. SQLite still permits one writer at a time,
with a five-second busy timeout. Reads can contend with writes. Each
admission aggregates live sizes. The backend targets bounded local use.
It is not a distributed store.

## Contract for recoverable lossy compression

1. Validate the original payload and keep the unchanged text in the caller.
2. Prepare a proposed candidate privately. Do not emit it.
3. Call `put(..., pending=True)` to reserve the original. On any rejection
   or storage failure immediately return the unchanged original.
4. The store generates the random identifier atomically with admission.
   Attach the returned reference and any recovery instructions to the candidate.
   Keep a separate trusted copy of the reference and its scope.
5. Count the complete proposed representation, including all framing and
   reference overhead, using the same tokenizer as the original. Compare
   with Phase 1 accounting and apply the preservation and savings policy.
6. Commit only if permitted and enough retention time remains. Release
   the candidate only after `commit` returns true. For any rejection,
   exception or failed commit, keep the original unchanged and attempt
   `abort` in a cleanup path. Aborting cannot remove a committed record.

A caller must keep the original until publication succeeds. A crash,
cancellation or backend outage during admission or cleanup can leave an
unpublished reservation or an unconsumed commit until TTL. Worker-thread
operations can finish after their awaiting task is cancelled. Abort any
known pending reference, and explicitly delete known unused committed
records when safe. Phase 5 also reads back and verifies the original before publication.

## Measured offline benchmark

Run `.venv/bin/python -m benchmarks.context_recovery` from the project root.
The benchmark creates a fresh store per configuration and removes its temporary
SQLite databases afterward. It uses deterministic synthetic ASCII fixtures
with distinct numeric labels. Real references are freshly randomized.

Measured on a MacBook Air with an Apple M4 (4 performance and 6 efficiency
cores), 16 GB RAM, macOS-27.0.1-arm64-arm-64bit, Python 3.12.14 and
SQLite 3.53.1. Each case uses one store, one scope, a 600-second TTL,
an entry limit of 128 and a byte budget for exactly 128 payloads. One warm-up
write, recovery and deletion precede timing. Each case measures 128 paired
writes and recoveries in total, distributed over the specified number of
async workers. Each worker awaits a write before recovering that record.
Store and recovery latency include scheduling, locking and integrity checks.
The timer excludes store opening, fixture generation, warm-up and final
capacity checks. Throughput is 256 operations divided by wall time for the
paired workload. Quantiles use the inclusive method. Latency units are ms.

| Store | Bytes each | Workers | Put p50 | Put p95 | Recovery p50 | Recovery p95 | Ops/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| memory | 256 | 1 | 0.0369 | 0.0477 | 0.0328 | 0.0431 | 27158.0 |
| memory | 256 | 4 | 0.1210 | 0.2479 | 0.1260 | 0.1999 | 28836.7 |
| memory | 256 | 16 | 0.3850 | 0.4347 | 0.3004 | 0.4270 | 44940.5 |
| memory | 4096 | 1 | 0.0418 | 0.0530 | 0.0385 | 0.0499 | 24106.5 |
| memory | 4096 | 4 | 0.1315 | 0.2067 | 0.1429 | 0.2195 | 27386.8 |
| memory | 4096 | 16 | 0.5555 | 0.9894 | 0.5216 | 1.1181 | 26711.8 |
| memory | 65536 | 1 | 0.0615 | 0.0782 | 0.0760 | 0.0918 | 13802.1 |
| memory | 65536 | 4 | 0.1683 | 0.2643 | 0.2144 | 0.3092 | 19732.4 |
| memory | 65536 | 16 | 0.5642 | 0.7881 | 0.6405 | 0.9279 | 25522.1 |
| sqlite | 256 | 1 | 0.2909 | 0.3930 | 0.0571 | 0.0706 | 5394.6 |
| sqlite | 256 | 4 | 0.8019 | 1.3648 | 0.5546 | 0.9168 | 5970.3 |
| sqlite | 256 | 16 | 2.7868 | 4.1068 | 2.5308 | 4.3256 | 5899.6 |
| sqlite | 4096 | 1 | 0.3224 | 0.3860 | 0.0601 | 0.0695 | 5033.6 |
| sqlite | 4096 | 4 | 0.9071 | 1.5466 | 0.6934 | 1.3454 | 4815.7 |
| sqlite | 4096 | 16 | 3.9338 | 7.8235 | 3.2197 | 6.1563 | 4272.4 |
| sqlite | 65536 | 1 | 0.4576 | 0.6464 | 0.1179 | 0.1255 | 3170.6 |
| sqlite | 65536 | 4 | 1.1434 | 2.0405 | 0.9065 | 1.6782 | 3539.9 |
| sqlite | 65536 | 16 | 3.6445 | 5.8223 | 3.3366 | 5.0663 | 4390.4 |

### Storage and correctness

Usage was the same at all three concurrency levels for each payload size.
SQLite file sizes exclude journal files. Memory usage below is retained
payload size, not process RSS.

| Bytes each | Records | Live bytes per store | SQLite file bytes |
| ---: | ---: | ---: | ---: |
| 256 | 128 | 32768 | 102400 |
| 4096 | 128 | 524288 | 630784 |
| 65536 | 128 | 8388608 | 8495104 |

Both stores recovered 1,152 of 1,152 timed originals exactly. Across all
18 cases, recovery success and exact string equality were both 100%
(2,304/2,304). Each case rejected an extra write with `capacity`, then
successfully recovered its first record unchanged. The numbers characterize
this local synthetic workload only. They do not measure multi-host operation,
network latency, LLM behavior or large-scale contention.
