"""Opt-in local SQLite persistence with one serialized connection per store."""

import os
import sqlite3
import stat
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

from contextflux.core.tokenizer import TokenCount
from contextflux.retrieval.schemas import ContextRecord, ContextScope, StorageStats, StoreLimits
from contextflux.retrieval.storage import (
    DEFAULT_LIMITS,
    Clock,
    IntegrityError,
    LocalStore,
    StorageError,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS contexts (
    reference TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    conversation TEXT NOT NULL,
    created REAL NOT NULL,
    expires REAL NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    digest TEXT NOT NULL,
    measurement TEXT,
    pending INTEGER NOT NULL CHECK (pending IN (0, 1)),
    payload BLOB NOT NULL
) STRICT
"""


def _open_private(path: Path) -> sqlite3.Connection:
    """Precreate the file privately. The parent directory must be trusted."""
    path = path.absolute()
    fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise StorageError("Expected a private regular database file")
        if os.name == "posix" and info.st_mode & 0o077:
            raise StorageError("Context database must have owner-only permissions")
    finally:
        os.close(fd)
    return sqlite3.connect(path, isolation_level=None, check_same_thread=False, timeout=5.0)


class SQLiteContextStore(LocalStore):
    """Persist originals at an explicit operator-selected path, without encryption."""

    def __init__(
        self, path: Path | str, *, limits: StoreLimits = DEFAULT_LIMITS, clock: Clock = time.time
    ) -> None:
        super().__init__(limits=limits, clock=clock)
        try:
            self._db = _open_private(Path(path))
        except (sqlite3.Error, OSError, ValueError):
            raise StorageError("Could not open context database") from None
        try:
            self._db.execute("PRAGMA trusted_schema=OFF")
            with self._begin(True):
                self._db.execute(_SCHEMA)
                self._db.execute("CREATE INDEX IF NOT EXISTS context_expiry ON contexts(expires)")
                self._db.execute(
                    "CREATE INDEX IF NOT EXISTS context_scope "
                    "ON contexts(tenant,conversation,expires)"
                )
        except (sqlite3.Error, StorageError):
            self._db.close()
            raise StorageError("Could not initialize context database") from None

    @contextmanager
    def _begin(self, write: bool) -> Iterator[None]:
        try:
            self._db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield
                self._db.commit()
            except BaseException:
                self._db.rollback()
                raise
        except sqlite3.Error:
            raise StorageError("Context database operation failed") from None

    def _insert(self, record: ContextRecord) -> None:
        self._db.execute(
            """INSERT INTO contexts
               (reference, tenant, conversation, created, expires, size_bytes,
                digest, measurement, pending, payload)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record.reference,
                record.scope.tenant_id,
                record.scope.conversation_id,
                record.created_at,
                record.expires_at,
                record.size_bytes,
                record.digest,
                record.token_count.model_dump_json() if record.token_count else None,
                record.pending,
                record.content.encode("utf-8"),
            ),
        )

    def _read(
        self, scope: ContextScope, reference: str, now: float, max_bytes: int, pending: bool
    ) -> ContextRecord | None:
        row = self._db.execute(
            """SELECT created, expires, size_bytes, digest, measurement, payload
               FROM contexts WHERE reference=? AND tenant=? AND conversation=?
               AND expires > ? AND pending=? AND length(payload) <= ?
               AND length(CAST(digest AS BLOB)) = 64
               AND (measurement IS NULL OR length(CAST(measurement AS BLOB)) <= 4096)""",
            (reference, scope.tenant_id, scope.conversation_id, now, pending, max_bytes),
        ).fetchone()
        if row is None:
            return None
        created, expires, size, digest, metadata, payload = row
        try:
            return ContextRecord(
                reference=reference,
                scope=scope,
                created_at=created,
                expires_at=expires,
                size_bytes=size,
                digest=digest,
                content=payload.decode("utf-8"),
                pending=pending,
                token_count=TokenCount.model_validate_json(metadata)
                if metadata is not None
                else None,
            )
        except (UnicodeError, ValidationError):
            raise IntegrityError("Invalid stored record") from None

    def _publish(self, scope: ContextScope, reference: str) -> None:
        self._db.execute(
            """UPDATE contexts SET pending=0 WHERE reference=? AND tenant=?
               AND conversation=? AND pending=1""",
            (reference, scope.tenant_id, scope.conversation_id),
        )

    def _remove(self, scope: ContextScope, reference: str, now: float, pending_only: bool) -> bool:
        cursor = self._db.execute(
            """DELETE FROM contexts WHERE reference=? AND tenant=? AND conversation=?
               AND expires > ? AND (? = 0 OR pending = 1)""",
            (reference, scope.tenant_id, scope.conversation_id, now, pending_only),
        )
        return cursor.rowcount == 1

    def _purge(self, scope: ContextScope | None, now: float) -> int:
        if scope is None:
            return self._db.execute("DELETE FROM contexts WHERE expires <= ?", (now,)).rowcount
        return self._db.execute(
            "DELETE FROM contexts WHERE tenant=? AND conversation=? AND expires <= ?",
            (scope.tenant_id, scope.conversation_id, now),
        ).rowcount

    def _usage(self, scope: ContextScope | None, now: float) -> StorageStats:
        if scope is None:
            row = self._db.execute(
                "SELECT count(*), sum(length(payload)), sum(pending) "
                "FROM contexts WHERE expires > ?",
                (now,),
            ).fetchone()
        else:
            row = self._db.execute(
                """SELECT count(*), sum(length(payload)), sum(pending) FROM contexts
                   WHERE tenant=? AND conversation=? AND expires > ?""",
                (scope.tenant_id, scope.conversation_id, now),
            ).fetchone()
        return StorageStats(entries=row[0], payload_bytes=row[1] or 0, pending_entries=row[2] or 0)

    def _close(self) -> None:
        self._db.close()
