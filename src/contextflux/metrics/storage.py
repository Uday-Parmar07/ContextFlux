"""Opt-in local SQLite storage for validated, content-free session totals."""

import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from contextflux.metrics.session import SessionStats

_APP = 0x43465853  # CFXS
_VERSION = 1


class StatsError(Exception):
    """A storage failure with no file paths, row contents or driver messages."""


def stats_path() -> Path:
    return Path(os.getenv("CONTEXTFLUX_STATS_DB") or "~/.contextflux/stats.sqlite3").expanduser()


def _check_file(path: Path) -> None:
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise StatsError("Session statistics require a regular, unlinked file.")
    metadata = path.stat()
    if metadata.st_nlink != 1 or (
        os.name == "posix" and (metadata.st_uid != os.getuid() or metadata.st_mode & 0o022)
    ):
        raise StatsError("Unsafe statistics file ownership or permissions.")


def _schema(db: sqlite3.Connection, *, write: bool) -> None:
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
    app = db.execute("PRAGMA application_id").fetchone()[0]
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if write and version == app == 0 and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
        # Upgrade an empty database atomically. Never initialize an unrelated database.
        db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, ended_ns INTEGER, totals TEXT)")
        db.execute("CREATE INDEX by_end ON sessions(ended_ns DESC)")
        db.execute(f"PRAGMA application_id={_APP}")
        db.execute("PRAGMA user_version=1")
    elif app != _APP or version != _VERSION:
        raise StatsError("Unsupported statistics database or schema version.")


def save_session(session: SessionStats) -> None:
    """One short transaction at shutdown. Validate again before serializing."""
    try:
        path = stats_path()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if path.is_symlink() or path.parent.is_symlink():
            raise StatsError("Refusing a symbolic link for session statistics.")
        try:
            path.touch(mode=0o600, exist_ok=False)
        except FileExistsError:
            pass
        _check_file(path)
        data = SessionStats.model_validate(session.model_dump())
        with closing(sqlite3.connect(path, timeout=5)) as db, db:
            _schema(db, write=True)
            if os.name == "posix":
                path.chmod(0o600)
            db.execute(
                "INSERT INTO sessions VALUES (?, ?, ?)",
                (data.session_id, time.time_ns(), data.model_dump_json()),
            )
    except (OSError, sqlite3.Error, ValueError, RuntimeError, TypeError):
        raise StatsError(
            "Could not save statistics. Check database health and permissions."
        ) from None


def read_sessions(*, session_id: str | None = None, last: bool = False) -> list[SessionStats]:
    """Read recent sessions without creating a database. Bound results and row sizes."""
    try:
        path = stats_path()
        if not path.exists():
            return []
        _check_file(path)
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            _schema(db, write=False)
            query = (
                "SELECT id, CASE WHEN length(CAST(totals AS BLOB)) <= 32768 "
                "THEN totals END FROM sessions"
            )
            params = ()
            if session_id is not None:
                query += " WHERE id=?"
                params = (session_id,)
            query += " ORDER BY ended_ns DESC LIMIT ?"
            rows = db.execute(query, (*params, 1 if last else 100))
            results = []
            for identifier, raw in rows:
                if not isinstance(raw, str) or len(raw) > 32768:
                    raise ValueError
                data = SessionStats.model_validate_json(raw)
                if (
                    identifier != data.session_id
                    or data.usage_samples.keys() != data.usage.model_dump(exclude_none=True).keys()
                ):
                    raise ValueError
                results.append(data)
            return results
    except (OSError, sqlite3.Error, ValueError, RuntimeError, TypeError):
        raise StatsError(
            "Could not read statistics. Check database health and permissions."
        ) from None
