"""SQLite connection helpers."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

_SQLITE_TIMEOUT_SEC = 15.0
_INIT_LOCK = threading.Lock()
_INITIALIZED_DBS: dict[Path, tuple[int, int]] = {}


def get_db_path() -> Path:
    from tri_back_study_app import config

    return config.STUDY_DB_PATH


def _schema_sql(schema_path: Path | None = None) -> str:
    root = Path(__file__).resolve().parent
    sql_path = schema_path or (root / "schema.sql")
    return sql_path.read_text(encoding="utf-8")


def _is_memory_path(path: Path) -> bool:
    raw = str(path)
    return raw == ":memory:" or raw.startswith("file::memory:")


def _file_identity(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    if st.st_size <= 0:
        return None
    return (st.st_dev, st.st_ino)


def _ensure_initialized(
    conn: sqlite3.Connection,
    path: Path,
    *,
    force: bool = False,
    schema_path: Path | None = None,
) -> None:
    if _is_memory_path(path):
        conn.executescript(_schema_sql(schema_path))
        return
    resolved = path.resolve()
    with _INIT_LOCK:
        ident = _file_identity(resolved)
        if (
            force
            or schema_path is not None
            or ident is None
            or _INITIALIZED_DBS.get(resolved) != ident
        ):
            conn.executescript(_schema_sql(schema_path))
            new_ident = _file_identity(resolved)
            if new_ident is not None:
                _INITIALIZED_DBS[resolved] = new_ident
            else:
                _INITIALIZED_DBS.pop(resolved, None)


@contextmanager
def db_connection(*, row_factory: bool = True):
    path = get_db_path()
    if not _is_memory_path(path):
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=_SQLITE_TIMEOUT_SEC)
    if row_factory:
        conn.row_factory = sqlite3.Row
    try:
        _ensure_initialized(conn, path)
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_schema(schema_path: Path | None = None) -> None:
    """Create an empty study database (tables only; no participant rows)."""
    path = get_db_path()
    if not _is_memory_path(path):
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=_SQLITE_TIMEOUT_SEC)
    try:
        _ensure_initialized(conn, path, force=True, schema_path=schema_path)
        conn.commit()
    finally:
        conn.close()
