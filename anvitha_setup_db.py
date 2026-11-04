"""Create or migrate the ANVITHA SQLite database (data/anvitha.db).

Safe to run repeatedly; the app runs it automatically on start.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

TABLES_SQL = [
    """
    CREATE TABLE IF NOT EXISTS files (
        id INTEGER PRIMARY KEY,
        filename TEXT,
        uploaded_at TIMESTAMP,
        total_pages INTEGER
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS pages (
        id INTEGER PRIMARY KEY,
        file_id INTEGER NOT NULL,
        page_num INTEGER NOT NULL,
        text TEXT NOT NULL,
        FOREIGN KEY (file_id) REFERENCES files(id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_pages_file ON pages(file_id, page_num)",
    """
    CREATE TABLE IF NOT EXISTS notes (
        path TEXT PRIMARY KEY,
        title TEXT,
        kind TEXT,
        content TEXT,
        hash TEXT,
        updated TIMESTAMP,
        embedding BLOB,
        embed_model TEXT,
        weight REAL DEFAULT 1.0
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        name TEXT,
        created_at TIMESTAMP,
        last_used TIMESTAMP
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS conversations (
        id INTEGER PRIMARY KEY,
        session_id TEXT,
        timestamp TIMESTAMP,
        user_query TEXT,
        final_answer TEXT,
        feedback REAL,
        FOREIGN KEY (session_id) REFERENCES sessions(session_id)
    )
    """,
]

FILE_COLUMNS = {
    "sha256": "TEXT",
    "stored_name": "TEXT",
    "kind": "TEXT",
    "status": "TEXT",
    "sections": "INTEGER DEFAULT 0",
    "topics": "INTEGER DEFAULT 0",
    "facts": "INTEGER DEFAULT 0",
    "ingest_seconds": "REAL",
    "model": "TEXT",
    "error": "TEXT",
}

CONVERSATION_COLUMNS = {
    "notes_used": "TEXT",
    "citations": "TEXT",
    "model": "TEXT",
    "latency_ms": "REAL",
    "removed": "TEXT",
}


def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    for name, definition in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _migrate_legacy_files(conn: sqlite3.Connection) -> None:
    """Files ingested by the old sentence/paragraph pipeline: rebuild page text from paragraph windows.

    The old pipeline did not keep the original file, so these are marked 'legacy' and can be
    turned into vault notes from the stored text.
    """
    if not _table_exists(conn, "paragraphs"):
        return
    rows = conn.execute("SELECT id FROM files WHERE status IS NULL").fetchall()
    for (file_id,) in rows:
        has_pages = conn.execute("SELECT 1 FROM pages WHERE file_id=? LIMIT 1", (file_id,)).fetchone()
        if not has_pages:
            per_page: dict = {}
            for page_num, text in conn.execute(
                "SELECT page_num, text FROM paragraphs WHERE file_id=? ORDER BY id", (file_id,)
            ).fetchall():
                seen = per_page.setdefault(page_num, [])
                for para in (p.strip() for p in (text or "").split("\n\n")):
                    if para and para not in seen:
                        seen.append(para)
            for page_num in sorted(per_page):
                conn.execute(
                    "INSERT INTO pages (file_id, page_num, text) VALUES (?, ?, ?)",
                    (file_id, page_num, "\n\n".join(per_page[page_num])),
                )
        conn.execute("UPDATE files SET status='legacy', kind='pdf' WHERE id=?", (file_id,))


def setup(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        for stmt in TABLES_SQL:
            conn.execute(stmt)
        _ensure_columns(conn, "files", FILE_COLUMNS)
        _ensure_columns(conn, "conversations", CONVERSATION_COLUMNS)
        _ensure_columns(conn, "notes", {"fact_embeddings": "BLOB"})
        _migrate_legacy_files(conn)
        conn.commit()
    finally:
        conn.close()


def main() -> None:
    path = Path("data") / "anvitha.db"
    setup(path)
    print(f"Database ready at {path}.")


if __name__ == "__main__":
    main()
