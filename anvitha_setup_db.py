import json
import os
import sqlite3
from pathlib import Path

DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "anvitha.db"

TABLES_SQL = [
    """
    CREATE TABLE IF NOT EXISTS files (
        id INTEGER PRIMARY KEY,
        filename TEXT,
        uploaded_at TIMESTAMP,
        total_pages INTEGER,
        total_sentences INTEGER,
        total_paragraphs INTEGER,
        doc_type TEXT,
        tags TEXT,
        quality_score REAL,
        flag_low_quality INTEGER,
        flag_outdated INTEGER,
        flag_primary_source INTEGER
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS sentences (
        id INTEGER PRIMARY KEY,
        file_id INTEGER,
        page_num INTEGER,
        paragraph_id INTEGER,
        text TEXT,
        embedding_idx INTEGER,
        FOREIGN KEY (file_id) REFERENCES files(id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS paragraphs (
        id INTEGER PRIMARY KEY,
        file_id INTEGER,
        page_num INTEGER,
        text TEXT,
        embedding_idx INTEGER,
        FOREIGN KEY (file_id) REFERENCES files(id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS structure_nodes (
        id INTEGER PRIMARY KEY,
        file_id INTEGER,
        node_type TEXT,
        title TEXT,
        page_num INTEGER,
        parent_id INTEGER,
        FOREIGN KEY (file_id) REFERENCES files(id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS query_log (
        id INTEGER PRIMARY KEY,
        query_text TEXT,
        query_embedding_idx INTEGER,
        retrieved_chunks TEXT,
        user_feedback REAL,
        timestamp TIMESTAMP,
        latency_ms REAL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        name TEXT,
        created_at TIMESTAMP,
        last_used TIMESTAMP
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS conversations (
        id INTEGER PRIMARY KEY,
        session_id TEXT,
        timestamp TIMESTAMP,
        user_query TEXT,
        retrieved_chunks TEXT,
        draft1 TEXT,
        draft2 TEXT,
        draft3 TEXT,
        draft4 TEXT,
        draft5 TEXT,
        final_answer TEXT,
        feedback REAL,
        FOREIGN KEY (session_id) REFERENCES sessions(session_id)
    );
    """,
]


def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict) -> None:
    info = conn.execute(f"PRAGMA table_info({table})").fetchall()
    existing = {row[1] for row in info}
    for name, definition in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    try:
        for stmt in TABLES_SQL:
            conn.execute(stmt)
        _ensure_columns(
            conn,
            "files",
            {
                "doc_type": "TEXT",
                "tags": "TEXT",
                "quality_score": "REAL",
                "flag_low_quality": "INTEGER",
                "flag_outdated": "INTEGER",
                "flag_primary_source": "INTEGER",
            },
        )
        _ensure_columns(conn, "query_log", {"latency_ms": "REAL"})
        conn.commit()
    finally:
        conn.close()

    (DATA_DIR / "pathway_weights.json").write_text(json.dumps({}, indent=2))
    (DATA_DIR / "concept_graph.json").write_text(json.dumps({"edges": []}, indent=2))
    (DATA_DIR / "emergent_topics.json").write_text(json.dumps({"topics": []}, indent=2))
    (DATA_DIR / "query_state.json").write_text(json.dumps({"query_count": 0}, indent=2))

    print("Database and state files initialized in data/.")


if __name__ == "__main__":
    main()
