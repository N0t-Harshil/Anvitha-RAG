//! SQLite schema. Same tables as the Python version, so an existing database opens unchanged.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Result;
use rusqlite::{params, Connection, OptionalExtension};

const TABLES: &str = "
CREATE TABLE IF NOT EXISTS files (id INTEGER PRIMARY KEY, filename TEXT, uploaded_at TIMESTAMP, total_pages INTEGER);
CREATE TABLE IF NOT EXISTS pages (id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL, page_num INTEGER NOT NULL,
    text TEXT NOT NULL, FOREIGN KEY (file_id) REFERENCES files(id));
CREATE INDEX IF NOT EXISTS idx_pages_file ON pages(file_id, page_num);
CREATE TABLE IF NOT EXISTS notes (path TEXT PRIMARY KEY, title TEXT, kind TEXT, content TEXT, hash TEXT,
    updated TIMESTAMP, embedding BLOB, embed_model TEXT, weight REAL DEFAULT 1.0);
CREATE TABLE IF NOT EXISTS passage_vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, name TEXT, created_at TIMESTAMP, last_used TIMESTAMP);
CREATE TABLE IF NOT EXISTS conversations (id INTEGER PRIMARY KEY, session_id TEXT, timestamp TIMESTAMP,
    user_query TEXT, final_answer TEXT, feedback REAL, FOREIGN KEY (session_id) REFERENCES sessions(session_id));
";

const COLUMNS: [(&str, &str, &str); 16] = [
    ("files", "sha256", "TEXT"),
    ("files", "stored_name", "TEXT"),
    ("files", "kind", "TEXT"),
    ("files", "status", "TEXT"),
    ("files", "sections", "INTEGER DEFAULT 0"),
    ("files", "topics", "INTEGER DEFAULT 0"),
    ("files", "facts", "INTEGER DEFAULT 0"),
    ("files", "ingest_seconds", "REAL"),
    ("files", "model", "TEXT"),
    ("files", "error", "TEXT"),
    ("conversations", "notes_used", "TEXT"),
    ("conversations", "citations", "TEXT"),
    ("conversations", "model", "TEXT"),
    ("conversations", "latency_ms", "REAL"),
    ("conversations", "removed", "TEXT"),
    ("notes", "fact_embeddings", "BLOB"),
];

fn exists(db: &Connection, sql: &str, p: impl rusqlite::Params) -> Result<bool> {
    Ok(db.query_row(sql, p, |_| Ok(())).optional()?.is_some())
}

/// Files ingested by the oldest (sentence/paragraph) version: rebuild page text from its paragraphs.
fn migrate_legacy(db: &Connection) -> Result<()> {
    if !exists(db, "SELECT 1 FROM sqlite_master WHERE type='table' AND name='paragraphs'", [])? {
        return Ok(());
    }
    let ids: Vec<i64> = db
        .prepare("SELECT id FROM files WHERE status IS NULL")?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    for id in ids {
        if !exists(db, "SELECT 1 FROM pages WHERE file_id=?1 LIMIT 1", [id])? {
            let mut per_page: BTreeMap<i64, Vec<String>> = BTreeMap::new();
            let mut stmt = db.prepare("SELECT page_num, text FROM paragraphs WHERE file_id=?1 ORDER BY id")?;
            let rows = stmt.query_map([id], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?)))?;
            for row in rows {
                let (page, text) = row?;
                let seen = per_page.entry(page).or_default();
                for para in text.unwrap_or_default().split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
                    if !seen.iter().any(|s| s == para) {
                        seen.push(para.to_string());
                    }
                }
            }
            for (page, paras) in per_page {
                db.execute(
                    "INSERT INTO pages (file_id, page_num, text) VALUES (?1, ?2, ?3)",
                    params![id, page, paras.join("\n\n")],
                )?;
            }
        }
        db.execute("UPDATE files SET status='legacy', kind='pdf' WHERE id=?1", [id])?;
    }
    Ok(())
}

pub fn open(path: &Path) -> Result<Connection> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let db = Connection::open(path)?;
    db.busy_timeout(std::time::Duration::from_secs(5))?;
    db.execute_batch(TABLES)?;
    for (table, column, definition) in COLUMNS {
        if !exists(&db, "SELECT 1 FROM pragma_table_info(?1) WHERE name=?2", [table, column])? {
            db.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {column} {definition}"))?;
        }
    }
    migrate_legacy(&db)?;
    Ok(db)
}

pub fn blob(vectors: &[Vec<f32>]) -> Vec<u8> {
    vectors.iter().flatten().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn floats(blob: &[u8]) -> Vec<f32> {
    blob.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
