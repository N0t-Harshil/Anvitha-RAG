//! The engine: builds a linked Markdown vault from your files and answers questions from it.
//!
//! Ingest:  file -> pages -> sections -> model topics (JSON) -> grounding filter
//!          -> merge into topic notes -> link -> summaries -> index.md + log.md
//! Answer:  question -> score topic notes (embeddings + BM25) -> relevance gate
//!          -> facts + page excerpts -> streamed answer -> checked and cited
//!
//! Locks: `vault` before `db`, and never held across an await. `write` serialises vault changes.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use futures::stream::{self, StreamExt};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};

use crate::brain;
use crate::checker::{self, Checker, Judge};
use crate::llm::{self, Chat, Embed, HttpChat, HttpEmbed, Message};
use crate::read;
use crate::rules::{self, Extracted, NOT_IN_VAULT};
use crate::text::{self, content_tokens, Page, Section, Tokens};
use crate::vault::{
    now_stamp, sha256_hex, title_key, Citation, Fact, NoteChange, SourceNote, TopicNote, Vault, ORIGINALS_DIR, SOURCE_PREFIX,
};
use crate::db;

pub type Emit<'a> = &'a (dyn Fn(Value) + Send + Sync);

/// Deliberately short: of the wordings tried, a small model admits most often with this one that it cannot answer.
const ANSWER_RULES: &str = "Answer ONLY from the context below. If the context does not contain the answer, reply \
    that it is not in the documents. Never use outside knowledge.";
/// Passages of the files an answer is written from.
const PASSAGES: usize = 4;
const PASSAGE_WORDS: usize = 400;

pub const ANSWER_STYLES: [(&str, &str); 5] = [
    ("concise", "Answer concisely."),
    ("detailed", "Give a thorough answer with short paragraphs."),
    ("bullets", "Answer as a short bulleted list."),
    ("step-by-step", "Answer as numbered steps."),
    ("simple", "Explain in plain, simple language for a beginner."),
];

pub fn default_config() -> Value {
    json!({
        "llm": {"provider": "ollama", "model": "qwen3.5:0.8b", "base_url": "", "num_ctx": 8192,
                "temperature": 0.1, "timeout_seconds": 300, "concurrency": 1},
        "embedding": {"provider": "ollama", "model": "nomic-embed-text", "base_url": "", "batch_size": 32},
        "ingest": {"section_words": 400, "max_topics_per_section": 4, "max_facts_per_topic": 6,
                   "min_fact_support": 0.6, "merge_threshold": 0.86, "link_threshold": 0.72, "fact_link_threshold": 0.86, "max_related": 8},
        "answer": {"style": "concise", "candidates": 6, "max_notes": 3, "min_score": 0.42, "strong_score": 0.65,
                   "llm_pick": false, "keep_ratio": 0.8, "history_turns": 3, "only_from_files": true},
        "server": {"host": "127.0.0.1", "port": 7860, "open_browser": true}
    })
}

fn merge(base: &mut Value, over: &Value) {
    match (base.as_object_mut(), over.as_object()) {
        (Some(b), Some(o)) => {
            for (k, v) in o {
                merge(b.entry(k.clone()).or_insert(Value::Null), v);
            }
        }
        _ => *base = over.clone(),
    }
}

fn topic_schema() -> Value {
    json!({"type": "object", "required": ["topics"], "properties": {"topics": {"type": "array", "items": {
        "type": "object", "required": ["title", "summary", "facts"], "properties": {
            "title": {"type": "string"}, "aliases": {"type": "array", "items": {"type": "string"}},
            "summary": {"type": "string"}, "facts": {"type": "array", "items": {"type": "string"}}}}}}})
}

fn summary_schema() -> Value {
    json!({"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]})
}

fn str_list(v: &Value) -> impl Iterator<Item = &str> {
    v.as_array().into_iter().flatten().filter_map(Value::as_str)
}

fn summary_of(raw: &str) -> String {
    let data = llm::parse_json(raw).unwrap_or_default();
    rules::clean_sentence(data["summary"].as_str().unwrap_or(""))
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x * y) as f64).sum()
}

fn file_stem(name: &str) -> String {
    Path::new(name).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

#[derive(Default)]
struct Models {
    llm: Option<Arc<dyn Chat>>,
    embed: Option<Arc<dyn Embed>>,
}

struct Found {
    passages: Vec<Passage>,
    order: Vec<usize>,
    query: String,
    /// Closest passage by meaning, and whether any passage shares a word with the question.
    meaning: f64,
    words: bool,
    /// A passage reached by following a link from the top results.
    linked: Option<usize>,
    /// How many of the first passages are the user's own corrections.
    taught: usize,
}

struct Ranked {
    note: TopicNote,
    score: f64,
}

pub struct Engine {
    config_path: PathBuf,
    env_path: PathBuf,
    pub vault_dir: PathBuf,
    config: RwLock<Value>,
    models: RwLock<Models>,
    db: Mutex<Connection>,
    vault: Mutex<Vault>,
    write: tokio::sync::Mutex<()>,
    session: Mutex<Option<String>>,
    checker_dir: PathBuf,
    judge: Mutex<Option<Arc<dyn Judge>>>,
}

impl Engine {
    pub fn open(config_path: &Path, data_dir: &Path, env_path: &Path) -> Result<Engine> {
        let user: Value = fs::read_to_string(config_path)
            .ok()
            .and_then(|s| serde_json::from_str(s.trim_start_matches('\u{feff}')).ok())
            .unwrap_or_default();
        let mut config = default_config();
        for (k, v) in user.as_object().into_iter().flatten() {
            if config.get(k).is_some() {
                merge(&mut config[k], v);
            }
        }
        load_env(env_path);
        let conn = db::open(&data_dir.join("anvitha.db"))?;
        let vault_dir = data_dir.join("vault");
        let mut vault = Vault::open(&vault_dir)?;
        let changes = vault.scan_external_edits(&conn)?;
        if !changes.is_empty() {
            log_external(&vault, &changes)?;
        }
        let engine = Engine {
            config_path: config_path.into(),
            env_path: env_path.into(),
            vault_dir,
            config: RwLock::new(config),
            models: RwLock::default(),
            db: Mutex::new(conn),
            vault: Mutex::new(vault),
            write: Default::default(),
            session: Mutex::new(None),
            checker_dir: data_dir.join("checker"),
            judge: Mutex::new(None),
        };
        engine.build_models();
        Ok(engine)
    }

    /// The answer checker, loaded on first use. None until it has been downloaded.
    async fn judge(&self) -> Result<Option<Arc<dyn Judge>>> {
        if let Some(judge) = self.judge.lock().unwrap_or_else(|p| p.into_inner()).clone() {
            return Ok(Some(judge));
        }
        if !checker::installed(&self.checker_dir) {
            return Ok(None);
        }
        let dir = self.checker_dir.clone();
        let judge: Arc<dyn Judge> = Arc::new(tokio::task::spawn_blocking(move || Checker::load(&dir)).await??);
        *self.judge.lock().unwrap_or_else(|p| p.into_inner()) = Some(judge.clone());
        Ok(Some(judge))
    }

    pub fn set_judge(&self, judge: Arc<dyn Judge>) {
        *self.judge.lock().unwrap_or_else(|p| p.into_inner()) = Some(judge);
    }

    pub async fn install_checker(&self, progress: &(dyn Fn(u64) + Send + Sync)) -> Result<()> {
        checker::install(&self.checker_dir, progress).await
    }

    fn db(&self) -> MutexGuard<'_, Connection> {
        self.db.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn vault(&self) -> MutexGuard<'_, Vault> {
        self.vault.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn cfg(&self, section: &str) -> Value {
        self.config.read().unwrap()[section].clone()
    }

    fn build_models(&self) {
        let llm = HttpChat::new(&self.cfg("llm")).ok().map(|c| Arc::new(c) as Arc<dyn Chat>);
        let embed = HttpEmbed::new(&self.cfg("embedding")).ok().map(|e| Arc::new(e) as Arc<dyn Embed>);
        *self.models.write().unwrap() = Models { llm, embed };
    }

    /// Replace the models (tests use scripted fakes).
    pub fn set_models(&self, llm: Arc<dyn Chat>, embed: Arc<dyn Embed>) {
        *self.models.write().unwrap() = Models { llm: Some(llm), embed: Some(embed) };
    }

    pub fn set_config(&self, section: &str, key: &str, value: Value) {
        self.config.write().unwrap()[section][key] = value;
    }

    fn require_models(&self) -> Result<(Arc<dyn Chat>, Arc<dyn Embed>)> {
        let m = self.models.read().unwrap();
        let llm = match &m.llm {
            Some(l) => l.clone(),
            None => return Err(HttpChat::new(&self.cfg("llm")).err().unwrap_or_else(|| anyhow!("No answer model."))),
        };
        let embed = match &m.embed {
            Some(e) => e.clone(),
            None => {
                return Err(HttpEmbed::new(&self.cfg("embedding")).err().unwrap_or_else(|| anyhow!("No embedding model.")))
            }
        };
        Ok((llm, embed))
    }

    pub async fn warmup(&self) {
        // Rewritten at every start, so an older vault gets a map and a newer version's improvements.
        {
            let _writing = self.write.lock().await;
            if let Err(e) = self.write_map().await {
                eprintln!("Could not write the map: {e}");
            }
        }
        let llm = self.models.read().unwrap().llm.clone();
        if let Some(llm) = llm {
            llm.warmup().await;
        }
    }

    // ------------------------------------------------------------------
    // Note embeddings
    // ------------------------------------------------------------------

    /// Embed topic notes whose embedding is missing or was made with another model.
    /// With `only`, those notes are re-embedded regardless.
    async fn ensure_embeddings(&self, only: Option<&[String]>) -> Result<()> {
        let (_, embed) = self.require_models()?;
        let label = embed.label();
        // One vector for the note (title + summary) and one per fact, in a single batch.
        let (mut texts, mut spans) = (vec![], vec![]);
        {
            let vault = self.vault();
            let db = self.db();
            let mut fresh = db.prepare(
                "SELECT 1 FROM notes WHERE path=?1 AND embedding IS NOT NULL AND fact_embeddings IS NOT NULL \
                 AND embed_model=?2",
            )?;
            for (key, note) in &vault.topics {
                let path = vault.path_for(note);
                let wanted = match only {
                    Some(keys) => keys.contains(key),
                    None => !fresh.exists(params![path, label])?,
                };
                if wanted {
                    let start = texts.len();
                    texts.push(note.embedding_text());
                    texts.extend(note.facts.iter().map(|f| f.text.clone()));
                    spans.push((path, start, texts.len()));
                }
            }
        }
        if spans.is_empty() {
            return Ok(());
        }
        let vectors = embed.embed(&texts, false).await?;
        let db = self.db();
        for (path, a, b) in spans {
            db.execute(
                "UPDATE notes SET embedding=?1, fact_embeddings=?2, embed_model=?3 WHERE path=?4",
                params![db::blob(&vectors[a..a + 1]), db::blob(&vectors[a + 1..b]), label, path],
            )?;
        }
        Ok(())
    }

    /// (title_key, note vector, fact vectors) for every embedded topic.
    // shortcut: read from SQLite on every query; cache in memory if a vault reaches thousands of notes.
    fn embeddings(&self, vault: &Vault) -> Result<Vec<(String, Vec<f32>, Vec<f32>)>> {
        let db = self.db();
        let mut stmt = db.prepare("SELECT embedding, fact_embeddings FROM notes WHERE path=?1")?;
        let mut out = vec![];
        for (key, note) in &vault.topics {
            let row = stmt
                .query_row([vault.path_for(note)], |r| {
                    Ok((r.get::<_, Option<Vec<u8>>>(0)?, r.get::<_, Option<Vec<u8>>>(1)?))
                })
                .optional()?;
            if let Some((Some(note_vec), facts)) = row {
                out.push((key.clone(), db::floats(&note_vec), db::floats(&facts.unwrap_or_default())));
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------
    // Files
    // ------------------------------------------------------------------

    pub fn list_files(&self) -> Result<Vec<Value>> {
        let db = self.db();
        let mut rows = query_json(&db, "SELECT * FROM files ORDER BY id DESC", [])?;
        for row in &mut rows {
            let available = row["stored_name"]
                .as_str()
                .is_some_and(|s| self.vault_dir.join(ORIGINALS_DIR).join(s).exists());
            row["original_available"] = json!(available);
        }
        Ok(rows)
    }

    pub fn original_path(&self, name: &str) -> Result<PathBuf> {
        let plain = Path::new(name).file_name().is_some_and(|f| f == Path::new(name).as_os_str());
        let path = self.vault_dir.join(ORIGINALS_DIR).join(name);
        if !plain || !path.is_file() {
            bail!("Not found: {name}");
        }
        Ok(path)
    }

    fn unique_original_name(&self, name: &str) -> String {
        let base = Path::new(name).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        let base: String = base
            .chars()
            .map(|c| if "<>:\"/\\|?*#[]^".contains(c) || c.is_control() { '_' } else { c })
            .collect();
        let base = match base.trim().trim_matches('.') {
            "" => "document".to_string(),
            _ => base.trim().to_string(),
        };
        let stem = file_stem(&base);
        let ext = Path::new(&base).extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
        let mut candidate = base.clone();
        let mut n = 2;
        while self.vault_dir.join(ORIGINALS_DIR).join(&candidate).exists() {
            candidate = format!("{stem} ({n}){ext}");
            n += 1;
        }
        candidate
    }

    /// Copy a file into the vault and build/merge its topic notes.
    pub async fn ingest(&self, path: &Path, display_name: Option<&str>, emit: Emit<'_>) -> Result<Value> {
        self.require_models()?;
        let name = display_name
            .map(str::to_string)
            .or_else(|| path.file_name().map(|f| f.to_string_lossy().into_owned()))
            .ok_or_else(|| anyhow!("Not a file."))?;
        read::check_supported(&name)?;
        read::check_size(path)?;
        let data = fs::read(path).map_err(|e| anyhow!("Could not read {name}: {e}"))?;
        let sha = sha256_hex(&data);
        let dup: Option<(i64, String)> = self
            .db()
            .query_row("SELECT id, filename FROM files WHERE sha256=?1", [&sha], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()?;
        if let Some((id, existing)) = dup {
            emit(json!({"stage": "skipped", "message": format!("{name} is already in the vault as {existing}.")}));
            return Ok(json!({"file_id": id, "skipped": true}));
        }

        let stored = self.unique_original_name(&name);
        let dest = self.vault_dir.join(ORIGINALS_DIR).join(&stored);
        fs::write(&dest, &data)?;
        drop(data);
        emit(json!({"stage": "reading", "message": format!("Reading {name}")}));
        let source = dest.clone();
        let read = tokio::task::spawn_blocking(move || read::document(&source)).await?;
        let doc = match read {
            Ok(doc) if doc.pages.iter().any(|p| !p.text.trim().is_empty()) => doc,
            other => {
                let _ = fs::remove_file(&dest);
                match other {
                    Err(e) => bail!("Could not read {name}: {e}"),
                    Ok(_) => bail!("{name} has no extractable text (scanned PDFs need OCR first)."),
                }
            }
        };

        let file_id = {
            let mut db = self.db();
            let tx = db.transaction()?;
            tx.execute(
                "INSERT INTO files (filename, uploaded_at, total_pages, sha256, stored_name, kind, status) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'processing')",
                params![stored, now_stamp(), doc.pages.len() as i64, sha, stored, doc.kind],
            )?;
            let id = tx.last_insert_rowid();
            for p in &doc.pages {
                tx.execute("INSERT INTO pages (file_id, page_num, text) VALUES (?1, ?2, ?3)", params![id, p.num, p.text])?;
            }
            tx.commit()?;
            id
        };
        self.build_vault_for_file(file_id, emit).await
    }

    /// Turn a stored file's pages into topic notes. Also used to retry and to rebuild legacy files.
    pub async fn build_vault_for_file(&self, file_id: i64, emit: Emit<'_>) -> Result<Value> {
        self.require_models()?;
        let result = self.build(file_id, emit).await;
        if let Err(e) = &result {
            let message: String = e.to_string().chars().take(500).collect();
            self.db().execute("UPDATE files SET status='error', error=?1 WHERE id=?2", params![message, file_id])?;
        }
        result
    }

    async fn build(&self, file_id: i64, emit: Emit<'_>) -> Result<Value> {
        let (llm, _) = self.require_models()?;
        let (filename, kind, status, sha, original, pages) = {
            let db = self.db();
            let row = db
                .query_row(
                    "SELECT filename, IFNULL(kind,'pdf'), IFNULL(status,''), IFNULL(sha256,''), \
                     IFNULL(stored_name,'') <> '' FROM files WHERE id=?1",
                    [file_id],
                    |r| {
                        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                            r.get::<_, String>(3)?, r.get::<_, bool>(4)?))
                    },
                )
                .optional()?
                .ok_or_else(|| anyhow!("File {file_id} not found."))?;
            let pages: Vec<Page> = db
                .prepare("SELECT page_num, text FROM pages WHERE file_id=?1 ORDER BY page_num")?
                .query_map([file_id], |r| Ok(Page { num: r.get(0)?, text: r.get(1)? }))?
                .collect::<rusqlite::Result<_>>()?;
            db.execute("UPDATE files SET status='processing', error=NULL WHERE id=?1", [file_id])?;
            (row.0, row.1, row.2, row.3, row.4, pages)
        };
        let started = Instant::now();
        let target = self.cfg("ingest")["section_words"].as_f64().unwrap_or(400.0);
        let sections = text::build_sections(&pages, target as usize, (target * 1.55) as usize);
        let n = sections.len();
        let plural = if n == 1 { "" } else { "s" };
        emit(json!({"stage": "sections", "message": format!("Split into {n} section{plural}"), "total": n, "done": 0}));

        let _writing = self.write.lock().await;
        self.ensure_embeddings(None).await?;
        let (_, embed) = self.require_models()?;
        let heads: Vec<String> = sections.iter().map(|s| s.text().chars().take(2000).collect()).collect();
        let vectors = embed.embed(&heads, false).await?;
        let hints: Vec<Vec<String>> = {
            let vault = self.vault();
            let known = self.embeddings(&vault)?;
            vectors.iter().map(|v| similar_titles(&vault, &known, v, 12)).collect()
        };
        let concurrency = self.cfg("llm")["concurrency"].as_u64().unwrap_or(1).max(1) as usize;
        let done = Mutex::new(0);
        // Collected first: a closure inside the stream makes this future unusable across threads.
        let jobs: Vec<_> = sections
            .iter()
            .zip(hints)
            .map(|(section, hints)| {
                let (llm, done, filename, kind) = (&llm, &done, &filename, &kind);
                async move {
                    let out = self.extract_topics(llm.as_ref(), filename, kind, section, &hints).await?;
                    let mut done = done.lock().unwrap();
                    *done += 1;
                    emit(json!({"stage": "extracting", "done": *done, "total": n,
                                "message": format!("Section {done}/{n}: {} topic(s)", out.0.len(), done = *done)}));
                    Ok(out)
                }
            })
            .collect();
        let results: Vec<Result<(Vec<Extracted>, usize)>> = stream::iter(jobs).buffered(concurrency).collect().await;
        let mut extracted = vec![];
        let mut dropped = 0;
        for r in results {
            let (topics, d) = r?;
            extracted.extend(topics);
            dropped += d;
        }

        emit(json!({"stage": "merging", "message": format!("Merging {} topics into the vault", extracted.len())}));
        let mut merged = self.merge_into_vault(&filename, extracted).await?;
        emit(json!({"stage": "summaries", "message": "Updating summaries and links"}));
        merged.changes.extend(self.refresh_summaries(llm.as_ref(), &merged.existing).await?);
        self.ensure_embeddings(Some(&merged.touched)).await?;
        merged.changes.extend(self.connect(&merged.touched)?);
        let source = self.write_source_note(llm.as_ref(), &filename, &sha, pages.len(), &sections, original).await?;
        merged.changes.push(source);

        let elapsed = started.elapsed().as_secs_f64();
        let (topics, created, existing, facts) =
            (merged.touched.len(), merged.created, merged.merged, merged.facts);
        let unit = match kind.as_str() {
            "pdf" => "pages",
            "slides" => "slides",
            _ => "parts",
        };
        {
            let vault = self.vault();
            vault.write_index()?;
            vault.append_log(
                if status == "legacy" { "rebuild" } else { "ingest" },
                &filename,
                &format!("system · {}", llm.label()),
                &dedupe(merged.changes),
                &format!(
                    "{} {unit}, {n} sections, {topics} topics ({created} new, {existing} merged), {facts} facts kept, \
                     {dropped} ungrounded facts dropped, {elapsed:.0}s",
                    pages.len()
                ),
            )?;
        }
        self.write_map().await?;
        self.db().execute(
            "UPDATE files SET status='ready', sections=?1, topics=?2, facts=?3, ingest_seconds=?4, model=?5 WHERE id=?6",
            params![n as i64, topics as i64, facts as i64, elapsed, llm.label(), file_id],
        )?;
        let result = json!({"file_id": file_id, "filename": filename, "sections": n,
                            "seconds": (elapsed * 10.0).round() / 10.0, "topics": topics, "created": created,
                            "merged": existing, "facts": facts, "dropped": dropped});
        if topics == 0 {
            emit(json!({"stage": "done", "warning": true, "result": result, "message":
                format!("No topics were found in {filename}. Use Build notes to try again, or a larger model.")}));
        } else {
            emit(json!({"stage": "done", "message": format!("{filename}: {topics} topics, {facts} facts"),
                        "result": result}));
        }
        Ok(result)
    }

    async fn extract_topics(&self, llm: &dyn Chat, filename: &str, kind: &str, section: &Section,
                            hints: &[String]) -> Result<(Vec<Extracted>, usize)> {
        let cfg = self.cfg("ingest");
        let max_topics = cfg["max_topics_per_section"].as_u64().unwrap_or(4) as usize;
        let max_facts = cfg["max_facts_per_topic"].as_u64().unwrap_or(6) as usize;
        let min_support = cfg["min_fact_support"].as_f64().unwrap_or(0.6);
        let unit = match kind {
            "pdf" => "pages",
            "slides" => "slides",
            _ => "parts",
        };
        let (start, end) = (section.page_start(), section.page_end());
        let span = if start == end { start.to_string() } else { format!("{start}-{end}") };
        let hint_text = if hints.is_empty() {
            String::new()
        } else {
            format!(
                "\nExisting topics in the vault (reuse one of these exact titles when the text is about it):\n{}",
                hints.join("; ")
            )
        };
        let body = section.text();
        let system = "You build a knowledge base from documents. You extract topics and facts that are explicitly \
                      stated in the text. You never add outside knowledge. You reply with JSON only.";
        let prompt = format!(
            "Document: {filename}\nSection: {heading} ({unit} {span})\n\nTEXT:\n\"\"\"\n{body}\n\"\"\"\n\n\
             List the main topics of this text (at most {max_topics}). For each topic give:\n\
             - title: a short specific noun phrase (1-5 words), like a wiki page title\n\
             - aliases: other names the text uses for it (can be empty)\n\
             - summary: one sentence describing the topic, based only on the text\n\
             - facts: up to {max_facts} facts from the text. Each fact is one complete sentence that names its \
             subject and keeps the exact numbers, names and terms used in the text.\n\
             Skip generic titles like Introduction or Conclusion.{hint_text}\n\n\
             Reply as: {{\"topics\":[{{\"title\":\"...\",\"aliases\":[],\"summary\":\"...\",\"facts\":[\"...\"]}}]}}",
            heading = section.heading
        );
        let raw = llm.complete(system, &prompt, Some(&topic_schema()), 1400).await?;
        let data = llm::parse_json(&raw).unwrap_or_default();
        let doc_name: String = file_stem(filename).replace(['-', '_'], " ");
        let source_tokens = content_tokens(&body);
        let body_lower = body.to_lowercase();
        let mut dropped = 0;
        let mut topics = vec![];
        for item in data["topics"].as_array().into_iter().flatten().take(max_topics + 2) {
            let mut title = rules::clean_title(item["title"].as_str().unwrap_or(""));
            if !title.is_empty() && title_key(&title) == title_key(&doc_name) {
                title = rules::strip_doc_words(&title); // "Heat Pump Notes" -> "Heat Pump"
            }
            if title.is_empty() || rules::is_generic_title(&title) {
                continue;
            }
            let mut facts: Vec<Fact> = vec![];
            for f in str_list(&item["facts"]).take(max_facts + 2) {
                let claim = rules::clean_sentence(f);
                let len = claim.chars().count();
                let lower = claim.to_lowercase();
                let meta = ["this ", "the "].iter().any(|a| {
                    ["document", "text", "section", "file", "paper"].iter().any(|w| {
                        lower.strip_prefix(a).and_then(|r| r.strip_prefix(w))
                            .is_some_and(|r| !r.starts_with(char::is_alphanumeric))
                    })
                });
                if !(15..=500).contains(&len) || meta || facts.iter().any(|s| text::jaccard(&claim, &s.text) > 0.8) {
                    continue;
                }
                if text::support_score(&claim, &source_tokens) < min_support || !text::numbers_supported(&claim, &body) {
                    dropped += 1;
                    continue;
                }
                let page = text::best_page(&claim, section);
                facts.push(Fact::new(claim, vec![Citation::new(filename, Some(page))]));
            }
            if facts.is_empty() {
                continue;
            }
            let mut summary = rules::clean_sentence(item["summary"].as_str().unwrap_or(""));
            if summary.is_empty()
                || text::support_score(&summary, &source_tokens) < 0.5
                || !text::numbers_supported(&summary, &body)
            {
                summary = facts[0].text.clone();
            }
            let aliases: Vec<String> = str_list(&item["aliases"])
                .map(rules::clean_title)
                .filter(|a| !a.is_empty() && title_key(a) != title_key(&title) && body_lower.contains(&a.to_lowercase()))
                .take(4)
                .collect();
            topics.push(Extracted { title, aliases, summary, facts, section: section.index });
        }
        Ok((rules::reassign_facts(topics), dropped))
    }

    async fn merge_into_vault(&self, _filename: &str, extracted: Vec<Extracted>) -> Result<Merged> {
        let (_, embed) = self.require_models()?;
        let cfg = self.cfg("ingest");
        let threshold = cfg["merge_threshold"].as_f64().unwrap_or(0.86);
        let max_related = cfg["max_related"].as_u64().unwrap_or(8) as usize;
        let texts: Vec<String> = extracted
            .iter()
            .map(|t| {
                let alias = if t.aliases.is_empty() {
                    String::new()
                } else {
                    format!("Also called: {}. ", t.aliases.join(", "))
                };
                format!("{}. {alias}{}", t.title, t.summary)
            })
            .collect();
        let vectors = if texts.is_empty() { vec![] } else { embed.embed(&texts, false).await? };

        let mut vault = self.vault();
        let known = self.embeddings(&vault)?;
        let before: HashSet<String> = vault.topics.keys().cloned().collect();
        let mut new_vectors: Vec<(String, Vec<f32>)> = vec![];
        let mut out = Merged::default();
        let mut by_section: BTreeMap<usize, Vec<String>> = BTreeMap::new();

        for (topic, vector) in extracted.into_iter().zip(vectors) {
            let found = vault.find(&topic.title, &topic.aliases).or_else(|| {
                known
                    .iter()
                    .map(|(k, v, _)| (k, v))
                    .chain(new_vectors.iter().map(|(k, v)| (k, v)))
                    .filter(|(k, v)| v.len() == vector.len() && vault.topics.contains_key(*k))
                    .map(|(k, v)| (k, dot(v, &vector)))
                    .filter(|(_, s)| *s >= threshold)
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(k, _)| k.clone())
            });
            let key = match found {
                None => {
                    let mut note = TopicNote::new(topic.title.clone());
                    note.summary = topic.summary.clone();
                    note.aliases = topic.aliases.clone();
                    let key = title_key(&note.title);
                    vault.topics.insert(key.clone(), note);
                    new_vectors.push((key.clone(), vector));
                    out.created += 1;
                    key
                }
                Some(key) => {
                    if before.contains(&key) {
                        out.merged += 1;
                        if !out.existing.contains(&key) {
                            out.existing.push(key.clone());
                        }
                    }
                    let note = vault.topics.get_mut(&key).unwrap();
                    for alias in std::iter::once(&topic.title).chain(&topic.aliases) {
                        let k = title_key(alias);
                        if k != key && note.aliases.iter().all(|a| title_key(a) != k) {
                            note.aliases.push(alias.clone());
                        }
                    }
                    note.aliases.truncate(6);
                    key
                }
            };
            let note = vault.topics.get_mut(&key).unwrap();
            out.facts += topic.facts.len();
            for mut fact in topic.facts {
                match note.facts.iter_mut().find(|f| rules::same_fact(&f.text, &fact.text)) {
                    Some(f) => f.add_citation(fact.citations.remove(0)),
                    None => note.facts.push(fact),
                }
            }
            let title = note.title.clone();
            let titles = by_section.entry(topic.section).or_default();
            if !titles.contains(&title) {
                titles.push(title);
            }
            if !out.touched.contains(&key) {
                out.touched.push(key);
            }
        }

        // Topics that appear together in a section are related.
        for titles in by_section.values() {
            for t in titles {
                let Some(note) = vault.topics.get_mut(&title_key(t)) else { continue };
                for other in titles.iter().filter(|o| *o != t) {
                    if !note.related.contains(other) && note.related.len() < max_related {
                        note.related.push(other.clone());
                    }
                }
            }
        }
        let db = self.db();
        for key in &out.touched {
            let note = vault.topics[key].clone();
            out.changes.push(vault.save_topic(&db, note)?);
        }
        Ok(out)
    }

    /// Rewrite the summary of existing notes that received facts from a new source.
    async fn refresh_summaries(&self, llm: &dyn Chat, keys: &[String]) -> Result<Vec<NoteChange>> {
        let mut changes = vec![];
        for key in keys {
            let Some(note) = self.vault().topics.get(key).cloned() else { continue };
            let facts = note.facts.iter().take(14).map(|f| format!("- {}", f.text)).collect::<Vec<_>>().join("\n");
            let prompt = format!(
                "Topic: {}\nFacts:\n{facts}\n\nWrite a 1-2 sentence summary of this topic using only these facts. \
                 Reply as {{\"summary\":\"...\"}}",
                note.title
            );
            let system = "You summarise knowledge-base notes. Reply with JSON only.";
            let Ok(raw) = llm.complete(system, &prompt, Some(&summary_schema()), 300).await else { continue };
            let summary = summary_of(&raw);
            let all = note.facts.iter().map(|f| f.text.as_str()).collect::<Vec<_>>().join(" ");
            let mut note = note;
            if !summary.is_empty()
                && text::support_score(&summary, &content_tokens(&all)) >= 0.6
                && text::numbers_supported(&summary, &all)
            {
                note.summary = summary;
            }
            let mut vault = self.vault();
            changes.push(vault.save_topic(&self.db(), note)?);
        }
        Ok(changes)
    }

    /// Grow the web of links: connect each touched note to its closest topics, by the whole note or by any
    /// single pair of facts, then give every link in the vault its reason and sources.
    fn connect(&self, keys: &[String]) -> Result<Vec<NoteChange>> {
        let cfg = self.cfg("ingest");
        let threshold = cfg["link_threshold"].as_f64().unwrap_or(0.72);
        let fact_threshold = cfg["fact_link_threshold"].as_f64().unwrap_or(0.86);
        let max_related = cfg["max_related"].as_u64().unwrap_or(8) as usize;
        let mut vault = self.vault();
        let known = self.embeddings(&vault)?;
        let by_key: HashMap<&str, (&[f32], &[f32])> =
            known.iter().map(|(k, v, f)| (k.as_str(), (v.as_slice(), f.as_slice()))).collect();
        for key in keys {
            let Some(&(vector, facts)) = by_key.get(key.as_str()) else { continue };
            let size = vector.len();
            if size == 0 {
                continue;
            }
            // How strongly each other note is connected, as a margin over its threshold.
            let mut near: Vec<(&str, f64)> = by_key
                .iter()
                .filter(|(k, (v, _))| **k != key && v.len() == size)
                .filter_map(|(k, (v, others))| {
                    let whole = dot(v, vector) - threshold;
                    let pair = facts
                        .chunks(size)
                        .flat_map(|a| others.chunks(size).map(move |b| dot(a, b)))
                        .fold(0.0, f64::max)
                        - fact_threshold;
                    let margin = whole.max(pair);
                    (margin >= 0.0).then_some((*k, margin))
                })
                .collect();
            near.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
            for (other, _) in near.into_iter().take(4) {
                for (from, to) in [(key.as_str(), other), (other, key.as_str())] {
                    let title = vault.topics[to].title.clone();
                    let note = vault.topics.get_mut(from).unwrap();
                    if !note.related.contains(&title) && note.related.len() < max_related {
                        note.related.push(title);
                    }
                }
            }
        }

        // The reason for a link: the fact over there closest to anything here, with a nudge towards another file.
        // shortcut: recomputed for the whole vault each time; keep per changed note past a few thousand topics.
        let mut reasons: Vec<(String, BTreeMap<String, Fact>)> = vec![];
        for (key, note) in &vault.topics {
            let mine = note.sources();
            let mut why = BTreeMap::new();
            for title in &note.related {
                let other_key = title_key(title);
                let Some(other) = vault.topics.get(&other_key) else { continue };
                let vectors = by_key.get(key.as_str()).zip(by_key.get(other_key.as_str()));
                let best = other.facts.iter().enumerate().map(|(i, fact)| {
                    let close = vectors.map_or(0.0, |((v, here), (_, there))| {
                        let Some(b) = there.chunks(v.len().max(1)).nth(i) else { return 0.0 };
                        here.chunks(v.len().max(1)).map(|a| dot(a, b)).fold(0.0, f64::max)
                    });
                    let new_file = fact.citations.iter().any(|c| !mine.contains(&c.source));
                    (close + if new_file { 0.05 } else { 0.0 }, fact)
                });
                if let Some((_, fact)) = best.max_by(|a, b| a.0.total_cmp(&b.0)) {
                    why.insert(title.clone(), fact.clone());
                }
            }
            reasons.push((key.clone(), why));
        }

        let db = self.db();
        let mut changes = vec![];
        for (key, why) in reasons {
            let mut note = vault.topics[&key].clone();
            note.why = why;
            changes.push(vault.save_topic(&db, note)?);
        }
        Ok(changes)
    }

    async fn write_source_note(&self, llm: &dyn Chat, filename: &str, sha: &str, page_count: usize,
                               sections: &[Section], original: bool) -> Result<NoteChange> {
        let (topics, listing, names) = {
            let vault = self.vault();
            let mut topics: Vec<(String, Vec<i64>)> = vault
                .topics
                .values()
                .filter(|n| n.sources().iter().any(|s| s == filename))
                .map(|n| (n.title.clone(), n.pages_for(filename)))
                .collect();
            topics.sort_by(|a, b| (a.1.first(), &a.0).cmp(&(b.1.first(), &b.0)));
            let listing = topics
                .iter()
                .take(15)
                .filter_map(|(t, _)| vault.get(t))
                .map(|n| format!("- {}: {}", n.title, n.summary))
                .collect::<Vec<_>>()
                .join("\n");
            (topics, listing, vault.save_sections(filename, sections)?)
        };
        let outline: Vec<(i64, String, String)> = sections
            .iter()
            .zip(names)
            .map(|(s, name)| (s.page_start(), s.heading.clone(), name))
            .take(200)
            .collect();
        let mut summary = String::new();
        if !topics.is_empty() {
            let prompt = format!(
                "Document: {filename}\nTopics it covers:\n{listing}\n\nWrite a 2-3 sentence overview of this \
                 document using only the topics above. Reply as {{\"summary\":\"...\"}}"
            );
            let system = "You summarise documents for a knowledge base. Reply with JSON only.";
            if let Ok(raw) = llm.complete(system, &prompt, Some(&summary_schema()), 300).await {
                summary = summary_of(&raw);
            }
        }
        let vault = self.vault();
        let db = self.db();
        vault.save_source_note(&db, SourceNote {
            filename,
            summary: &summary,
            sha256: sha,
            page_count,
            topics: &topics,
            outline: &outline,
            original_available: original,
        })
    }

    pub async fn delete_file(&self, file_id: i64) -> Result<Value> {
        let _writing = self.write.lock().await;
        // Locks are released before the await below.
        let (filename, stored, mut changes) = {
        let mut vault = self.vault();
        let db = self.db();
        let (filename, stored): (String, String) = db
            .query_row("SELECT filename, IFNULL(stored_name,'') FROM files WHERE id=?1", [file_id], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .optional()?
            .ok_or_else(|| anyhow!("File not found."))?;
        let mut changes = vec![];
        let keys: Vec<String> = vault.topics.keys().cloned().collect();
        for key in keys {
            let Some(mut note) = vault.topics.get(&key).cloned() else { continue };
            if !note.sources().contains(&filename) {
                continue;
            }
            note.facts.iter_mut().for_each(|f| f.citations.retain(|c| c.source != filename));
            note.facts.retain(|f| !f.citations.is_empty());
            if note.facts.is_empty() {
                changes.extend(vault.delete_topic(&db, &key)?);
            } else {
                changes.push(vault.save_topic(&db, note)?);
            }
        }
        changes.extend(vault.delete_source_note(&db, &filename)?);
        vault.delete_sections(&filename)?;
        (filename, stored, changes)
        };
        // Links may have been explained by a fact that just went: re-read the reasons.
        let _ = self.ensure_embeddings(None).await;
        {
        let mut vault = self.vault();
        // Drop dangling related links.
        let titles: HashSet<String> = vault.topics.keys().cloned().collect();
        let db = self.db();
        let dangling: Vec<TopicNote> = vault
            .topics
            .values()
            .filter(|n| n.related.iter().any(|t| !titles.contains(&title_key(t))))
            .cloned()
            .collect();
        for mut note in dangling {
            note.related.retain(|t| titles.contains(&title_key(t)));
            changes.push(vault.save_topic(&db, note)?);
        }
        }
        changes.extend(self.connect(&[])?);
        let count = {
        let vault = self.vault();
        let db = self.db();
        if !stored.is_empty() && self.original_path(&stored).is_ok() {
            fs::remove_file(self.vault_dir.join(ORIGINALS_DIR).join(&stored))?;
        }
        db.execute("DELETE FROM pages WHERE file_id=?1", [file_id])?;
        for table in ["sentences", "paragraphs", "structure_nodes"] {
            let _ = db.execute(&format!("DELETE FROM {table} WHERE file_id=?1"), [file_id]); // legacy tables
        }
        db.execute("DELETE FROM files WHERE id=?1", [file_id])?;
        vault.write_index()?;
        let count = changes.len();
        vault.append_log("delete", &filename, "user · app", &dedupe(changes), "")?;
        count
        };
        self.write_map().await?;
        Ok(json!({"deleted": filename, "notes_changed": count}))
    }

    // ------------------------------------------------------------------
    // Vault browsing / editing
    // ------------------------------------------------------------------

    /// Pick up edits made outside the app. Skipped while something else is writing.
    pub fn refresh_vault(&self) -> Result<usize> {
        let Ok(_writing) = self.write.try_lock() else { return Ok(0) };
        let mut vault = self.vault();
        let changes = vault.scan_external_edits(&self.db())?;
        if !changes.is_empty() {
            log_external(&vault, &changes)?;
        }
        Ok(changes.len())
    }

    pub fn list_topics(&self) -> Vec<Value> {
        let vault = self.vault();
        let mut notes: Vec<&TopicNote> = vault.topics.values().collect();
        notes.sort_by_key(|n| n.title.to_lowercase());
        notes
            .into_iter()
            .map(|n| {
                json!({"title": n.title, "path": vault.path_for(n), "summary": n.summary, "facts": n.facts.len(),
                       "sources": n.sources(), "related": n.related.len(), "updated": n.updated})
            })
            .collect()
    }

    pub fn list_sources(&self) -> Vec<Value> {
        self.vault()
            .source_notes()
            .iter()
            .map(|name| json!({"title": file_stem(name), "path": format!("sources/{name}")}))
            .collect()
    }

    pub fn get_note(&self, relpath: &str) -> Result<Value> {
        let vault = self.vault();
        let path = vault.resolve(relpath)?;
        let content = fs::read_to_string(&path).map_err(|_| anyhow!("Not found: {relpath}"))?;
        let title = file_stem(relpath);
        let backlinks: Vec<Value> = vault
            .topics
            .values()
            .filter(|n| n.related.contains(&title) && vault.path_for(n) != relpath)
            .map(|n| json!({"title": n.title, "path": vault.path_for(n)}))
            .collect();
        let editable = relpath.starts_with("topics/") || relpath.starts_with("sources/");
        Ok(json!({"path": relpath, "title": title, "content": content, "backlinks": backlinks, "editable": editable}))
    }

    pub async fn save_note(&self, relpath: &str, content: &str) -> Result<Value> {
        if !(relpath.starts_with("topics/") || relpath.starts_with("sources/")) {
            bail!("Only topic and source notes can be edited.");
        }
        let _writing = self.write.lock().await;
        // The vault lock has to be released before the await below.
        let (change, changed) = {
        let mut vault = self.vault();
        let change = vault.save_user_edit(&self.db(), relpath, content)?;
        let changed = change.kind != "unchanged";
        if changed {
            vault.append_log("edit", &change.title, "user · app editor", std::slice::from_ref(&change), "")?;
            vault.write_index()?;
        }
        (change, changed)
        };
        if changed {
            self.write_map().await?;
        }
        Ok(json!({"path": relpath, "changed": changed, "added": change.added.len(), "removed": change.removed.len()}))
    }

    pub fn resolve_link(&self, target: &str) -> Option<String> {
        self.vault().resolve_link(target)
    }

    pub fn graph(&self) -> Value {
        let vault = self.vault();
        let (mut nodes, mut edges) = (vec![], vec![]);
        let titles: HashSet<&str> = vault.topics.values().map(|n| n.title.as_str()).collect();
        let mut seen = HashSet::new();
        let mut sources: BTreeMap<String, Vec<&str>> = BTreeMap::new();
        for n in vault.topics.values() {
            nodes.push(json!({"id": n.title, "path": vault.path_for(n), "type": "topic", "size": n.facts.len(),
                              "sources": n.sources()}));
            for other in n.related.iter().filter(|o| titles.contains(o.as_str())) {
                let mut key = [n.title.as_str(), other.as_str()];
                key.sort_unstable();
                if seen.insert(key) {
                    edges.push(json!({"source": key[0], "target": key[1], "type": "related"}));
                }
            }
            for s in n.sources() {
                sources.entry(s).or_default().push(&n.title);
            }
        }
        // Every file is on the graph, including one the model made no topics from.
        let files: Vec<String> = {
            let db = self.db();
            db.prepare("SELECT filename FROM files ORDER BY id")
                .and_then(|mut q| q.query_map([], |r| r.get(0))?.collect())
                .unwrap_or_default()
        };
        for file in &files {
            sources.entry(file.clone()).or_default();
        }
        let id_of = |file: &str| format!("{SOURCE_PREFIX}{}", file_stem(file));
        for (file, notes) in &sources {
            let id = id_of(file);
            let path = Vault::source_note_relpath(file);
            let path = if self.vault_dir.join(&path).is_file() { path } else { brain::BACKBONE.to_string() };
            nodes.push(json!({"id": id, "path": path, "type": "source", "size": 4, "file": file}));
            edges.extend(notes.iter().map(|t| json!({"source": id, "target": t, "type": "source"})));
        }
        // The backbone is the hub: every file hangs from it, and so do the index and the lessons.
        if let Ok(map) = fs::read_to_string(self.vault_dir.join(brain::BACKBONE)) {
            nodes.push(json!({"id": "Backbone", "path": brain::BACKBONE, "type": "hub", "size": 20}));
            edges.extend(sources.keys().map(|f| json!({"source": "Backbone", "target": id_of(f), "type": "map"})));
            for (id, path) in [("Index", "index.md"), ("Lessons", brain::LEARN)] {
                if self.vault_dir.join(path).is_file() {
                    nodes.push(json!({"id": id, "path": path, "type": "hub", "size": 6}));
                    edges.push(json!({"source": "Backbone", "target": id, "type": "map"}));
                }
            }
            for (a, b) in brain::links_in(&map) {
                if sources.contains_key(&a) && sources.contains_key(&b) {
                    edges.push(json!({"source": id_of(&a), "target": id_of(&b), "type": "link"}));
                }
            }
        }
        json!({"nodes": nodes, "edges": edges})
    }

    pub fn log_entries(&self) -> Vec<Value> {
        self.vault().log_entries(200)
    }

    pub fn stats(&self) -> Result<Value> {
        let vault = self.vault();
        let files: i64 = self.db().query_row("SELECT COUNT(*) FROM files", [], |r| r.get(0))?;
        Ok(json!({"topics": vault.topics.len(), "facts": vault.topics.values().map(|n| n.facts.len()).sum::<usize>(),
                  "sources": vault.source_notes().len(), "files": files}))
    }

    pub fn status(&self) -> Result<Value> {
        let llm_cfg = self.cfg("llm");
        let (llm, embed) = {
            let m = self.models.read().unwrap();
            (m.llm.as_ref().map(|l| l.label()), m.embed.as_ref().map(|e| e.label()))
        };
        Ok(json!({"llm": llm, "llm_provider": llm_cfg["provider"], "llm_model": llm_cfg["model"],
                  "embedding": embed, "stats": self.stats()?, "session_id": self.ensure_session()?}))
    }

    // ------------------------------------------------------------------
    // Answering
    // ------------------------------------------------------------------

    /// Answer from the vault, emitting status, notes, token and done events.
    pub async fn ask(&self, question: &str, session_id: Option<&str>, style: Option<&str>, emit: Emit<'_>) -> Result<Value> {
        let (llm, _) = self.require_models()?;
        let started = Instant::now();
        let question = question.trim();
        if question.is_empty() {
            bail!("Ask a question first.");
        }
        let session = match session_id.filter(|s| !s.is_empty()) {
            Some(s) => s.to_string(),
            None => self.ensure_session()?,
        };
        let cfg = self.cfg("answer");
        let style = style
            .into_iter()
            .chain(cfg["style"].as_str())
            .find_map(|s| ANSWER_STYLES.iter().find(|(k, _)| *k == s))
            .unwrap_or(&ANSWER_STYLES[0]);
        let history = self.history(&session, cfg["history_turns"].as_i64().unwrap_or(3))?;

        let lessons = self.lessons();
        if let Some(lesson) = lessons.iter().find(|l| brain::same_question(&l.question, question)) {
            let answer = format!("{}\n\n_From your correction on {}._", lesson.answer, lesson.date);
            let id = self.save_conversation(&session, question, &answer, &[], &[], &llm.label(), started, &[])?;
            emit(json!({"type": "notes", "notes": []}));
            emit(json!({"type": "token", "text": answer}));
            let done = json!({"type": "done", "answer": answer, "citations": [], "notes": [], "conversation_id": id,
                              "session_id": session, "latency_ms": started.elapsed().as_millis() as u64});
            emit(done.clone());
            return Ok(done);
        }

        emit(json!({"type": "status", "message": "Searching your files"}));
        self.ensure_embeddings(None).await?;
        let count = cfg["candidates"].as_u64().unwrap_or(6) as usize;
        let (candidates, sem, lexical) = self.candidates(question, &history, count).await?;
        let mut found = self.rank_passages(question, &history).await?;
        for lesson in brain::related(&lessons, question).into_iter().take(2) {
            found.order.insert(found.taught, found.passages.len());
            found.passages.push(Passage {
                file: brain::LEARN.into(),
                page: 1,
                text: format!("{}\n{}", lesson.question, lesson.answer),
                available: false,
                kind: "text".into(),
            });
            found.taught += 1;
        }
        let strong = cfg["strong_score"].as_f64().unwrap_or(0.65);
        let minimum = cfg["min_score"].as_f64().unwrap_or(0.42);
        // Either the notes or the stored passages can show a question belongs here: a file with no notes
        // must still be answerable.
        let relevant = |sem: f64, lexical: bool| sem >= strong || (sem >= minimum && lexical);
        if !(found.taught > 0 || (!candidates.is_empty() && relevant(sem, lexical)) || relevant(found.meaning, found.words))
        {
            let answer = format!(
                "{NOT_IN_VAULT} I couldn't find anything about this. Add a file that covers it in Library and \
                 I'll be able to answer."
            );
            let id = self.save_conversation(&session, question, &answer, &[], &[], &llm.label(), started, &[])?;
            emit(json!({"type": "notes", "notes": []}));
            emit(json!({"type": "token", "text": answer}));
            let done = json!({"type": "done", "answer": answer, "citations": [], "notes": [], "conversation_id": id,
                              "session_id": session, "latency_ms": started.elapsed().as_millis() as u64});
            emit(done.clone());
            return Ok(done);
        }

        let keep = cfg["keep_ratio"].as_f64().unwrap_or(0.86);
        let max_notes = cfg["max_notes"].as_u64().unwrap_or(3) as usize;
        let top = candidates.first().map_or(0.0, |r| r.score);
        let picks: Vec<usize> = if cfg["llm_pick"].as_bool().unwrap_or(false) && candidates.len() > 1 {
            emit(json!({"type": "status", "message": "Choosing the right notes"}));
            pick_notes(llm.as_ref(), question, &candidates, max_notes).await
        } else {
            (0..candidates.len()).filter(|&i| candidates[i].score >= top * keep).take(max_notes).collect()
        };
        let chosen: Vec<&Ranked> = picks.iter().map(|&i| &candidates[i]).collect();
        let refs: Vec<Value> = {
            let vault = self.vault();
            chosen
                .iter()
                .map(|r| {
                    json!({"title": r.note.title, "path": vault.path_for(&r.note),
                           "score": (r.score * 1000.0).round() / 1000.0, "summary": r.note.summary,
                           "sources": r.note.sources()})
                })
                .collect()
        };
        emit(json!({"type": "notes", "notes": refs}));

        let (context, check, mut sources) = build_context(&found, &chosen);
        let mut files: Vec<&str> = sources.iter().filter_map(|s| s.json["file"].as_str()).collect();
        files.sort_unstable();
        files.dedup();
        emit(json!({"type": "status", "message": format!("Reading {}", files.join(", "))}));

        // Ask whether the passages hold an answer before any chat model is asked to write one.
        let only_from_files = cfg["only_from_files"].as_bool().unwrap_or(true);
        if only_from_files && !checker::cannot_judge(question, !history.is_empty()) {
            if let Some(judge) = self.judge().await? {
                emit(json!({"type": "status", "message": "Checking that the answer is there"}));
                let mut passages: Vec<String> = sources.iter().map(|s| s.page_text.clone()).collect();
                // Facts typed by hand are in no file.
                let typed: Vec<&str> = chosen.iter().flat_map(|r| &r.note.facts).map(|f| f.text.as_str()).collect();
                passages.push(typed.join("\n"));
                let parts = checker::parts(question);
                let found_answer = tokio::task::spawn_blocking(move || -> Result<bool> {
                    for part in &parts {
                        for passage in passages.iter().filter(|p| !p.is_empty()) {
                            if judge.holds(part, passage)? {
                                return Ok(true);
                            }
                        }
                    }
                    Ok(false)
                })
                .await??;
                if !found_answer {
                    let answer = format!("{NOT_IN_VAULT} I found the subject, but your files don't answer this.");
                    let id =
                        self.save_conversation(&session, question, &answer, &refs, &[], &llm.label(), started, &[])?;
                    emit(json!({"type": "token", "text": answer}));
                    let done = json!({"type": "done", "answer": answer, "citations": [], "notes": refs,
                                      "conversation_id": id, "session_id": session,
                                      "latency_ms": started.elapsed().as_millis() as u64});
                    emit(done.clone());
                    return Ok(done);
                }
            }
        }

        let system = format!("{ANSWER_RULES} {}", style.1);
        let mut messages = vec![];
        for turn in &history {
            let answer = rules::strip_citations(turn["answer"].as_str().unwrap_or(""));
            messages.push(Message { role: "user", content: turn["user_query"].as_str().unwrap_or("").into() });
            messages.push(Message { role: "assistant", content: answer.chars().take(800).collect() });
        }
        messages.push(Message { role: "user", content: format!("CONTEXT:\n{context}\n\nQUESTION: {question}") });

        emit(json!({"type": "status", "message": format!("Writing with {}", llm.model())}));
        let mut raw = String::new();
        llm.stream(&system, &messages, 900, &mut |delta| {
            raw.push_str(delta);
            emit(json!({"type": "token", "text": delta}));
        })
        .await?;

        emit(json!({"type": "status", "message": "Checking each sentence against your files"}));
        let (mut answer, removed) = rules::ground_answer(&rules::tidy_answer(&raw, sources.len()), &check);
        // "Not in the documents" is the model saying so; show it the same way as any other refusal.
        if rules::is_refusal(raw.split(['.', '\n']).next().unwrap_or("")) {
            answer = format!("{NOT_IN_VAULT} I found the subject, but your files don't answer this.");
        }
        let used = rules::cited_numbers(&answer, sources.len());
        // Show the passage that supports what the answer actually says.
        for &i in &used {
            let tag = format!("[{i}]");
            let said = text::split_after(&answer, &['.', '!', '?'], "\"'([")
                .into_iter()
                .filter(|s| s.contains(&tag))
                .collect::<Vec<_>>()
                .join(" ");
            let page = &sources[i - 1].page_text;
            if !said.is_empty() && !page.is_empty() {
                let excerpt = text::best_excerpt(&rules::strip_citations(&said), page);
                sources[i - 1].json["excerpt"] = json!(excerpt);
            }
        }
        let sources: Vec<Value> = sources.into_iter().map(|s| s.json).collect();
        let citations: Vec<Value> = used
            .iter()
            .map(|&i| {
                let mut c = sources[i - 1].clone();
                c["n"] = json!(i);
                c
            })
            .collect();
        let id = self.save_conversation(&session, question, &answer, &refs, &citations, &llm.label(), started, &removed)?;
        let done = json!({"type": "done", "answer": answer, "citations": citations, "sources": sources, "notes": refs,
                          "removed": removed, "conversation_id": id, "session_id": session,
                          "latency_ms": started.elapsed().as_millis() as u64});
        emit(done.clone());
        Ok(done)
    }

    /// Rank topic notes. Also returns the evidence the relevance gate uses.
    async fn candidates(&self, question: &str, history: &[Value], count: usize) -> Result<(Vec<Ranked>, f64, bool)> {
        let (_, embed) = self.require_models()?;
        if self.vault().topics.is_empty() {
            return Ok((vec![], 0.0, false));
        }
        let mut queries = vec![question.to_string()];
        let mut lexical_text = question.to_string();
        if let Some(last) = history.last().filter(|_| rules::is_follow_up(question)) {
            lexical_text = format!("{} {question}", last["user_query"].as_str().unwrap_or(""));
            queries.push(lexical_text.clone());
        }
        let query_vectors = embed.embed(&queries, true).await?;
        let vault = self.vault();
        let dim = query_vectors[0].len();
        let best = |v: &[f32]| query_vectors.iter().map(|q| dot(v, q)).fold(f64::MIN, f64::max);
        let mut sem: HashMap<String, f64> = HashMap::new();
        for (key, note_vec, facts) in self.embeddings(&vault)? {
            if note_vec.len() != dim {
                continue;
            }
            // A note is as relevant as its best-matching fact.
            let mut score = best(&note_vec);
            if facts.len() % dim == 0 {
                score = facts.chunks(dim).map(best).fold(score, f64::max);
            }
            sem.insert(key, score);
        }
        let corpus: Vec<Vec<String>> = vault.topics.values().map(|n| text::tokenize(&n.search_text())).collect();
        let scores = rules::bm25(&corpus, &text::tokenize(&lexical_text));
        let top = scores.iter().copied().fold(0.0, f64::max);
        let weights: HashMap<String, f64> = {
            let db = self.db();
            let mut stmt = db.prepare("SELECT path, IFNULL(weight, 1.0) FROM notes WHERE kind='topic'")?;
            let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
            rows.collect::<rusqlite::Result<_>>()?
        };
        let mut ranked: Vec<Ranked> = vault
            .topics
            .iter()
            .zip(&scores)
            .map(|((key, note), lex)| {
                let lex = if top > 0.0 { lex / top } else { 0.0 };
                let weight = weights.get(&vault.path_for(note)).copied().unwrap_or(1.0);
                let score = (0.75 * sem.get(key).copied().unwrap_or(0.0) + 0.25 * lex) * weight;
                Ranked { note: note.clone(), score }
            })
            .collect();
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
        ranked.truncate(count);
        let strongest = sem.values().copied().fold(0.0, f64::max);
        Ok((ranked, strongest, top > 0.0))
    }

    /// The passages closest to the question, by meaning and by keywords (reciprocal rank fusion).
    async fn rank_passages(&self, question: &str, history: &[Value]) -> Result<Found> {
        let (_, embed) = self.require_models()?;
        let passages = self.passages()?;
        let query = match history.last().filter(|_| rules::is_follow_up(question)) {
            Some(last) => format!("{} {question}", last["user_query"].as_str().unwrap_or("")),
            None => question.to_string(),
        };

        let vectors = self.passage_vectors(&passages).await?;

        let q = embed.embed(std::slice::from_ref(&query), true).await?.remove(0);
        let meaning: Vec<f64> = vectors.iter().map(|v| dot(v, &q)).collect();
        let corpus: Vec<Vec<String>> = passages.iter().map(|p| text::tokenize(&p.text)).collect();
        let words = rules::bm25(&corpus, &text::tokenize(&query));
        // Not `words > 0`: BM25 scores a match at zero or below when there are only a passage or two.
        let asked = text::tokenize(&query);
        let matched = corpus.iter().any(|d| d.iter().any(|w| asked.contains(w)));
        let rank = |scores: &[f64]| {
            let mut order: Vec<usize> = (0..scores.len()).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            let mut rank = vec![0; scores.len()];
            order.iter().enumerate().for_each(|(r, &i)| rank[i] = r);
            rank
        };
        let (by_meaning, by_words) = (rank(&meaning), rank(&words));
        let fused: Vec<f64> = (0..passages.len())
            .map(|i| 1.0 / (60.0 + by_meaning[i] as f64) + 1.0 / (60.0 + by_words[i] as f64))
            .collect();
        let mut order: Vec<usize> = (0..passages.len()).collect();
        order.sort_by(|&a, &b| fused[b].total_cmp(&fused[a]));

        let best = meaning.iter().copied().fold(0.0, f64::max);
        let linked = {
            let pairs: Vec<(&str, &str)> = passages.iter().map(|p| (p.file.as_str(), p.text.as_str())).collect();
            brain::follow(&self.file_map(&passages, &vectors), &pairs, &order, PASSAGES, &query)
        };
        Ok(Found { passages, order, query, meaning: best, words: matched, linked, taught: 0 })
    }

    /// One vector per passage. Each is embedded once and remembered; vectors of removed files are dropped.
    async fn passage_vectors(&self, passages: &[Passage]) -> Result<Vec<Vec<f32>>> {
        let (_, embed) = self.require_models()?;
        let keys: Vec<String> = passages
            .iter()
            .map(|p| sha256_hex(format!("{}\n{}", embed.label(), p.text).as_bytes()))
            .collect();
        let mut vectors: HashMap<String, Vec<f32>> = {
            let db = self.db();
            let mut stmt = db.prepare("SELECT key, vector FROM passage_vectors")?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, db::floats(&r.get::<_, Vec<u8>>(1)?))))?;
            rows.collect::<rusqlite::Result<_>>()?
        };
        let missing: Vec<usize> = (0..passages.len()).filter(|&i| !vectors.contains_key(&keys[i])).collect();
        if !missing.is_empty() {
            let texts: Vec<String> = missing.iter().map(|&i| passages[i].text.clone()).collect();
            let new = embed.embed(&texts, false).await?;
            let db = self.db();
            for (&i, v) in missing.iter().zip(new) {
                db.execute(
                    "INSERT OR REPLACE INTO passage_vectors (key, vector) VALUES (?1, ?2)",
                    params![keys[i], db::blob(std::slice::from_ref(&v))],
                )?;
                vectors.insert(keys[i].clone(), v);
            }
        }
        {
            let live: HashSet<&String> = keys.iter().collect();
            let db = self.db();
            for dead in vectors.keys().filter(|k| !live.contains(k)) {
                db.execute("DELETE FROM passage_vectors WHERE key=?1", [dead])?;
            }
        }
        Ok(keys.iter().map(|k| vectors[k].clone()).collect())
    }

    // ------------------------------------------------------------------
    // The brain world: the map of the files, and what the user has taught
    // ------------------------------------------------------------------

    fn file_map(&self, passages: &[Passage], vectors: &[Vec<f32>]) -> Vec<brain::File> {
        let pairs: Vec<(&str, &str)> = passages.iter().map(|p| (p.file.as_str(), p.text.as_str())).collect();
        let topics: Vec<(String, Vec<String>)> = {
            let vault = self.vault();
            let mut topics: Vec<_> = vault.topics.values().map(|n| (n.title.clone(), n.sources())).collect();
            topics.sort();
            topics
        };
        brain::map(&pairs, vectors, &topics)
    }

    fn lessons(&self) -> Vec<brain::Lesson> {
        brain::parse_lessons(&fs::read_to_string(self.vault_dir.join(brain::LEARN)).unwrap_or_default())
    }

    /// Rewrite backbone.md. Without an embedding model it still links files through shared topics.
    async fn write_map(&self) -> Result<()> {
        let passages = self.passages()?;
        let vectors = self.passage_vectors(&passages).await.unwrap_or_default();
        let files = self.file_map(&passages, &vectors);
        fs::write(self.vault_dir.join(brain::BACKBONE), brain::render_map(&files, &self.lessons(), &now_stamp()))?;
        let learned = self.vault_dir.join(brain::LEARN);
        if !learned.is_file() {
            fs::write(learned, brain::render_lessons(&[]))?;
        }
        Ok(())
    }

    /// The user says an answer was wrong and gives the right one. This is the only thing that writes learn.md.
    pub async fn correct(&self, conversation_id: i64, correction: &str) -> Result<()> {
        let correction = correction.trim();
        if correction.is_empty() || correction.chars().count() > 2000 {
            bail!("Write the right answer, in up to 2000 characters.");
        }
        let (question, before): (String, Option<String>) = self
            .db()
            .query_row(
                "SELECT user_query, (SELECT user_query FROM conversations b WHERE b.session_id = a.session_id \
                 AND b.id < a.id ORDER BY b.id DESC LIMIT 1) FROM conversations a WHERE id=?1",
                [conversation_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?
            .ok_or_else(|| anyhow!("That answer is no longer there."))?;
        // "How long does it last?" means nothing on its own, so keep what it followed.
        let question = match before.filter(|_| rules::is_follow_up(&question)) {
            Some(before) => format!("{before} {question}"),
            None => question,
        };
        let _writing = self.write.lock().await;
        let mut lessons = self.lessons();
        let now = now_stamp();
        brain::add_lesson(&mut lessons, &question, correction, now.get(..10).unwrap_or(&now));
        fs::write(self.vault_dir.join(brain::LEARN), brain::render_lessons(&lessons))?;
        self.write_map().await
    }

    /// Every stored page, in pieces small enough to put several in front of the model.
    fn passages(&self) -> Result<Vec<Passage>> {
        let db = self.db();
        let mut stmt = db.prepare(
            "SELECT f.filename, p.page_num, p.text, IFNULL(f.stored_name,'') <> '', IFNULL(f.kind,'pdf') \
             FROM pages p JOIN files f ON f.id = p.file_id ORDER BY f.id, p.page_num",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?, r.get::<_, String>(2)?, r.get(3)?, r.get::<_, String>(4)?))
        })?;
        let mut out = vec![];
        for row in rows {
            let (file, page, text, available, kind) = row?;
            let mut piece = String::new();
            let mut lines = text.lines().peekable();
            while let Some(line) = lines.next() {
                piece.push_str(line);
                piece.push('\n');
                if (text::word_count(&piece) >= PASSAGE_WORDS || lines.peek().is_none()) && !piece.trim().is_empty() {
                    out.push(Passage { file: file.clone(), page, text: std::mem::take(&mut piece).trim().to_string(),
                                       available, kind: kind.clone() });
                }
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------
    // Sessions and feedback
    // ------------------------------------------------------------------

    fn ensure_session(&self) -> Result<String> {
        if let Some(s) = self.session.lock().unwrap().clone() {
            return Ok(s);
        }
        let last: Option<String> = self
            .db()
            .query_row("SELECT session_id FROM sessions ORDER BY last_used DESC LIMIT 1", [], |r| r.get(0))
            .optional()?;
        match last {
            Some(s) => {
                *self.session.lock().unwrap() = Some(s.clone());
                Ok(s)
            }
            None => self.create_session(None),
        }
    }

    pub fn create_session(&self, name: Option<&str>) -> Result<String> {
        let id = uuid::Uuid::new_v4().simple().to_string()[..12].to_string();
        let now = now_stamp();
        self.db().execute(
            "INSERT INTO sessions (session_id, name, created_at, last_used) VALUES (?1, ?2, ?3, ?3)",
            params![id, name.filter(|n| !n.is_empty()).unwrap_or("New chat"), now],
        )?;
        *self.session.lock().unwrap() = Some(id.clone());
        Ok(id)
    }

    pub fn list_sessions(&self) -> Result<Vec<Value>> {
        query_json(
            &self.db(),
            "SELECT s.session_id, s.name, s.created_at, s.last_used, COUNT(c.id) AS turns FROM sessions s \
             LEFT JOIN conversations c ON c.session_id = s.session_id GROUP BY s.session_id ORDER BY s.last_used DESC",
            [],
        )
    }

    pub fn rename_session(&self, id: &str, name: &str) -> Result<()> {
        let name: String = name.trim().chars().take(80).collect();
        let name = if name.is_empty() { "Chat".to_string() } else { name };
        self.db().execute("UPDATE sessions SET name=?1 WHERE session_id=?2", params![name, id])?;
        Ok(())
    }

    pub fn delete_session(&self, id: &str) -> Result<()> {
        let db = self.db();
        db.execute("DELETE FROM conversations WHERE session_id=?1", [id])?;
        db.execute("DELETE FROM sessions WHERE session_id=?1", [id])?;
        let mut current = self.session.lock().unwrap();
        if current.as_deref() == Some(id) {
            *current = None;
        }
        Ok(())
    }

    /// The last `limit` turns of a chat, oldest first.
    pub fn history(&self, session_id: &str, limit: i64) -> Result<Vec<Value>> {
        let mut rows = query_json(
            &self.db(),
            "SELECT id, timestamp AS time, user_query, IFNULL(final_answer,'') AS answer, feedback, \
             notes_used AS notes, citations, model, latency_ms, removed FROM conversations \
             WHERE session_id=?1 ORDER BY id DESC LIMIT ?2",
            params![session_id, limit],
        )?;
        for row in &mut rows {
            for key in ["notes", "citations", "removed"] {
                let parsed = row[key].as_str().and_then(|s| serde_json::from_str(s).ok());
                row[key] = parsed.unwrap_or_else(|| json!([]));
            }
        }
        rows.reverse();
        Ok(rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn save_conversation(&self, session: &str, question: &str, answer: &str, notes: &[Value], citations: &[Value],
                         model: &str, started: Instant, removed: &[String]) -> Result<i64> {
        let db = self.db();
        let now = now_stamp();
        db.execute(
            "INSERT INTO conversations (session_id, timestamp, user_query, final_answer, notes_used, citations, \
             model, latency_ms, removed) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![session, now, question, answer, serde_json::to_string(notes)?, serde_json::to_string(citations)?,
                    model, started.elapsed().as_secs_f64() * 1000.0, serde_json::to_string(removed)?],
        )?;
        let id = db.last_insert_rowid();
        let title: String = question.chars().take(60).collect();
        db.execute(
            "UPDATE sessions SET name=?1 WHERE session_id=?2 AND IFNULL(name,'') IN ('New chat','')",
            params![title, session],
        )?;
        db.execute("UPDATE sessions SET last_used=?1 WHERE session_id=?2", params![now, session])?;
        Ok(id)
    }

    /// Helpful (+1) / unhelpful (-1): nudges the ranking weight of the notes that were used.
    pub fn record_feedback(&self, conversation_id: i64, score: f64) -> Result<()> {
        let db = self.db();
        let notes: Option<String> = db
            .query_row("SELECT IFNULL(notes_used,'[]') FROM conversations WHERE id=?1", [conversation_id], |r| r.get(0))
            .optional()?;
        let Some(notes) = notes else { return Ok(()) };
        db.execute("UPDATE conversations SET feedback=?1 WHERE id=?2", params![score, conversation_id])?;
        let factor = if score > 0.0 { 1.1 } else { 0.9 };
        let notes: Vec<Value> = serde_json::from_str(&notes)?;
        for path in notes.iter().filter_map(|n| n["path"].as_str()) {
            db.execute(
                "UPDATE notes SET weight=MIN(1.3, MAX(0.7, IFNULL(weight,1.0) * ?1)) WHERE path=?2",
                params![factor, path],
            )?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Settings
    // ------------------------------------------------------------------

    pub fn settings(&self) -> Value {
        let providers: Vec<Value> = llm::PROVIDERS
            .iter()
            .map(|p| {
                json!({"id": p.id, "label": p.label, "local": p.local, "embeddings": p.embeddings,
                       "base_url": p.base_url, "key_env": p.key_env, "has_key": llm::api_key(p).is_some(),
                       "chat_model": p.chat_model, "embed_model": p.embed_model})
            })
            .collect();
        let models = self.models.read().unwrap();
        let styles: Vec<&str> = ANSWER_STYLES.iter().map(|s| s.0).collect();
        json!({"llm": self.cfg("llm"), "embedding": self.cfg("embedding"), "answer": self.cfg("answer"),
               "checker": {"installed": checker::installed(&self.checker_dir), "size_mb": checker::SIZE_MB},
               "ingest": self.cfg("ingest"), "providers": providers, "styles": styles,
               "llm_ready": models.llm.is_some(), "embedding_ready": models.embed.is_some()})
    }

    pub fn update_settings(&self, patch: &Value) -> Result<Value> {
        {
            let mut config = self.config.write().unwrap();
            for section in ["llm", "embedding", "answer", "ingest"] {
                if !patch[section].is_object() {
                    continue;
                }
                if let Some(p) = patch[section]["provider"].as_str() {
                    llm::provider(p)?; // validates
                }
                merge(&mut config[section], &patch[section]);
            }
            fs::write(&self.config_path, serde_json::to_string_pretty(&*config)? + "\n")?;
        }
        self.build_models();
        Ok(self.settings())
    }

    pub fn save_api_key(&self, provider: &str, key: &str) -> Result<()> {
        let spec = llm::provider(provider)?;
        let env = spec.key_env.ok_or_else(|| anyhow!("{} does not use an API key.", spec.label))?;
        let key = key.trim();
        if key.chars().any(char::is_control) {
            bail!("That is not a valid API key.");
        }
        let old = fs::read_to_string(&self.env_path).unwrap_or_default();
        let mut lines: Vec<String> = old
            .lines()
            .filter(|l| l.split_once('=').is_none_or(|(k, _)| k.trim() != env))
            .map(str::to_string)
            .collect();
        lines.push(format!("{env}={key}"));
        fs::write(&self.env_path, lines.join("\n") + "\n")?;
        std::env::set_var(env, key);
        self.build_models();
        Ok(())
    }

    /// Cheap setup check (no model call): is each provider reachable and each model installed?
    pub async fn health(&self) -> Value {
        let mut problems = vec![];
        for (role, section) in [("answer", "llm"), ("embedding", "embedding")] {
            let cfg = self.cfg(section);
            let Ok(spec) = llm::provider(cfg["provider"].as_str().unwrap_or("")) else { continue };
            let default = if role == "answer" { spec.chat_model } else { spec.embed_model };
            let model = cfg["model"].as_str().filter(|m| !m.is_empty()).unwrap_or(default);
            if spec.key_env.is_some() && !spec.local && spec.id != "custom" && llm::api_key(spec).is_none() {
                problems.push(json!({"role": role, "message": format!("Add your {} API key in Settings.", spec.label),
                                     "fix": null}));
                continue;
            }
            if spec.kind != llm::Kind::Ollama {
                continue;
            }
            match llm::list_models(spec.id, cfg["base_url"].as_str().unwrap_or("")).await {
                Err(_) => {
                    problems.push(json!({"role": role, "message": "Ollama is not running.", "fix": "ollama serve"}));
                    break;
                }
                Ok(installed) => {
                    if !installed.iter().any(|m| m == model || *m == format!("{model}:latest")) {
                        problems.push(json!({"role": role,
                            "message": format!("The {role} model {model} is not installed."),
                            "fix": format!("ollama pull {model}")}));
                    }
                }
            }
        }
        json!({"ok": problems.is_empty(), "problems": problems})
    }

    pub async fn test_connection(&self) -> Value {
        let (llm, embed) = {
            let m = self.models.read().unwrap();
            (m.llm.clone(), m.embed.clone())
        };
        let mut out = json!({});
        out["llm"] = match llm {
            None => json!({"ok": false, "error": "The answer model is not set up."}),
            Some(llm) => {
                let t = Instant::now();
                match llm.complete("Reply with one word.", "Say: ready", None, 10).await {
                    Ok(r) => json!({"ok": true, "reply": r.chars().take(40).collect::<String>(),
                                    "ms": t.elapsed().as_millis() as u64, "model": llm.label()}),
                    Err(e) => json!({"ok": false, "error": e.to_string()}),
                }
            }
        };
        out["embedding"] = match embed {
            None => json!({"ok": false, "error": "The embedding model is not set up."}),
            Some(embed) => {
                let t = Instant::now();
                match embed.embed(&["hello".to_string()], true).await {
                    Ok(v) => json!({"ok": true, "dims": v[0].len(), "ms": t.elapsed().as_millis() as u64,
                                    "model": embed.label()}),
                    Err(e) => json!({"ok": false, "error": e.to_string()}),
                }
            }
        };
        out
    }
}

/// What the model reads, the same text one claim per line for the grounding check, and the numbered sources.
fn build_context(found: &Found, notes: &[&Ranked]) -> (String, String, Vec<SourceRef>) {
    let mut sources = vec![];
    let (mut blocks, mut check) = (vec![], vec![]);
    for &i in found.order.iter().take(PASSAGES + found.taught).chain(&found.linked) {
        let p = &found.passages[i];
        let n = sources.len() + 1;
        blocks.push(format!("({})\n{}", p.file, p.text));
        check.extend(claims(&p.text, n));
        sources.push(SourceRef {
            json: json!({"file": p.file, "page": p.page, "excerpt": text::best_excerpt(&found.query, &p.text),
                         "available": p.available, "kind": p.kind}),
            page_text: p.text.clone(),
        });
    }

    // Facts typed or edited by hand are in no file, so the chosen notes add them.
    let pages: Vec<(Tokens, &str)> = found.passages.iter().map(|p| (content_tokens(&p.text), p.text.as_str())).collect();
    for fact in notes.iter().flat_map(|r| &r.note.facts) {
        let in_files = pages.iter().any(|(tokens, page)| {
            text::support_score(&fact.text, tokens) >= 0.6 && text::numbers_supported(&fact.text, page)
        });
        if !in_files {
            let cited = fact.citations.first().and_then(|c| {
                sources.iter().position(|s| s.json["file"] == c.source.as_str()).map(|i| i + 1)
            });
            blocks.push(fact.text.clone());
            check.push(match cited {
                Some(n) => format!("- {} [{n}]", fact.text),
                None => format!("- {}", fact.text),
            });
        }
    }
    (blocks.join("\n\n"), check.join("\n"), sources)
}

#[derive(Default)]
struct Merged {
    changes: Vec<NoteChange>,
    /// Keys of notes that existed before this file.
    existing: Vec<String>,
    touched: Vec<String>,
    created: usize,
    merged: usize,
    facts: usize,
}

struct Passage {
    file: String,
    page: i64,
    text: String,
    available: bool,
    kind: String,
}

/// One line per sentence, tagged with its source, which is how the grounding check reads evidence.
fn claims(passage: &str, n: usize) -> Vec<String> {
    passage
        .lines()
        .flat_map(|line| text::split_after(line, &['.', '!', '?'], "\"'(["))
        .map(|sentence| format!("- {} [{n}]", sentence.trim()))
        .collect()
}

struct SourceRef {
    json: Value,
    page_text: String,
}

fn similar_titles(vault: &Vault, known: &[(String, Vec<f32>, Vec<f32>)], vector: &[f32], k: usize) -> Vec<String> {
    let mut near: Vec<(&String, f64)> =
        known.iter().filter(|(_, v, _)| v.len() == vector.len()).map(|(key, v, _)| (key, dot(v, vector))).collect();
    near.sort_by(|a, b| b.1.total_cmp(&a.1));
    near.into_iter().take(k).filter(|(_, s)| *s > 0.45).map(|(key, _)| vault.topics[key].title.clone()).collect()
}

async fn pick_notes(llm: &dyn Chat, question: &str, candidates: &[Ranked], max_notes: usize) -> Vec<usize> {
    let listing = candidates
        .iter()
        .enumerate()
        .map(|(i, r)| format!("{}. {}: {}", i + 1, r.note.title, r.note.summary.chars().take(220).collect::<String>()))
        .collect::<Vec<_>>()
        .join("\n");
    let prompt = format!(
        "Question: {question}\n\nNotes in the knowledge vault:\n{listing}\n\nWhich notes contain the information \
         needed to answer the question? Choose 1 to {max_notes} note numbers, most useful first. \
         Reply as {{\"notes\":[numbers]}}"
    );
    let schema = json!({"type": "object", "required": ["notes"],
                        "properties": {"notes": {"type": "array", "items": {"type": "integer"}}}});
    let system = "You choose which knowledge-base notes answer a question. Reply with JSON only.";
    let raw = llm.complete(system, &prompt, Some(&schema), 60).await.unwrap_or_default();
    let data = llm::parse_json(&raw).unwrap_or_default();
    // The best-scoring note is always kept; the model may add others that are reasonably close.
    let mut chosen = vec![0];
    for p in data["notes"].as_array().into_iter().flatten().filter_map(Value::as_u64) {
        let i = (p as usize).wrapping_sub(1);
        if chosen.len() >= max_notes {
            break;
        }
        if i < candidates.len() && !chosen.contains(&i) && candidates[i].score >= candidates[0].score * 0.65 {
            chosen.push(i);
        }
    }
    chosen
}

/// Collapse several writes of the same note into one log line.
fn dedupe(changes: Vec<NoteChange>) -> Vec<NoteChange> {
    let mut out: Vec<NoteChange> = vec![];
    for c in changes.into_iter().filter(|c| c.kind != "unchanged") {
        match out.iter_mut().find(|p| p.path == c.path) {
            Some(prev) => {
                for a in c.added {
                    if !prev.added.contains(&a) {
                        prev.added.push(a);
                    }
                }
                for r in c.removed {
                    if !prev.removed.contains(&r) {
                        prev.removed.push(r);
                    }
                }
                if c.kind == "deleted" {
                    prev.kind = "deleted";
                }
            }
            None => out.push(c),
        }
    }
    out
}

fn log_external(vault: &Vault, changes: &[NoteChange]) -> Result<()> {
    let subject = format!("{} note(s) changed outside ANVITHA", changes.len());
    vault.append_log("edit", &subject, "user · external edit", changes, "")?;
    vault.write_index()
}

/// Read KEY=VALUE lines from .env without overriding variables already set.
fn load_env(path: &Path) {
    for line in fs::read_to_string(path).unwrap_or_default().lines() {
        let line = line.trim_start_matches('\u{feff}').trim();
        if line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let (k, v) = (k.trim().trim_start_matches("export "), v.trim().trim_matches(['"', '\'']));
            if !k.is_empty() && !v.is_empty() && std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        }
    }
}

/// Rows as JSON objects keyed by column name.
fn query_json(db: &Connection, sql: &str, args: impl rusqlite::Params) -> Result<Vec<Value>> {
    let mut stmt = db.prepare(sql)?;
    let names: Vec<String> = stmt.column_names().into_iter().map(|s| s.to_string()).collect();
    let rows = stmt.query_map(args, |row| {
        let mut obj = serde_json::Map::new();
        for (i, name) in names.iter().enumerate() {
            use rusqlite::types::ValueRef::*;
            let v = match row.get_ref(i)? {
                Null | Blob(_) => Value::Null,
                Integer(n) => json!(n),
                Real(f) => json!(f),
                Text(t) => json!(String::from_utf8_lossy(t)),
            };
            obj.insert(name.clone(), v);
        }
        Ok(Value::Object(obj))
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}
