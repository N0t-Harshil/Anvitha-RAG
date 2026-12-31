//! The vault: an Obsidian-compatible folder of linked Markdown notes (the source of truth).
//! SQLite keeps each note's last known content and hash (to detect outside edits).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;

use anyhow::{bail, Result};
use regex::Regex;
use rusqlite::{params, Connection, OptionalExtension};
use sha2::{Digest, Sha256};
use similar::{ChangeTag, TextDiff};

pub const TOPICS_DIR: &str = "topics";
pub const SOURCES_DIR: &str = "sources";
pub const ORIGINALS_DIR: &str = "originals";
pub const SECTIONS_DIR: &str = "sections";
pub const SOURCE_PREFIX: &str = "Source - ";
pub const CONNECTIONS: &str = "connections";

macro_rules! regex {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap());
    };
}
regex!(CITATION, r"\[\[([^\]|#]+)(?:#page=(\d+))?(?:\|[^\]]*)?\]\]");
regex!(CITATION_GROUP, r"\s*\(((?:\s*\[\[[^\]]+\]\]\s*,?)+)\)\s*$");
regex!(WIKILINK, r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]");
regex!(BAD_FILENAME, r#"[<>:"/\\|?*\x00-\x1f#\[\]^]"#);
regex!(LABEL_PAGE, r"\|[^\]]*?(?:p\.|part )\s*(\d+)\]\]");
regex!(NON_ALNUM, r"[^a-z0-9 ]+");
regex!(DIFF_IGNORE, r"^(updated|created|sources):");
regex!(LOG_HEAD, r"^## \[([^\]]+)\] ([^|]+)\|\s*(.+)");
regex!(LOG_ACTOR, r"\*\*by:\*\* (.+)");

pub fn now_stamp() -> String {
    chrono::Local::now().format("%Y-%m-%d %H:%M").to_string()
}

pub fn safe_filename(title: &str) -> String {
    let name = BAD_FILENAME.replace_all(title, " ").split_whitespace().collect::<Vec<_>>().join(" ");
    let name = name.trim_matches([' ', '.']);
    if name.is_empty() {
        "Untitled".into()
    } else {
        name.chars().take(80).collect()
    }
}

pub fn title_key(title: &str) -> String {
    let lower = title.to_lowercase();
    NON_ALNUM
        .replace_all(&lower, " ")
        .split_whitespace()
        .map(|w| if w.len() > 3 && w.ends_with('s') && !w.ends_with("ss") { &w[..w.len() - 1] } else { w })
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn sha256_hex(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

fn file_stem(name: &str) -> String {
    Path::new(name).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// How a citation's number is written: PDF pages can be linked, the rest are numbered parts.
pub fn unit_for(source: &str) -> &'static str {
    match Path::new(source).extension().map(|e| e.to_string_lossy().to_lowercase()).as_deref() {
        Some("pdf") => "p.",
        Some("pptx") => "slide ",
        _ => "part ",
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Citation {
    pub source: String,
    pub page: Option<i64>,
}

impl Citation {
    pub fn new(source: impl Into<String>, page: Option<i64>) -> Self {
        Citation { source: source.into(), page }
    }
    pub fn render(&self) -> String {
        let stem = file_stem(&self.source);
        let Some(page) = self.page else { return format!("[[{}|{stem}]]", self.source) };
        let unit = unit_for(&self.source);
        let anchor = if unit == "p." { format!("#page={page}") } else { String::new() };
        format!("[[{}{anchor}|{stem} {unit}{page}]]", self.source)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Fact {
    pub text: String,
    pub citations: Vec<Citation>,
}

impl Fact {
    pub fn new(text: impl Into<String>, citations: Vec<Citation>) -> Self {
        Fact { text: text.into(), citations }
    }
    pub fn render(&self) -> String {
        let cites = self.citations.iter().map(Citation::render).collect::<Vec<_>>().join(", ");
        if cites.is_empty() {
            format!("- {}", self.text)
        } else {
            format!("- {} ({cites})", self.text)
        }
    }
    pub fn add_citation(&mut self, c: Citation) {
        if !self.citations.contains(&c) {
            self.citations.push(c);
        }
    }
}

#[derive(Clone, Debug)]
pub struct TopicNote {
    pub title: String,
    pub summary: String,
    pub aliases: Vec<String>,
    pub facts: Vec<Fact>,
    pub related: Vec<String>,
    /// Related title -> the fact over there that connects the two, with its sources.
    pub why: BTreeMap<String, Fact>,
    pub created: String,
    pub updated: String,
    /// User-added sections, kept verbatim.
    pub extra_sections: Vec<(String, String)>,
}

impl TopicNote {
    pub fn new(title: impl Into<String>) -> Self {
        TopicNote {
            title: title.into(),
            summary: String::new(),
            aliases: vec![],
            facts: vec![],
            related: vec![],
            why: BTreeMap::new(),
            created: now_stamp(),
            updated: now_stamp(),
            extra_sections: vec![],
        }
    }
    pub fn sources(&self) -> Vec<String> {
        let mut seen = Vec::new();
        for c in self.facts.iter().flat_map(|f| &f.citations) {
            if !seen.contains(&c.source) {
                seen.push(c.source.clone());
            }
        }
        seen
    }
    pub fn pages_for(&self, source: &str) -> Vec<i64> {
        let mut pages: Vec<i64> =
            self.facts.iter().flat_map(|f| &f.citations).filter(|c| c.source == source).filter_map(|c| c.page).collect();
        pages.sort_unstable();
        pages.dedup();
        pages
    }
    /// The sources behind the summary: those of the facts it shares most words with.
    fn summary_citations(&self) -> Vec<Citation> {
        let mut scored: Vec<(f64, &Fact)> =
            self.facts.iter().map(|f| (crate::text::jaccard(&self.summary, &f.text), f)).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut out: Vec<Citation> = vec![];
        for c in scored.iter().take(2).filter(|(s, _)| *s > 0.0).flat_map(|(_, f)| &f.citations) {
            if !out.contains(c) {
                out.push(c.clone());
            }
        }
        out
    }
    pub fn relpath(&self) -> String {
        format!("{TOPICS_DIR}/{}.md", safe_filename(&self.title))
    }
    pub fn embedding_text(&self) -> String {
        let alias = if self.aliases.is_empty() {
            String::new()
        } else {
            format!(" Also called: {}.", self.aliases.join(", "))
        };
        format!("{}.{alias} {}", self.title, self.summary)
    }
    pub fn search_text(&self) -> String {
        let mut parts = vec![self.title.clone(); 3];
        parts.extend(self.aliases.clone());
        parts.push(self.summary.clone());
        parts.extend(self.facts.iter().map(|f| f.text.clone()));
        parts.join(" ")
    }
}

fn cite_list(citations: &[Citation]) -> String {
    citations.iter().map(Citation::render).collect::<Vec<_>>().join(", ")
}

/// " (p. links)" for a line that has sources, nothing for one that has none.
fn cited(citations: &[Citation]) -> String {
    if citations.is_empty() {
        String::new()
    } else {
        format!(" ({})", cite_list(citations))
    }
}

/// Split "text ([[a.pdf#page=2|a p.2]])" into the text and its citations.
fn split_citations(line: &str) -> Fact {
    let mut text = line.trim().to_string();
    let mut citations = vec![];
    if let Some(m) = CITATION_GROUP.captures(&text) {
        for c in CITATION.captures_iter(&m[1]) {
            let page = c
                .get(2)
                .map(|p| p.as_str().to_string())
                .or_else(|| LABEL_PAGE.captures(&c[0]).map(|x| x[1].to_string()))
                .and_then(|p| p.parse().ok());
            citations.push(Citation::new(c[1].trim(), page));
        }
        let start = m.get(0).unwrap().start();
        text.truncate(start);
        text.truncate(text.trim_end().len());
    }
    Fact::new(text, citations)
}

fn json_str<T: serde::Serialize + ?Sized>(value: &T) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

pub fn render_topic(note: &TopicNote) -> String {
    let sources = note.sources();
    let mut b: Vec<String> = vec![
        "---".into(),
        format!("title: {}", json_str(&note.title)),
        format!("aliases: {}", json_str(&note.aliases)),
        "type: topic".into(),
        format!("sources: {}", json_str(&sources)),
        format!("created: {}", note.created),
        format!("updated: {}", note.updated),
        "---".into(),
        String::new(),
        format!("# {}", note.title),
        String::new(),
    ];
    if !note.summary.is_empty() {
        b.push(format!("{}{}", note.summary.trim(), cited(&note.summary_citations())));
        b.push(String::new());
    }
    b.push("## Facts".into());
    if note.facts.is_empty() {
        b.push("- (no facts yet)".into());
    }
    b.extend(note.facts.iter().map(Fact::render));
    b.extend([String::new(), "## Related".into()]);
    if note.related.is_empty() {
        b.push("- (none yet)".into());
    }
    b.extend(note.related.iter().map(|t| match note.why.get(t) {
        Some(f) => format!("- [[{t}]] — {}{}", f.text, cited(&f.citations)),
        None => format!("- [[{t}]]"),
    }));
    b.extend([String::new(), "## Sources".into()]);
    for src in &sources {
        let pages = note.pages_for(src);
        let unit = match unit_for(src) {
            "p." => "pages",
            "slide " => "slides",
            _ => "parts",
        };
        let links: Vec<Citation> = pages.iter().map(|p| Citation::new(src.clone(), Some(*p))).collect();
        let page_txt = if pages.is_empty() { String::new() } else { format!(" · {unit}: {}", cite_list(&links)) };
        b.push(format!("- [[{SOURCE_PREFIX}{}]] · [[{src}]]{page_txt}", file_stem(src)));
    }
    if sources.is_empty() {
        b.push("- (none)".into());
    }
    for (heading, text) in &note.extra_sections {
        b.extend([String::new(), format!("## {heading}"), text.trim_end().into()]);
    }
    format!("{}\n", b.join("\n").trim_end())
}

fn parse_frontmatter(text: &str) -> (HashMap<String, serde_json::Value>, &str) {
    let mut meta = HashMap::new();
    let Some(end) = text.strip_prefix("---").and_then(|rest| rest.find("\n---")) else { return (meta, text) };
    for line in text[3..3 + end].trim().lines() {
        let Some((key, value)) = line.split_once(':') else { continue };
        let value = value.trim();
        let parsed = serde_json::from_str(value)
            .unwrap_or_else(|_| serde_json::Value::String(value.trim_matches('"').to_string()));
        meta.insert(key.trim().to_string(), parsed);
    }
    (meta, text[3 + end + 4..].trim_start_matches(['\r', '\n']))
}

fn meta_str(meta: &HashMap<String, serde_json::Value>, key: &str) -> Option<String> {
    let v = meta.get(key)?;
    let s = v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string());
    (!s.is_empty()).then_some(s)
}

pub fn parse_topic(text: &str, fallback_title: &str) -> TopicNote {
    let (meta, body) = parse_frontmatter(text);
    let title = meta_str(&meta, "title")
        .unwrap_or_else(|| if fallback_title.is_empty() { "Untitled".into() } else { fallback_title.into() });
    let mut note = TopicNote::new(title);
    if let Some(list) = meta.get("aliases").and_then(|v| v.as_array()) {
        note.aliases =
            list.iter().filter_map(|a| a.as_str()).filter(|a| !a.trim().is_empty()).map(str::to_string).collect();
    }
    note.created = meta_str(&meta, "created").unwrap_or_else(now_stamp);
    note.updated = meta_str(&meta, "updated").unwrap_or_else(now_stamp);

    // None = the intro (summary) before the first "## " heading.
    let mut sections: Vec<(Option<String>, Vec<&str>)> = vec![(None, vec![])];
    for line in body.lines() {
        if let Some(h) = line.strip_prefix("## ") {
            sections.push((Some(h.trim().to_string()), vec![]));
        } else if line.starts_with("# ") && sections.len() == 1 && sections[0].1.is_empty() {
            continue;
        } else {
            sections.last_mut().unwrap().1.push(line);
        }
    }

    for (heading, lines) in sections {
        let content = lines.join("\n").trim().to_string();
        let Some(heading) = heading else {
            note.summary = split_citations(&content).text;
            continue;
        };
        match heading.to_lowercase().as_str() {
            "facts" => {
                for line in lines {
                    let line = line.trim();
                    let Some(item) = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) else { continue };
                    let fact = split_citations(item);
                    if !fact.text.is_empty() && fact.text != "(no facts yet)" {
                        note.facts.push(fact);
                    }
                }
            }
            "related" => {
                // The first link on a line is the related note; any later ones are the reason's sources.
                for line in lines {
                    let Some(c) = WIKILINK.captures(line) else { continue };
                    let target = c[1].trim().to_string();
                    let rest = line[c.get(0).unwrap().end()..].trim_start();
                    if let Some(reason) = rest.strip_prefix('—') {
                        note.why.insert(target.clone(), split_citations(reason));
                    }
                    if !note.related.contains(&target) {
                        note.related.push(target);
                    }
                }
            }
            "sources" => {} // derived from fact citations
            _ => note.extra_sections.push((heading, content)),
        }
    }
    note
}

#[derive(Clone, Debug)]
pub struct NoteChange {
    pub title: String,
    pub path: String,
    /// created | updated | deleted | unchanged
    pub kind: &'static str,
    pub added: Vec<String>,
    pub removed: Vec<String>,
}

impl NoteChange {
    pub fn new(title: impl Into<String>, path: impl Into<String>, kind: &'static str) -> Self {
        NoteChange { title: title.into(), path: path.into(), kind, added: vec![], removed: vec![] }
    }
}

pub fn diff_lines(old: &str, new: &str) -> (Vec<String>, Vec<String>) {
    let (mut added, mut removed) = (vec![], vec![]);
    let (a, b): (Vec<&str>, Vec<&str>) = (old.lines().collect(), new.lines().collect());
    for change in TextDiff::from_slices(&a, &b).iter_all_changes() {
        let text = change.value().trim();
        if text.is_empty() || DIFF_IGNORE.is_match(text) || text == "---" {
            continue;
        }
        match change.tag() {
            ChangeTag::Insert => added.push(text.to_string()),
            ChangeTag::Delete => removed.push(text.to_string()),
            ChangeTag::Equal => {}
        }
    }
    (added, removed)
}

fn short(text: &str) -> String {
    let text = CITATION.replace_all(text, |c: &regex::Captures| {
        let page = c.get(2).map(|p| format!(" p.{}", p.as_str())).unwrap_or_default();
        format!("{}{page}", file_stem(&c[1]))
    });
    let text = text.trim_start_matches(['-', ' ']).trim();
    if text.chars().count() <= 140 {
        text.to_string()
    } else {
        text.chars().take(139).collect::<String>() + "…"
    }
}

fn interesting(lines: &[String]) -> impl Iterator<Item = &String> {
    const SKIP: [&str; 8] = ["#", "title:", "aliases:", "type:", "file:", "sha256:", "pages:", "added:"];
    lines
        .iter()
        .filter(|l| !SKIP.iter().any(|p| l.starts_with(p)) && !["## Facts", "## Related", "## Sources"].contains(&l.as_str()))
}

fn md_files(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "md"))
        .collect();
    out.sort();
    out
}

fn name_of(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

pub struct SourceNote<'a> {
    pub filename: &'a str,
    pub summary: &'a str,
    pub sha256: &'a str,
    pub page_count: usize,
    pub topics: &'a [(String, Vec<i64>)],
    /// (page, heading, section note name)
    pub outline: &'a [(i64, String, String)],
    pub original_available: bool,
}

pub struct Vault {
    pub root: PathBuf,
    /// title_key -> note. BTreeMap keeps a stable order for scoring ties.
    pub topics: BTreeMap<String, TopicNote>,
    paths: HashMap<String, String>,
}

impl Vault {
    pub fn open(root: &Path) -> Result<Self> {
        for sub in [TOPICS_DIR, SOURCES_DIR, ORIGINALS_DIR, SECTIONS_DIR] {
            fs::create_dir_all(root.join(sub))?;
        }
        let log = root.join("log.md");
        if !log.exists() {
            fs::write(
                &log,
                "# Vault log\n\nEvery change to the vault is recorded here: when it happened, who made it, \
                 and what was added or removed.\n",
            )?;
        }
        let mut vault = Vault { root: root.to_path_buf(), topics: BTreeMap::new(), paths: HashMap::new() };
        vault.load();
        Ok(vault)
    }

    pub fn load(&mut self) {
        self.topics.clear();
        self.paths.clear();
        for path in md_files(&self.root.join(TOPICS_DIR)) {
            let Ok(text) = fs::read_to_string(&path) else { continue };
            let note = parse_topic(&text, &file_stem(&name_of(&path)));
            let key = title_key(&note.title);
            self.paths.insert(key.clone(), format!("{TOPICS_DIR}/{}", name_of(&path)));
            self.topics.insert(key, note);
        }
    }

    pub fn get(&self, title: &str) -> Option<&TopicNote> {
        self.topics.get(&title_key(title))
    }

    /// Key of the note matching a title or any alias.
    pub fn find(&self, title: &str, aliases: &[String]) -> Option<String> {
        let keys: Vec<String> = std::iter::once(title).chain(aliases.iter().map(String::as_str)).map(title_key).collect();
        if let Some(k) = keys.iter().find(|k| self.topics.contains_key(*k)) {
            return Some(k.clone());
        }
        keys.iter().find_map(|k| {
            self.topics.iter().find(|(_, n)| n.aliases.iter().any(|a| &title_key(a) == k)).map(|(key, _)| key.clone())
        })
    }

    pub fn path_for(&self, note: &TopicNote) -> String {
        self.paths.get(&title_key(&note.title)).cloned().unwrap_or_else(|| note.relpath())
    }

    fn upsert(db: &Connection, relpath: &str, title: &str, kind: &str, content: &str) -> Result<()> {
        db.execute(
            "INSERT INTO notes (path, title, kind, content, hash, updated) VALUES (?1, ?2, ?3, ?4, ?5, ?6) \
             ON CONFLICT(path) DO UPDATE SET title=excluded.title, kind=excluded.kind, content=excluded.content, \
             hash=excluded.hash, updated=excluded.updated",
            params![relpath, title, kind, content, sha256_hex(content.as_bytes()), now_stamp()],
        )?;
        Ok(())
    }

    fn unique_relpath(&self, note: &TopicNote) -> String {
        let base = safe_filename(&note.title);
        let taken: HashSet<&String> = self.paths.values().collect();
        let mut candidate = format!("{TOPICS_DIR}/{base}.md");
        let mut n = 2;
        while taken.contains(&candidate) || self.root.join(&candidate).exists() {
            candidate = format!("{TOPICS_DIR}/{base} ({n}).md");
            n += 1;
        }
        candidate
    }

    fn write_note(&self, db: &Connection, relpath: &str, title: &str, kind: &str, content: String) -> Result<NoteChange> {
        let path = self.root.join(relpath);
        let old = fs::read_to_string(&path).unwrap_or_default();
        if content == old {
            return Ok(NoteChange::new(title, relpath, "unchanged"));
        }
        fs::write(&path, &content)?;
        Self::upsert(db, relpath, title, kind, &content)?;
        let mut change = NoteChange::new(title, relpath, if old.is_empty() { "created" } else { "updated" });
        (change.added, change.removed) = diff_lines(&old, &content);
        Ok(change)
    }

    pub fn save_topic(&mut self, db: &Connection, mut note: TopicNote) -> Result<NoteChange> {
        let key = title_key(&note.title);
        let relpath = self.paths.get(&key).cloned().unwrap_or_else(|| self.unique_relpath(&note));
        let old = fs::read_to_string(self.root.join(&relpath)).unwrap_or_default();
        // Only bump "updated" when something else changed.
        if !old.is_empty() && render_topic(&note) != old {
            note.updated = now_stamp();
        }
        let change = self.write_note(db, &relpath, &note.title, "topic", render_topic(&note))?;
        self.paths.insert(key.clone(), relpath);
        self.topics.insert(key, note);
        Ok(change)
    }

    pub fn delete_topic(&mut self, db: &Connection, key: &str) -> Result<Option<NoteChange>> {
        let Some(note) = self.topics.remove(key) else { return Ok(None) };
        let relpath = self.paths.remove(key).unwrap_or_else(|| note.relpath());
        let path = self.root.join(&relpath);
        let old = fs::read_to_string(&path).unwrap_or_default();
        if path.exists() {
            fs::remove_file(&path)?;
        }
        db.execute("DELETE FROM notes WHERE path = ?1", [&relpath])?;
        for other in self.topics.values_mut() {
            other.related.retain(|t| t != &note.title);
        }
        let mut change = NoteChange::new(note.title, relpath, "deleted");
        change.removed = diff_lines(&old, "").1.into_iter().filter(|r| r.starts_with("- ")).take(5).collect();
        Ok(Some(change))
    }

    pub fn source_note_relpath(filename: &str) -> String {
        format!("{SOURCES_DIR}/{}.md", safe_filename(&format!("{SOURCE_PREFIX}{}", file_stem(filename))))
    }

    pub fn save_source_note(&self, db: &Connection, s: SourceNote) -> Result<NoteChange> {
        let relpath = Self::source_note_relpath(s.filename);
        let old = fs::read_to_string(self.root.join(&relpath)).unwrap_or_default();
        let title = format!("{SOURCE_PREFIX}{}", file_stem(s.filename));
        let added = meta_str(&parse_frontmatter(&old).0, "added").unwrap_or_else(now_stamp);
        let mut lines: Vec<String> = vec![
            "---".into(),
            format!("title: {}", json_str(&title)),
            "type: source".into(),
            format!("file: {}", json_str(s.filename)),
            format!("sha256: {}", s.sha256),
            format!("pages: {}", s.page_count),
            format!("added: {added}"),
            "---".into(),
            String::new(),
            format!("# {}", s.filename),
            String::new(),
            if s.summary.trim().is_empty() {
                "_No summary yet._".into()
            } else {
                format!("{}{}", s.summary.trim(), cited(&[Citation::new(s.filename, None)]))
            },
            String::new(),
            if s.original_available {
                format!("**Original file:** [[{}]]", s.filename)
            } else {
                "**Original file:** not kept (ingested by an older version of ANVITHA)".into()
            },
            String::new(),
            "## Topics".into(),
        ];
        for (t, pages) in s.topics {
            let links: Vec<Citation> = pages.iter().map(|p| Citation::new(s.filename, Some(*p))).collect();
            let at = if links.is_empty() { String::new() } else { format!(" — {}", cite_list(&links)) };
            lines.push(format!("- [[{t}]]{at}"));
        }
        if s.topics.is_empty() {
            lines.push("- (none)".into());
        }
        lines.extend([String::new(), "## Outline".into()]);
        for (page, heading, note) in s.outline {
            let at = cite_list(&[Citation::new(s.filename, Some(*page))]);
            lines.push(format!("- [[{note}|{}]] — {at}", heading.replace(['[', ']', '|'], " ")));
        }
        if s.outline.is_empty() {
            lines.push("- (none)".into());
        }
        let content = format!("{}\n", lines.join("\n").trim_end());
        self.write_note(db, &relpath, &title, "source", content)
    }

    pub fn delete_source_note(&self, db: &Connection, filename: &str) -> Result<Option<NoteChange>> {
        let relpath = Self::source_note_relpath(filename);
        let path = self.root.join(&relpath);
        if !path.exists() {
            return Ok(None);
        }
        fs::remove_file(path)?;
        db.execute("DELETE FROM notes WHERE path = ?1", [&relpath])?;
        Ok(Some(NoteChange::new(format!("{SOURCE_PREFIX}{}", file_stem(filename)), relpath, "deleted")))
    }

    // --- section notes: one readable file per section, derived from the original ---

    pub fn section_folder(filename: &str) -> String {
        format!("{SECTIONS_DIR}/{}", safe_filename(filename))
    }

    /// Writes `sections/<file>/NNN - <heading>.md` and returns each note's link name.
    pub fn save_sections(&self, filename: &str, sections: &[crate::text::Section]) -> Result<Vec<String>> {
        let folder = self.root.join(Self::section_folder(filename));
        if folder.exists() {
            fs::remove_dir_all(&folder)?;
        }
        fs::create_dir_all(&folder)?;
        let source = format!("{SOURCE_PREFIX}{}", file_stem(filename));
        let mut names = vec![];
        for s in sections {
            let short: String = safe_filename(&s.heading).chars().take(40).collect();
            let name = format!("{:03} - {}", s.index + 1, short.trim_end_matches([' ', '.']));
            let body = format!(
                "---\ntype: section\nfile: {}\n---\n\n# {}\n\nFrom [[{source}]].\n\n{}\n",
                json_str(filename),
                s.heading,
                s.paragraphs
                    .iter()
                    .map(|(page, text)| format!("{text}{}", cited(&[Citation::new(filename, Some(*page))])))
                    .collect::<Vec<_>>()
                    .join("\n\n")
            );
            fs::write(folder.join(format!("{name}.md")), body)?;
            names.push(format!("{}/{name}", Self::section_folder(filename)));
        }
        Ok(names)
    }

    pub fn delete_sections(&self, filename: &str) -> Result<()> {
        let folder = self.root.join(Self::section_folder(filename));
        if folder.exists() {
            fs::remove_dir_all(folder)?;
        }
        Ok(())
    }

    pub fn source_notes(&self) -> Vec<String> {
        md_files(&self.root.join(SOURCES_DIR)).iter().map(|p| name_of(p)).collect()
    }

    pub fn write_index(&self) -> Result<()> {
        let mut topics: Vec<&TopicNote> = self.topics.values().collect();
        topics.sort_by_key(|n| n.title.to_lowercase());
        let sources = self.source_notes();
        let mut lines = vec![
            "# Vault index".to_string(),
            String::new(),
            format!("_{} topics from {} sources · updated {}_", topics.len(), sources.len(), now_stamp()),
            String::new(),
            "Start here. Each topic note merges what every source says about it, with page-level citations back \
             to the original files. [[connections]] shows what your files share; [[log]] is the change history."
                .into(),
            String::new(),
            "## Topics".into(),
        ];
        for n in topics {
            let summary = n.summary.trim();
            let first = crate::text::split_after(summary, &['.', '!', '?'], "\"'([").first().copied().unwrap_or("");
            let srcs = cite_list(&n.sources().into_iter().map(|s| Citation::new(s, None)).collect::<Vec<_>>());
            lines.push(format!("- [[{}]] — {first} _({} facts · {srcs})_", n.title, n.facts.len()));
        }
        lines.extend([String::new(), "## Sources".into()]);
        if sources.is_empty() {
            lines.push("- (none yet)".into());
        }
        lines.extend(sources.iter().map(|s| format!("- [[{}]]", file_stem(s))));
        fs::write(self.root.join("index.md"), lines.join("\n") + "\n")?;
        self.write_connections()
    }

    /// The map of the whole vault: what more than one file talks about, every line with its sources.
    fn write_connections(&self) -> Result<()> {
        let mut shared: Vec<String> = vec![];
        let mut links = vec![];
        let mut paired = HashSet::new();
        for n in self.topics.values() {
            let sources = n.sources();
            if sources.len() > 1 {
                shared.push(format!("### [[{}]]", n.title));
                for src in &sources {
                    if let Some(f) = n.facts.iter().find(|f| f.citations.iter().any(|c| &c.source == src)) {
                        let line = format!("- {}{}", f.text, cited(&f.citations));
                        if shared.last() != Some(&line) {
                            shared.push(line);
                        }
                    }
                }
            }
            for other in &n.related {
                // Each pair once, and only when the reason comes from a file this note does not use.
                let Some(f) = n.why.get(other) else { continue };
                let pair = if n.title < *other { (&n.title, other) } else { (other, &n.title) };
                if f.citations.iter().any(|c| !sources.contains(&c.source)) && paired.insert(pair) {
                    links.push(format!("- [[{}]] ↔ [[{other}]] — {}{}", n.title, f.text, cited(&f.citations)));
                }
            }
        }
        let mut lines = vec![
            "# Connections".to_string(),
            String::new(),
            "What your files have in common. Rebuilt after every change.".into(),
            String::new(),
            "## Topics covered by more than one file".into(),
        ];
        if shared.is_empty() {
            shared.push("- (none yet)".into());
        }
        if links.is_empty() {
            links.push("- (none yet)".into());
        }
        lines.extend(shared);
        lines.extend([String::new(), "## Links between files".into()]);
        lines.extend(links);
        fs::write(self.root.join("connections.md"), lines.join("\n") + "\n")?;
        Ok(())
    }

    pub fn append_log(&self, kind: &str, subject: &str, actor: &str, changes: &[NoteChange], details: &str) -> Result<()> {
        let changes: Vec<&NoteChange> = changes.iter().filter(|c| c.kind != "unchanged").collect();
        let mut lines =
            vec![String::new(), format!("## [{}] {kind} | {subject}", now_stamp()), format!("- **by:** {actor}")];
        if !details.is_empty() {
            lines.push(format!("- **details:** {details}"));
        }
        for c in &changes {
            let link = if c.kind == "deleted" {
                format!("~~{}~~", c.title)
            } else {
                format!("[[{}]]", file_stem(&c.path))
            };
            let counts = if c.kind == "updated" {
                format!(" (+{} / −{} lines)", c.added.len(), c.removed.len())
            } else {
                String::new()
            };
            lines.push(format!("- {} {link}{counts}", c.kind));
            lines.extend(interesting(&c.added).take(3).map(|a| format!("    - added: {}", short(a))));
            lines.extend(interesting(&c.removed).take(3).map(|r| format!("    - removed: {}", short(r))));
        }
        if changes.is_empty() {
            lines.push("- no notes changed".into());
        }
        let mut fh = fs::OpenOptions::new().append(true).create(true).open(self.root.join("log.md"))?;
        writeln!(fh, "{}", lines.join("\n"))?;
        Ok(())
    }

    pub fn log_entries(&self, limit: usize) -> Vec<serde_json::Value> {
        let text = fs::read_to_string(self.root.join("log.md")).unwrap_or_default().replace("\r\n", "\n");
        let mut entries: Vec<serde_json::Value> = text
            .split("\n## [")
            .skip(1)
            .filter_map(|block| {
                let block = format!("## [{}", block.trim());
                let m = LOG_HEAD.captures(&block)?;
                let body = block.split_once('\n').map(|x| x.1).unwrap_or("");
                let actor = LOG_ACTOR.captures(body).map(|a| a[1].trim().to_string()).unwrap_or_default();
                Some(serde_json::json!({"time": &m[1], "kind": m[2].trim(), "subject": m[3].trim(),
                                        "actor": actor, "body": body}))
            })
            .collect();
        entries.reverse();
        entries.truncate(limit);
        entries
    }

    /// Find notes changed outside ANVITHA (e.g. in Obsidian) since we last wrote them.
    pub fn scan_external_edits(&mut self, db: &Connection) -> Result<Vec<NoteChange>> {
        let mut changes = vec![];
        let mut on_disk = HashSet::new();
        for (sub, kind) in [(TOPICS_DIR, "topic"), (SOURCES_DIR, "source")] {
            for path in md_files(&self.root.join(sub)) {
                let relpath = format!("{sub}/{}", name_of(&path));
                on_disk.insert(relpath.clone());
                let content = fs::read_to_string(&path)?;
                let row: Option<(String, String)> = db
                    .query_row(
                        "SELECT IFNULL(hash,''), IFNULL(content,'') FROM notes WHERE path = ?1",
                        [&relpath],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .optional()?;
                if row.as_ref().is_some_and(|r| r.0 == sha256_hex(content.as_bytes())) {
                    continue;
                }
                let stem = file_stem(&name_of(&path));
                let title = if kind == "topic" { parse_topic(&content, &stem).title } else { stem };
                let old = row.as_ref().map(|r| r.1.as_str()).unwrap_or("");
                let mut change = NoteChange::new(&title, &relpath, if row.is_none() { "created" } else { "updated" });
                (change.added, change.removed) = diff_lines(old, &content);
                Self::upsert(db, &relpath, &title, kind, &content)?;
                if kind == "topic" {
                    db.execute("UPDATE notes SET embedding = NULL WHERE path = ?1", [&relpath])?;
                }
                changes.push(change);
            }
        }
        let known: Vec<(String, String)> = db
            .prepare("SELECT path, IFNULL(title, path) FROM notes")?
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        for (relpath, title) in known.into_iter().filter(|k| !on_disk.contains(&k.0)) {
            db.execute("DELETE FROM notes WHERE path = ?1", [&relpath])?;
            changes.push(NoteChange::new(title, relpath, "deleted"));
        }
        if !changes.is_empty() {
            self.load();
        }
        Ok(changes)
    }

    pub fn save_user_edit(&mut self, db: &Connection, relpath: &str, content: &str) -> Result<NoteChange> {
        let path = self.resolve(relpath)?;
        let mut content = content.to_string();
        if !content.ends_with('\n') {
            content.push('\n');
        }
        let kind = if relpath.starts_with("topics/") { "topic" } else { "source" };
        let stem = file_stem(&name_of(&path));
        let title = if kind == "topic" { parse_topic(&content, &stem).title } else { stem };
        let mut change = self.write_note(db, relpath, &title, kind, content)?;
        if change.kind != "unchanged" {
            change.kind = "updated";
            if kind == "topic" {
                db.execute("UPDATE notes SET embedding = NULL WHERE path = ?1", [relpath])?;
            }
            self.load();
        }
        Ok(change)
    }

    /// Map a vault-relative path to disk, refusing anything outside the vault.
    pub fn resolve(&self, relpath: &str) -> Result<PathBuf> {
        let rel = relpath.replace('\\', "/");
        let rel = Path::new(rel.trim_start_matches('/'));
        let inside = rel.components().all(|c| matches!(c, Component::Normal(_)));
        if !inside || rel.extension().is_none_or(|e| !e.eq_ignore_ascii_case("md")) {
            bail!("Invalid note path.");
        }
        Ok(self.root.join(rel))
    }

    /// Resolve a [[wikilink]] target to a vault-relative note path.
    pub fn resolve_link(&self, target: &str) -> Option<String> {
        let target = target.trim();
        let lower = target.to_lowercase();
        if lower == "log" || lower == "index" || lower == CONNECTIONS {
            return Some(format!("{lower}.md"));
        }
        if let Some(key) = self.find(target, &[]) {
            return Some(self.path_for(&self.topics[&key]));
        }
        let nested = format!("{target}.md");
        if target.starts_with("sections/") && self.resolve(&nested).is_ok_and(|p| p.exists()) {
            return Some(nested);
        }
        let src = format!("{SOURCES_DIR}/{}.md", safe_filename(target));
        self.root.join(&src).exists().then_some(src)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topic_note_round_trip() {
        let mut note = TopicNote::new("Solar Panels");
        note.summary = "Panels make power.".into();
        note.aliases = vec!["PV".into()];
        note.facts = vec![Fact::new(
            "Panels use silicon.",
            vec![Citation::new("a.pdf", Some(3)), Citation::new("notes.txt", Some(2))],
        )];
        note.related = vec!["Battery Storage".into()];
        let text = render_topic(&note);
        assert!(text.contains("[[a.pdf#page=3|a p.3]]"));
        let back = parse_topic(&text, "");
        assert_eq!(back.title, "Solar Panels");
        assert_eq!(back.aliases, vec!["PV"]);
        assert_eq!(back.facts[0].text, "Panels use silicon.");
        assert_eq!(back.facts[0].citations, note.facts[0].citations);
        assert_eq!(back.related, vec!["Battery Storage"]);
    }

    #[test]
    fn link_reasons_and_summary_sources_round_trip() {
        let mut note = TopicNote::new("Solar Panels");
        note.summary = "Panels use silicon.".into();
        note.facts = vec![Fact::new("Panels use silicon.", vec![Citation::new("a.pdf", Some(3))])];
        note.related = vec!["Net Metering".into()];
        let reason = Fact::new("Credits pay for surplus power.", vec![Citation::new("b.pdf", Some(2))]);
        note.why.insert("Net Metering".into(), reason);
        let text = render_topic(&note);
        assert!(text.contains("Panels use silicon. ([[a.pdf#page=3|a p.3]])\n\n## Facts"), "{text}");
        assert!(text.contains("- [[Net Metering]] — Credits pay for surplus power. ([[b.pdf#page=2|b p.2]])"), "{text}");
        let back = parse_topic(&text, "");
        assert_eq!(back.summary, "Panels use silicon.");
        assert_eq!(back.related, vec!["Net Metering"]);
        assert_eq!(back.why["Net Metering"].citations, vec![Citation::new("b.pdf", Some(2))]);
        assert_eq!(render_topic(&back).lines().count(), text.lines().count());
    }

    #[test]
    fn title_key_merges_case_and_plurals() {
        assert_eq!(title_key("Solar Panels"), title_key("solar panel"));
    }

    #[test]
    fn note_paths_cannot_escape_vault() {
        let dir = tempfile::tempdir().unwrap();
        let vault = Vault::open(&dir.path().join("vault")).unwrap();
        for bad in ["../config.json", "topics/../../secret.md", "C:/x.md", "../vault-old/a.md", "topics/a.txt"] {
            assert!(vault.resolve(bad).is_err(), "{bad}");
        }
        assert!(vault.resolve("topics/A.md").is_ok());
    }
}
