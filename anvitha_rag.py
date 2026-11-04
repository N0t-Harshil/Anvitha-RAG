"""ANVITHA engine: builds a linked Markdown vault from your files and answers questions from it.

Ingest:  file -> pages -> clean -> sections -> LLM topics (JSON) -> grounding filter
         -> merge into topic notes -> link -> summaries -> index.md + log.md
Answer:  question -> score topic notes (embeddings + BM25) -> LLM picks notes
         -> facts + page excerpts from the originals -> streamed, cited answer
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import re
import shutil
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

import anvitha_setup_db
from anvitha_extract import (
    Page,
    Section,
    best_excerpt,
    best_page,
    build_sections,
    clean_pages,
    content_tokens,
    jaccard,
    mentions,
    numbers_supported,
    read_document,
    support_score,
    tokenize,
)
from anvitha_llm import PROVIDERS, ChatModel, Embedder, LLMError, list_models, parse_json, provider_spec
from anvitha_vault import (
    ORIGINALS_DIR,
    Citation,
    Fact,
    NoteChange,
    TopicNote,
    Vault,
    now_stamp,
    title_key,
)

DEFAULT_CONFIG: Dict[str, Any] = {
    "llm": {
        "provider": "ollama",
        "model": "qwen3.5:0.8b",
        "base_url": "",
        "num_ctx": 8192,
        "temperature": 0.1,
        "timeout_seconds": 300,
        "concurrency": 1,
    },
    "embedding": {"provider": "ollama", "model": "nomic-embed-text", "base_url": "", "batch_size": 32},
    "ingest": {
        "section_words": 400,
        "max_topics_per_section": 4,
        "max_facts_per_topic": 6,
        "min_fact_support": 0.6,
        "merge_threshold": 0.86,
        "link_threshold": 0.72,
        "max_related": 8,
    },
    "answer": {
        "style": "concise",
        "candidates": 6,
        "max_notes": 3,
        "min_score": 0.42,
        "strong_score": 0.65,
        "llm_pick": False,
        "keep_ratio": 0.8,
        "max_context_words": 1800,
        "history_turns": 3,
    },
    "server": {"host": "127.0.0.1", "port": 7860, "open_browser": True},
}

ANSWER_STYLES = {
    "concise": "Answer in 2-5 sentences.",
    "detailed": "Give a thorough answer with short paragraphs.",
    "bullets": "Answer as a short bulleted list.",
    "step-by-step": "Answer as numbered steps.",
    "simple": "Explain in plain, simple language for a beginner.",
}

GENERIC_TITLES = {
    "introduction", "conclusion", "summary", "overview", "abstract", "references", "document", "section",
    "table of contents", "contents", "appendix", "background", "discussion", "result", "results", "method",
    "methods", "text", "chapter", "page", "the document", "this document", "acknowledgement", "acknowledgements",
}

NOT_IN_VAULT = "Your vault doesn't cover this yet."

TOPIC_SCHEMA = {
    "type": "object",
    "properties": {
        "topics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "summary": {"type": "string"},
                    "facts": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "summary", "facts"],
            },
        }
    },
    "required": ["topics"],
}

PICK_SCHEMA = {
    "type": "object",
    "properties": {"notes": {"type": "array", "items": {"type": "integer"}}},
    "required": ["notes"],
}

SUMMARY_SCHEMA = {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}

ProgressFn = Callable[[Dict[str, Any]], None]


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass
class ExtractedTopic:
    title: str
    aliases: List[str]
    summary: str
    facts: List[Fact]
    section: int


class BrainRAG:
    def __init__(self, config_path: str = "config.json", data_dir: str = "data", env_path: str = ".env") -> None:
        self.config_path = Path(config_path)
        self.data_dir = Path(data_dir)
        self.env_path = Path(env_path)
        self.db_path = self.data_dir / "anvitha.db"
        self.vault_dir = self.data_dir / "vault"
        self.config = self._load_config()
        self._load_env()
        self.conn: Optional[sqlite3.Connection] = None
        self.vault: Optional[Vault] = None
        self.llm: Optional[ChatModel] = None
        self.embedder: Optional[Embedder] = None
        self.write_lock = asyncio.Lock()
        self._matrix: Optional[np.ndarray] = None
        self._matrix_keys: List[str] = []
        self._facts: Optional[np.ndarray] = None
        self._fact_keys: List[str] = []
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_keys: List[str] = []
        self._weights: Dict[str, float] = {}
        self._initialized = False
        self.session_id: Optional[str] = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def _load_config(self) -> Dict[str, Any]:
        user: Dict[str, Any] = {}
        if self.config_path.exists():
            try:
                user = json.loads(self.config_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                user = {}
        allowed = {k: v for k, v in user.items() if k in DEFAULT_CONFIG}
        return _merge(DEFAULT_CONFIG, allowed)

    def save_config(self) -> None:
        self.config_path.write_text(json.dumps(self.config, indent=2) + "\n", encoding="utf-8")

    def _load_env(self) -> None:
        if self.env_path.exists():
            from dotenv import dotenv_values

            for k, v in dotenv_values(self.env_path).items():
                if v and k not in os.environ:
                    os.environ[k] = v

    async def initialize(self) -> None:
        if self._initialized:
            return
        anvitha_setup_db.setup(self.db_path)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.vault = Vault(self.vault_dir, self.conn)
        self._build_models()
        changes = self.vault.scan_external_edits()
        if changes:
            self.vault.append_log("edit", f"{len(changes)} note(s) changed outside ANVITHA", "user · external edit",
                                  changes)
            self.vault.write_index()
        self._load_weights()
        self._initialized = True

    def _build_models(self) -> None:
        try:
            self.llm = ChatModel(self.config["llm"])
        except LLMError:
            self.llm = None
        try:
            self.embedder = Embedder(self.config["embedding"])
        except LLMError:
            self.embedder = None

    def _require_models(self) -> Tuple[ChatModel, Embedder]:
        if self.llm is None:
            ChatModel(self.config["llm"])  # raises a helpful LLMError
        if self.embedder is None:
            Embedder(self.config["embedding"])
        assert self.llm and self.embedder
        return self.llm, self.embedder

    def _db(self) -> sqlite3.Connection:
        assert self.conn is not None, "call initialize() first"
        return self.conn

    def _vault(self) -> Vault:
        assert self.vault is not None, "call initialize() first"
        return self.vault

    # ------------------------------------------------------------------
    # Note embeddings / search index
    # ------------------------------------------------------------------
    def _load_weights(self) -> None:
        self._weights = {r["path"]: float(r["weight"] or 1.0)
                         for r in self._db().execute("SELECT path, weight FROM notes WHERE kind='topic'")}

    def _invalidate_index(self) -> None:
        self._matrix = None
        self._facts = None
        self._bm25 = None

    async def _ensure_embeddings(self, notes: Optional[Sequence[TopicNote]] = None) -> None:
        """Embed topic notes whose embedding is missing or was made with another model."""
        _, embedder = self._require_models()
        vault = self._vault()
        db = self._db()
        targets = list(notes) if notes is not None else list(vault.topics.values())
        stale: List[TopicNote] = []
        for note in targets:
            row = db.execute("SELECT embedding, fact_embeddings, embed_model FROM notes WHERE path=?",
                             (vault.path_for(note),)).fetchone()
            if (notes is not None or row is None or row["embedding"] is None or row["fact_embeddings"] is None
                    or row["embed_model"] != embedder.label):
                stale.append(note)
        if not stale:
            return
        # One vector for the note (title + summary) and one per fact, embedded in a single batch.
        texts: List[str] = []
        spans: List[Tuple[int, int]] = []
        for n in stale:
            start = len(texts)
            texts.append(n.embedding_text())
            texts.extend(f.text for f in n.facts)
            spans.append((start, len(texts)))
        vectors = await embedder.embed(texts, kind="document")
        for note, (a, b) in zip(stale, spans):
            db.execute("UPDATE notes SET embedding=?, fact_embeddings=?, embed_model=? WHERE path=?",
                       (vectors[a].astype(np.float32).tobytes(), vectors[a + 1:b].astype(np.float32).tobytes(),
                        embedder.label, vault.path_for(note)))
        db.commit()
        self._invalidate_index()

    def _fact_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """All fact vectors stacked, with the title key of the note each fact belongs to."""
        if self._facts is not None:
            return self._facts, self._fact_keys
        vault = self._vault()
        keys: List[str] = []
        rows: List[np.ndarray] = []
        matrix, _ = self._note_matrix()
        dim = matrix.shape[1] if matrix.shape[0] else 0
        for key, note in vault.topics.items():
            row = self._db().execute("SELECT fact_embeddings FROM notes WHERE path=?", (vault.path_for(note),)).fetchone()
            if dim and row is not None and row["fact_embeddings"]:
                arr = np.frombuffer(row["fact_embeddings"], dtype=np.float32)
                if arr.size % dim == 0:
                    arr = arr.reshape(-1, dim)
                    rows.append(arr)
                    keys.extend([key] * arr.shape[0])
        self._facts = np.vstack(rows) if rows else np.zeros((0, max(dim, 1)), dtype=np.float32)
        self._fact_keys = keys
        return self._facts, self._fact_keys

    def _note_matrix(self) -> Tuple[np.ndarray, List[str]]:
        if self._matrix is not None:
            return self._matrix, self._matrix_keys
        vault = self._vault()
        keys, rows = [], []
        for key, note in vault.topics.items():
            row = self._db().execute("SELECT embedding FROM notes WHERE path=?", (vault.path_for(note),)).fetchone()
            if row is not None and row["embedding"] is not None:
                keys.append(key)
                rows.append(np.frombuffer(row["embedding"], dtype=np.float32))
        dims = {r.shape[0] for r in rows}
        if len(dims) > 1:  # mixed models; caller will re-embed
            rows, keys = [], []
        self._matrix = np.vstack(rows) if rows else np.zeros((0, 1), dtype=np.float32)
        self._matrix_keys = keys
        return self._matrix, self._matrix_keys

    def _bm25_index(self) -> Tuple[Optional[BM25Okapi], List[str]]:
        if self._bm25 is not None:
            return self._bm25, self._bm25_keys
        vault = self._vault()
        keys = list(vault.topics.keys())
        corpus = [tokenize(vault.topics[k].search_text()) or ["_"] for k in keys]
        self._bm25 = BM25Okapi(corpus) if corpus else None
        self._bm25_keys = keys
        return self._bm25, self._bm25_keys

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------
    def list_files(self) -> List[Dict[str, Any]]:
        rows = self._db().execute("SELECT * FROM files ORDER BY id DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            stored = d.get("stored_name")
            d["original_available"] = bool(stored and (self.vault_dir / ORIGINALS_DIR / stored).exists())
            out.append(d)
        return out

    def original_path(self, name: str) -> Path:
        root = (self.vault_dir / ORIGINALS_DIR).resolve()
        path = (root / name).resolve()
        if path.parent != root or not path.exists():
            raise FileNotFoundError(name)
        return path

    async def ingest(self, path: str, display_name: Optional[str] = None,
                     progress: Optional[ProgressFn] = None) -> Dict[str, Any]:
        """Copy a file into the vault and build/merge its topic notes."""
        await self.initialize()
        self._require_models()
        emit = progress or (lambda e: None)
        src = Path(path)
        name = display_name or src.name
        data = src.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        db = self._db()
        dup = db.execute("SELECT id, filename FROM files WHERE sha256=?", (sha,)).fetchone()
        if dup:
            emit({"stage": "skipped", "message": f"{name} is already in the vault as {dup['filename']}."})
            return {"file_id": dup["id"], "skipped": True}

        stored = self._unique_original_name(name)
        dest = self.vault_dir / ORIGINALS_DIR / stored
        if src.resolve() != dest.resolve():
            shutil.copyfile(src, dest)
        emit({"stage": "reading", "message": f"Reading {name}"})
        try:
            kind, pages = await asyncio.to_thread(read_document, dest)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise ValueError(f"Could not read {name}: {exc}") from exc
        pages = clean_pages(pages)
        if not any(p.text.strip() for p in pages):
            dest.unlink(missing_ok=True)
            raise ValueError(f"{name} has no extractable text (scanned PDFs need OCR first).")

        cur = db.execute(
            "INSERT INTO files (filename, uploaded_at, total_pages, sha256, stored_name, kind, status) "
            "VALUES (?, ?, ?, ?, ?, ?, 'processing')",
            (stored, now_stamp(), len(pages), sha, stored, kind),
        )
        file_id = int(cur.lastrowid)
        db.executemany("INSERT INTO pages (file_id, page_num, text) VALUES (?, ?, ?)",
                       [(file_id, p.num, p.text) for p in pages])
        db.commit()
        return await self.build_vault_for_file(file_id, progress=emit)

    def _unique_original_name(self, name: str) -> str:
        base = re.sub(r'[<>:"/\\|?*\x00-\x1f#\[\]^]', "_", Path(name).name).strip() or "document"
        stem, ext = Path(base).stem, Path(base).suffix
        candidate, n = base, 2
        while (self.vault_dir / ORIGINALS_DIR / candidate).exists():
            candidate = f"{stem} ({n}){ext}"
            n += 1
        return candidate

    async def build_vault_for_file(self, file_id: int, progress: Optional[ProgressFn] = None) -> Dict[str, Any]:
        """Turn a stored file's pages into topic notes. Also used to rebuild legacy files."""
        await self.initialize()
        llm, embedder = self._require_models()
        emit = progress or (lambda e: None)
        db = self._db()
        vault = self._vault()
        row = db.execute("SELECT * FROM files WHERE id=?", (file_id,)).fetchone()
        if row is None:
            raise ValueError(f"File {file_id} not found.")
        filename = row["filename"]
        kind = row["kind"] or "pdf"
        pages = [Page(r["page_num"], r["text"])
                 for r in db.execute("SELECT page_num, text FROM pages WHERE file_id=? ORDER BY page_num", (file_id,))]
        started = time.time()
        db.execute("UPDATE files SET status='processing', error=NULL WHERE id=?", (file_id,))
        db.commit()

        cfg = self.config["ingest"]
        sections = build_sections(pages, target_words=int(cfg["section_words"]),
                                  max_words=int(cfg["section_words"] * 1.55))
        emit({"stage": "sections", "message": f"Split into {len(sections)} section{'' if len(sections) == 1 else 's'}",
              "total": len(sections),
              "done": 0})
        try:
            async with self.write_lock:
                await self._ensure_embeddings()
                section_vecs = await embedder.embed([s.text[:2000] for s in sections], kind="document")
                done = 0
                lock = asyncio.Lock()

                async def run(section: Section, vec: np.ndarray) -> List[ExtractedTopic]:
                    nonlocal done
                    hints = self._similar_titles(vec, 12)
                    topics = await self._extract_topics(llm, filename, kind, section, hints)
                    async with lock:
                        done += 1
                        emit({"stage": "extracting", "done": done, "total": len(sections),
                              "message": f"Section {done}/{len(sections)}: {len(topics)} topic(s)"})
                    return topics

                results = await asyncio.gather(*(run(s, v) for s, v in zip(sections, section_vecs)))
                extracted = [t for group in results for t in group]
                emit({"stage": "merging", "message": f"Merging {len(extracted)} topics into the vault"})
                changes, touched, stats = await self._merge_into_vault(filename, extracted, emit)
                emit({"stage": "summaries", "message": "Updating summaries and links"})
                changes += await self._refresh_summaries(llm, touched["existing"])
                await self._ensure_embeddings(list(touched["all"].values()))
                changes += self._link_neighbours(list(touched["all"].values()))
                source_change = await self._write_source_note(llm, file_id, filename, kind, sha=row["sha256"] or "",
                                                              page_count=len(pages), sections=sections,
                                                              original=bool(row["stored_name"]))
                changes.append(source_change)
                vault.write_index()
                elapsed = time.time() - started
                vault.append_log(
                    "ingest" if row["status"] != "legacy" else "rebuild",
                    filename,
                    f"system · {llm.label}",
                    _dedupe_changes(changes),
                    details=(f"{len(pages)} {'pages' if kind == 'pdf' else 'parts'}, {len(sections)} sections, "
                             f"{stats['topics']} topics ({stats['created']} new, {stats['merged']} merged), "
                             f"{stats['facts']} facts kept, {stats['dropped']} ungrounded facts dropped, "
                             f"{elapsed:.0f}s"),
                )
                db.execute(
                    "UPDATE files SET status='ready', sections=?, topics=?, facts=?, ingest_seconds=?, model=? WHERE id=?",
                    (len(sections), stats["topics"], stats["facts"], elapsed, llm.label, file_id),
                )
                db.commit()
                self._invalidate_index()
                self._load_weights()
        except Exception as exc:
            db.execute("UPDATE files SET status='error', error=? WHERE id=?", (str(exc)[:500], file_id))
            db.commit()
            raise
        result = {"file_id": file_id, "filename": filename, "sections": len(sections), "seconds": round(elapsed, 1),
                  **stats}
        if stats["topics"] == 0:
            emit({"stage": "done", "warning": True, "result": result,
                  "message": f"No topics were found in {filename}. Use Build notes to try again, or a larger model."})
        else:
            emit({"stage": "done", "message": f"{filename}: {stats['topics']} topics, {stats['facts']} facts",
                  "result": result})
        return result

    def _similar_titles(self, vec: np.ndarray, k: int) -> List[str]:
        matrix, keys = self._note_matrix()
        if not keys or matrix.shape[1] != vec.shape[0]:
            return []
        sims = matrix @ vec
        order = np.argsort(-sims)[:k]
        return [self._vault().topics[keys[i]].title for i in order if sims[i] > 0.45]

    async def _extract_topics(self, llm: ChatModel, filename: str, kind: str, section: Section,
                              hints: List[str]) -> List[ExtractedTopic]:
        cfg = self.config["ingest"]
        unit = "pages" if kind == "pdf" else "parts"
        span = (f"{section.page_start}" if section.page_start == section.page_end
                else f"{section.page_start}-{section.page_end}")
        hint_text = ("\nExisting topics in the vault (reuse one of these exact titles when the text is about it):\n"
                     + "; ".join(hints)) if hints else ""
        system = ("You build a knowledge base from documents. You extract topics and facts that are explicitly "
                  "stated in the text. You never add outside knowledge. You reply with JSON only.")
        prompt = (
            f"Document: {filename}\nSection: {section.heading} ({unit} {span})\n\n"
            f"TEXT:\n\"\"\"\n{section.text}\n\"\"\"\n\n"
            f"List the main topics of this text (at most {cfg['max_topics_per_section']}). For each topic give:\n"
            "- title: a short specific noun phrase (1-5 words), like a wiki page title\n"
            "- aliases: other names the text uses for it (can be empty)\n"
            "- summary: one sentence describing the topic, based only on the text\n"
            f"- facts: up to {cfg['max_facts_per_topic']} facts from the text. Each fact is one complete sentence "
            "that names its subject and keeps the exact numbers, names and terms used in the text.\n"
            "Skip generic titles like Introduction or Conclusion."
            f"{hint_text}\n\n"
            'Reply as: {"topics":[{"title":"...","aliases":[],"summary":"...","facts":["..."]}]}'
        )
        try:
            raw = await llm.complete(system, prompt, json_schema=TOPIC_SCHEMA, max_tokens=1400)
        except LLMError:
            raise
        data = parse_json(raw)
        items = data.get("topics", []) if isinstance(data, dict) else []
        doc_name = re.sub(r"[-_]+", " ", Path(filename).stem)
        src_tokens = content_tokens(section.text)
        min_support = float(cfg["min_fact_support"])
        topics: List[ExtractedTopic] = []
        for item in items[: int(cfg["max_topics_per_section"]) + 2]:
            if not isinstance(item, dict):
                continue
            title = _clean_title(str(item.get("title", "")))
            if title and title_key(title) == title_key(doc_name):
                title = _strip_doc_words(title)  # "Heat Pump Notes" (the file's name) -> "Heat Pump"
            if not title or title.casefold() in GENERIC_TITLES:
                continue
            facts: List[Fact] = []
            seen: List[str] = []
            for f in item.get("facts", [])[: int(cfg["max_facts_per_topic"]) + 2]:
                text = _clean_sentence(str(f))
                if (len(text) < 15 or len(text) > 500 or any(jaccard(text, s) > 0.8 for s in seen)
                        or re.match(r"^(this|the) (document|text|section|file|paper)\b", text, re.IGNORECASE)):
                    continue
                if support_score(text, src_tokens) < min_support or not numbers_supported(text, section.text):
                    self._dropped += 1
                    continue
                seen.append(text)
                facts.append(Fact(text, [Citation(filename, best_page(text, section))]))
            if not facts:
                continue
            summary = _clean_sentence(str(item.get("summary", "")))
            if not summary or support_score(summary, src_tokens) < 0.5 or not numbers_supported(summary, section.text):
                summary = facts[0].text
            aliases = []
            for a in item.get("aliases", []) or []:
                a = _clean_title(str(a))
                if a and title_key(a) != title_key(title) and a.casefold() in section.text.casefold():
                    aliases.append(a)
            topics.append(ExtractedTopic(title, aliases[:4], summary, facts, section.index))
        return _reassign_facts(topics)

    _dropped = 0

    async def _merge_into_vault(self, filename: str, extracted: List[ExtractedTopic], emit: ProgressFn):
        vault = self._vault()
        _, embedder = self._require_models()
        cfg = self.config["ingest"]
        changes: List[NoteChange] = []
        touched_existing: Dict[str, TopicNote] = {}
        touched_all: Dict[str, TopicNote] = {}
        by_section: Dict[int, List[str]] = {}
        stats = {"topics": 0, "created": 0, "merged": 0, "facts": 0, "dropped": self._dropped}
        self._dropped = 0
        new_vecs: Dict[str, np.ndarray] = {}

        cand_vecs = await embedder.embed(
            [f"{t.title}. {('Also called: ' + ', '.join(t.aliases) + '. ') if t.aliases else ''}{t.summary}"
             for t in extracted], kind="document") if extracted else []

        for topic, vec in zip(extracted, cand_vecs):
            note = vault.find(topic.title, topic.aliases)
            if note is None:
                note = self._nearest_note(vec, float(cfg["merge_threshold"]), new_vecs)
            if note is None:
                note = TopicNote(title=topic.title, summary=topic.summary, aliases=list(topic.aliases))
                key = title_key(note.title)
                vault.topics[key] = note
                new_vecs[key] = vec
                stats["created"] += 1
                is_existing = False
            else:
                key = title_key(note.title)
                is_existing = key not in new_vecs and vault.path_for(note) in {
                    r["path"] for r in self._db().execute("SELECT path FROM notes WHERE kind='topic'")}
                if is_existing:
                    stats["merged"] += 1
                for alias in [topic.title, *topic.aliases]:
                    if title_key(alias) != key and all(title_key(alias) != title_key(a) for a in note.aliases):
                        note.aliases.append(alias)
                note.aliases = note.aliases[:6]
            added = 0
            for fact in topic.facts:
                match = next((f for f in note.facts if _same_fact(f.text, fact.text)), None)
                if match:
                    match.add_citation(fact.citations[0])
                else:
                    note.facts.append(fact)
                    added += 1
            stats["facts"] += len(topic.facts)
            stats["topics"] += 1
            touched_all[key] = note
            if is_existing:
                touched_existing[key] = note
            by_section.setdefault(topic.section, [])
            if note.title not in by_section[topic.section]:
                by_section[topic.section].append(note.title)

        # Topics that appear together in a section are related.
        max_related = int(cfg["max_related"])
        for titles in by_section.values():
            for t in titles:
                note = vault.get(t)
                if not note:
                    continue
                for other in titles:
                    if other != t and other not in note.related and len(note.related) < max_related:
                        note.related.append(other)

        for note in touched_all.values():
            changes.append(vault.save_topic(note))
        self._db().commit()
        stats["topics"] = len(touched_all)
        return changes, {"existing": touched_existing, "all": touched_all}, stats

    def _nearest_note(self, vec: np.ndarray, threshold: float, new_vecs: Dict[str, np.ndarray]) -> Optional[TopicNote]:
        vault = self._vault()
        best_key, best = None, threshold
        matrix, keys = self._note_matrix()
        if keys and matrix.shape[1] == vec.shape[0]:
            sims = matrix @ vec
            i = int(np.argmax(sims))
            if sims[i] >= best:
                best_key, best = keys[i], float(sims[i])
        for key, v in new_vecs.items():
            s = float(v @ vec)
            if s >= best:
                best_key, best = key, s
        return vault.topics.get(best_key) if best_key else None

    async def _refresh_summaries(self, llm: ChatModel, notes: Dict[str, TopicNote]) -> List[NoteChange]:
        """Rewrite the summary of existing notes that received facts from a new source."""
        vault = self._vault()
        changes: List[NoteChange] = []

        async def one(note: TopicNote) -> Optional[NoteChange]:
            facts = "\n".join(f"- {f.text}" for f in note.facts[:14])
            prompt = (f"Topic: {note.title}\nFacts:\n{facts}\n\nWrite a 1-2 sentence summary of this topic using only "
                      'these facts. Reply as {"summary":"..."}')
            try:
                raw = await llm.complete("You summarise knowledge-base notes. Reply with JSON only.", prompt,
                                         json_schema=SUMMARY_SCHEMA, max_tokens=300)
            except LLMError:
                return None
            data = parse_json(raw)
            summary = _clean_sentence(str(data.get("summary", ""))) if isinstance(data, dict) else ""
            fact_text = " ".join(f.text for f in note.facts)
            if summary and support_score(summary, content_tokens(fact_text)) >= 0.6 and numbers_supported(summary, fact_text):
                note.summary = summary
            return vault.save_topic(note)

        for result in await asyncio.gather(*(one(n) for n in notes.values())):
            if result:
                changes.append(result)
        self._db().commit()
        return changes

    def _link_neighbours(self, notes: List[TopicNote]) -> List[NoteChange]:
        """Link each touched note to its closest topics by meaning (both directions)."""
        vault = self._vault()
        cfg = self.config["ingest"]
        threshold, max_related = float(cfg["link_threshold"]), int(cfg["max_related"])
        self._invalidate_index()
        matrix, keys = self._note_matrix()
        if not keys:
            return []
        index = {k: i for i, k in enumerate(keys)}
        dirty: Dict[str, TopicNote] = {}
        for note in notes:
            k = title_key(note.title)
            if k not in index:
                continue
            sims = matrix @ matrix[index[k]]
            for j in np.argsort(-sims)[1:4]:
                if sims[j] < threshold:
                    break
                other = vault.topics[keys[j]]
                if other.title == note.title:
                    continue
                if other.title not in note.related and len(note.related) < max_related:
                    note.related.append(other.title)
                    dirty[k] = note
                if note.title not in other.related and len(other.related) < max_related:
                    other.related.append(note.title)
                    dirty[keys[j]] = other
        changes = [vault.save_topic(n) for n in dirty.values()]
        self._db().commit()
        return changes

    async def _write_source_note(self, llm: ChatModel, file_id: int, filename: str, kind: str, *, sha: str,
                                 page_count: int, sections: List[Section], original: bool) -> NoteChange:
        vault = self._vault()
        topics = [(n.title, n.pages_for(filename)) for n in vault.topics.values() if filename in n.sources]
        topics.sort(key=lambda t: (t[1][0] if t[1] else 0, t[0]))
        outline = []
        for s in sections:
            if not outline or outline[-1][1] != s.heading:
                outline.append((s.page_start, s.heading))
        summary = ""
        if topics:
            lines = "\n".join(f"- {vault.get(t).title}: {vault.get(t).summary}" for t, _ in topics[:15] if vault.get(t))
            try:
                raw = await llm.complete(
                    "You summarise documents for a knowledge base. Reply with JSON only.",
                    f"Document: {filename}\nTopics it covers:\n{lines}\n\nWrite a 2-3 sentence overview of this "
                    'document using only the topics above. Reply as {"summary":"..."}',
                    json_schema=SUMMARY_SCHEMA, max_tokens=300)
                data = parse_json(raw)
                summary = _clean_sentence(str(data.get("summary", ""))) if isinstance(data, dict) else ""
            except LLMError:
                summary = ""
        return vault.save_source_note(filename, summary=summary, sha256=sha, page_count=page_count, kind=kind,
                                      topics=topics, outline=outline[:40], original_available=original)

    async def delete_file(self, file_id: int) -> Dict[str, Any]:
        await self.initialize()
        db = self._db()
        vault = self._vault()
        row = db.execute("SELECT * FROM files WHERE id=?", (file_id,)).fetchone()
        if row is None:
            raise ValueError("File not found.")
        filename = row["filename"]
        async with self.write_lock:
            changes: List[NoteChange] = []
            for note in list(vault.topics.values()):
                if filename not in note.sources:
                    continue
                kept: List[Fact] = []
                for f in note.facts:
                    f.citations = [c for c in f.citations if c.source != filename]
                    if f.citations:
                        kept.append(f)
                note.facts = kept
                changes.append(vault.delete_topic(note) if not kept else vault.save_topic(note))
            sc = vault.delete_source_note(filename)
            if sc:
                changes.append(sc)
            for note in list(vault.topics.values()):  # drop dangling related links
                before = list(note.related)
                note.related = [t for t in note.related if vault.get(t)]
                if note.related != before:
                    changes.append(vault.save_topic(note))
            stored = row["stored_name"]
            if stored:
                (self.vault_dir / ORIGINALS_DIR / stored).unlink(missing_ok=True)
            db.execute("DELETE FROM pages WHERE file_id=?", (file_id,))
            for table in ("sentences", "paragraphs", "structure_nodes"):
                try:
                    db.execute(f"DELETE FROM {table} WHERE file_id=?", (file_id,))
                except sqlite3.OperationalError:
                    pass
            db.execute("DELETE FROM files WHERE id=?", (file_id,))
            db.commit()
            vault.write_index()
            vault.append_log("delete", filename, "user · app", _dedupe_changes(changes))
            self._invalidate_index()
        return {"deleted": filename, "notes_changed": len(changes)}

    # ------------------------------------------------------------------
    # Vault browsing / editing
    # ------------------------------------------------------------------
    async def refresh_vault(self) -> int:
        await self.initialize()
        vault = self._vault()
        async with self.write_lock:
            changes = vault.scan_external_edits()
            if changes:
                vault.append_log("edit", f"{len(changes)} note(s) changed outside ANVITHA", "user · external edit",
                                 changes)
                vault.write_index()
                self._invalidate_index()
        return len(changes)

    def list_topics(self) -> List[Dict[str, Any]]:
        vault = self._vault()
        out = []
        for note in vault.topics.values():
            out.append({"title": note.title, "path": vault.path_for(note), "summary": note.summary,
                        "facts": len(note.facts), "sources": note.sources, "related": len(note.related),
                        "updated": note.updated})
        out.sort(key=lambda d: d["title"].casefold())
        return out

    def list_sources(self) -> List[Dict[str, Any]]:
        vault = self._vault()
        return [{"title": p.stem, "path": f"sources/{p.name}"}
                for p in sorted((vault.root / "sources").glob("*.md"))]

    def get_note(self, relpath: str) -> Dict[str, Any]:
        vault = self._vault()
        path = vault.resolve(relpath)
        if not path.exists():
            raise FileNotFoundError(relpath)
        content = path.read_text(encoding="utf-8")
        title = path.stem
        backlinks = []
        for note in vault.topics.values():
            if title in note.related and vault.path_for(note) != relpath:
                backlinks.append({"title": note.title, "path": vault.path_for(note)})
        return {"path": relpath, "title": title, "content": content, "backlinks": backlinks,
                "editable": relpath.startswith(("topics/", "sources/"))}

    async def save_note(self, relpath: str, content: str) -> Dict[str, Any]:
        await self.initialize()
        vault = self._vault()
        if not relpath.startswith(("topics/", "sources/")):
            raise ValueError("Only topic and source notes can be edited.")
        async with self.write_lock:
            change = vault.save_user_edit(relpath, content)
            if change.kind != "unchanged":
                vault.append_log("edit", change.title, "user · app editor", [change])
                vault.write_index()
                self._invalidate_index()
        return {"path": relpath, "changed": change.kind != "unchanged", "added": len(change.added),
                "removed": len(change.removed)}

    def resolve_link(self, target: str) -> Optional[str]:
        return self._vault().resolve_link(target)

    def graph(self) -> Dict[str, Any]:
        vault = self._vault()
        nodes, edges, seen_edges = [], [], set()
        for note in vault.topics.values():
            nodes.append({"id": note.title, "path": vault.path_for(note), "type": "topic", "size": len(note.facts),
                          "sources": note.sources})
        titles = {n.title for n in vault.topics.values()}
        for note in vault.topics.values():
            for other in note.related:
                if other in titles:
                    key = tuple(sorted((note.title, other)))
                    if key not in seen_edges:
                        seen_edges.add(key)
                        edges.append({"source": key[0], "target": key[1], "type": "related"})
        for src in {s for n in vault.topics.values() for s in n.sources}:
            sid = "Source - " + Path(src).stem
            nodes.append({"id": sid, "path": vault.source_note_relpath(src), "type": "source", "size": 4,
                          "file": src})
            for note in vault.topics.values():
                if src in note.sources:
                    edges.append({"source": sid, "target": note.title, "type": "source"})
        return {"nodes": nodes, "edges": edges}

    def log_entries(self, limit: int = 200) -> List[Dict[str, Any]]:
        return self._vault().log_entries(limit)

    def stats(self) -> Dict[str, Any]:
        vault = self._vault()
        files = self._db().execute("SELECT COUNT(*) AS n FROM files").fetchone()["n"]
        return {"topics": len(vault.topics), "facts": sum(len(n.facts) for n in vault.topics.values()),
                "sources": len(list((vault.root / "sources").glob("*.md"))), "files": files}

    # ------------------------------------------------------------------
    # Answering
    # ------------------------------------------------------------------
    async def ask(self, question: str, session_id: Optional[str] = None,
                  style: Optional[str] = None) -> AsyncIterator[Dict[str, Any]]:
        """Answer from the vault. Yields events: status, notes, token, done."""
        await self.initialize()
        llm, embedder = self._require_models()
        started = time.time()
        question = question.strip()
        session_id = session_id or self._ensure_session()
        cfg = self.config["answer"]
        style = style if style in ANSWER_STYLES else cfg["style"]
        history = self.get_history(session_id, limit=int(cfg["history_turns"]))

        yield {"type": "status", "message": "Searching the vault"}
        await self._ensure_embeddings()
        candidates, gate = await self._candidates(question, history, int(cfg["candidates"]))
        relevant = gate["sem"] >= float(cfg["strong_score"]) or (gate["sem"] >= float(cfg["min_score"])
                                                                  and gate["lexical"])
        if not candidates or not relevant:
            answer = (f"{NOT_IN_VAULT} I couldn't find a topic note about this. "
                      "Add a file that covers it in Library and I'll be able to answer.")
            cid = self._save_conversation(session_id, question, answer, [], [], llm.label, started)
            yield {"type": "notes", "notes": []}
            yield {"type": "token", "text": answer}
            yield {"type": "done", "answer": answer, "citations": [], "notes": [], "conversation_id": cid,
                   "session_id": session_id, "latency_ms": int((time.time() - started) * 1000)}
            return

        top = candidates[0][1]
        chosen = [c for c in candidates if c[1] >= top * float(cfg["keep_ratio"])][: int(cfg["max_notes"])]
        if cfg.get("llm_pick", False) and len(candidates) > 1:
            yield {"type": "status", "message": "Choosing the right notes"}
            chosen = await self._pick_notes(llm, question, candidates, int(cfg["max_notes"]))
        notes = [n for n, _ in chosen]
        yield {"type": "notes", "notes": [self._note_ref(n, s) for n, s in chosen]}

        context, sources = self._build_context(question, notes, int(cfg["max_context_words"]))
        system = (
            "You are ANVITHA, an assistant that answers ONLY from the user's knowledge vault shown below. "
            "The vault notes and source excerpts are the only facts you may use. Every sentence that states a fact "
            "must end with the number of its source in square brackets, like [1] or [2][3]. "
            f"If the vault does not contain the answer, reply exactly: \"{NOT_IN_VAULT}\" "
            "Never use outside knowledge and never invent sources. "
            f"{ANSWER_STYLES[style]}"
        )
        messages: List[Dict[str, str]] = []
        for turn in history:
            messages.append({"role": "user", "content": turn["user_query"]})
            messages.append({"role": "assistant", "content": _strip_citations(turn["answer"])[:800]})
        messages.append({"role": "user", "content": f"VAULT:\n{context}\n\nQUESTION: {question}"})

        yield {"type": "status", "message": f"Writing with {llm.model}"}
        parts: List[str] = []
        async for delta in llm.stream(system, messages, max_tokens=900):
            parts.append(delta)
            yield {"type": "token", "text": delta}
        answer = _tidy_answer("".join(parts), len(sources))
        answer, removed = _ground_answer(answer, context)
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(sources)})
        for i in used:  # show the passage that supports what the answer actually says
            said = " ".join(s for s in re.split(r"(?<=[.!?])\s+", answer) if f"[{i}]" in s)
            if said and sources[i - 1].get("_page_text"):
                sources[i - 1]["excerpt"] = best_excerpt(_strip_citations(said), sources[i - 1]["_page_text"])
        for src in sources:
            src.pop("_page_text", None)
        citations = [dict(sources[i - 1], n=i) for i in used]
        note_refs = [self._note_ref(n, s) for n, s in chosen]
        cid = self._save_conversation(session_id, question, answer, note_refs, citations, llm.label, started,
                                      removed)
        yield {"type": "done", "answer": answer, "citations": citations, "sources": sources, "notes": note_refs,
               "removed": removed, "conversation_id": cid, "session_id": session_id,
               "latency_ms": int((time.time() - started) * 1000)}

    async def query(self, question: str, session_id: Optional[str] = None) -> str:
        """Convenience wrapper: return the final answer text."""
        answer = ""
        async for event in self.ask(question, session_id):
            if event["type"] == "done":
                answer = event["answer"]
        return answer

    async def _candidates(self, question: str, history: List[Dict[str, Any]],
                          k: int) -> Tuple[List[Tuple[TopicNote, float]], Dict[str, Any]]:
        """Rank topic notes for a question. Also returns the evidence used by the relevance gate."""
        vault = self._vault()
        _, embedder = self._require_models()
        gate: Dict[str, Any] = {"sem": 0.0, "lexical": False}
        if not vault.topics:
            return [], gate
        queries = [question]
        lexical_text = question
        if history and _is_follow_up(question):
            queries.append(history[-1]["user_query"] + " " + question)
            lexical_text = history[-1]["user_query"] + " " + question
        qvecs = await embedder.embed(queries, kind="query")
        matrix, keys = self._note_matrix()
        sem: Dict[str, float] = {}
        if keys and matrix.shape[1] == qvecs.shape[1]:
            sims = (matrix @ qvecs.T).max(axis=1)
            sem = {keys[i]: float(sims[i]) for i in range(len(keys))}
            facts, fkeys = self._fact_matrix()
            if fkeys and facts.shape[1] == qvecs.shape[1]:
                fsims = (facts @ qvecs.T).max(axis=1)
                for i, fkey in enumerate(fkeys):  # a note is as relevant as its best-matching fact
                    if fsims[i] > sem.get(fkey, 0.0):
                        sem[fkey] = float(fsims[i])
        bm25, bkeys = self._bm25_index()
        lex: Dict[str, float] = {}
        if bm25 is not None:
            scores = bm25.get_scores(tokenize(lexical_text))
            top = float(scores.max()) if len(scores) else 0.0
            if top > 0:
                lex = {bkeys[i]: float(scores[i]) / top for i in range(len(bkeys))}
        gate = {"sem": max(sem.values(), default=0.0), "lexical": bool(lex)}
        ranked = []
        for key, note in vault.topics.items():
            s = 0.75 * sem.get(key, 0.0) + 0.25 * lex.get(key, 0.0)
            s *= self._weights.get(vault.path_for(note), 1.0)
            ranked.append((note, s))
        ranked.sort(key=lambda t: t[1], reverse=True)
        return ranked[:k], gate

    async def _pick_notes(self, llm: ChatModel, question: str, candidates: List[Tuple[TopicNote, float]],
                          max_notes: int) -> List[Tuple[TopicNote, float]]:
        listing = "\n".join(f"{i + 1}. {n.title}: {n.summary[:220]}" for i, (n, _) in enumerate(candidates))
        prompt = (f"Question: {question}\n\nNotes in the knowledge vault:\n{listing}\n\n"
                  f"Which notes contain the information needed to answer the question? Choose 1 to {max_notes} "
                  'note numbers, most useful first. Reply as {"notes":[numbers]}')
        try:
            raw = await llm.complete("You choose which knowledge-base notes answer a question. Reply with JSON only.",
                                     prompt, json_schema=PICK_SCHEMA, max_tokens=60)
            data = parse_json(raw)
            picks = [int(x) for x in (data.get("notes", []) if isinstance(data, dict) else [])
                     if str(x).lstrip("-").isdigit()]
        except (LLMError, ValueError, TypeError):
            picks = []
        # The best-scoring note is always kept; the model may add others that are reasonably close.
        top = candidates[0][1]
        chosen, seen = [candidates[0]], {1}
        for p in picks:
            if len(chosen) >= max_notes:
                break
            if 1 <= p <= len(candidates) and p not in seen and candidates[p - 1][1] >= top * 0.65:
                seen.add(p)
                chosen.append(candidates[p - 1])
        return chosen

    def _note_ref(self, note: TopicNote, score: float) -> Dict[str, Any]:
        return {"title": note.title, "path": self._vault().path_for(note), "score": round(float(score), 3),
                "summary": note.summary, "sources": note.sources}

    def _build_context(self, question: str, notes: List[TopicNote], max_words: int) -> Tuple[str, List[Dict[str, Any]]]:
        db = self._db()
        files = {r["filename"]: r for r in db.execute("SELECT id, filename, stored_name, kind FROM files")}
        qtokens = content_tokens(question)
        sources: List[Dict[str, Any]] = []
        index: Dict[Tuple[str, Optional[int]], int] = {}
        blocks: List[str] = []
        words = 0
        page_cache: Dict[Tuple[int, int], str] = {}

        def source_number(c: Citation, fact: str) -> int:
            key = c.key()
            if key in index:
                return index[key]
            row = files.get(c.source)
            excerpt = ""
            if row is not None and c.page:
                pk = (row["id"], c.page)
                if pk not in page_cache:
                    r = db.execute("SELECT text FROM pages WHERE file_id=? AND page_num=?", pk).fetchone()
                    page_cache[pk] = r["text"] if r else ""
                excerpt = best_excerpt(f"{question} {question} {fact}", page_cache[pk])
            sources.append({"file": c.source, "page": c.page, "excerpt": excerpt,
                            "_page_text": page_cache.get((row["id"], c.page), "") if row is not None and c.page else "",
                            "available": bool(row is not None and row["stored_name"]),
                            "kind": (row["kind"] if row is not None else "pdf")})
            index[key] = len(sources)
            return index[key]

        for note in notes:
            facts = sorted(note.facts, key=lambda f: -len(qtokens & content_tokens(f.text)))
            lines = [f"## {note.title}", note.summary]
            for fact in facts[:14]:
                nums = "".join(f"[{source_number(c, fact.text)}]" for c in fact.citations[:3])
                lines.append(f"- {fact.text} {nums}")
            block = "\n".join(lines)
            words += len(block.split())
            blocks.append(block)
            if words > max_words:
                break
        excerpt_lines = ["", "SOURCE EXCERPTS (from the original files):"]
        for i, s in enumerate(sources, start=1):
            if s["excerpt"] and words < max_words * 1.4:
                where = f"p.{s['page']}" if s["kind"] == "pdf" else f"part {s['page']}"
                line = f"[{i}] {s['file']} {where}: \"{s['excerpt']}\""
                words += len(line.split())
                excerpt_lines.append(line)
        return "\n\n".join(blocks) + "\n" + "\n".join(excerpt_lines), sources

    # ------------------------------------------------------------------
    # Sessions & feedback
    # ------------------------------------------------------------------
    def _ensure_session(self) -> str:
        if self.session_id:
            return self.session_id
        row = self._db().execute("SELECT session_id FROM sessions ORDER BY last_used DESC LIMIT 1").fetchone()
        self.session_id = row["session_id"] if row else self.create_session()
        return self.session_id

    def create_session(self, name: Optional[str] = None) -> str:
        sid = uuid.uuid4().hex[:12]
        ts = now_stamp()
        self._db().execute("INSERT INTO sessions (session_id, name, created_at, last_used) VALUES (?, ?, ?, ?)",
                           (sid, name or "New chat", ts, ts))
        self._db().commit()
        self.session_id = sid
        return sid

    def list_sessions(self) -> List[Dict[str, Any]]:
        rows = self._db().execute(
            "SELECT s.session_id, s.name, s.created_at, s.last_used, COUNT(c.id) AS turns FROM sessions s "
            "LEFT JOIN conversations c ON c.session_id = s.session_id GROUP BY s.session_id ORDER BY s.last_used DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def rename_session(self, session_id: str, name: str) -> None:
        self._db().execute("UPDATE sessions SET name=? WHERE session_id=?", (name.strip()[:80] or "Chat", session_id))
        self._db().commit()

    def delete_session(self, session_id: str) -> None:
        self._db().execute("DELETE FROM conversations WHERE session_id=?", (session_id,))
        self._db().execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
        self._db().commit()
        if self.session_id == session_id:
            self.session_id = None

    def get_history(self, session_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        sid = session_id or self._ensure_session()
        rows = self._db().execute(
            "SELECT id, timestamp, user_query, final_answer, feedback, notes_used, citations, model, latency_ms, "
            "removed "
            "FROM conversations WHERE session_id=? ORDER BY id DESC LIMIT ?", (sid, limit)).fetchall()
        out = []
        for r in reversed(rows):
            out.append({"id": r["id"], "time": r["timestamp"], "user_query": r["user_query"],
                        "answer": r["final_answer"] or "", "feedback": r["feedback"],
                        "notes": json.loads(r["notes_used"] or "[]"), "citations": json.loads(r["citations"] or "[]"),
                        "model": r["model"], "latency_ms": r["latency_ms"],
                        "removed": json.loads(r["removed"] or "[]")})
        return out

    def _save_conversation(self, session_id: str, question: str, answer: str, notes: List[Dict[str, Any]],
                           citations: List[Dict[str, Any]], model: str, started: float,
                           removed: Optional[List[str]] = None) -> int:
        db = self._db()
        ts = now_stamp()
        cur = db.execute(
            "INSERT INTO conversations (session_id, timestamp, user_query, final_answer, notes_used, citations, model, "
            "latency_ms, removed) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (session_id, ts, question, answer, json.dumps(notes), json.dumps(citations), model,
             (time.time() - started) * 1000, json.dumps(removed or [])))
        row = db.execute("SELECT name FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        if row and row["name"] in ("New chat", None, ""):
            db.execute("UPDATE sessions SET name=? WHERE session_id=?", (question[:60], session_id))
        db.execute("UPDATE sessions SET last_used=? WHERE session_id=?", (ts, session_id))
        db.commit()
        return int(cur.lastrowid)

    def record_feedback(self, conversation_id: int, score: float) -> None:
        """Helpful (+1) / unhelpful (-1): nudges the ranking weight of the notes that were used."""
        db = self._db()
        row = db.execute("SELECT notes_used FROM conversations WHERE id=?", (conversation_id,)).fetchone()
        if row is None:
            return
        db.execute("UPDATE conversations SET feedback=? WHERE id=?", (float(score), conversation_id))
        factor = 1.1 if score > 0 else 0.9
        for ref in json.loads(row["notes_used"] or "[]"):
            path = ref.get("path")
            w = min(1.3, max(0.7, self._weights.get(path, 1.0) * factor))
            self._weights[path] = w
            db.execute("UPDATE notes SET weight=? WHERE path=?", (w, path))
        db.commit()

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def settings(self) -> Dict[str, Any]:
        providers = []
        for p in PROVIDERS.values():
            providers.append({"id": p.id, "label": p.label, "local": p.local, "embeddings": p.embeddings,
                              "base_url": p.base_url, "key_env": p.key_env,
                              "has_key": bool(p.key_env and os.environ.get(p.key_env)),
                              "chat_model": p.chat_model, "embed_model": p.embed_model})
        return {"llm": self.config["llm"], "embedding": self.config["embedding"], "answer": self.config["answer"],
                "ingest": self.config["ingest"], "providers": providers, "styles": list(ANSWER_STYLES),
                "llm_ready": self.llm is not None, "embedding_ready": self.embedder is not None}

    async def update_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        for section in ("llm", "embedding", "answer", "ingest"):
            if isinstance(patch.get(section), dict):
                if section in ("llm", "embedding") and "provider" in patch[section]:
                    provider_spec(patch[section]["provider"])  # validates
                self.config[section] = _merge(self.config[section], patch[section])
        self.save_config()
        old_embed = self.embedder.label if self.embedder else None
        self._build_models()
        if self.embedder and self.embedder.label != old_embed:
            self._invalidate_index()  # notes are re-embedded lazily with the new model
        return self.settings()

    def save_api_key(self, provider: str, key: str) -> None:
        spec = provider_spec(provider)
        if not spec.key_env:
            raise ValueError(f"{spec.label} does not use an API key.")
        from dotenv import set_key

        if not self.env_path.exists():
            self.env_path.write_text("", encoding="utf-8")
        set_key(str(self.env_path), spec.key_env, key.strip(), quote_mode="never")
        os.environ[spec.key_env] = key.strip()
        self._build_models()

    async def provider_models(self, provider: str, base_url: str = "") -> List[str]:
        return await list_models(provider, base_url)

    async def health(self) -> Dict[str, Any]:
        """Cheap setup check (no model call): is each provider reachable and is each model installed?"""
        out: Dict[str, Any] = {"ok": True, "problems": []}
        for role, section in (("answer", "llm"), ("embedding", "embedding")):
            cfg = self.config[section]
            spec = provider_spec(cfg["provider"])
            model = cfg.get("model") or (spec.chat_model if role == "answer" else spec.embed_model)
            if spec.key_env and not spec.local and spec.id != "custom" and not os.environ.get(spec.key_env):
                out["problems"].append({"role": role, "message": f"Add your {spec.label} API key in Settings.",
                                        "fix": None})
                continue
            if spec.kind != "ollama":
                continue
            try:
                installed = await list_models(spec.id, cfg.get("base_url", ""))
            except LLMError:
                out["problems"].append({"role": role, "message": "Ollama is not running.", "fix": "ollama serve"})
                break
            names = set(installed) | {m.split(":")[0] for m in installed if m.endswith(":latest")}
            if model not in names:
                out["problems"].append({"role": role, "message": f"The {role} model {model} is not installed.",
                                        "fix": f"ollama pull {model}"})
        out["ok"] = not out["problems"]
        return out

    async def test_connection(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        try:
            llm, _ = self._require_models()
            t = time.time()
            reply = await llm.complete("Reply with one word.", "Say: ready", max_tokens=10)
            out["llm"] = {"ok": True, "reply": reply[:40], "ms": int((time.time() - t) * 1000), "model": llm.label}
        except LLMError as exc:
            out["llm"] = {"ok": False, "error": str(exc)}
        try:
            _, embedder = self._require_models()
            t = time.time()
            vec = await embedder.embed(["hello"], kind="query")
            out["embedding"] = {"ok": True, "dims": int(vec.shape[1]), "ms": int((time.time() - t) * 1000),
                                "model": embedder.label}
        except LLMError as exc:
            out["embedding"] = {"ok": False, "error": str(exc)}
        return out


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _same_fact(a: str, b: str) -> bool:
    """Two facts say the same thing: high word overlap, or the same numbers with moderate overlap."""
    j = jaccard(a, b)
    if j >= 0.7:
        return True
    na, nb = set(_NUM.findall(a)), set(_NUM.findall(b))
    return bool(na) and na == nb and j >= 0.3


def _reassign_facts(topics: List[ExtractedTopic]) -> List[ExtractedTopic]:
    """Move a fact to the topic it is actually about.

    Small models often list a section's facts under the wrong topic. A fact that names none of its
    topic's words, but does name another topic from the same section, is moved there.
    """
    if len(topics) < 2:
        return topics
    for topic in topics:
        names = [topic.title, *topic.aliases]
        keep = []
        for fact in topic.facts:
            if any(mentions(fact.text, n) for n in names):
                keep.append(fact)
                continue
            target = next((t for t in topics if t is not topic
                           and any(mentions(fact.text, n) for n in [t.title, *t.aliases])), None)
            if target is not None and all(jaccard(fact.text, f.text) < 0.8 for f in target.facts):
                target.facts.append(fact)
            elif target is None:
                keep.append(fact)
        topic.facts = keep
    return [t for t in topics if t.facts]


_DOC_WORDS = {"notes", "note", "guide", "brief", "report", "overview", "summary", "document", "handbook",
              "manual", "introduction", "basics", "primer", "paper", "draft", "final"}


def _strip_doc_words(title: str) -> str:
    """Turn a document-style title into a topic title by dropping words like 'notes' or 'guide'."""
    words = [w for w in title.split() if w.casefold() not in _DOC_WORDS]
    return " ".join(words) if words else ""


def _clean_title(text: str) -> str:
    text = re.sub(r"[\[\]#*_`\"|]", "", text).strip(" .:-–")
    text = re.sub(r"\s+", " ", text)
    if not text or len(text) > 70 or len(text.split()) > 8:
        return ""
    if text.islower():
        text = " ".join(w.capitalize() if len(w) > 3 or i == 0 else w for i, w in enumerate(text.split()))
    return text


def _clean_sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", text.replace("[[", "").replace("]]", "")).strip(" -•*")
    if text and text[-1] not in ".!?":
        text += "."
    return text[:1].upper() + text[1:] if text else text


_FOLLOW_UP = re.compile(r"\b(it|its|they|them|their|this|that|these|those|he|she|him|her|there|above|more|else|"
                        r"also|same|previous|earlier)\b", re.IGNORECASE)


def _is_follow_up(question: str) -> bool:
    """A question that refers back to the previous turn ('how long do they last?')."""
    if not _FOLLOW_UP.search(question):
        return False
    own_words = content_tokens(_FOLLOW_UP.sub(" ", question)) - {"tell", "explain", "describe"}
    return len(own_words) <= 2  # "how efficient are they?" yes; "what is net metering and why does it help?" no


def _ground_answer(answer: str, context: str, min_support: float = 0.5) -> Tuple[str, List[str]]:
    """Drop answer sentences whose content words or numbers are not in the vault context.

    Small models sometimes add outside knowledge even when told not to; this check runs in code,
    so an unsupported sentence never reaches the user.
    """
    if answer.strip().startswith(NOT_IN_VAULT):
        return NOT_IN_VAULT, []
    ctx_tokens = content_tokens(context)
    removed: List[str] = []
    out_lines: List[str] = []
    for line in answer.splitlines():
        if not line.strip():
            out_lines.append("")
            continue
        m = re.match(r"^(\s*(?:[-*•]|\d+[.)])\s+)?(.*)$", line)
        prefix, body = (m.group(1) or ""), m.group(2)
        kept = []
        for sentence in re.split(r"(?<=[.!?\]])\s+(?=[A-Z0-9\"'(*])", body):
            plain = _strip_citations(sentence).strip()
            tokens = content_tokens(plain)
            if len(tokens) < 3 or plain.rstrip(":").endswith(("following", "include", "includes")):
                kept.append(sentence)
                continue
            grounded, cut = _ground_sentence(sentence, ctx_tokens, context, min_support)
            if grounded:
                kept.append(grounded)
                if cut:
                    removed.append(cut)
            else:
                removed.append(plain)
        if kept and any(len(content_tokens(_strip_citations(s))) >= 3 for s in kept):
            out_lines.append(prefix + " ".join(kept))
        elif kept and not removed:
            out_lines.append(prefix + " ".join(kept))
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()
    if not text or not any(len(content_tokens(_strip_citations(ln))) >= 3 for ln in text.splitlines()):
        return NOT_IN_VAULT, removed
    return _add_missing_citations(text, context), removed


_CLAUSE_SPLIT = re.compile(r"(,\s+|;\s+|\s+(?=(?:due to|because|which|while|so that|to ensure|meaning|"
                           r"thereby|as a result|in order to)\b))", re.IGNORECASE)


_UNIT_CACHE: Dict[int, List[set]] = {}


def _context_units(context: str) -> List[set]:
    """Token sets of each fact line and excerpt line in the context (cached per context)."""
    key = hash(context)
    if key not in _UNIT_CACHE:
        if len(_UNIT_CACHE) > 32:
            _UNIT_CACHE.clear()
        _UNIT_CACHE[key] = [content_tokens(ln) for ln in context.splitlines()
                            if ln.startswith("- ") or re.match(r"^\[\d+\] ", ln) or (ln and not ln.startswith("#"))]
    return _UNIT_CACHE[key]


def _ground_sentence(sentence: str, ctx_tokens: set, context: str,
                     min_support: float) -> Tuple[Optional[str], str]:
    """Keep the supported leading clauses of a sentence; cut the rest.

    Returns (kept sentence or None, the text that was cut).
    """
    cites = "".join(re.findall(r"\[\d+\]", sentence))
    plain = _strip_citations(sentence).strip().rstrip(".!?").strip()
    end = sentence.rstrip()[-1] if sentence.rstrip()[-1:] in ".!?" else "."

    units = _context_units(context)

    def ok(text: str) -> bool:
        if support_score(text, ctx_tokens) < min_support or not numbers_supported(text, context):
            return False
        # Most of the claim must come from one fact or excerpt, not from words scattered across notes.
        return max((support_score(text, u) for u in units), default=0.0) >= 0.4

    if ok(plain):
        return sentence, ""
    pieces = _CLAUSE_SPLIT.split(plain)
    clauses: List[str] = []
    buf = ""
    for piece in pieces:
        buf += piece
        if _CLAUSE_SPLIT.fullmatch(piece) is None and len(content_tokens(buf)) >= 3:
            clauses.append(buf)
            buf = ""
    if buf:
        if clauses:
            clauses[-1] += buf
        else:
            clauses.append(buf)
    kept = ""
    for clause in clauses:
        candidate = kept + clause
        if not ok(clause) or not ok(candidate):
            break
        kept = candidate
    kept = kept.rstrip(" ,;")
    if not kept or len(content_tokens(kept)) < 3:
        return None, plain
    cut = plain[len(kept):].strip(" ,;")
    return f"{kept}{(' ' + cites) if cites else ''}{end}", cut


def _add_missing_citations(answer: str, context: str) -> str:
    """Attach [n] to factual sentences the model left uncited, using the vault fact they match best."""
    facts = []
    for line in context.splitlines():
        m = re.match(r"^- (.*?)\s*((?:\[\d+\])+)\s*$", line)
        if m:
            facts.append((content_tokens(m.group(1)), re.findall(r"\[\d+\]", m.group(2))[0]))
    if not facts:
        return answer

    def fix(sentence: str) -> str:
        if re.search(r"\[\d+\]", sentence):
            return sentence
        tokens = content_tokens(sentence)
        if len(tokens) < 3:
            return sentence
        best, cite = 0.0, ""
        for ftokens, c in facts:
            score = len(tokens & ftokens) / len(tokens)
            if score > best:
                best, cite = score, c
        if best < 0.5:
            return sentence
        stripped = sentence.rstrip()
        if stripped and stripped[-1] in ".!?":
            return stripped[:-1] + f" {cite}" + stripped[-1]
        return stripped + f" {cite}"

    lines = []
    for line in answer.splitlines():
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*])", line)
        lines.append(" ".join(fix(p) for p in parts))
    return "\n".join(lines)


def _strip_citations(text: str) -> str:
    return re.sub(r"\s*\[\d+\]", "", text or "")


def _tidy_answer(text: str, n_sources: int) -> str:
    """Remove citation numbers that point to no source, and tidy whitespace."""
    # "damage. [1] Next" -> "damage [1]. Next": keep each citation with the sentence it belongs to.
    text = re.sub(r"([.!?])[ \t]*((?:\[\d+(?:\s*,\s*\d+)*\])+)", r" \2\1", text)
    text = re.sub(r"\[(\d+)\]", lambda m: m.group(0) if 1 <= int(m.group(1)) <= n_sources else "", text)
    text = re.sub(r"\[(\d+(?:\s*,\s*\d+)+)\]",
                  lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")
                                    if 1 <= int(n) <= n_sources), text)
    return re.sub(r"[ \t]+\n", "\n", text).strip()


def _dedupe_changes(changes: List[NoteChange]) -> List[NoteChange]:
    """Collapse several writes of the same note into one log line."""
    merged: Dict[str, NoteChange] = {}
    for c in changes:
        if c.kind == "unchanged":
            continue
        if c.path in merged:
            prev = merged[c.path]
            prev.added += [a for a in c.added if a not in prev.added]
            prev.removed += [r for r in c.removed if r not in prev.removed]
            if c.kind == "deleted":
                prev.kind = "deleted"
        else:
            merged[c.path] = NoteChange(c.title, c.path, c.kind, list(c.added), list(c.removed))
    return list(merged.values())
