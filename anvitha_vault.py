"""The ANVITHA vault: an Obsidian-compatible folder of linked Markdown notes.

    vault/
      index.md      catalogue of all topics and sources
      log.md        append-only change history (who / when / what was added or removed)
      originals/    the user's files, unchanged
      sources/      one "Source - <name>.md" note per original file
      topics/       one note per topic, merged across files

Markdown files are the source of truth. SQLite (`notes` table) keeps the last
known content, a hash (to detect outside edits), the embedding and a feedback weight.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

TOPICS_DIR = "topics"
SOURCES_DIR = "sources"
ORIGINALS_DIR = "originals"
SOURCE_PREFIX = "Source - "

_CITATION = re.compile(r"\[\[([^\]|#]+)(?:#page=(\d+))?(?:\|[^\]]*)?\]\]")
_CITATION_GROUP = re.compile(r"\s*\(((?:\s*\[\[[^\]]+\]\]\s*,?)+)\)\s*$")
_WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
_BAD_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f#\[\]^]')


def now_stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M")


def safe_filename(title: str) -> str:
    name = _BAD_FILENAME.sub(" ", title)
    name = re.sub(r"\s+", " ", name).strip(" .")
    return (name or "Untitled")[:80]


def title_key(title: str) -> str:
    words = re.sub(r"[^a-z0-9 ]+", " ", title.casefold()).split()
    stemmed = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]
    return " ".join(stemmed)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Note model
# ---------------------------------------------------------------------------


@dataclass
class Citation:
    source: str  # original filename, e.g. "report.pdf"
    page: Optional[int] = None

    def render(self) -> str:
        stem = Path(self.source).stem
        if self.page is None:
            return f"[[{self.source}|{stem}]]"
        unit = "p." if self.source.lower().endswith(".pdf") else "part "
        anchor = f"#page={self.page}" if self.source.lower().endswith(".pdf") else ""
        return f"[[{self.source}{anchor}|{stem} {unit}{self.page}]]"

    def key(self) -> Tuple[str, Optional[int]]:
        return (self.source, self.page)


@dataclass
class Fact:
    text: str
    citations: List[Citation] = field(default_factory=list)

    def render(self) -> str:
        cites = ", ".join(c.render() for c in self.citations)
        return f"- {self.text}" + (f" ({cites})" if cites else "")

    def add_citation(self, citation: Citation) -> bool:
        if any(c.key() == citation.key() for c in self.citations):
            return False
        self.citations.append(citation)
        return True


@dataclass
class TopicNote:
    title: str
    summary: str = ""
    aliases: List[str] = field(default_factory=list)
    facts: List[Fact] = field(default_factory=list)
    related: List[str] = field(default_factory=list)
    created: str = field(default_factory=now_stamp)
    updated: str = field(default_factory=now_stamp)
    extra_sections: List[Tuple[str, str]] = field(default_factory=list)  # user-added sections, kept verbatim

    @property
    def sources(self) -> List[str]:
        seen: Dict[str, None] = {}
        for f in self.facts:
            for c in f.citations:
                seen.setdefault(c.source, None)
        return list(seen)

    def pages_for(self, source: str) -> List[int]:
        return sorted({c.page for f in self.facts for c in f.citations if c.source == source and c.page})

    @property
    def filename(self) -> str:
        return safe_filename(self.title) + ".md"

    @property
    def relpath(self) -> str:
        return f"{TOPICS_DIR}/{self.filename}"

    def embedding_text(self) -> str:
        alias = f" Also called: {', '.join(self.aliases)}." if self.aliases else ""
        return f"{self.title}.{alias} {self.summary}"

    def search_text(self) -> str:
        return " ".join([self.title] * 3 + self.aliases + [self.summary] + [f.text for f in self.facts])


def render_topic(note: TopicNote) -> str:
    fm = [
        "---",
        f"title: {json.dumps(note.title, ensure_ascii=False)}",
        f"aliases: {json.dumps(note.aliases, ensure_ascii=False)}",
        "type: topic",
        f"sources: {json.dumps(note.sources, ensure_ascii=False)}",
        f"created: {note.created}",
        f"updated: {note.updated}",
        "---",
        "",
        f"# {note.title}",
        "",
    ]
    body = fm
    if note.summary:
        body += [note.summary.strip(), ""]
    body += ["## Facts"]
    body += [f.render() for f in note.facts] or ["- (no facts yet)"]
    body += ["", "## Related"]
    body += [f"- [[{t}]]" for t in note.related] or ["- (none yet)"]
    body += ["", "## Sources"]
    for src in note.sources:
        pages = note.pages_for(src)
        unit = "pages" if src.lower().endswith(".pdf") else "parts"
        page_txt = f" ({unit} {', '.join(map(str, pages))})" if pages else ""
        body.append(f"- [[{SOURCE_PREFIX}{Path(src).stem}]] · [[{src}]]{page_txt}")
    if not note.sources:
        body.append("- (none)")
    for heading, text in note.extra_sections:
        body += ["", f"## {heading}", text.rstrip()]
    return "\n".join(body).rstrip() + "\n"


def _parse_frontmatter(text: str) -> Tuple[Dict[str, object], str]:
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    meta: Dict[str, object] = {}
    for line in text[3:end].strip().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        try:
            meta[key.strip()] = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            meta[key.strip()] = value.strip('"')
    return meta, text[end + 4 :].lstrip("\n")


def parse_citations(text: str) -> List[Citation]:
    return [Citation(m.group(1).strip(), int(m.group(2)) if m.group(2) else None) for m in _CITATION.finditer(text)]


def _parse_citation_label_page(raw: str) -> Optional[int]:
    m = re.search(r"\|[^\]]*?(?:p\.|part )\s*(\d+)\]\]", raw)
    return int(m.group(1)) if m else None


def parse_topic(text: str, fallback_title: str = "") -> TopicNote:
    meta, body = _parse_frontmatter(text)
    title = str(meta.get("title") or fallback_title or "Untitled")
    aliases = [str(a) for a in meta.get("aliases", []) if str(a).strip()] if isinstance(meta.get("aliases"), list) else []
    note = TopicNote(title=title, aliases=aliases,
                     created=str(meta.get("created") or now_stamp()), updated=str(meta.get("updated") or now_stamp()))

    sections: List[Tuple[str, List[str]]] = [("__intro__", [])]
    for line in body.splitlines():
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif line.startswith("# ") and sections[-1][0] == "__intro__" and not sections[-1][1]:
            continue
        else:
            sections[-1][1].append(line)

    for heading, lines in sections:
        content = "\n".join(lines).strip()
        low = heading.lower()
        if heading == "__intro__":
            note.summary = content
        elif low == "facts":
            for line in lines:
                line = line.strip()
                if not line.startswith(("- ", "* ")) or line[2:].strip() == "(no facts yet)":
                    continue
                item = line[2:].strip()
                cites: List[Citation] = []
                m = _CITATION_GROUP.search(item)
                if m:
                    group = m.group(1)
                    for cm in _CITATION.finditer(group):
                        page = int(cm.group(2)) if cm.group(2) else _parse_citation_label_page(cm.group(0))
                        cites.append(Citation(cm.group(1).strip(), page))
                    item = item[: m.start()].rstrip()
                if item:
                    note.facts.append(Fact(item, cites))
        elif low == "related":
            for m in _WIKILINK.finditer(content):
                target = m.group(1).strip()
                if target not in note.related:
                    note.related.append(target)
        elif low == "sources":
            continue  # derived from fact citations
        else:
            note.extra_sections.append((heading, content))
    return note


@dataclass
class NoteChange:
    title: str
    path: str
    kind: str  # created | updated | deleted
    added: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)


def diff_lines(old: str, new: str) -> Tuple[List[str], List[str]]:
    ignore = re.compile(r"^(updated|created|sources):")
    added, removed = [], []
    for line in difflib.ndiff(old.splitlines(), new.splitlines()):
        tag, text = line[:2], line[2:].strip()
        if not text or ignore.match(text) or text in {"---"}:
            continue
        if tag == "+ ":
            added.append(text)
        elif tag == "- ":
            removed.append(text)
    return added, removed


# ---------------------------------------------------------------------------
# Vault store
# ---------------------------------------------------------------------------


class Vault:
    def __init__(self, root: Path, conn: sqlite3.Connection) -> None:
        self.root = Path(root)
        self.conn = conn
        for sub in (TOPICS_DIR, SOURCES_DIR, ORIGINALS_DIR):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.log_path = self.root / "log.md"
        self.index_path = self.root / "index.md"
        if not self.log_path.exists():
            self.log_path.write_text(
                "# Vault log\n\nEvery change to the vault is recorded here: when it happened, who made it, "
                "and what was added or removed.\n",
                encoding="utf-8",
            )
        self.topics: Dict[str, TopicNote] = {}  # title_key -> note
        self.paths: Dict[str, str] = {}  # title_key -> relpath on disk
        self.load()

    # -- loading -----------------------------------------------------------
    def load(self) -> None:
        self.topics.clear()
        self.paths.clear()
        for path in sorted((self.root / TOPICS_DIR).glob("*.md")):
            try:
                note = parse_topic(path.read_text(encoding="utf-8"), fallback_title=path.stem)
            except OSError:
                continue
            key = title_key(note.title)
            self.topics[key] = note
            self.paths[key] = f"{TOPICS_DIR}/{path.name}"

    def get(self, title: str) -> Optional[TopicNote]:
        return self.topics.get(title_key(title))

    def find(self, title: str, aliases: Iterable[str] = ()) -> Optional[TopicNote]:
        keys = [title_key(title)] + [title_key(a) for a in aliases]
        for k in keys:
            if k in self.topics:
                return self.topics[k]
        alias_index = {title_key(a): n for n in self.topics.values() for a in n.aliases}
        for k in keys:
            if k in alias_index:
                return alias_index[k]
        return None

    def path_for(self, note: TopicNote) -> str:
        return self.paths.get(title_key(note.title), note.relpath)

    # -- db helpers --------------------------------------------------------
    def _db_row(self, relpath: str) -> Optional[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM notes WHERE path = ?", (relpath,)).fetchone()

    def _db_upsert(self, relpath: str, title: str, kind: str, content: str) -> None:
        self.conn.execute(
            "INSERT INTO notes (path, title, kind, content, hash, updated) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(path) DO UPDATE SET title=excluded.title, kind=excluded.kind, content=excluded.content, "
            "hash=excluded.hash, updated=excluded.updated",
            (relpath, title, kind, content, sha256_text(content), now_stamp()),
        )

    # -- writing -----------------------------------------------------------
    def save_topic(self, note: TopicNote) -> NoteChange:
        key = title_key(note.title)
        relpath = self.paths.get(key) or self._unique_relpath(note)
        path = self.root / relpath
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        is_new = not old
        if not is_new:
            note.updated = now_stamp()
        content = render_topic(note)
        if content == old:
            return NoteChange(note.title, relpath, "unchanged")
        path.write_text(content, encoding="utf-8")
        self._db_upsert(relpath, note.title, "topic", content)
        self.topics[key] = note
        self.paths[key] = relpath
        added, removed = diff_lines(old, content)
        return NoteChange(note.title, relpath, "created" if is_new else "updated", added, removed)

    def _unique_relpath(self, note: TopicNote) -> str:
        base = safe_filename(note.title)
        candidate = f"{TOPICS_DIR}/{base}.md"
        n = 2
        taken = set(self.paths.values())
        while candidate in taken or (self.root / candidate).exists():
            candidate = f"{TOPICS_DIR}/{base} ({n}).md"
            n += 1
        return candidate

    def delete_topic(self, note: TopicNote) -> NoteChange:
        key = title_key(note.title)
        relpath = self.paths.pop(key, note.relpath)
        self.topics.pop(key, None)
        path = self.root / relpath
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        if path.exists():
            path.unlink()
        self.conn.execute("DELETE FROM notes WHERE path = ?", (relpath,))
        for other in self.topics.values():
            if note.title in other.related:
                other.related.remove(note.title)
        _, removed = diff_lines(old, "")
        return NoteChange(note.title, relpath, "deleted", [], [r for r in removed if r.startswith("- ")][:5])

    def source_note_relpath(self, filename: str) -> str:
        return f"{SOURCES_DIR}/{safe_filename(SOURCE_PREFIX + Path(filename).stem)}.md"

    def save_source_note(
        self,
        filename: str,
        *,
        summary: str,
        sha256: str,
        page_count: int,
        kind: str,
        topics: List[Tuple[str, List[int]]],
        outline: List[Tuple[int, str]],
        original_available: bool = True,
    ) -> NoteChange:
        relpath = self.source_note_relpath(filename)
        path = self.root / relpath
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        unit = "p." if kind == "pdf" else "part"
        lines = [
            "---",
            f"title: {json.dumps(SOURCE_PREFIX + Path(filename).stem, ensure_ascii=False)}",
            "type: source",
            f"file: {json.dumps(filename, ensure_ascii=False)}",
            f"sha256: {sha256}",
            f"pages: {page_count}",
            f"added: {now_stamp() if not old else _parse_frontmatter(old)[0].get('added', now_stamp())}",
            "---",
            "",
            f"# {filename}",
            "",
            summary.strip() or "_No summary yet._",
            "",
            f"**Original file:** [[{filename}]]" if original_available
            else "**Original file:** not kept (ingested by an older version of ANVITHA)",
            "",
            "## Topics",
        ]
        lines += [
            f"- [[{t}]]" + (f" — {unit} {', '.join(map(str, pages))}" if pages else "") for t, pages in topics
        ] or ["- (none)"]
        lines += ["", "## Outline"]
        lines += [f"- {unit} {p}: {h}" for p, h in outline] or ["- (none)"]
        content = "\n".join(lines).rstrip() + "\n"
        if content == old:
            return NoteChange(SOURCE_PREFIX + Path(filename).stem, relpath, "unchanged")
        path.write_text(content, encoding="utf-8")
        self._db_upsert(relpath, SOURCE_PREFIX + Path(filename).stem, "source", content)
        added, removed = diff_lines(old, content)
        return NoteChange(SOURCE_PREFIX + Path(filename).stem, relpath, "created" if not old else "updated",
                          added, removed)

    def delete_source_note(self, filename: str) -> Optional[NoteChange]:
        relpath = self.source_note_relpath(filename)
        path = self.root / relpath
        if not path.exists():
            return None
        path.unlink()
        self.conn.execute("DELETE FROM notes WHERE path = ?", (relpath,))
        return NoteChange(SOURCE_PREFIX + Path(filename).stem, relpath, "deleted")

    # -- index -------------------------------------------------------------
    def write_index(self) -> None:
        topics = sorted(self.topics.values(), key=lambda n: n.title.casefold())
        sources = sorted((self.root / SOURCES_DIR).glob("*.md"))
        lines = [
            "# Vault index",
            "",
            f"_{len(topics)} topics from {len(sources)} sources · updated {now_stamp()}_",
            "",
            "Start here. Each topic note merges what every source says about it, with page-level citations "
            "back to the original files. See [[log]] for the change history.",
            "",
            "## Topics",
        ]
        for n in topics:
            first = re.split(r"(?<=[.!?])\s", n.summary.strip(), maxsplit=1)[0] if n.summary else ""
            srcs = ", ".join(Path(s).stem for s in n.sources)
            lines.append(f"- [[{n.title}]] — {first} _({len(n.facts)} facts · {srcs})_")
        lines += ["", "## Sources"]
        lines += [f"- [[{p.stem}]]" for p in sources] or ["- (none yet)"]
        self.index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # -- log ---------------------------------------------------------------
    def append_log(self, kind: str, subject: str, actor: str, changes: List[NoteChange], details: str = "") -> None:
        changes = [c for c in changes if c.kind != "unchanged"]
        lines = ["", f"## [{now_stamp()}] {kind} | {subject}", f"- **by:** {actor}"]
        if details:
            lines.append(f"- **details:** {details}")
        for c in changes:
            link = f"[[{Path(c.path).stem}]]" if c.kind != "deleted" else f"~~{c.title}~~"
            counts = f"(+{len(c.added)} / −{len(c.removed)} lines)" if c.kind == "updated" else ""
            lines.append(f"- {c.kind} {link} {counts}".rstrip())
            for a in _interesting(c.added)[:3]:
                lines.append(f"    - added: {_short(a)}")
            for r in _interesting(c.removed)[:3]:
                lines.append(f"    - removed: {_short(r)}")
        if not changes:
            lines.append("- no notes changed")
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    def log_entries(self, limit: int = 200) -> List[Dict[str, object]]:
        text = self.log_path.read_text(encoding="utf-8")
        entries = []
        for block in re.split(r"\n(?=## \[)", text):
            m = re.match(r"## \[([^\]]+)\] ([^|]+)\|\s*(.+)", block.strip())
            if not m:
                continue
            body = block.strip().split("\n", 1)[1] if "\n" in block.strip() else ""
            actor = re.search(r"\*\*by:\*\* (.+)", body)
            entries.append({
                "time": m.group(1),
                "kind": m.group(2).strip(),
                "subject": m.group(3).strip(),
                "actor": actor.group(1).strip() if actor else "",
                "body": body,
            })
        return list(reversed(entries))[:limit]

    # -- user edits --------------------------------------------------------
    def scan_external_edits(self) -> List[NoteChange]:
        """Find notes changed outside ANVITHA (e.g. in Obsidian) since we last wrote them."""
        changes: List[NoteChange] = []
        on_disk = {}
        for sub, kind in ((TOPICS_DIR, "topic"), (SOURCES_DIR, "source")):
            for path in (self.root / sub).glob("*.md"):
                on_disk[f"{sub}/{path.name}"] = (path, kind)
        for relpath, (path, kind) in on_disk.items():
            content = path.read_text(encoding="utf-8")
            row = self._db_row(relpath)
            if row is not None and row["hash"] == sha256_text(content):
                continue
            old = row["content"] if row is not None else ""
            added, removed = diff_lines(old, content)
            title = parse_topic(content, path.stem).title if kind == "topic" else path.stem
            self._db_upsert(relpath, title, kind, content)
            if kind == "topic":
                self.conn.execute("UPDATE notes SET embedding = NULL WHERE path = ?", (relpath,))
            changes.append(NoteChange(title, relpath, "created" if row is None else "updated", added, removed))
        known = {r["path"] for r in self.conn.execute("SELECT path FROM notes").fetchall()}
        for relpath in known - set(on_disk):
            row = self._db_row(relpath)
            self.conn.execute("DELETE FROM notes WHERE path = ?", (relpath,))
            changes.append(NoteChange(row["title"] if row else relpath, relpath, "deleted"))
        if changes:
            self.conn.commit()
            self.load()
        return changes

    def save_user_edit(self, relpath: str, content: str) -> NoteChange:
        path = self.resolve(relpath)
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        if not content.endswith("\n"):
            content += "\n"
        if content == old:
            return NoteChange(path.stem, relpath, "unchanged")
        path.write_text(content, encoding="utf-8")
        kind = "topic" if relpath.startswith(TOPICS_DIR + "/") else "source"
        title = parse_topic(content, path.stem).title if kind == "topic" else path.stem
        self._db_upsert(relpath, title, kind, content)
        if kind == "topic":
            self.conn.execute("UPDATE notes SET embedding = NULL WHERE path = ?", (relpath,))
        self.conn.commit()
        self.load()
        added, removed = diff_lines(old, content)
        return NoteChange(title, relpath, "updated", added, removed)

    def resolve(self, relpath: str) -> Path:
        """Map a vault-relative path to disk, refusing anything outside the vault."""
        relpath = relpath.replace("\\", "/").lstrip("/")
        path = (self.root / relpath).resolve()
        if not str(path).startswith(str(self.root.resolve())) or path.suffix.lower() != ".md":
            raise ValueError("Invalid note path.")
        return path

    def resolve_link(self, target: str) -> Optional[str]:
        """Resolve a [[wikilink]] target to a vault-relative note path."""
        target = target.strip()
        if target.lower() in {"log", "index"}:
            return f"{target.lower()}.md"
        note = self.find(target)
        if note:
            return self.path_for(note)
        src = self.root / SOURCES_DIR / f"{safe_filename(target)}.md"
        if src.exists():
            return f"{SOURCES_DIR}/{src.name}"
        return None


def _interesting(lines: List[str]) -> List[str]:
    return [ln for ln in lines if not ln.startswith(("#", "title:", "aliases:", "type:", "file:", "sha256:", "pages:",
                                                       "added:")) and ln not in {"## Facts", "## Related", "## Sources"}]


def _short(text: str, n: int = 140) -> str:
    text = _CITATION.sub(lambda m: f"{Path(m.group(1)).stem}{' p.' + m.group(2) if m.group(2) else ''}", text)
    text = text.lstrip("- ").strip()
    return text if len(text) <= n else text[: n - 1] + "…"
