"""Document reading, cleaning, sectioning and fact-grounding helpers.

Everything here is deterministic (no model calls) so it is fast and testable.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence, Set, Tuple

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "than", "to", "of", "in", "on", "for", "with",
    "by", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that", "these",
    "those", "at", "from", "into", "over", "under", "about", "we", "you", "they", "he", "she", "i", "me",
    "my", "our", "your", "their", "them", "his", "her", "which", "who", "whom", "what", "when", "where",
    "why", "how", "can", "could", "should", "would", "will", "may", "might", "must", "do", "does", "did",
    "has", "have", "had", "not", "no", "so", "also", "such", "there", "here", "all", "any", "each",
    "more", "most", "other", "some", "very", "only", "own", "same", "both", "between", "through",
    "during", "before", "after", "above", "below", "up", "down", "out", "off", "again", "further",
    "once", "while", "because", "until", "against", "among", "per", "via", "within", "without", "s",
}

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_PAGE_NUMBER_LINE = re.compile(r"^\s*(?:page\s*)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?\s*$", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_NUMBERED_HEADING = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.|chapter\s+\d+|section\s+\d+)\s+\S", re.IGNORECASE)


@dataclass
class Page:
    num: int
    text: str


@dataclass
class Section:
    index: int
    heading: str
    paragraphs: List[Tuple[int, str]] = field(default_factory=list)  # (page, text)

    @property
    def text(self) -> str:
        return "\n\n".join(p for _, p in self.paragraphs)

    @property
    def pages(self) -> List[int]:
        return sorted({pg for pg, _ in self.paragraphs})

    @property
    def page_start(self) -> int:
        return self.pages[0] if self.paragraphs else 1

    @property
    def page_end(self) -> int:
        return self.pages[-1] if self.paragraphs else 1

    @property
    def words(self) -> int:
        return sum(len(p.split()) for _, p in self.paragraphs)


# ---------------------------------------------------------------------------
# Tokens and grounding
# ---------------------------------------------------------------------------


def _stem(word: str) -> str:
    if len(word) <= 4 or word.endswith("ss"):
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("ses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if word.endswith("s"):
        return word[:-1]
    return word


def tokenize(text: str) -> List[str]:
    return [_stem(w.lower().strip("'-")) for w in _WORD.findall(text) if w.lower() not in STOPWORDS and len(w) > 1]


def content_tokens(text: str) -> Set[str]:
    return set(tokenize(text))


def _prefixes(tokens: Set[str]) -> Set[str]:
    return {t[:5] for t in tokens if len(t) >= 5}


def support_score(claim: str, source_tokens: Set[str]) -> float:
    """Fraction of a claim's content words that appear in the source text.

    Words of 5+ letters also match on their first five letters, so "replacement" matches "replacing".
    """
    tokens = content_tokens(claim)
    if not tokens:
        return 0.0
    prefixes = _prefixes(source_tokens)
    hits = sum(1 for t in tokens if t in source_tokens or (len(t) >= 5 and t[:5] in prefixes))
    return hits / len(tokens)


def mentions(text: str, name: str) -> bool:
    """True when text mentions any content word of name (prefix-tolerant)."""
    name_tokens = content_tokens(name)
    if not name_tokens:
        return False
    return support_score(" ".join(name_tokens), content_tokens(text)) > 0


def numbers_supported(claim: str, source_text: str) -> bool:
    """Every number in the claim must literally appear in the source (guards invented figures)."""
    src_numbers = {n.replace(",", "") for n in _NUMBER.findall(source_text)}
    for n in _NUMBER.findall(claim):
        if n.replace(",", "") not in src_numbers:
            return False
    return True


def jaccard(a: str, b: str) -> float:
    """Word-overlap similarity; words of 5+ letters compare on their first five letters."""
    ta = {t[:5] if len(t) >= 5 else t for t in content_tokens(a)}
    tb = {t[:5] if len(t) >= 5 else t for t in content_tokens(b)}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def best_page(claim: str, section: Section) -> int:
    tokens = content_tokens(claim)
    best, best_score = section.page_start, -1.0
    by_page: dict = {}
    for page, text in section.paragraphs:
        by_page.setdefault(page, set()).update(content_tokens(text))
    for page, page_tokens in by_page.items():
        score = len(tokens & page_tokens)
        if score > best_score:
            best, best_score = page, score
    return best


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(re.sub(r"\s+", " ", text)) if s.strip()]


def best_excerpt(claim: str, page_text: str, max_words: int = 70) -> str:
    """The 1-2 sentence window of page_text that best supports the claim."""
    sentences = split_sentences(page_text)
    if not sentences:
        return ""
    tokens = content_tokens(claim)
    best_i, best_score = 0, -1.0
    for i, s in enumerate(sentences):
        score = support_score(" ".join(tokens), content_tokens(s))
        if score > best_score:
            best_i, best_score = i, score
    window = sentences[best_i]
    if best_i + 1 < len(sentences) and len(window.split()) < max_words // 2:
        window += " " + sentences[best_i + 1]
    words = window.split()
    return " ".join(words[:max_words]) + ("…" if len(words) > max_words else "")


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def read_document(path: Path) -> Tuple[str, List[Page]]:
    """Return (kind, pages). kind is "pdf" or "text"."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: PDF, TXT, MD.")
    if ext == ".pdf":
        return "pdf", _read_pdf(path)
    raw = path.read_text(encoding="utf-8", errors="replace")
    return "text", _split_text_into_parts(raw)


def _read_pdf(path: Path) -> List[Page]:
    import pypdfium2 as pdfium

    pages: List[Page] = []
    pdf = pdfium.PdfDocument(str(path))
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            textpage = page.get_textpage()
            try:
                text = textpage.get_text_bounded()
            finally:
                textpage.close()
                page.close()
            pages.append(Page(i + 1, text or ""))
    finally:
        pdf.close()
    return pages


def _split_text_into_parts(raw: str, part_chars: int = 3500) -> List[Page]:
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    blocks = [b for b in re.split(r"\n\s*\n", raw) if b.strip()]
    parts: List[Page] = []
    buf: List[str] = []
    size = 0
    for block in blocks:
        if buf and size + len(block) > part_chars:
            parts.append(Page(len(parts) + 1, "\n\n".join(buf)))
            buf, size = [], 0
        buf.append(block)
        size += len(block)
    if buf:
        parts.append(Page(len(parts) + 1, "\n\n".join(buf)))
    return parts or [Page(1, "")]


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def _line_signature(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def clean_pages(pages: Sequence[Page]) -> List[Page]:
    """Remove repeated headers/footers and page numbers, fix hyphenation, re-flow lines into paragraphs."""
    split = [[ln.rstrip() for ln in p.text.replace("\r\n", "\n").replace("\r", "\n").split("\n")] for p in pages]

    repeated: Set[str] = set()
    if len(pages) >= 3:
        counts: Counter = Counter()
        for lines in split:
            nonblank = [ln for ln in lines if ln.strip()]
            depth = 2 if len(nonblank) >= 8 else 1
            edge = nonblank[:depth] + nonblank[-depth:]
            counts.update({_line_signature(ln) for ln in edge if len(ln.strip()) < 90})
        threshold = max(2, int(len(pages) * 0.4))
        repeated = {sig for sig, c in counts.items() if c >= threshold}

    cleaned: List[Page] = []
    for page, lines in zip(pages, split):
        kept = [ln for ln in lines if not _PAGE_NUMBER_LINE.match(ln) and _line_signature(ln) not in repeated]
        cleaned.append(Page(page.num, _reflow(kept)))
    return cleaned


def is_heading(line: str) -> bool:
    text = line.strip()
    if not text or len(text) < 3 or len(text) > 90:
        return False
    words = text.split()
    if len(words) > 12 or text[-1] in ".,;:!?" and not _NUMBERED_HEADING.match(text):
        return False
    if text.endswith((".", ",", ";")):
        return False
    if _NUMBERED_HEADING.match(text):
        return True
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.8 and len(letters) > 3:
        return True
    capitalised = sum(1 for w in words if w[0].isupper() or not w[0].isalpha())
    return len(words) <= 8 and capitalised / len(words) >= 0.75 and not text.endswith(":")


def _reflow(lines: List[str]) -> str:
    """Join hard-wrapped lines into paragraphs; keep headings on their own line."""
    paragraphs: List[str] = []
    current: List[str] = []
    lengths = [len(ln.strip()) for ln in lines if ln.strip()]
    typical = sorted(lengths)[len(lengths) // 2] if lengths else 80

    def flush() -> None:
        if current:
            paragraphs.append(" ".join(current).strip())
            current.clear()

    for raw in lines:
        line = raw.strip()
        if not line:
            flush()
            continue
        md_heading = re.match(r"^#{1,6}\s+(.+)$", line)
        if md_heading:  # Markdown heading in .md files
            flush()
            paragraphs.append(md_heading.group(1).strip())
            continue
        if is_heading(line) and (not current or current[-1].endswith((".", ":", "!", "?"))):
            flush()
            paragraphs.append(line)
            continue
        if current:
            prev = current[-1]
            if prev.endswith("-") and line[:1].islower():
                current[-1] = prev[:-1] + line
                continue
            short_prev = len(prev) < typical * 0.7
            if prev.endswith((".", "!", "?", ":")) and short_prev and line[:1].isupper():
                flush()
        if line.startswith(("•", "- ", "* ", "–")) or re.match(r"^\(?\d+[.)]\s", line):
            flush()
        current.append(line)
    flush()
    return "\n\n".join(p for p in paragraphs if p)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def build_sections(pages: Sequence[Page], target_words: int = 550, max_words: int = 850) -> List[Section]:
    """Group paragraphs into sections of roughly target_words, breaking at headings when possible."""
    sections: List[Section] = []
    current = Section(index=0, heading="")

    def close() -> None:
        nonlocal current
        if current.paragraphs:
            if not current.heading:
                current.heading = _guess_heading(current)
            sections.append(current)
        current = Section(index=len(sections), heading="")

    for page in pages:
        for para in (p.strip() for p in page.text.split("\n\n")):
            if not para:
                continue
            words = len(para.split())
            if is_heading(para) and words <= 12:
                if current.words >= target_words * 0.45:
                    close()
                if not current.paragraphs:
                    current.heading = para
                    continue
            if current.words + words > max_words and current.paragraphs:
                close()
            if words > max_words:
                for piece in _split_long(para, target_words):
                    if current.words + len(piece.split()) > max_words and current.paragraphs:
                        close()
                    current.paragraphs.append((page.num, piece))
                continue
            current.paragraphs.append((page.num, para))
            if current.words >= target_words:
                close()
    close()
    for i, s in enumerate(sections):
        s.index = i
    return sections


def _split_long(paragraph: str, target_words: int) -> Iterable[str]:
    buf: List[str] = []
    count = 0
    for sentence in split_sentences(paragraph):
        n = len(sentence.split())
        if buf and count + n > target_words:
            yield " ".join(buf)
            buf, count = [], 0
        buf.append(sentence)
        count += n
    if buf:
        yield " ".join(buf)


def _guess_heading(section: Section) -> str:
    first = section.paragraphs[0][1]
    words = first.split()
    return " ".join(words[:8]) + ("…" if len(words) > 8 else "")
