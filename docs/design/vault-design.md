# ANVITHA vault: design

## Goal

Ingesting a file builds a **vault**: a folder of linked Markdown notes, one per topic, merged across every
file the user adds. Answers are built only from that vault, and every fact traces back to a page, slide,
sheet row or part of an original file.

## Decisions

- Original files are kept unchanged in `vault/originals/`.
- One topic note per topic. When two files cover the same topic, their facts merge and each keeps its citations.
- Each section of a file is also written to its own `.md` file, linked from the file's source note. Retrieval
  does not read these; splitting files does not by itself reduce made-up answers, the grounding checks do.
- `log.md` records every change: when, who (system and model, or user), and what was added or removed.
- Answers come **only** from the user's files and notes. Notes or passages must show the question is relevant; the answer is
  written from the original passages. No outside knowledge and no fallback model.
- A desktop program in Rust. The engine (`core/`) has no interface code; the shell (`app/`) has no logic.
- No local web server: the screen calls the engine through Tauri, so no port is open.

## Vault layout

```
data/vault/
  index.md              catalogue of every topic and source
  log.md                append-only change history
  originals/            added files, byte-for-byte
  sources/              "Source - <name>.md": overview, topics, outline of one file
  sections/<file>/      "001-<heading>.md", one per section of that file
  topics/               "<Topic>.md": summary, cited facts, related topics, sources
```

Obsidian-compatible: `[[wikilinks]]`, YAML frontmatter, citations as `[[file.pdf#page=4|file p.4]]`.
SQLite (`data/anvitha.db`) holds page text, note hashes, embeddings, feedback weights and chats. The tables
match the earlier Python version, so an existing data folder opens unchanged.

## Reading files

| File | What is read | A citation names |
|---|---|---|
| PDF | Text with positions. Columns are detected and read one after another; a full-width line splits the page into bands. The reference list in the second half of a document is left out. | page |
| PPTX | Slide text, tables, speaker notes | slide |
| XLSX, XLS, ODS, CSV | Each row as `Header: value; …`, labelled with sheet and row numbers | part |
| DOCX | Paragraphs; table rows as one line each | part |
| TEX | Title, sections, text and lists with commands removed; maths kept as source. `\input` is not followed. | part |
| TXT, MD | As written | part |

Uploads are untrusted: 200 MB per file, limits on unzipped size, XML entities other than the five built-in
ones are ignored, macros are never run.

Columns are only accepted when every side of the gap holds running text (at least five segments with a median
of 20 characters), so that tables and forms are not split.

## Ingestion

1. Hash the file (duplicates are skipped) and copy it to `originals/`.
2. Read it into pages, and for PDF and text files clean headers, footers, page numbers and hyphenation.
3. Split into sections of about 400 words at headings.
4. For each section the model returns JSON topics (schema enforced on Ollama). The prompt lists the most
   similar existing titles, so names stay consistent.
5. **Grounding filter:** a fact is kept only if at least 60% of its content words and every number are in the
   section. Its page is the one with the highest word overlap.
6. **Topic resolution:** merge when the title or an alias matches, or embedding cosine is ≥ 0.86.
7. Combine near-duplicate facts, link related topics, refresh summaries from facts.
8. Write the source note and section files, rebuild `index.md`, append to `log.md`.

## Answering

1. Score notes by embedding cosine (best of the note and each fact) × 0.75 plus BM25 × 0.25, times feedback weight.
2. If neither the notes nor the passages pass the relevance gate, say the vault does not cover it. No model call.
3. Rank passages of the stored pages (at most 400 words each) by embedding and BM25, fused by reciprocal rank;
   take four. Add facts of the chosen notes that no page contains (typed or edited by hand).
4. Stream the answer under a short instruction: a longer one, or note bullets as context, made a small model
   answer questions the files do not answer (14 of 20 trap questions, against 2 now).
5. Cut every sentence or clause the passages do not support, and attach citations.

## Edits

- Notes edited in the app are logged as `user · app editor`; edits made elsewhere are found by file hash.
- Deleting a file removes its citations and section files, and notes left with no facts.
