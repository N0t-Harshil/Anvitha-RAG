# ANVITHA Vault: design

Date: 2026-11-04

## Goal

Ingesting a file no longer produces a pile of anonymous sentence vectors. Instead it builds a **vault**: a folder of linked Markdown notes, one per topic, merged across every file the user adds. Answers are built only from that vault, and every fact traces back to a page of an original file.

## Decisions (from the user)

- Original files are kept unchanged in `vault/originals/`.
- One topic note per topic. When two files cover the same topic, their facts merge into one note and each fact keeps its own citations.
- `log.md` sits at the centre of the vault and records every change: when, who (system + model, or user), and what was added or removed.
- Answers come **only** from the vault. There is no vector-search fallback and no fallback model.
- The default model is the smallest one installed (`qwen3.5:0.8b`), and other providers can be selected (Ollama, LM Studio, OpenAI, Anthropic, Gemini, OpenRouter, Groq, DeepSeek, Mistral, Together, xAI, custom OpenAI-compatible).
- Nothing is pushed to GitHub.

## Vault layout

```
data/vault/
  index.md        catalogue of every topic and source (read first when navigating)
  log.md          append-only change history
  originals/      uploaded files, byte-for-byte
  sources/        "Source - <name>.md": summary, topics, outline of one file
  topics/         "<Topic>.md": summary, cited facts, related topics, sources
```

The vault is Obsidian-compatible: `[[wikilinks]]`, YAML frontmatter, and citations as `[[file.pdf#page=4|file p.4]]`, which open the original PDF at that page.

## Ingestion pipeline

1. Hash the file (duplicates are skipped) and copy it to `originals/`.
2. Extract the text per page (pypdfium2 for PDFs; `.txt` and `.md` are split into parts).
3. Clean it: repeated headers and footers, page numbers, hyphenation, re-flowed lines.
4. Split it into sections of about 550 words, broken at headings.
5. For each section, the LLM returns JSON topics. A JSON schema is enforced on Ollama. The prompt includes the titles of the most similar existing topics, so names stay consistent.
6. **Grounding filter:** a fact is kept only if at least 60% of its content words, and every number it contains, appear in the section text. Its page is the page with the highest word overlap. This removes the small model's invented facts.
7. **Topic resolution:** a topic is merged into an existing note if its title or an alias matches, or if the embedding cosine is ≥ 0.86. Otherwise a new note is created.
8. **Fact merge:** near-duplicate facts (token Jaccard ≥ 0.7) are combined into one fact with several citations.
9. Topics extracted from the same section are linked, and each touched note is also linked to its nearest neighbours by embedding.
10. Summaries of existing notes that received new facts are regenerated from their facts.
11. Write the source note, rebuild `index.md`, and append one entry to `log.md` listing every created or updated note with its added and removed lines.

## Answering

1. Score topic notes by embedding cosine (the question, plus the question combined with the previous turn) and BM25 over the note text. Multiply by the note's feedback weight.
2. Take the top 6 candidates. The LLM picks the notes it needs (up to 3). If its output is unusable, the top-scoring notes are used. These are still vault notes, not a different retrieval method.
3. Build the context from the chosen notes' facts plus, for each cited page, an excerpt from the original page text.
4. Stream the answer with numbered citations. Citation numbers that don't exist are dropped.
5. If no note scores above the threshold, the system says the vault doesn't cover the question and makes no LLM call.

## Edits

- Notes edited in the app are saved and logged as `user · app editor`.
- Notes edited outside the app (Obsidian) are detected by hash on startup or refresh and logged as `user · external edit`.
- Deleting a file removes its citations from every note. Notes left with no facts are deleted. The change is logged.

## UI

A FastAPI backend plus a dependency-free single-page frontend (`web/`): Chat, Vault (note reader and editor, graph), Library (drag-and-drop ingest with live progress), Log, and Settings (providers, models, API keys). No CDN and no build step.
