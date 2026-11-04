# ANVITHA

ANVITHA turns your documents into a **vault of linked Markdown notes**, one note per topic, and answers questions using only that vault. Every answer cites the page of the original file it came from, and every sentence is checked against the vault before you see it.

It runs fully locally with Ollama by default, and can also use OpenAI, Anthropic (Claude), Gemini, OpenRouter, Groq, DeepSeek, Mistral, Together, xAI, LM Studio or any OpenAI-compatible endpoint.

![Chat answer with citations](docs/screenshots/chat-answer.png)

**Contents:** [Features](#features) · [Screenshots](#screenshots) · [Measured performance](#measured-performance) · [Engineering highlights](#engineering-highlights) · [Known limitations](#known-limitations) · [Install](#install) · [How it works](#how-it-works) · [Tech stack](#tech-stack) · [Configuration](#configuration) · [Tests](#tests)

---

## Features

### Building the vault from your files

- **Originals are kept as-is.** Every uploaded file is copied byte-for-byte into `vault/originals/`, and citations link back to it.
- **PDF, TXT and Markdown input.** PDFs are read page by page with pypdfium2. Text and Markdown files are split into numbered parts, and Markdown `#` headings are recognised.
- **Text clean-up before reading.** Repeated headers and footers, page numbers and hyphenated line breaks are removed, and hard-wrapped lines are rejoined into paragraphs.
- **Heading-aware sections.** Each document is split into sections of about 400 words, breaking at headings where possible, so even a small model sees a manageable chunk.
- **Topic extraction as structured JSON.** For each section the model returns topics, aliases, a summary and facts. On Ollama the reply is constrained by a JSON schema.
- **Consistent names across files.** The prompt lists the existing vault topics most similar to the section, so the model reuses "Solar Panels" instead of inventing "PV Modules".
- **Grounding filter for every fact.** A fact is kept only if most of its content words (with tolerance for word forms) and all of its numbers appear in the section it came from.
- **Page-accurate citations.** Each kept fact is tied to the page with the strongest word overlap, not to a page number the model guesses.
- **Misfiled facts are moved.** A fact that doesn't mention its own topic but names another topic from the same section is moved to that topic.
- **Merging across files.** A topic is merged into an existing note when its title or an alias matches, or when its embedding is close enough (cosine ≥ 0.86). Otherwise a new note is created.
- **Duplicate facts become one fact with several citations.** Facts with high word overlap, or with the same numbers and moderate overlap, are combined, so "10 to 15 kWh" stated in two PDFs appears once with both sources.
- **Automatic linking.** Topics found in the same section are linked, and each changed note is also linked to its nearest topics by meaning, in both directions.
- **Summaries refreshed from facts.** When a note gains facts from a new file, its summary is rewritten from its facts and checked against them.
- **Source notes.** Each file gets a `Source - <name>.md` note with an overview, the topics it contributed (with pages) and an outline of its sections.
- **`index.md`.** A catalogue of every topic (one-line summary, fact count, sources) and every source, rebuilt after each change.
- **Duplicate uploads are skipped.** Files are identified by SHA-256, so the same file is never ingested twice.
- **Live progress.** Upload progress streams to the browser: a six-step stepper, a progress bar, and per-section messages.
- **Clear failures.** A scanned PDF with no text layer is rejected with an explanation. A file that yields no topics is flagged "No topics" and gets a "Try again" button.

### Answering questions

- **Answers come only from the vault.** There is no fallback to raw-text search and no fallback model.
- **Two-level retrieval.** Notes are ranked by the best of their note embedding and their individual fact embeddings, blended with BM25 keyword scores and the note's feedback weight.
- **Relevance gate.** If no note is relevant enough, the answer is "Your vault doesn't cover this yet" and **no model call is made**. Unrelated questions are refused in under 0.3 s.
- **Follow-up questions.** A question like "How efficient are they?" is matched together with the previous question. A question that names its own subject is not.
- **Focused context.** The best note, plus any note scoring within 80% of it, is sent to the model, with each fact numbered and an excerpt of each cited page from the original text.
- **Streaming answers** with live status ("Searching the vault", "Writing with …") and a Stop button.
- **Answer grounding in code.** After the model finishes, each sentence, and each clause within a sentence, must be supported by a single vault fact or excerpt, including every number. Unsupported parts are cut.
- **Transparent checking.** Each answer shows "Checked against your vault", or "Checked: N unsupported parts removed" with a click-to-see list of what was removed.
- **Citation repair.** Citation numbers that point to nothing are dropped, citations placed after a full stop are moved back into the sentence, and factual sentences the model left uncited get the citation of the fact they match.
- **Evidence for each citation.** The excerpt shown for `[n]` is the passage on that page that best matches the sentences citing `[n]`, and it links to the original PDF at that page.
- **Five answer styles:** concise, detailed, bullets, step-by-step, simple.
- **Feedback that changes ranking.** "Helpful" and "Not helpful" adjust the weight of the notes that were used (bounded between 0.7× and 1.3×).
- **Optional model note-picking.** The model can choose which candidate notes to read, but this is off by default because the 0.8B model picked worse than the score ranking in testing. The best-scoring note is always kept.

### The vault and its history

- **Obsidian-style Markdown.** `[[wikilinks]]`, YAML frontmatter, aliases, and citations like `[[report.pdf#page=4|report p.4]]`.
- **`log.md` change history.** Every create, update and delete is recorded with time, actor (`system · <model>`, `user · app editor` or `user · external edit`), counts of lines added and removed, and examples of both.
- **Edit in the app.** Notes have a Markdown editor (Ctrl+S saves). Saved edits are diffed, logged and re-embedded.
- **Edit anywhere else.** Changes made in Obsidian or any text editor are detected by file hash on start-up and whenever the vault is opened, then logged and re-embedded.
- **Safe deletion.** Deleting a file removes its citations from every note, deletes notes left with no facts, removes dangling links, deletes the original, and logs everything.
- **Path safety.** Note and file paths are resolved inside the vault, and anything that escapes it (such as `../config.json`) is refused.

### Interface

- **No-framework web app.** About 100 KB of HTML, CSS and JavaScript in total, with no CDN, web fonts or build step, so it loads instantly and works offline.
- **Chat:** chats grouped by Today, Yesterday, This week and Older; filter, rename (double-click) and delete; suggested questions built from your biggest topics; "Copy" (answer plus source list); a sources panel with excerpts.
- **Vault:** filterable topic list sortable by name, fact count, recency or number of sources; "merged" badges on multi-source topics; backlinks; links to the original files; "Ask about it".
- **Graph view:** a force-directed graph of topics and source files drawn on canvas. It fits to screen, supports zoom, pan and drag, highlights neighbours on hover, highlights matches while you type in the filter, and "Show in graph" from any note.
- **Search palette (Ctrl+K):** jump to any topic, source, chat, page or action, with fuzzy matching and keyboard navigation.
- **Library:** drag-and-drop upload, per-file stats (pages, sections, topics, facts, time taken, model used), file-type labels, open original, jump to the file's notes.
- **Log:** a timeline of every change, filterable by ingest, edit, delete and rebuild.
- **Settings:** separate answer and embedding providers, live model lists from each provider, API-key entry (stored in `.env`, never sent back to the browser), timeouts, parallel requests, and "Test connection" with real latency.
- **Setup check:** if Ollama isn't running, a model isn't installed or an API key is missing, the chat shows what's wrong and a copyable fix (for example `ollama pull qwen3.5:0.8b`).
- **Themes and layout:** dark and light themes (following the system setting by default), a phone layout with bottom navigation, visible keyboard focus, and support for reduced motion.

### Models and providers

- **12 providers through one interface:** Ollama, LM Studio, OpenAI, Anthropic, Gemini, OpenRouter, Groq, DeepSeek, Mistral, Together, xAI, and any OpenAI-compatible endpoint.
- **Answer and embedding models are chosen independently.** For example, answer with Claude and embed locally.
- **Local-model details.** Thinking mode is turned off for thinking models (faster answers), models are kept loaded between calls, and the model is warmed up at start-up.
- **Task prefixes for `nomic-embed-text`** (`search_document:` / `search_query:`), which that model is trained to use.
- **Embeddings in batches** (32 per request) instead of one request per text.
- **Readable errors.** Missing models, stopped servers, missing keys and timeouts all produce a message that says how to fix them.

---

## Screenshots

| Every answer is checked against the vault | Answers combine notes from different files |
|---|---|
| ![Checked answer](docs/screenshots/chat-checked.png) | ![Answer from merged notes](docs/screenshots/chat-cross.png) |

| A topic note merged from two PDFs | Graph: one note, its neighbours and its source files |
|---|---|
| ![Vault note](docs/screenshots/vault-note.png) | ![Graph focus](docs/screenshots/graph-focus.png) |

| Whole-vault graph | Search palette (Ctrl+K) |
|---|---|
| ![Vault graph](docs/screenshots/vault-graph.png) | ![Search](docs/screenshots/search.png) |

| Library with live ingest progress | Change log |
|---|---|
| ![Library](docs/screenshots/library.png) | ![Log](docs/screenshots/log.png) |

| Settings (providers) | Light theme | Phone |
|---|---|---|
| ![Settings](docs/screenshots/settings.png) | ![Light theme](docs/screenshots/chat-light.png) | ![Phone](docs/screenshots/phone.png) |

---

## Measured performance

All numbers below were measured on one machine on 2026-11-04. They are single runs, not averages. The small model's output varies between runs, so the number of topics per file and the timings change a little each time.

**Machine**

| | |
|---|---|
| CPU | Intel Core i5-1135G7 (4 cores, 8 threads, 2.4 GHz base) |
| RAM | 23.7 GB |
| GPU | Intel Iris Xe (integrated, not used by Ollama) |
| OS | Windows 11 |
| Python | 3.12.10 |
| Ollama | 0.40.6 |
| Answer model | `qwen3.5:0.8b` (752M parameters, Q8_0), thinking turned off |
| Embedding model | `nomic-embed-text` (768 dimensions) |

**Ingesting the three sample files in `samples/`** (uploaded together through the HTTP API, starting from an empty vault)

| File | Size | Time | Topic notes touched | Facts kept |
|---|---|---|---|---|
| `home-solar-guide.pdf` | 3 pages, 364 words | 36 s | 4 (4 new) | 19 |
| `renewable-policy-brief.pdf` | 3 pages, 273 words | 52 s | 5 (3 new, 2 merged into existing notes) | 16 |
| `wind-power-notes.md` | 130 words | 13 s | 1 (new) | 6 |
| **Total** | | **1 min 41 s** | **8 notes in the vault** | **36** (after merging) |

A fourth small Markdown file (about 100 words on heat pumps) added afterwards took 40 s and touched 4 notes: 2 new, 2 merged into "Solar Panels" and "Home Battery Storage". A 3-page PDF from an earlier ANVITHA version, rebuilt from its stored text, took 76 s and produced 4 topics with 34 facts.

**Answering 12 questions** (each in a new chat, through the HTTP API, on the 3-file vault)

| | |
|---|---|
| Questions the vault covers | 8 of 8 answered |
| Time to first word (median) | 4.4 s |
| Full answer (median / slowest) | 7.4 s / 8.5 s |
| Unrelated questions ("capital of France", "who won the 2018 World Cup", …) | 4 of 4 refused in under 0.3 s, without calling the model |

**Other numbers:** the front end is about 100 KB. "Test connection" measured 626 ms for a one-word reply from `qwen3.5:0.8b` and 287 ms for one embedding. The test suite runs in about 1.5 s.

---

## Engineering highlights

Problems found while building and testing ANVITHA against a real 0.8B model, and how each was solved:

- **The small model answered from general knowledge.** Asked "What is the capital of France?", it replied "Paris" with a fake citation. **Fix:** a relevance gate before the model (semantic score plus keyword evidence), and sentence- and clause-level grounding after it. Unrelated questions are now refused without a model call, and unsupported clauses are cut and shown to the user.
- **The model invented facts during ingestion.** In an early test it added "green light is reflected", which wasn't in the text. **Fix:** every extracted fact must have its words and numbers present in the source section before it enters the vault.
- **Letting the model choose notes was worse than scoring.** For "What is net metering?" it skipped the "Net Metering" note, which was ranked first. **Fix:** score-based selection by default; model choice is optional and can never drop the top note.
- **Correct answers were being cut.** The grounding check rejected "Inverters typically require replacement after 10 to 15 years due to aging…" because of the padded ending. **Fix:** clause-level trimming keeps the supported core and cuts only the unsupported clause, and prefix matching handles word forms ("replacement" and "replacing").
- **Facts were filed under the wrong topic,** so notes became hard to find. **Fix:** a fact reassignment step at ingest, and fact-level embeddings at query time, so a note is found by any of its facts.
- **Wrong excerpts were shown.** The cited-page excerpt was the first fact on that page, not the one the answer used. **Fix:** the excerpt is chosen after the answer is written, from the sentences that cite it.
- **A whole file produced zero topics.** The model named its only topic after the file ("Heat Pump Notes"), and a filter discarded it with all its facts. **Fix:** such titles are cleaned ("Heat Pump"), and the UI flags files with no topics and offers "Try again".
- **Duplicate facts across files.** "A typical home battery stores between 10 and 15 kWh" and "A typical unit stores between 10 and 15 kilowatt-hours" weren't merged because of a stemming bug ("stores" became "stor"). **Fix:** a corrected stemmer plus a merge rule that combines facts with the same numbers.

## Known limitations

- **Small models make small mistakes.** With `qwen3.5:0.8b`, a fact is sometimes filed under the wrong topic, a summary may be worded loosely, and the same fact can appear in two notes. Facts are always checked against the source text, while summaries are checked more loosely. A larger model should give cleaner topics, at the cost of slower ingestion. Only `qwen3.5:0.8b` was measured above.
- **The answer check works on words, not meaning.** It reliably removes invented content (outside knowledge, wrong numbers, padded explanations), but it can let through a sentence that wrongly combines words that are all in the vault.
- **Scanned PDFs need OCR first.** ANVITHA reads the PDF's text layer and does not do OCR.
- **Ingestion is LLM-bound.** On the CPU above, each ~400-word section took 13–40 seconds with the default model. Cloud models should be much faster, and you can raise "Parallel requests" in Settings for them.
- **Only the Ollama path was run for this README.** The other providers are implemented but were not tested here.
- **Obsidian compatibility** follows Obsidian's link format, but hasn't been verified in Obsidian itself. Inside ANVITHA the links and page citations work.

---

## Install

Requirements: Python 3.10+ and [Ollama](https://ollama.com) (for local models).

```powershell
git clone <your-repo-url> anvitha
cd anvitha
python -m venv venv
.\venv\Scripts\activate          # Windows  (source venv/bin/activate on Linux/macOS)
pip install -r requirements.txt

ollama pull qwen3.5:0.8b
ollama pull nomic-embed-text
```

Optional: `pip install anthropic` to use Claude, and `pip install pywebview` for a desktop window.

## Run

```powershell
python anvitha.py               # opens http://127.0.0.1:7860
python anvitha.py --desktop     # native window (pywebview)
python anvitha.py --no-browser --port 8000
```

1. **Library:** drop PDF, TXT or Markdown files and watch each section being read.
2. **Chat:** ask a question. Click a numbered citation to see the passage and open the original page.
3. **Vault:** browse and edit notes (edits are logged), sort them, or open the graph.
4. **Log:** the full change history.
5. **Settings:** choose providers and models, paste API keys, and test the connection.

Keyboard: **Ctrl+K** opens search, **/** focuses the question box, **Esc** closes panels, and **Ctrl+S** saves a note.

Command line: `python anvitha_ingest.py file1.pdf file2.md` adds files without the UI.

## Providers

| Provider | Answer model | Embeddings | Key variable |
|---|---|---|---|
| Ollama (default, local) | yes | yes | (none) |
| LM Studio (local) | yes | yes | (none) |
| OpenAI | yes | yes | `OPENAI_API_KEY` |
| Anthropic (Claude) | yes | no | `ANTHROPIC_API_KEY` |
| Google Gemini | yes | yes | `GEMINI_API_KEY` |
| OpenRouter | yes | no | `OPENROUTER_API_KEY` |
| Groq | yes | no | `GROQ_API_KEY` |
| DeepSeek | yes | no | `DEEPSEEK_API_KEY` |
| Mistral | yes | yes | `MISTRAL_API_KEY` |
| Together AI | yes | yes | `TOGETHER_API_KEY` |
| xAI (Grok) | yes | no | `XAI_API_KEY` |
| Custom OpenAI-compatible | yes | yes | `CUSTOM_API_KEY` |

---

## How it works

```
                 ┌──────────── ingest ────────────┐
file ─► SHA-256 (skip duplicates) ─► copy to originals/
     ─► extract text per page (pypdfium2) ─► clean (headers, footers, page numbers, hyphenation, re-flow)
     ─► sections (~400 words, split at headings)
     ─► LLM: topics + facts as JSON (schema-constrained on Ollama; similar existing titles in the prompt)
     ─► grounding filter (words + numbers must be in the section) ─► page = best word overlap
     ─► move misfiled facts to the topic they name
     ─► resolve topic: title/alias match or embedding ≥ 0.86 ─► merge or create
     ─► merge duplicate facts (same numbers or high word overlap)
     ─► link related topics ─► refresh summaries ─► embed note + every fact
     ─► write topics/*.md, sources/*.md, index.md, append log.md

                 ┌──────────── answer ────────────┐
question ─► embed (and with previous question if it's a follow-up)
         ─► score notes: max(note, best fact) cosine × 0.75 + BM25 × 0.25, × feedback weight
         ─► relevance gate (nothing relevant ─► refuse, no model call)
         ─► top note + notes within 80% of its score
         ─► context: numbered facts + excerpts of the cited pages
         ─► stream answer ─► clause-level grounding ─► repair citations
         ─► excerpt for each citation picked from the sentences that cite it
```

### Vault layout

```
data/vault/
├── index.md        catalogue of every topic and source: start here
├── log.md          append-only change history
├── originals/      your files, unchanged
├── sources/        "Source - <file>.md": overview, topics, outline
└── topics/         "<Topic>.md": summary, cited facts, related, sources
```

A topic note:

```markdown
---
title: "Home Battery Storage"
aliases: ["Battery Storage Incentives"]
type: topic
sources: ["home-solar-guide.pdf", "renewable-policy-brief.pdf"]
---
# Home Battery Storage

Home batteries store solar energy during the day and release it in the evening.

## Facts
- A typical home battery stores between 10 and 15 kilowatt-hours of energy. ([[home-solar-guide.pdf#page=2|home-solar-guide p.2]], [[renewable-policy-brief.pdf#page=2|renewable-policy-brief p.2]])

## Related
- [[Net Metering]]

## Sources
- [[Source - home-solar-guide]] · [[home-solar-guide.pdf]] (pages 2)
```

A log entry, copied from the measured run:

```markdown
## [2026-11-04 13:09] ingest | renewable-policy-brief.pdf
- **by:** system · qwen3.5:0.8b (Ollama)
- **details:** 3 pages, 2 sections, 5 topics (3 new, 2 merged), 16 facts kept, 0 ungrounded facts dropped, 52s
- updated [[Home Battery Storage]] (+9 / −4 lines)
    - added: A typical home battery stores between 10 and 15 kilowatt-hours of energy. (home-solar-guide p.2, renewable-policy-brief p.2)
    - added: Some programmes also pay households to install home batteries. (renewable-policy-brief p.2)
```

### Code map

| File | Lines | Purpose |
|---|---|---|
| `anvitha.py` | 344 | Entry point: FastAPI server, 26 HTTP endpoints, NDJSON streaming |
| `anvitha_rag.py` | 1,500 | Engine: ingestion, merging, retrieval, answering, grounding, sessions, settings |
| `anvitha_vault.py` | 574 | Markdown note format and parser, `index.md`, `log.md`, diffs, edit detection, path safety |
| `anvitha_extract.py` | 377 | PDF/text reading, cleaning, sectioning, grounding helpers (no model calls) |
| `anvitha_llm.py` | 431 | Provider layer: Ollama, OpenAI-compatible, Anthropic; JSON repair; model listing |
| `anvitha_setup_db.py` | 147 | SQLite schema and migration from the old format |
| `web/app.js` | 952 | Front end: chat, vault, library, log, settings, search palette |
| `web/graph.js` | 194 | Canvas force-directed graph with fit, focus and search |
| `web/md.js` | 114 | Markdown renderer with wikilinks and page citations |
| `web/style.css` | 383 | Theme (dark/light), layout, phone layout |
| `tests/test_vault.py` | 394 | 26 tests with a scripted fake model |

## Tech stack

- **Backend:** Python 3.12, FastAPI, Uvicorn, SQLite, NumPy, rank-bm25, pypdfium2, python-dotenv
- **Models:** `ollama`, `openai` (for every OpenAI-compatible provider) and `anthropic` (optional) client libraries
- **Front end:** plain HTML, CSS and JavaScript (no framework), Canvas 2D for the graph, streaming over `fetch` with NDJSON
- **Storage:** Markdown files as the source of truth; SQLite for page text, note hashes, embeddings, feedback weights and chats
- **Testing:** pytest, with a scripted fake model and fake embedder

## Configuration

`config.json`:

| Key | Default | Meaning |
|---|---|---|
| `llm.provider` / `llm.model` | `ollama` / `qwen3.5:0.8b` | Answer and extraction model |
| `llm.concurrency` | `1` | Parallel model calls (raise for cloud providers) |
| `llm.timeout_seconds` | `300` | Per-call timeout |
| `embedding.provider` / `embedding.model` | `ollama` / `nomic-embed-text` | Embedding model |
| `ingest.section_words` | `400` | Target section size sent to the model |
| `ingest.min_fact_support` | `0.6` | Share of a fact's words that must appear in the source |
| `ingest.merge_threshold` | `0.86` | Embedding similarity needed to merge two topics |
| `answer.min_score` / `answer.strong_score` | `0.42` / `0.65` | Relevance gate: a keyword match plus `min_score`, or `strong_score` alone |
| `answer.max_notes` / `answer.keep_ratio` | `3` / `0.8` | Notes sent per answer, and how close to the best score they must be |
| `answer.llm_pick` | `false` | Let the model choose notes |

The data folder can be moved with the `ANVITHA_DATA` environment variable.

## Tests

```powershell
pip install pytest
python -m pytest tests
```

The 26 tests use a scripted fake model, so they run in about 1.5 seconds without Ollama. They cover cleaning, sectioning, Markdown headings, the grounding checks (facts, sentences and clauses), citation repair, the note format round trip, merging across files, duplicate-fact merging, fact reassignment, deletion, edit logging (in the app and outside it), path safety, follow-up detection, the relevance gate and feedback weights.

## Upgrading from the old version

Files ingested by the previous sentence/paragraph version are detected on first start. Their stored text is recovered and they appear in Library as **Old format**. Click **Build notes** to turn them into vault notes. The old version did not keep the original files, so these notes have no "open page" link. Old chat sessions are kept. The previous `*.faiss`, `*.npy` and `*.json` files in `data/` are no longer used and can be deleted.

## License

MIT. See `LICENSE`.
