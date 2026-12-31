# ANVITHA

ANVITHA is a Windows desktop app that turns your documents into a **vault of linked Markdown notes**, one note
per topic, connects what your files have in common, and answers questions using only that vault. Every answer
cites the page, slide or part it came from, and every sentence is checked against the vault before you keep it.

It is written in Rust. It runs fully locally with Ollama by default and can use 24 other providers.

![An answer with its cited pages](docs/screenshots/chat.png)

## What it does

### Reads your files

| File | What is read | A citation names |
|---|---|---|
| PDF | Text in reading order, including two and three column pages; a paper's reference list is left out | page |
| PowerPoint (`.pptx`) | Slide text, tables and speaker notes | slide |
| Excel and CSV (`.xlsx .xls .ods .csv`) | Each row with its column headers | part (with sheet and row numbers) |
| Word (`.docx`) | Paragraphs and table rows | part |
| LaTeX (`.tex`) | Title, sections, text and lists; maths kept as source | part |
| Text and Markdown | As written | part |

Originals are copied unchanged into the vault, and the same file is never added twice.

### Builds a world out of them

- Each file is split into sections of about 400 words, and **each section is also saved as its own `.md` file**.
- The model lists the topics and facts in each section. Code keeps a fact only if its words and numbers really
  are in that section, and records its page.
- The same topic in different files **merges into one note**, and each fact keeps all its sources.
- Related topics are **linked, and each link says why**: it quotes the fact that connects them, with its source.
- `connections.md` shows what your files share: topics covered by more than one file, and links across files.
- The web grows as you add files: new files connect to notes that are already there.
- **Every line of content has a link back to the original**: facts, summaries, link reasons, source overviews,
  section paragraphs and the index.

![The connections note](docs/screenshots/connections.png)

A topic note:

```markdown
# Home Battery Storage

Home batteries store solar energy for the evening. ([[home-solar-guide.pdf#page=2|home-solar-guide p.2]])

## Facts
- A typical home battery stores between 10 and 15 kilowatt-hours of energy. ([[home-solar-guide.pdf#page=2|home-solar-guide p.2]], [[renewable-policy-brief.pdf#page=2|renewable-policy-brief p.2]])

## Related
- [[Battery Safety]] — Lithium iron phosphate batteries are less likely to overheat. ([[battery-safety.pptx|battery-safety slide 1]])
```

### Answers from the vault only

- Notes are ranked by meaning (the note and each fact) and by keywords.
- If nothing is relevant it says so **without calling the model**.
- If notes are on the subject, the model first checks that the original passages answer the question, and
  otherwise says they don't.
- After the model writes, every sentence and clause the vault does not support is removed, and you can see what was.
- Citations open the original at the cited page.

**Enter** sends the question. **Shift+Enter** starts a new line. **Ctrl+K** searches everything.

### The rest

Vault browser and editor, a graph of topics and files, a change log of every edit, chats that are saved,
helpful / not helpful feedback that changes ranking, light and dark themes. Notes are Obsidian-style Markdown,
and edits made in another editor are picked up and logged.

| Graph | A topic note |
|---|---|
| ![Graph](docs/screenshots/graph.png) | ![Note](docs/screenshots/note.png) |

| Library | Change log |
|---|---|
| ![Library](docs/screenshots/library.png) | ![Log](docs/screenshots/log.png) |

| Settings | Dark |
|---|---|
| ![Settings](docs/screenshots/settings.png) | ![Dark theme](docs/screenshots/chat-dark.png) |

## Rust compared with the old Python version

Measured on one laptop (Intel i5-1135G7, 23.7 GB RAM, Windows 11, Ollama 0.40.6, `qwen3.5:0.8b` and
`nomic-embed-text`, no GPU) on 2026-12-31. Medians of three runs on the three sample files and
12 questions (`bench/`).

| | Python | Rust |
|---|---|---|
| Engine start-up | 1.82 s | **0.06 s** |
| Engine memory, idle | 60 MB | **9.5 MB** |
| Engine memory, peak | 91 MB | **18 MB** |
| Time to first word | 3.8 s | **2.9 s** |
| Full answer (median) | 7.8 s | **5.7 s** |
| Full answer (slowest) | 11.0 s | **9.5 s** |
| Reading the three files | 163 s | 110 s |
| Covered questions answered correctly, per run (of 8) | 4, 8, 8 | 6, 7, 8 |
| Unrelated questions refused (of 4) | 4, 4, 4 | 4, 4, 4 |

What these numbers do and don't say:

- **The speeds were measured before the answerability check was added.** It costs one more model call on every
  question that reaches the model, so answers are now slower than shown.
- **The desktop app with its window uses about 75 MB** of its own memory: the program itself is about 5 MB and
  the rest is the Windows web view that draws the screen. The Python version's 60 MB was a server only; you also
  needed a browser tab, which was not measured.
- **The models are the big cost and have not changed:** Ollama reports about 0.9 to 1.0 GB for the two models.
  After several hundred questions in a row its chat process was seen holding 7.8 GB, probably its prompt cache.
- Reading and answering times depend on the model. It writes different text each run, so read those rows as
  "no slower", not as an exact speed-up.
- Accuracy is about the same. It is limited by the very small default model.

Run it yourself: `cargo build --release`, then `powershell -File bench\run.ps1`.

## Hallucination: compared with other RAG designs

The same nine sample files, the same two models and 48 questions for every system (`bench/compare.py`):
23 the files answer, 20 **trap questions** that are on the right subject but answered nowhere in the files, and
5 unrelated ones.

**This is one run** on a very small set of files, so treat differences of a few answers as noise.

| | Answered a trap (of 20) | Answered an unrelated question (of 5) | Answers with a number found in no file | Correct (of 23) |
|---|---|---|---|---|
| Model alone, no retrieval | 15 | 5 | 23 | 6 |
| Chunk RAG (embedding search) | **2** | 3 | 1 | **23** |
| Hybrid RAG (embeddings + BM25) | **2** | 2 | 1 | **23** |
| ANVITHA | 6 | **1** | **0** | 19 |
| *ANVITHA before the answerability check* | *14* | *1* | *0* | *23* |

**Plain RAG is still better on this test.** ANVITHA puts no invented number in an answer and turns away unrelated
questions well, but it answers more trap questions and misses more covered ones.

- **Trap questions** were the big weakness: 14 of 20 answered. ANVITHA now first asks the model whether the original
  passages answer the question, which brought this to 6. Those still answered mostly state true facts that miss
  the point.
- **Covered questions:** 19 of 23, down from 23. One miss is the new check refusing a question the files answer.
  The other three come from answering out of the notes' facts and short excerpts: what the model picks out of
  your files when it builds the notes differs from build to build, and a skipped fact can be missed.

The check was chosen on a separate set of practice questions, but the problem it fixes was found with these 48,
so they are not a fully unseen test. No larger model was measured.

"Chunk RAG" and "Hybrid RAG" are plain versions written for this test (top 4 sections, strict prompt), not other
products. All answers are saved in `bench/results/`. Run it: `python bench/compare.py` (needs Python; `--resume`
finishes missing runs).

## Install

You need Windows 10 or 11 and, for local models, [Ollama](https://ollama.com):

```powershell
ollama pull qwen3.5:0.8b
ollama pull nomic-embed-text
```

Then run `ANVITHA_2.0.0_x64-setup.exe` (built as below). The installed app keeps its data in
`%APPDATA%\io.github.harshil0011.anvitha`. To use an existing data folder, set the `ANVITHA_DATA`
environment variable to it.

## Build from source

Needs [Rust](https://rustup.rs) with the MSVC build tools, and Node (only to run the installer builder).

1. Download `pdfium-win-x64.tgz` from [pdfium-binaries](https://github.com/bblanchon/pdfium-binaries/releases)
   and put `bin\pdfium.dll` and `LICENSE` in `vendor\pdfium\`.
2. Then:

```powershell
cargo build --release                      # target\release\anvitha.exe
npx @tauri-apps/cli@2 build                # installer in target\release\bundle\nsis\
cargo test -p anvitha-core                 # 34 tests, no Ollama needed
```

A program run from the project folder uses `.\data`, `config.json` and `.env` there.

Terminal use:

```powershell
target\release\anvitha-cli.exe add report.pdf slides.pptx
target\release\anvitha-cli.exe ask "What is net metering?"
```

## Providers

Choose the answer model and the embedding model separately in Settings.

| Where | Providers |
|---|---|
| On your computer (no key) | Ollama (default), LM Studio, llama.cpp, Jan, vLLM |
| Cloud (your API key) | OpenAI, Anthropic (Claude), Google Gemini, OpenRouter, Groq, DeepSeek, Mistral, Together AI, xAI, Cohere, Perplexity, NVIDIA NIM, Cerebras, Fireworks AI, Hugging Face, Qwen, Moonshot (Kimi), Z.ai (GLM), Azure OpenAI |
| Anything else | Any OpenAI-compatible address ("Custom") |

For providers without a preset model, pick one from the list Settings loads. Azure needs your own base URL
(`https://<resource>.openai.azure.com/openai/v1`). Keys are stored in `.env`.

## How it works

```
file ─► skip if already added ─► copy to originals/ ─► read pages ─► sections of ~400 words
     ─► model: topics and facts ─► keep only what the section supports ─► page for each fact
     ─► merge with existing topics ─► link by meaning, with the connecting fact
     ─► topics/, sources/, sections/, index.md, connections.md, log.md

question ─► score notes ─► nothing relevant? refuse ─► do the passages answer it? no: say so
         ─► facts + page excerpts to the model
         ─► stream ─► remove unsupported parts ─► repair citations
```

```
data/vault/
├── index.md         every topic and source
├── connections.md   what your files share
├── log.md           every change
├── originals/       your files, unchanged
├── sources/         one overview per file
├── sections/        each file, one note per section
└── topics/          one note per topic
```

| Folder | Purpose |
|---|---|
| `core/` | The engine: readers, ingestion, linking, retrieval, grounding, providers (Rust) |
| `app/` | The desktop shell (Rust, Tauri 2). No web server and no open port |
| `web/` | The screen: plain HTML, CSS and JavaScript, no framework and no build step |
| `bench/` | Questions, scripts and results behind the table above |

The look is described in [DESIGN.md](DESIGN.md), the decisions in
[docs/design/vault-design.md](docs/design/vault-design.md).

## Known limitations

- **A question the files almost cover can still get an answer that misses the point** instead of "not in your vault".
  See the comparison above.
- **Small models make small mistakes.** With `qwen3.5:0.8b` a fact is sometimes filed under the wrong topic,
  and an answer can combine true statements badly. The check works on words and numbers, not meaning. A larger
  model should do better, but none was measured.
- **Links can be loose.** They come from how similar the text is, so on files about one broad subject some
  connections are weak.
- **No OCR.** Scanned pages, pictures, charts and equations drawn as images are not read.
- LaTeX is read, not compiled, and `\input` files are not followed. Newspaper stories that jump pages are not rejoined.
- Legacy `.doc` and `.ppt` files are not supported. Windows only for now.
- Only Ollama was run for real; the other providers are untested against their services.

## Upgrading from the Python version

Point ANVITHA at the same `data` folder: notes, chats and settings carry over. Files from the oldest format show
as **Old format** in Library; click **Build notes**. The Python code is still in the history of the `main` branch.

## License

MIT, see `LICENSE`. PDFium (BSD-style) and the bundled fonts (SIL OFL) keep their own licenses.
