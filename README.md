# ANVITHA

**Created by [Harshil Gorasiya](https://github.com/N0t-Harshil). All rights reserved, see [License](#license).**

ANVITHA is a Windows desktop app that turns your documents into a **vault of linked Markdown notes**, one note
per topic, connects what your files have in common, and answers questions from your files only. Every answer
cites the page, slide or part it came from, and every sentence is checked against that text before you keep it.

It keeps a **map of your files** (`backbone.md`) and follows its links, learns from **your corrections**, and
can check that your files hold an answer before any chat model writes one.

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

### Answers from your files only

- The notes decide whether your files cover the subject at all. If not, ANVITHA says so **without calling the
  model**.
- The answer is written from the original passages closest to your question, by meaning and by keywords, not from
  the notes' summary of them. Facts you typed into a note yourself are included too.
- After the model writes, code removes every sentence and clause those passages do not support, adds the page
  numbers, and lets you see what was removed. If the passages do not answer the question, it says so.
- Citations open the original at the cited page.
- With the answer check installed (below), a question your files do not answer is usually refused before the
  chat model is called.

**Enter** sends the question. **Shift+Enter** starts a new line. **Ctrl+K** searches everything.

### A map it follows, and lessons from you

- **`backbone.md`** lists every file: how it opens, its key words, its topics and the files it links to. Files are
  linked when they share a topic or their text is close; a file with no such link is joined to its closest file.
  Code writes it, so it is there even when a small model finds no topics. In the graph it is the centre that every
  file hangs from.
- **Link following:** search looks at all your passages, then, when a top result comes from a linked file, reads
  one passage from the other file too.
- **`learn.md`** holds your corrections. Press **Wrong? Teach it** under an answer. Ask the same question again and you get your answer back, marked as yours. Nothing else writes to this file.

Whether the map and link following improve answers has not been measured yet. The similarity cut-offs for links
were picked on nine sample files.

### An answer check (optional)

A small model on your computer ([tinyroberta-squad2](https://huggingface.co/deepset/tinyroberta-squad2), 312 MB, downloaded once from Settings) checks that the passages hold an answer before your chat model writes one. Switch it off with **Only answer when my files say so**. It skips overview questions and follow-ups. It does not make an answer complete or correct.

### The rest

Vault browser and editor, a graph of the backbone, topics and files, a change log of every edit, chats that are saved,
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
`nomic-embed-text`, no GPU): Python on 2026-12-31, Rust on 2027-01-01. Medians of three runs on the three sample files and
12 questions (`bench/`).

| | Python | Rust |
|---|---|---|
| Engine start-up | 1.82 s | **0.08 s** |
| Engine memory, idle | 60 MB | **9.5 MB** |
| Engine memory, peak | 91 MB | **19 MB** |
| Time to first word | **3.8 s** | 5.4 s |
| Full answer (median) | 7.8 s | **6.8 s** |
| Full answer (slowest) | 11.0 s | **7.9 s** |
| Reading the three files | 163 s | 99 s |
| Covered questions answered correctly, per run (of 8) | 4, 8, 8 | 7, 7, 8 |
| Unrelated questions refused (of 4) | 4, 4, 4 | 4, 4, 4 |

What these numbers do and don't say:

- **The first word takes longer than in the Python version:** the model now reads whole passages before it
  writes, which is what made answers accurate (see below). The full answer is still quicker.
- **The desktop app with its window uses about 75 MB** of its own memory: the program itself is about 5 MB and
  the rest is the Windows web view that draws the screen. The Python version's 60 MB was a server only; you also
  needed a browser tab, which was not measured.
- **The models are the big cost and have not changed:** Ollama reports about 0.9 to 1.0 GB for the two models.
  After several hundred questions in a row its chat process was seen holding 7.8 GB, probably its prompt cache.
- Reading and answering times depend on the model. It writes different text each run, so read those rows as
  rough, not exact.
- Accuracy is about the same. It is limited by the very small default model.

Run it yourself: `cargo build --release`, then `powershell -File bench\run.ps1`.

## Hallucination: compared with other RAG designs

These results were measured before the map, link following and the answer check were added.

The same nine sample files, the same two models and 48 questions for every system (`bench/compare.py`):
23 the files answer, 20 **trap questions** that are on the right subject but answered nowhere in the files, and
5 unrelated ones.

**This is one run** on a very small set of files, so treat differences of one or two answers as noise.

| | Answered a trap (of 20) | Answered an unrelated question (of 5) | Answers with a number found in no file | Correct (of 23) |
|---|---|---|---|---|
| Model alone, no retrieval | 15 | 5 | 23 | 6 |
| Chunk RAG (embedding search) | 2 | 3 | 1 | 23 |
| Hybrid RAG (embeddings + BM25) | 2 | 2 | 1 | 23 |
| ANVITHA without the sentence check | 3 | 1 | 2 | 23 |
| **ANVITHA** | **2** | **0** | **0** | **23** |

ANVITHA ties plain RAG on covered and trap questions, and does better at turning away unrelated questions and
keeping invented numbers out. The 2 traps it still answers give the replacement interval of inverters and panels
when asked about a warranty or a battery's life: true numbers, wrong question. A check of words and numbers
cannot catch that.

How it got there: the first version wrote answers from the notes' facts and answered **14 of 20** traps. A small
model given short facts recites related ones instead of saying it does not know. Writing from the original
passages fixed most of that.

**Read the score with care.** These 48 questions showed which mistakes to fix, so they are no longer an unseen
test. Choices were also tried on 24 other questions about the same files (12 answerable all answered, 4 of 12
traps answered), where traps did worse than here. No larger model and no large library of files was measured.

"Chunk RAG" and "Hybrid RAG" are plain versions written for this test (top 4 sections, strict prompt), not other
products. All answers are saved in `bench/results/`. Run it: `python bench/compare.py` (needs Python; `--resume`
finishes missing runs).

### Questions that need two files, and a smaller model

20 more questions each need two or more files (`bench/crossfile.json`), asked with the default model. One run.

| | Correct (of 20) |
|---|---|
| Model handed the right passages | 18 |
| **ANVITHA** | **17** |
| Hybrid RAG | 16 |

The same tests with a weaker 1 billion parameter model (`llama3.2:1b`), which also built the notes:

| `llama3.2:1b` | Correct (of 23) | Trap questions answered (of 20) | Unrelated answered (of 5) | Two-file questions (of 20) |
|---|---|---|---|---|
| Hybrid RAG | 22 | 11 | 2 | 12 |
| ANVITHA | 22 | **13** | 0 | **10** |

**ANVITHA does not yet hold up on a model that small.** Saying "that is not in the files" is still left to the
model, and this one rarely does. Checking this in code (rejecting words the files lack) refused 14 of 20 reworded
real questions, and asking the small model to check itself did not work either. The optional answer check
(below) is what replaced them.

### A harder public test: SQuAD 2.0

200 questions from [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) over 50 files: 100 the files answer and
100 they do not, written to look as if they do (`bench/squad.py`). One run, **without** the answer check.

| | Right (of 100) | Wrong | Refused | Answered although the files do not (of 100) |
|---|---|---|---|---|
| `qwen3.5:0.8b`, hybrid RAG | 76 | 22 | 2 | 78 |
| `qwen3.5:0.8b`, ANVITHA | 69 | 25 | 6 | 80 |
| `llama3.2:1b`, hybrid RAG | 61 | 36 | 3 | 86 |
| `llama3.2:1b`, ANVITHA | 61 | 32 | 7 | 83 |

**Without the check, ANVITHA does not beat plain hybrid RAG here:** it is behind with the default model and level
with the smaller one.

### What the answer check changes

Measured in a trial outside the app, on the saved answers. The app's checker gives the same scores as the trial's,
but these tests have **not** been rerun inside the app.

| Trial | Without | With the check |
|---|---|---|
| SQuAD, `qwen3.5:0.8b`: answered although the files do not (of 100) | 80 | 11 |
| SQuAD, `qwen3.5:0.8b`: right (of 100) | 69 | 64 |
| Own 48 questions, `llama3.2:1b`: trap questions answered (of 20) | 13 | 7 |
| Own 48 questions, `llama3.2:1b`: correct (of 23) | 22 | 22 |

The checker learned from SQuAD's training questions, so the SQuAD rows flatter it. The trial judged every question;
the app skips overview questions and follow-ups.

## Install

You need Windows 10 or 11 and, for local models, [Ollama](https://ollama.com):

```powershell
ollama pull qwen3.5:0.8b
ollama pull nomic-embed-text
```

Then run `ANVITHA_2.0.0_x64-setup.exe` (built as below). For the answer check, open Settings and press
**Download the answer checker**. The installed app keeps its data in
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
cargo test -p anvitha-core                 # 46 tests, no Ollama needed (one more needs the checker)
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
     ─► topics/, sources/, sections/, index.md, backbone.md, connections.md, log.md

question ─► corrected before? answer with your correction
         ─► do the notes or passages cover the subject? no: refuse
         ─► 4 passages, by meaning and keywords, plus one from a linked file
         ─► answer check (optional): not there? refuse
         ─► model ─► remove unsupported sentences ─► add page numbers
```

```
data/vault/
├── index.md         every topic and source
├── backbone.md      the map: every file and its links
├── learn.md         your corrections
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

- **A question the files almost cover can still get an answer that misses the point** instead of "not in your vault",
  even with the answer check. With the check, some questions your files do answer are refused.
- **A correction stays in force if the file later changes.** Edit or delete it in `learn.md`.
- The answer check is an English model and was not measured on other languages.
- Answers are written from four passages of the files, so a question that needs many places at once may be
  answered only partly.
  See the comparisons above.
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

**A personal project, not open source. All rights reserved.** You are welcome to try the unchanged app on your own
computer and send suggestions. You may not change it, share it, use it for work or business, or claim it as yours
without written permission. Every fork or permitted use must credit [Harshil Gorasiya](https://github.com/N0t-Harshil)
as the original creator. Use outside these terms may be charged for and pursued under German law. See `LICENSE`. PDFium, the bundled fonts,
the libraries and the downloaded models keep their own licenses.
