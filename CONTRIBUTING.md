# Contributing

ANVITHA is created and owned by [Harshil Gorasiya](https://github.com/N0t-Harshil). It is **not open source** (see
`LICENSE`). Suggestions and bug reports are welcome; ask before you change any code. By sending a change you agree that Harshil Gorasiya may use,
change, license and sell it as part of ANVITHA.

## Quick start
1. Once your request is agreed, fork the repo and create a feature branch.
2. Keep changes focused and add a test when you add logic.
3. Run `cargo test -p anvitha-core` before submitting (no Ollama needed).
4. Open a pull request that says what changes and why.

## Layout
- `core/`: the engine. File readers, ingestion, retrieval, grounding, the vault, providers. All logic belongs here.
- `app/`: the desktop shell. It only passes requests between the screen and the engine.
- `web/`: the screen (plain HTML, CSS, JavaScript; no framework, no build step). Follow `DESIGN.md`.
- `bench/`: the questions and scripts behind the numbers in the README.

## Areas of interest
- Better topic extraction with small models
- Checking answers by meaning, not only by words
- OCR for scanned PDFs
- Charts and images inside documents
- macOS and Linux builds
- Benchmarks on other hardware and models

## Style
- Prefer small, readable functions.
- Mark a known limit with a `shortcut:` comment that says when to upgrade it.
- Treat every uploaded file as untrusted.
